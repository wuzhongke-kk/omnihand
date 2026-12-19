"""Feedback-driven A3 scheduling. ROS, command ownership and the clock stay local."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time

import numpy as np

from ._a3.core import InitPoseCandidate, Pose
from .a3_grid import quarter_grid
from .a3_preflight import prepare_bridges
from .a3_state import A3TaskFrame
from .a3_step import A3SingleStepExecutor, _copy_pose
from .action_adapter import StrengthReference
from .robot_state import RobotState
from .safety import SafetyError
from .task_fsm import TaskPhase

TICK_MS = 10
TICK_NS = TICK_MS * 1_000_000


@dataclass(frozen=True)
class RuleCommand:
    """One uncorrected rule reference and the two calibrated grip inputs."""
    frame: A3TaskFrame
    strength: StrengthReference
    # A measured clockwise-positive angle of the active layer, never a command.
    turn_angle_deg: float | None = None


@dataclass(frozen=True)
class ExitSample:
    """Post-motion measurements. The nominal pose and expected grid are goals."""
    frame: A3TaskFrame
    alignment_deg: float
    target_reached: bool


@dataclass(frozen=True, kw_only=True)
class A3Site:
    """Site callbacks supply data only. The executor is the sole motion writer."""
    frame: Callable[[str, int, RobotState], A3TaskFrame]
    plan: Callable[[], np.ndarray | None]
    tail: Callable[[str, int, RobotState, np.ndarray], RuleCommand | ExitSample]
    prefix: Callable[[str, int, RobotState], RuleCommand | None] | None = None
    hand_to_sdk: Callable[[np.ndarray], np.ndarray] | None = None
    strength_to_hand: Callable[[StrengthReference, np.ndarray, RobotState], np.ndarray] | None = None
    start: Callable[[object, InitPoseCandidate | None, Pose, tuple[str, ...]], bool] | None = None
    stop_requested: Callable[[], bool] | None = None
    finish: Callable[[Pose, BaseException | None], None] | None = None

    def validate(self, real: bool):
        required = ("frame", "plan", "tail")
        if real:
            required += ("start", "finish", "stop_requested", "strength_to_hand")
        for name in required:
            if not callable(getattr(self, name)):
                raise SafetyError(f"missing A3 site callback: {name}")


class A3ControlLoop:
    """Prepare a signed sequence before opening ROS, then run one bounded session."""

    def __init__(self, edges: Sequence[str], site: A3Site, *, device="cpu"):
        site.validate(False)
        self.site = site
        self.edges = tuple(edges)
        self.bridges = prepare_bridges(self.edges, hand_to_sdk=site.hand_to_sdk, device=device)
        self.first_bridge = self.bridges[self.edges[0]]
        self._started = False

    def _wait_tick(self):
        s = self.session
        now = s.reader.now_ns
        due = self._start_ns + self.ticks * TICK_NS
        while (remaining := due - now()) > 0:
            self._sleep(remaining / 1e9)
        # Checked again by the executor after planning/inference, before publication.
        s.deadline_ns = due + TICK_NS
        s._check_running()
        self.ticks += 1

    def _finish_tick(self):
        s = self.session
        if s.reader.now_ns() >= s.deadline_ns:
            raise SafetyError("A3 control deadline missed")
        s.deadline_ns = None

    def run(self, session: A3SingleStepExecutor, *, sleep=time.sleep, activate=None) -> dict:
        """Own the control thread. Reuse the host's node, guard and command state."""
        if self._started or session.stopped or session.bridge is not self.first_bridge:
            raise SafetyError("expected a new A3 loop with its prepared first bridge")
        if session._last_stamps is not None or session.current is None:
            raise SafetyError("expected a fresh session with its startup command")
        site = self.site
        site.validate(session.real)
        self._started = True
        self.session, self._sleep, self.ticks = session, sleep, 0
        session.plan = site.plan
        if site.strength_to_hand is not None:
            session.strength_to_hand = site.strength_to_hand
        host_stop = session.stop_requested
        if site.stop_requested is not None:
            def stopped():
                host = host_stop()
                if not isinstance(host, (bool, np.bool_)) or host:
                    return True
                return site.stop_requested()
            session.stop_requested = stopped
        error = None
        results = []
        try:
            session._check_running()
            if (session.reader.now_ns is time.monotonic_ns
                    and time.get_clock_info("monotonic").resolution >= TICK_NS / 1e9):
                raise SafetyError("A3 monotonic clock resolution is too coarse for 10 ms scheduling")
            if site.start is not None and site.start(
                session.node, session.candidate, _copy_pose(session.current), self.edges
            ) is not True:
                raise SafetyError("A3 site rejected startup pose or task readiness")
            if activate is not None:
                activate(session)
            session._check_running()
            self._start_ns = session.reader.now_ns()
            previous_grid = None
            for index, edge in enumerate(self.edges):
                if index:
                    session.begin_next_bridge(self.bridges[edge])
                start = self.ticks
                if site.prefix is not None:
                    previous_grid = self._rules(edge, prefix=True, entry_grid=previous_grid)
                decisions, grid, face = self._bridge(edge, previous_grid)
                previous_grid = self._rules(edge, prefix=False, entry_grid=grid, face=face)
                fsm = session.bridge.fsm
                fsm.transition(TaskPhase.COMPLETE if index + 1 == len(self.edges) else TaskPhase.NEXT_SKILL)
                results.append(dict(edge=edge, ticks=self.ticks - start, ppo_decisions=decisions,
                                    bridge_pass=fsm.bridge_pass, full_skill_pass=fsm.full_skill_pass))
            return dict(mode=session.safety.mode, phase=fsm.phase.value, ticks=self.ticks,
                        published=session.published_count, stages=results)
        except BaseException as exc:
            error = exc
            session.bridge.fsm.fault()
            raise
        finally:
            session.stop()
            session.deadline_ns = None
            session.stop_requested = host_stop
            if site.finish is not None:
                try:
                    site.finish(_copy_pose(session.current), error)
                except BaseException as exc:
                    session.bridge.fsm.fault()
                    if error is None:
                        raise
                    error.add_note(f"A3 handover failed: {exc!r}")

    def _bridge(self, edge, previous_grid):
        s = self.session
        start, decisions, grid, face = self.ticks, 0, previous_grid, None

        def frame(robot):
            nonlocal grid, face
            elapsed = (self.ticks - start - 1) * TICK_MS
            data = self.site.frame(edge, elapsed, robot)
            if data.steps != elapsed:
                raise SafetyError("bridge clock disagrees with scheduler")
            if grid is not None and data.expected_grid != grid:
                raise SafetyError("bridge grid differs from the verified previous state")
            if not s.bridge.fsm.flip:
                if data.working_face not in tuple("URFDLB") or (face and data.working_face != face):
                    raise SafetyError("missing or changing physical working face")
                face = data.working_face
            grid = data.expected_grid
            return data

        while True:
            self._wait_tick()
            result = s.step(frame, keep_for_tail=True)
            self._finish_tick()
            if result.bridge_pass:
                return decisions, grid, face
            if result.decision and not s.bridge.zero_residual:
                decisions += 1

    def _rules(self, edge, *, prefix, entry_grid=None, face=None):
        s = self.session
        fsm = s.bridge.fsm
        sign = fsm.cases[edge]["next_sign"]
        goal_grid = entry_grid
        if prefix:
            fsm.transition(TaskPhase.RULE_PREFIX)
        else:
            if fsm.phase != TaskPhase.RULE_TAIL or not fsm.bridge_pass:
                raise SafetyError("rule tail without verified entry")
            plan = np.array(fsm.window.last_plan, dtype=float, copy=True)
            plan.setflags(write=False)
            if not fsm.flip:
                goal_grid = quarter_grid(entry_grid, face, sign)
        start = self.ticks
        horizon = verify_at = stable_since = None
        peak_turn = 0.
        while True:
            elapsed = (self.ticks - start) * TICK_MS
            self._wait_tick()
            sample = s._read_feedback()
            if prefix:
                item = self.site.prefix(edge, elapsed, sample.robot)
                if item is None:
                    s._check_running()
                    self._finish_tick()
                    fsm.transition(TaskPhase.PPO_BRIDGE)
                    return entry_grid
            else:
                item = self.site.tail(edge, elapsed, sample.robot, plan)
            if not isinstance(item, (RuleCommand, ExitSample)):
                raise SafetyError("invalid rule callback result")
            frame = item.frame
            if prefix:
                if entry_grid is not None and frame.expected_grid != entry_grid:
                    raise SafetyError("unintended grid change during rule prefix")
                entry_grid = frame.expected_grid
            if horizon is None:
                horizon = frame.horizon
            if (not isinstance(horizon, (int, np.integer)) or frame.steps != elapsed
                    or frame.horizon != horizon or elapsed >= horizon):
                raise SafetyError("invalid rule clock or expired horizon")
            if isinstance(item, RuleCommand):
                if verify_at is not None:
                    raise SafetyError("cannot resume motion during verification")
                mid_turn = False
                if not prefix and frame.expected_grid not in (entry_grid, goal_grid):
                    raise SafetyError("unexpected rule grid")
                if not prefix and not fsm.flip and frame.working_face not in (None, face):
                    raise SafetyError("physical working face changed during turn")
                if item.turn_angle_deg is not None:
                    if prefix or fsm.flip or frame.working_face != face:
                        raise SafetyError("unexpected moving layer")
                    angle = item.turn_angle_deg * (1 if sign == "+" else -1)
                    if not np.isfinite(angle) or not peak_turn - 3. <= angle <= 93.:
                        raise SafetyError("incorrect turn direction or angle")
                    peak_turn = max(peak_turn, angle)
                    mid_turn = 3. < angle < 87.
                    if mid_turn and frame.cube.cube_grid is not None:
                        raise SafetyError("aligned grid inconsistent with moving layer")
                if frame.cube.cube_grid is None and not mid_turn:
                    raise SafetyError("missing grid without a measured turn")
                s._checked_inputs(sample, frame, mid_turn=mid_turn)
                if not isinstance(item.strength, StrengthReference):
                    raise SafetyError("missing rule grip strengths")
                strengths = (item.strength.left, item.strength.right)
                if any(v is None or not np.isfinite(v) or v < 0 for v in strengths):
                    raise SafetyError("invalid rule grip strengths")
                target = s.bridge.map_reference(frame.reference_target, waist=s.current.waist,
                                                actuator_names=frame.actuator_names)
                s._apply_target(sample, frame, target, item.strength, mid_turn=mid_turn)
            else:
                if prefix or not elapsed:
                    raise SafetyError("exit requires an executed rule tail")
                inputs = s._checked_inputs(sample, frame)
                if verify_at is None:
                    fsm.transition(TaskPhase.VERIFY)
                    verify_at = elapsed
                if frame.expected_grid != goal_grid:
                    raise SafetyError("unexpected exit grid for signed skill")
                if elapsed - verify_at > 1000:
                    raise SafetyError("exit stability timeout")
                if self._exit_ok(item, inputs):
                    if stable_since is None:
                        stable_since = (elapsed, sample.stamps_ns[0], s._sensor_stamps)
                    ms, stamp, sensors = stable_since
                    duration = fsm.window.cfg.stable_ticks
                    sensors_ready = not s.real or all(
                        t - origin >= duration * 1_000_000 and t > stamp
                        for t, origin in zip(s._sensor_stamps, sensors, strict=True)
                    )
                    if (elapsed - ms >= duration and sample.stamps_ns[0] - stamp >= duration * 1_000_000
                            and sensors_ready):
                        s._check_fresh(sample, frame)
                        s._check_running()
                        if not fsm.record_full_skill(
                            cube_valid=frame.cube.valid, layer_aligned=True, planning_pass=True,
                            contact_valid=inputs.contact_valid, right_contact=inputs.right_contact,
                            pads=inputs.pads, tail_pass=True,
                        ):
                            raise SafetyError("skill exit rejected")
                        self._finish_tick()
                        return goal_grid
                else:
                    stable_since = None
                # Hold the last bounded SDK positions. Never reapply grip to them.
                hold = np.concatenate((s.current.arm, s.current.hand, s.current.waist))
                s._apply_target(sample, frame, hold, None)
            self._finish_tick()

    def _exit_ok(self, item, inputs):
        fsm = self.session.bridge.fsm
        cfg = fsm.window.cfg
        if not isinstance(item.target_reached, (bool, np.bool_)) or not np.isfinite(item.alignment_deg):
            raise SafetyError("invalid measured exit status")
        if fsm.flip and (np.linalg.norm(inputs.pos_error_m) * 1000 > cfg.max_cube_position_error_mm
                         or np.rad2deg(np.linalg.norm(inputs.rot_error_rad)) > cfg.max_cube_rotation_error_deg):
            return False
        return (item.target_reached and item.frame.grid_matches() is True
                and 0 <= item.alignment_deg <= 3. and inputs.speed_ratio <= cfg.max_speed_ratio
                and inputs.contact_valid and inputs.right_contact
                and min(inputs.pads[:2]) >= cfg.left_pad_min_force
                and min(inputs.pads[2:]) >= cfg.right_pad_min_force)
