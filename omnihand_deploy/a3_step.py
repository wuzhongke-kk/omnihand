"""An OmniHand tick on the A3 command path. No policy chunk or background publisher."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from ._a3 import core
from ._a3.executor import CONFIRM_TOKEN, publish_hold_once, require_arm_compliance
from ._a3.side_scope import A3SideScope
from .a3_state import A3Feedback, A3StateAdapter, A3TaskFrame
from .action_adapter import StrengthReference
from .bridge import BridgeProposal, PPOBridge
from .robot_state import RobotState
from .safety import SafetyError, SafetyPolicy
from .task_fsm import TaskPhase


def check_motion_args(args):
    if (getattr(args, "confirm_token", None) != CONFIRM_TOKEN
            or any(getattr(args, flag, False) for flag in ("validate_only", "dry_run", "init_only"))):
        raise SafetyError("A3 motion authorization absent or read-only mode selected")
    if getattr(args, "arm_execution_mode", None) != "gravity-compliance":
        raise SafetyError("A3 requires gravity-compliance")
    rate = getattr(args, "control_rate", None)
    if rate is None or not np.isfinite(rate) or rate <= 0:
        raise SafetyError("invalid A3 control frequency")


@dataclass(frozen=True)
class A3StepResult:
    feedback: A3Feedback
    command: core.Pose
    proposal: BridgeProposal | None
    limits: dict[str, float]
    decision: bool
    motion_published: bool
    bridge_pass: bool = False


def _copy_pose(pose):
    return core.Pose.from_state(np.concatenate((pose.arm, pose.hand, pose.waist)))


class A3SingleStepExecutor:
    """One instance per signed bridge. The host owns ROS, MDU, scheduling and stop handling.

    Pass the active executor's node, args, current command and templates. Default
    shadow mode never calls a publisher. The real path is opt-in and requires
    calibrated hand conversion and time-stamped task feedback.
    """

    def __init__(
        self, node, bridge: PPOBridge, *, args=None, current=None, candidate=None,
        lower_lock=None, side_scope=None, safety: SafetyPolicy | None = None,
        state_adapter: A3StateAdapter | None = None,
        strength_to_hand: Callable[[StrengthReference, np.ndarray, RobotState], np.ndarray] | None = None,
        stop_requested: Callable[[], bool] = lambda: False,
        plan: Callable[[], np.ndarray | None] | None = None,
    ):
        self.node, self.bridge, self.args = node, bridge, args
        self.candidate, self.lower_lock = candidate, lower_lock
        self.scope = side_scope or A3SideScope(("left", "right"))
        self.safety = safety or SafetyPolicy()
        self.reader = state_adapter or A3StateAdapter(max_age_s=getattr(node, "max_state_age_s", .1))
        self.strength_to_hand = strength_to_hand
        self.stop_requested, self.plan = stop_requested, plan
        self.current = _copy_pose(current) if current is not None else None
        if self.current is not None:
            core.validate_pose(self.current)
        self.stopped = False
        self.published_count = 0
        self.deadline_ns: int | None = None
        self._sensor_stamps = None
        self._last_step = self._last_stamps = self._last_publish_ns = None
        self._first_step = self._horizon = None
        self.stride = bridge.fsm.skills["stride"]
        if self.stride <= 0 or self.stride % 10:
            raise ValueError("PPO stride must be a multiple of 10 ms")
        if self.real:
            if current is None or candidate is None or args is None:
                raise SafetyError("real execution needs the active A3 command, templates and args")
            check_motion_args(args)
            if tuple(args.active_sides) != self.scope.active_sides:
                raise SafetyError("active sides differ from A3 startup configuration")
            if not callable(strength_to_hand):
                raise SafetyError("a calibrated strength_to_hand converter is required")
            if not callable(plan):
                raise SafetyError("real execution needs an entry planner")
            if bridge.fsm.cases[bridge.fsm.edge]["verification_kind"] == "stopped_latest_needs_validation":
                raise SafetyError("unvalidated checkpoint is restricted to offline testing")
            if args.lock_lower != (lower_lock is not None):
                raise SafetyError("lower lock differs from A3 startup configuration")
            if self.scope.is_scoped and self.scope.locked_pose is None:
                raise SafetyError("inactive sides require the A3 startup lock")
            core.validate_arm_template(candidate.arm_template)
            core.validate_hand_template(candidate.hand_template)
            core.validate_waist_height(candidate.waist_height)
            self.node.verify_consumers(include_lower=args.lock_lower)
            if self.node.publisher_conflicts(include_lower=args.lock_lower):
                raise SafetyError("A3 command publisher conflict")
            self._check_running()
        bridge.reset()
        bridge.fsm.transition(TaskPhase.PPO_BRIDGE)

    @property
    def real(self):
        return self.safety.mode == "real" and self.safety.allow_real_motion

    def stop(self):
        self.stopped = True

    def begin_next_bridge(self, bridge: PPOBridge) -> None:
        """Switch only after verified exit. Keep all transport and motion state."""
        self._check_running()
        previous = self.bridge.fsm
        if previous.phase != TaskPhase.NEXT_SKILL or not previous.full_skill_pass:
            raise SafetyError("previous skill did not pass")
        case = bridge.fsm.cases[bridge.fsm.edge]
        if self.real and case["verification_kind"] == "stopped_latest_needs_validation":
            raise SafetyError("unvalidated checkpoint is restricted to offline testing")
        if bridge.fsm.skills["stride"] != self.stride:
            raise SafetyError("inconsistent PPO stride")
        self.bridge = bridge
        self._last_step = self._first_step = self._horizon = None
        bridge.reset()
        bridge.fsm.transition(TaskPhase.PPO_BRIDGE)

    def _check_running(self):
        stop = self.stopped or self.stop_requested()
        if not isinstance(stop, (bool, np.bool_)) or stop:
            raise SafetyError("stop_requested")
        if self.real:
            check_motion_args(self.args)
            maximum = getattr(self.args, "max_actions", 0)
            if maximum and self.published_count >= maximum:
                raise SafetyError("A3 action limit reached")
            require_arm_compliance(self.args)
        if self.deadline_ns is not None and self.reader.now_ns() >= self.deadline_ns:
            raise SafetyError("A3 control deadline missed")

    def _check_fresh(self, sample, frame, *, mid_turn=False):
        self.reader.fresh(*sample.stamps_ns)
        if self.real:
            self.reader.fresh(frame.cube.timestamp_ns, frame.tactile_timestamp_ns)
            stamps = (frame.cube.timestamp_ns, frame.tactile_timestamp_ns)
            if self._sensor_stamps is not None and any(
                t < p for t, p in zip(stamps, self._sensor_stamps, strict=True)
            ):
                raise SafetyError("regressing cube or tactile timestamp")
            self._sensor_stamps = stamps
            if (frame.tactile is None or not isinstance(frame.tactile.contact_valid, (bool, np.bool_))
                    or not frame.tactile.contact_valid
                    or frame.tactile.source != "o10_cube_normal_force_sum"):
                raise SafetyError("real execution requires calibrated cube tactile feedback")
            unaligned = (mid_turn and self.bridge.fsm.phase == TaskPhase.RULE_TAIL
                         and not self.bridge.fsm.flip and frame.cube.cube_grid is None)
            if ((frame.grid_matches() is not True and not unaligned) or not isinstance(frame.expected_grid, str)
                    or len(frame.expected_grid) != 54
                    or any(frame.expected_grid.count(c) != 9 for c in "URFDLB")):
                raise SafetyError("unverified cube facelets")
        else:
            for stamp in (frame.cube.timestamp_ns, frame.tactile_timestamp_ns):
                if stamp is not None:
                    self.reader.fresh(stamp)

    def _limits(self):
        if self.args is None:
            return {}
        limits = dict(max_arm_step=self.args.max_arm_step, max_hand_step=self.args.max_hand_step,
                      max_waist_step=self.args.max_waist_step)
        if getattr(self.args, "control_rate", None) is not None:
            # A3 per-step bounds are tied to its configured frequency. A faster
            # host must not multiply the allowed displacement per second.
            dt = .01
            if self._last_publish_ns is not None:
                dt = min(dt, (self.reader.now_ns() - self._last_publish_ns) / 1.e9)
            scale = min(1., self.args.control_rate * dt)
            for key, maximum in zip(limits, (core.HARD_MAX_ARM_STEP, core.HARD_MAX_HAND_STEP,
                                            core.HARD_MAX_WAIST_STEP), strict=True):
                if not 0 < limits[key] <= maximum:
                    raise SafetyError(f"invalid A3 {key}")
                limits[key] *= scale
        return limits

    def _read_feedback(self) -> A3Feedback:
        self._check_running()
        sample = self.reader.read(self.node)
        if self._last_stamps is not None:
            previous = self._last_stamps
            if (sample.stamps_ns[0] <= previous[0]
                    or any(t < p for t, p in zip(sample.stamps_ns, previous, strict=True))):
                raise SafetyError("repeated arm feedback or regressing timestamp")
        self._last_stamps = sample.stamps_ns
        if self.current is None:
            self.current = core.Pose.from_state(sample.robot.qpose)
        return sample

    def _checked_inputs(self, sample, frame, *, mid_turn=False):
        self._check_fresh(sample, frame, mid_turn=mid_turn)
        inputs = self.reader.inputs(sample, frame)
        if inputs.speed_ratio > 1.:
            raise SafetyError("measured joint speed exceeds training limit")
        if frame.grid_matches() is False:
            raise SafetyError("unintended grid change")
        return inputs

    def step(self, task: A3TaskFrame | Callable[[RobotState], A3TaskFrame], *,
             keep_for_tail: bool = False) -> A3StepResult:
        """Read once and issue at most one command. Any fault latches the session closed."""
        if self.stopped:
            raise SafetyError("stop_requested")
        try:
            if self.bridge.fsm.phase != TaskPhase.PPO_BRIDGE:
                raise SafetyError("PPO step outside bridge phase")
            sample = self._read_feedback()
            frame = task(sample.robot) if callable(task) else task
            return self._tick(sample, frame, keep_for_tail)
        except Exception:
            self.stop()
            self.bridge.fsm.fault()
            raise

    def _tick(self, sample, frame, keep_for_tail):
        if (not isinstance(frame.steps, (int, np.integer)) or not isinstance(frame.horizon, (int, np.integer))
                or frame.steps < 0 or frame.steps > frame.horizon or frame.horizon <= 0):
            raise SafetyError("invalid control clock or expired horizon")
        if self._last_step is None:
            self._first_step, self._horizon = frame.steps, frame.horizon
            self._stable_since_ns = sample.stamps_ns[0]
            self._stable_sensors = (frame.cube.timestamp_ns, frame.tactile_timestamp_ns)
        elif frame.steps != self._last_step + 10 or frame.horizon != self._horizon:
            raise SafetyError("expected consecutive 10 ms A3 ticks and a fixed horizon")

        fsm = self.bridge.fsm
        inputs = self._checked_inputs(sample, frame)
        if self._last_step is not None:
            # Don't authorize a tail just because the caller advanced a logical clock.
            # If the last sample arrived a little early, wait for the next tick.
            elapsed_ns = sample.stamps_ns[0] - self._stable_since_ns
            interval_ns = fsm.window.cfg.stable_ticks * 1_000_000
            ready = elapsed_ns >= interval_ns
            if self.real:
                ready &= all(t - origin >= interval_ns and t > self._stable_since_ns
                             for t, origin in zip(self._sensor_stamps, self._stable_sensors, strict=True))
            if fsm.update_entry(inputs, grid_matches=frame.grid_matches(), plan=self.plan if ready else None):
                self._check_fresh(sample, frame)
                self._check_running()
                fsm.transition(TaskPhase.RULE_TAIL)
                if not keep_for_tail:
                    self.stop()
                return A3StepResult(sample, _copy_pose(self.current), None, {}, False, False, True)
            if fsm.window.stable_ticks == 0:
                self._stable_since_ns = sample.stamps_ns[0]
                self._stable_sensors = self._sensor_stamps
            if fsm.phase == TaskPhase.FAULT:
                raise SafetyError("entry gate fault")
        if frame.steps >= self._horizon:
            raise SafetyError("PPO bridge timed out")
        inputs = replace(inputs, stable_ms=fsm.window.stable_ticks)
        decide = (frame.steps - self._first_step) % self.stride == 0
        wrist = self.reader.left_wrist(sample, frame) if self.bridge.bimanual else None
        proposal = self.bridge.propose(
            inputs, frame.reference_target, actuator_names=frame.actuator_names,
            waist=self.current.waist, left_wrist=wrist, decide=decide,
        )
        command, stats = self._apply_target(sample, frame, proposal.target, proposal.strength)
        self._last_step = frame.steps
        return A3StepResult(sample, command, proposal, stats, decide, self.real)

    def _apply_target(self, sample, frame, target, strength, *, mid_turn=False):
        """Single bounded command path shared by PPO and the rule controller."""
        robot = sample.robot
        live = core.Pose.from_state(robot.qpose)
        requested = np.array(target, dtype=np.float64, copy=True)
        self.safety.validate_target(requested)
        requested[34:] = self.current.waist
        if self.strength_to_hand is not None and strength is not None:
            hand = np.asarray(self.strength_to_hand(strength, requested[14:34].copy(), robot),
                              dtype=np.float64)
            if hand.shape != (20,) or not np.isfinite(hand).all() or np.any((hand < 0) | (hand > 4095)):
                raise SafetyError("invalid hand conversion, expected 20 A3 SDK positions")
            requested[14:34] = hand
        self.safety.validate_target(requested)
        if np.any((requested[14:34] < 0) | (requested[14:34] > 4095)):
            raise SafetyError("invalid SDK hand reference")
        scoped = self.scope.hold_state(requested, robot.qpose)
        command, stats = core.bounded_action(self.current, scoped, **self._limits())
        command = self.scope.hold_pose(command, live)
        core.validate_pose(command)
        self._check_fresh(sample, frame, mid_turn=mid_turn)
        self._check_running()
        if self.real:
            command = publish_hold_once(self.node, command, candidate=self.candidate,
                                        lower_lock=self.lower_lock, side_scope=self.scope)
            self.published_count += 1
            self._last_publish_ns = self.reader.now_ns()
            core.validate_pose(command)
        self.current = _copy_pose(command)
        return command, stats
