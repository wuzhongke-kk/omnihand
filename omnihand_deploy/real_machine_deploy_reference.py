"""
OmniHand / A3 Rubik real-machine deployment reference.

This file is intentionally hardware-SDK neutral. Replace HardwareInterface methods
with your real arm and hand SDK. Keep the 9D PPO action contract and the runtime
actuator-name mapping below unchanged until sim2real validation is complete.

Action contract (PPO, shape 9):
  action[0:7] : right-arm 7-DOF residual, in radians
  action[7]   : left-hand strength residual
  action[8]   : right-hand strength residual

Joint output contract:
  The active actuator count is determined at runtime by Controller.actq / Controller.actj.
  The 7 right-arm residuals are added only to `Controller.armq['r']`.
  Left/right strengths are not joint residuals; they become tip-force requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .policy import PPOPolicy
from .task_fsm import EntryWindow, GateConfig


# -----------------------------------------------------------------------------
# 1. Hardware abstraction
# -----------------------------------------------------------------------------

class HardwareInterface(Protocol):
    """The methods a real robot adapter must provide."""

    def read_joint_positions(self) -> np.ndarray:
        """Return active actuator positions in the exact order from JointMapper.names."""
        ...

    def read_joint_velocities(self) -> np.ndarray:
        """Return active actuator velocities."""
        ...

    def read_pad_forces(self) -> np.ndarray:
        """Return [left_thumb, left_index, right_thumb, right_index] forces."""
        ...

    def write_joint_targets(self, target_active: np.ndarray) -> None:
        """Send active actuator targets to the real robot/hand controller."""
        ...

    def write_tip_forces(self, forces: dict[str, np.ndarray]) -> None:
        """Send desired left/right thumb and index forces when supported."""
        ...


@dataclass
class SafetyConfig:
    max_arm_step_rad: float = 0.035
    max_joint_speed_ratio: float = 1.0
    max_entry_speed_ratio: float = 0.05
    max_cube_position_error_mm: float = 3.0
    max_cube_rotation_error_deg: float = 3.0
    max_joint_position_margin_rad: float = 0.01
    control_period_s: float = 0.01


class JointMapper:
    """
    Maps a model's actuator-space target to the runtime active-actuator target.

    In simulation:
      target_64 = full MuJoCo qpos
      target_64[controller.actq] = Nactive actuator command positions
      controller.couple(target_64) fills mimic/finger qpos

    On hardware:
      target_active is the same Nactive actuator positions, ordered by controller.actj.
    """

    def __init__(self, model, controller):
        self.model = model
        self.controller = controller
        self.actuator_ids = np.asarray(controller.actj, dtype=int)
        self.actuator_qpos_ids = np.asarray(controller.actq, dtype=int)
        self.names = [model.joint(int(j)).name for j in self.actuator_ids]
        if len(self.names) != len(set(self.names)) or not all(self.names):
            raise ValueError("controller actuator joint names must be unique and non-empty")
        self.n_actuators = len(self.names)

        self.armq = {
            side: np.asarray(controller.armq[side], dtype=int)
            for side in ("l", "r")
        }
        self.handq = {
            side: np.asarray(controller.handq[side], dtype=int)
            for side in ("l", "r")
        }

        self.right_arm_actuator_indices = np.asarray([
            int(np.flatnonzero(self.actuator_qpos_ids == q)[0])
            for q in self.armq["r"]
        ], dtype=int)

        self.lower_active = np.asarray(controller.bounds[:, 0], dtype=float)
        self.upper_active = np.asarray(controller.bounds[:, 1], dtype=float)
        if self.lower_active.shape != (self.n_actuators,) or self.upper_active.shape != (self.n_actuators,):
            raise ValueError("controller bounds do not match runtime actuator count")
        # Read-only compatibility names retained for callers of the earlier
        # draft.  Their length is self.n_actuators, never assumed to be 36.
        self.lower_36 = self.lower_active
        self.upper_36 = self.upper_active

    def qpos_to_active(self, qpos64: np.ndarray) -> np.ndarray:
        return np.asarray(qpos64[self.actuator_qpos_ids], dtype=float).copy()

    def apply_active_target(self, target64: np.ndarray, target_active: np.ndarray) -> np.ndarray:
        target64 = np.asarray(target64, dtype=float).copy()
        target_active = np.asarray(target_active, dtype=float).reshape(-1)
        if target_active.shape != (self.n_actuators,):
            raise ValueError(f"active target must have shape {(self.n_actuators,)}")
        target_active = np.clip(target_active, self.lower_active, self.upper_active)
        target64[self.actuator_qpos_ids] = target_active
        self.controller.couple(target64)
        return target64

    # Compatibility aliases for the earlier draft's ``36`` names.  They are
    # deliberately dynamic: the runtime count is ``self.n_actuators``.
    qpos_to_36 = qpos_to_active
    apply_36_target = apply_active_target

    def add_right_arm_residual(
        self,
        target64: np.ndarray,
        raw_action_9: np.ndarray,
        residual_scale_rad: float = 0.035,
    ) -> np.ndarray:
        target64 = np.asarray(target64, dtype=float).copy()
        a = np.asarray(raw_action_9, dtype=float).reshape(9)
        target64[self.armq["r"]] += residual_scale_rad * np.clip(a[:7], -1.0, 1.0)
        target64[self.armq["r"]] = np.clip(
            target64[self.armq["r"]],
            self.controller.bounds[
                self.right_arm_actuator_indices, 0
            ],
            self.controller.bounds[
                self.right_arm_actuator_indices, 1
            ],
        )
        self.controller.couple(target64)
        return target64


# -----------------------------------------------------------------------------
# 2. Action filtering and phase target
# -----------------------------------------------------------------------------

@dataclass
class ResidualState:
    applied_action: np.ndarray

    @classmethod
    def initial(cls, dtype=np.float32):
        return cls(applied_action=np.zeros(9, dtype=dtype))


def filter_action(
    state: ResidualState,
    raw_action: np.ndarray,
    action_amplitude: float,
    action_filter_alpha: float,
) -> np.ndarray:
    """Use the exact same exponential filter as training."""
    raw_action = np.asarray(raw_action, dtype=np.float32).reshape(9)
    state.applied_action = (
        action_filter_alpha * action_amplitude * raw_action
        + (1.0 - action_filter_alpha) * state.applied_action
    ).astype(np.float32)
    return state.applied_action.copy()


class PhaseTarget:
    """
    Converts the 9D PPO residual to the model's full target vector.

    Call this once per control period (the original code executes 10 ms blocks,
    so deploy at the same 100 Hz or a faster interpolated loop).
    """

    def __init__(
        self,
        mapper: JointMapper,
        mission,
        run,
        flip: bool,
        case: dict,
    ):
        self.mapper = mapper
        self.mission = mission
        self.run = run
        self.flip = flip
        self.case = case

        self.base_target64 = run.target.copy()
        self.arm_start = None
        self.goal_arm = None
        self.right_grip = None
        self.open_grip = None

    def configure_flip(
        self,
        arm_start: np.ndarray,
        goal_arm: np.ndarray,
        right_grip: np.ndarray,
        open_grip: np.ndarray,
    ) -> None:
        self.arm_start = np.asarray(arm_start).copy()
        self.goal_arm = np.asarray(goal_arm).copy()
        self.right_grip = np.asarray(right_grip).copy()
        self.open_grip = np.asarray(open_grip).copy()

    def update(self, action_9: np.ndarray) -> np.ndarray:
        """Return a full 64D target, and update mission force settings."""
        action_9 = np.asarray(action_9, dtype=float).reshape(9)
        target64 = self.base_target64.copy()

        if getattr(self.run, "track", None) is not None:
            ticks = min(self.run.steps, self.run.time[-1])
            target64[self.mapper.actuator_qpos_ids] = [
                np.interp(ticks, self.run.time, self.run.track[:, i])
                for i in range(self.run.track.shape[1])
            ]

        if self.case.get("rule_reference", False):
            self.mission.strength["r"] = 0.0
            self.mission.strength["l"] = 4.0 + 0.45 * action_9[7]
            target64[self.mapper.armq["r"]] += 0.035 * action_9[:7]
            return target64

        if self.flip:
            phase = float(np.clip((self.run.steps - 240) / 1350.0, 0.0, 1.0))
            opening = float(np.clip(self.run.steps / 400.0, 0.0, 1.0))

            target64[self.mapper.armq["r"]] = (
                self.arm_start + phase * (self.goal_arm - self.arm_start)
            )
            target64[self.mapper.handq["r"]] = (
                self.right_grip + opening * (self.open_grip - self.right_grip)
            )

            self.mission.strength["r"] = max(
                0.0,
                2.0 * (1.0 - opening)
                + 0.45 * action_9[8] * (1.0 - opening),
            )
            self.mission.weight["r"] = 0.46 * (1.0 - opening)
            self.mission.weight["l"] = 0.92 - self.mission.weight["r"]
        else:
            self.mission.strength["r"] = 2.0 + 0.45 * action_9[8]

        target64[self.mapper.armq["r"]] += 0.035 * action_9[:7]
        self.mission.strength["l"] = 2.0 + 0.45 * action_9[7]

        probe_goal = getattr(self, "probe_goal", None)
        if probe_goal is not None:
            ids = self.mapper.armq["l"]
            target64[ids] = (
                self.base_target64[ids]
                + min(1.0, self.run.steps / 500.0)
                * (probe_goal - self.base_target64[ids])
            )

        self.mapper.controller.couple(target64)
        return target64


# -----------------------------------------------------------------------------
# 3. Baseline / simulation controller interface
# -----------------------------------------------------------------------------

class BaselineAdapter:
    """
    Thin reference adapter around Baseline + SolveMission.

    For deployment, initialize the same model and snapshots used in your case.
    Do not recreate a new Mission object while the live chain is in progress.
    """

    def __init__(self, run, mission, controller):
        self.run = run
        self.mission = mission
        self.controller = controller
        self.mapper = JointMapper(run.m, controller)

    def set_full_target(self, target64: np.ndarray) -> np.ndarray:
        target64 = np.asarray(target64).copy()
        target64[self.controller.actq] = np.clip(
            target64[self.controller.actq],
            self.controller.bounds[:, 0],
            self.controller.bounds[:, 1],
        )
        self.controller.couple(target64)
        self.run.target[:] = target64
        return target64

    def advance_simulation(self, ticks: int = 10) -> None:
        self.mission.advance(ticks)


# -----------------------------------------------------------------------------
# 4. Entry gate, native tail, and safety monitoring
# -----------------------------------------------------------------------------

class EntryGate:
    """Apply the same 10 ms entry checks to a live native mission."""

    def __init__(
        self, mission, run, cube, nominal_cube_position, nominal_cube_rotation,
        flip: bool, cfg: GateConfig, *, goal_arm=None, right_start=None, plan=None,
    ):
        self.mission = mission
        self.run = run
        self.cube = cube
        self.nominal_cube_position = np.array(nominal_cube_position, dtype=float)
        self.nominal_cube_rotation = np.array(nominal_cube_rotation, dtype=float)
        self.expected = mission.expected()
        self.flip = flip
        self.cfg = cfg
        self.goal_arm = None if goal_arm is None else np.asarray(goal_arm, dtype=float).reshape(7)
        self.plan = plan
        if flip:
            if right_start is None:
                right_start = mission.wrist("r")[0]
            self.right_start = np.array(right_start, dtype=float)
            direction = self.right_start - self.nominal_cube_position
            if np.linalg.norm(direction) < 1.e-9:
                raise ValueError("undefined right retreat direction")
            self.outward = direction / np.linalg.norm(direction)
        self.window = EntryWindow(flip, cfg)

    @property
    def stable_ticks(self):
        return self.window.stable_ticks

    @property
    def last_plan(self):
        return self.window.last_plan

    @property
    def last_plan_step(self):
        return self.window.last_plan_step

    def measure(self):
        xyz, rot = self.mission.cube_pose()
        dx = float(np.linalg.norm(xyz - self.nominal_cube_position) * 1000.0)
        dr = float(np.degrees(Rotation.from_matrix(rot @ self.nominal_cube_rotation.T).magnitude()))
        pads, right_contact = self.run.contacts()
        return dx, dr, np.asarray(pads), right_contact

    def ready(self) -> tuple[bool, dict]:
        dx, dr, pads, right_contact = self.measure()
        retreat, error = np.nan, np.nan
        if self.flip:
            wrist = self.mission.wrist("r")[0]
            retreat = float((wrist - self.right_start) @ self.outward * 1000.)
        elif self.goal_arm is not None:
            actual = self.run.d.qpos[self.mission.c.armq["r"]]
            error = float(np.linalg.norm(actual - self.goal_arm))
        grid = self.cube.decode(self.run.d)[0]
        valid = getattr(self.run, "contact_valid", None)
        if valid is None:
            # Only native simulation has an intrinsic cube-contact measurement.
            import sys
            valid = isinstance(self.run.d, getattr(sys.modules.get("mujoco"), "MjData", ()))
        result = self.window.update(
            step=self.run.steps, grid_matches=None if grid is None else grid == self.expected,
            position_mm=dx, rotation_deg=dr, speed_ratio=self.run.speed_ratio,
            pads=pads, right_contact=right_contact, retreat_mm=retreat, wrist_error_rad=error,
            contact_valid=valid,
            plan=self.plan,
        )
        return result.passed, {
            "position_mm": dx, "rotation_deg": dr, "pads": pads.tolist(),
            "right_contact": right_contact, "stable_ms": self.stable_ticks,
            "retreat_mm": retreat if self.flip else None,
            "wrist_error_rad": error if not self.flip else None,
            "reason": result.reason,
        }


class TailExecutor:
    """Execute the native turn or flip path only after the entry gate passes."""

    def __init__(self, mission, run, case: dict, flip: bool, carry_goal: Optional[tuple] = None):
        self.mission = mission
        self.run = run
        self.case = case
        self.flip = flip
        self.carry_goal = carry_goal

    def plan(self):
        """Return None on recoverable native planning failure, as in Bridge.step."""
        from a3_rubik.mission import PlanningFailure
        from .carry import carry_path

        try:
            if not self.flip:
                return self.mission.stroke_path(self.case["face"], self.case["next_sign"] == "+")
            if self.carry_goal is None:
                raise ValueError("carry_goal is required before flip planning")
            goal, rotation = self.carry_goal
            closed = self.mission.closed["r"]
            self.mission.closed["r"] = False
            try:
                return carry_path(self.mission, goal, rotation.as_matrix(), np.zeros(3),
                                  samples=81 if self.case.get("rule_reference") else 41)
            finally:
                self.mission.closed["r"] = closed
        except PlanningFailure:
            return None

    def execute(self, last_plan) -> str:
        if last_plan is None:
            raise RuntimeError("entry passed without a valid plan")
        m = self.mission
        if not self.flip:
            face = self.case["face"]
            sign = self.case["next_sign"]
            original = m.stroke_path
            m.stroke_path = lambda *_args, **_kwargs: last_plan
            try:
                m.quarter(face, sign == "+")
                self.run.stable(m.expected())
            finally:
                m.stroke_path = original
            return face + ("" if sign == "+" else "'")

        if self.carry_goal is None:
            raise RuntimeError("carry_goal is required for flip deployment")
        from a3_rubik.cube import FACES, NORMALS
        from .carry import check_target, fast_01

        center, rotation = self.carry_goal
        expected = m.expected()
        axis = m.cube_pose()[1] @ NORMALS[FACES.index(self.case["face"])]
        face = FACES[int(np.argmax(NORMALS @ rotation.inv().apply(axis)))]
        with fast_01(m):
            m.closed["r"] = False
            m.strength["l"] = 4.0
            m.weight.update(l=.92, r=0.)
            m.execute(last_plan, ["l"], seconds=5.)
            self.run.stable(expected, "left")
            m.station = m.frame(face)
            m.top = m.right_face = face
            m.right_spin = m.approach("r", face, (180., 90., 0., 270.))
            m.regrip_left(face)
            self.run.stable(expected)
            check_target(m, center, rotation.as_matrix())
        return "flip"


# -----------------------------------------------------------------------------
# 5. Sim2sim/sim2real runtime wrapper
# -----------------------------------------------------------------------------

@dataclass
class DeployConfig:
    action_amplitude: float = 1.0
    action_filter_alpha: float = 0.4
    control_period_s: float = 0.01
    max_arm_target_step_rad: float = 0.035
    stop_on_safety_violation: bool = True
    allow_real_motion: bool = False


class ResidualRuntime:
    """
    Shared runtime for MuJoCo and real hardware.

    The policy sees exactly the 60D observation used by training.  In real
    hardware, build the same observation fields from measured/estimated state.
    """

    def __init__(
        self,
        policy,
        mapper: JointMapper,
        baseline: BaselineAdapter,
        hardware: Optional[HardwareInterface],
        cfg: DeployConfig,
        get_observation: Callable[[object], np.ndarray],
    ):
        self.policy = policy
        self.mapper = mapper
        self.baseline = baseline
        self.hardware = hardware
        self.cfg = cfg
        if hardware is not None and not cfg.allow_real_motion:
            raise RuntimeError(
                "real hardware output is disabled; use offline/shadow mode until "
                "baseline, sensor, actuator mapping and safety validation are complete"
            )
        self.get_observation = get_observation
        self.residual_state = ResidualState.initial()
        self.last_target_active = np.asarray(mapper.qpos_to_active(baseline.run.d.qpos), dtype=float)

    def infer_action(self, live_state: object) -> np.ndarray:
        obs = np.asarray(self.get_observation(live_state), dtype=np.float32)
        if obs.shape != (60,):
            raise RuntimeError(f"Expected 60D observation, got {obs.shape}")

        # SB3 deterministic=True; on hardware, disable exploration and action noise.
        if isinstance(self.policy, PPOPolicy):
            return self.policy.predict(obs)
        action, _ = self.policy.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(9)

    def step(
        self,
        live_state: object,
        phase_target: PhaseTarget,
        *,
        held_action: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        case = phase_target.case
        if held_action is None:
            raw_action = (np.zeros(9, np.float32) if case.get("verification_kind") == "zero_residual"
                          else self.infer_action(live_state))
            action = filter_action(
                self.residual_state, raw_action,
                case.get("action_amplitude", self.cfg.action_amplitude),
                case.get("action_filter_alpha", self.cfg.action_filter_alpha),
            )
        else:
            raw_action = held_action
            action = self.residual_state.applied_action
        target64 = phase_target.update(action)

        target_active = self.mapper.qpos_to_active(target64)
        target_active = np.clip(target_active, self.mapper.lower_active, self.mapper.upper_active)

        # Positional rate limit is mandatory between policy decisions.
        delta = target_active - self.last_target_active
        max_delta = (
            self.cfg.max_arm_target_step_rad
            * self.cfg.control_period_s
            / 0.01
        )
        target_active = self.last_target_active + np.clip(delta, -max_delta, max_delta)
        self.last_target_active = target_active.copy()

        if self.hardware is None:
            # Sim2sim / sim2real simulation mode.
            target64 = self.mapper.apply_active_target(target64, target_active)
            self.baseline.set_full_target(target64)
            self.baseline.advance_simulation(10)
        else:
            # Real hardware: send only the runtime active actuator targets.
            self.hardware.write_joint_targets(target_active)

            left_strength = phase_target.mission.strength["l"]
            right_strength = phase_target.mission.strength["r"]
            self.hardware.write_tip_forces({
                "l": np.asarray([left_strength, left_strength]),
                "r": np.asarray([right_strength, right_strength]),
            })

        return target_active, {
            "raw_action": raw_action.tolist(),
            "filtered_action": action.tolist(),
            "target_active": target_active.tolist(),
            "active_joint_names": list(self.mapper.names),
        }


# -----------------------------------------------------------------------------
# 6. Minimal deployment loop
# -----------------------------------------------------------------------------

def deployment_loop(
    runtime: ResidualRuntime,
    phase_target: PhaseTarget,
    gate: EntryGate,
    tail_executor: TailExecutor,
    stop_requested: Callable[[], bool],
    *,
    stride: int = 40,
) -> dict:
    """Reference loop. Replace live_state assembly with the real robot stack."""
    bridge_pass = False
    full_pass = False
    gate_status, status = {}, {}
    if gate.flip != tail_executor.flip or gate.flip != phase_target.flip:
        raise ValueError("inconsistent skill type")
    if gate.plan is None:
        gate.plan = tail_executor.plan
    if gate.goal_arm is None and not gate.flip:
        if phase_target.goal_arm is None:
            raise ValueError("turn entry requires the reference seven-joint goal_arm")
        gate.goal_arm = np.asarray(phase_target.goal_arm).reshape(7)

    if stride <= 0 or stride % 10:
        raise ValueError("stride must be a positive multiple of 10 ticks")
    elapsed = 0
    while not stop_requested():
        live_state = runtime.baseline.run.d if runtime.hardware is None else None
        held = np.asarray(status["raw_action"]) if elapsed % stride else None
        _, status = runtime.step(live_state, phase_target, held_action=held)
        elapsed += 10

        passed, gate_status = gate.ready()
        if gate.window.faulted:
            break
        if passed:
            bridge_pass = True
            break

    if bridge_pass and not stop_requested():
        last_plan = gate.last_plan
        full_pass = bool(tail_executor.execute(last_plan))

    return {
        "bridge_pass": bridge_pass,
        "full_skill_pass": full_pass,
        "gate": gate_status,
        "last_status": status,
    }
