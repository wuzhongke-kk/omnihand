"""
OmniHand / A3 Rubik real-machine deployment reference.

This file is intentionally hardware-SDK neutral. Replace HardwareInterface methods
with your real arm and hand SDK. Keep the 9D PPO action contract unchanged until sim2real validation is complete.
Actuator dimensions and names must always come from the runtime Controller/model.

Action contract (PPO, shape 9):
  action[0:7] : right-arm 7-DOF residual, in radians
  action[7]   : left-hand strength residual
  action[8]   : right-hand strength residual

Joint output contract:
  Active actuator dimension is runtime: len(Controller.actq) == len(Controller.actj).
  The 7 right-arm residuals are added only to `Controller.armq['r']`.
  Left/right strengths are not actuator residuals; they become tip-force requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol
import time

import numpy as np
from scipy.spatial.transform import Rotation


# -----------------------------------------------------------------------------
# 1. Hardware abstraction
# -----------------------------------------------------------------------------

class HardwareInterface(Protocol):
    """The methods a real robot adapter must provide."""

    def read_joint_positions(self) -> np.ndarray:
        """Return len(JointMapper.names) actuator positions in JointMapper.names order."""
        ...

    def read_joint_velocities(self) -> np.ndarray:
        """Return actuator velocities in JointMapper.names order."""
        ...

    def read_pad_forces(self) -> np.ndarray:
        """Return [left_thumb, left_index, right_thumb, right_index] forces."""
        ...

    def write_joint_targets(self, target_actuators: np.ndarray) -> None:
        """Send runtime actuator targets to the real robot/hand controller."""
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
    Maps runtime actuator indices to a hardware target vector.

    In simulation:
      target_qpos = full MuJoCo qpos
      target_qpos[controller.actq] = controller actuator command positions
      controller.couple(target_qpos) fills mimic/finger qpos

    On hardware:
      target_actuators is ordered by runtime Controller.actj names.
      Do not infer 34/36/other from manifest comments; derive it here.
    """

    def __init__(self, model, controller):
        self.model = model
        self.controller = controller
        self.actuator_ids = np.asarray(controller.actj, dtype=int).reshape(-1)
        self.actuator_qpos_ids = np.asarray(controller.actq, dtype=int).reshape(-1)
        self.names = [model.joint(int(j)).name for j in self.actuator_ids]

        self.actuator_count = len(self.names)
        runtime_nu = int(getattr(model, "nu", self.actuator_count))

        if len(self.actuator_ids) != len(self.actuator_qpos_ids):
            raise RuntimeError("Controller.actj and Controller.actq lengths differ")
        if self.actuator_count != runtime_nu:
            raise RuntimeError(
                f"Runtime actuator count mismatch: len(actj)={self.actuator_count}, model.nu={runtime_nu}"
            )
        if len(set(self.names)) != self.actuator_count:
            raise RuntimeError("Duplicate actuator joint names in runtime model")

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

        self.lower_actuators = np.asarray(controller.bounds[:, 0], dtype=float).reshape(-1)
        self.upper_actuators = np.asarray(controller.bounds[:, 1], dtype=float).reshape(-1)
        if len(self.lower_actuators) != self.actuator_count or len(self.upper_actuators) != self.actuator_count:
            raise RuntimeError("Controller.bounds size differs from runtime actuator count")

    def validate_actuator_vector(self, value: np.ndarray, label: str) -> np.ndarray:
        vector = np.asarray(value, dtype=float).reshape(-1)
        if len(vector) != self.actuator_count:
            raise RuntimeError(
                f"{label}: expected runtime actuator count {self.actuator_count}, got {len(vector)}"
            )
        return vector

    def qpos_to_actuators(self, qpos64: np.ndarray) -> np.ndarray:
        return self.validate_actuator_vector(
            qpos64[self.actuator_qpos_ids], "qpos actuator target"
        )

    def apply_actuator_target(self, target64: np.ndarray, target_actuators: np.ndarray) -> np.ndarray:
        target64 = np.asarray(target64, dtype=float).copy()
        target_actuators = self.validate_actuator_vector(target_actuators, "actuator target")
        target_actuators = np.clip(target_actuators, self.lower_actuators, self.upper_actuators)
        target64[self.actuator_qpos_ids] = target_actuators
        self.controller.couple(target64)
        return target64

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

@dataclass
class GateConfig:
    stable_ticks: int = 100
    left_pad_min_force: float = 0.5
    right_pad_min_force: float = 0.5
    max_cube_position_error_mm: float = 3.0
    max_cube_rotation_error_deg: float = 3.0
    max_speed_ratio: float = 0.05


class EntryGate:
    def __init__(
        self,
        mission,
        run,
        cube,
        nominal_cube_position,
        nominal_cube_rotation,
        flip: bool,
        cfg: GateConfig,
    ):
        self.mission = mission
        self.run = run
        self.cube = cube
        self.nominal_cube_position = np.asarray(nominal_cube_position)
        self.nominal_cube_rotation = np.asarray(nominal_cube_rotation)
        self.flip = flip
        self.cfg = cfg

        self.stable_ticks = 0
        self.last_plan = None
        self.last_plan_step = -200

    def measure(self):
        xyz, rot = self.mission.cube_pose()
        dx = float(np.linalg.norm(xyz - self.nominal_cube_position) * 1000.0)
        dr = float(Rotation.from_matrix(
            rot @ self.nominal_cube_rotation.T
        ).magnitude() * 180.0 / np.pi)
        pads, right_contact = self.run.contacts()
        return dx, dr, np.asarray(pads), bool(right_contact)

    def ready(self) -> tuple[bool, dict]:
        dx, dr, pads, right_contact = self.measure()
        healthy = (
            min(pads[:2]) >= self.cfg.left_pad_min_force
            and dx <= self.cfg.max_cube_position_error_mm
            and dr <= self.cfg.max_cube_rotation_error_deg
            and self.run.speed_ratio <= self.cfg.max_speed_ratio
        )

        if self.flip:
            ready = (not right_contact)  # retreat requirement is added in real state
        else:
            right_ready = min(pads[2:]) >= self.cfg.right_pad_min_force
            ready = right_ready

        if healthy and ready:
            self.stable_ticks += 10
        else:
            self.stable_ticks = 0

        return self.stable_ticks >= self.cfg.stable_ticks, {
            "position_mm": dx,
            "rotation_deg": dr,
            "pads": pads.tolist(),
            "right_contact": right_contact,
            "stable_ms": self.stable_ticks,
        }


class TailExecutor:
    """Execute the native turn or flip path only after the entry gate passes."""

    def __init__(self, mission, run, case: dict, flip: bool, carry_goal: Optional[tuple] = None):
        self.mission = mission
        self.run = run
        self.case = case
        self.flip = flip
        self.carry_goal = carry_goal

    def execute(self, last_plan) -> str:
        if not self.flip:
            face = self.case["face"]
            sign = self.case["next_sign"]
            token = face + ("" if sign == "+" else "'")

            original = self.mission.stroke_path
            self.mission.stroke_path = lambda *_args, **_kwargs: last_plan
            try:
                self.mission.quarter(face, sign == "+")
                self.run.stable(
                    self.run.cube_decode_expected if hasattr(self.run, "cube_decode_expected")
                    else None
                )
            finally:
                self.mission.stroke_path = original
            return token

        if last_plan is None:
            raise RuntimeError("Flip entry passed without a valid carry plan")

        start, rot = self.mission.cube_pose()
        initial = Rotation.from_matrix(rot)

        self.mission.closed["r"] = False
        self.mission.strength["l"] = 4.0
        self.mission.weight.update(l=0.92, r=0.0)
        self.mission.execute(last_plan, ["l"], seconds=5.0)

        if self.carry_goal is None:
            raise RuntimeError("carry_goal is required for flip deployment")
        carry_center, carry_rot = self.carry_goal

        pos, rot = self.mission.cube_pose()
        position_error = float(np.linalg.norm(pos - carry_center))
        rotation_error = float((carry_rot * Rotation.from_matrix(rot).inv()).magnitude())
        if position_error > 0.003 or rotation_error > np.deg2rad(3.0):
            raise RuntimeError("relative flip target missed after regrasp")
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
        self.get_observation = get_observation
        self.residual_state = ResidualState.initial()
        self.last_target_actuators = np.asarray(mapper.qpos_to_actuators(baseline.run.d.qpos), dtype=float)

    def infer_action(self, live_state: object) -> np.ndarray:
        obs = np.asarray(self.get_observation(live_state), dtype=np.float32)
        if obs.shape != (60,):
            raise RuntimeError(f"Expected 60D observation, got {obs.shape}")

        # SB3 deterministic=True; on hardware, disable exploration and action noise.
        action, _ = self.policy.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(9)

    def step(
        self,
        live_state: object,
        phase_target: PhaseTarget,
    ) -> tuple[np.ndarray, dict]:
        raw_action = self.infer_action(live_state)
        action = filter_action(
            self.residual_state,
            raw_action,
            self.cfg.action_amplitude,
            self.cfg.action_filter_alpha,
        )
        target64 = phase_target.update(action)

        target_actuators = self.mapper.qpos_to_actuators(target64)
        target_actuators = np.clip(target_actuators, self.mapper.lower_actuators, self.mapper.upper_actuators)

        # Positional rate limit is mandatory between policy decisions.
        delta = target_actuators - self.last_target_actuators
        max_delta = (
            self.cfg.max_arm_target_step_rad
            * self.cfg.control_period_s
            / 0.01
        )
        target_actuators = self.last_target_actuators + np.clip(delta, -max_delta, max_delta)
        self.last_target_actuators = target_actuators.copy()

        if self.hardware is None:
            # Sim2sim / sim2real simulation mode.
            target64 = self.mapper.apply_actuator_target(target64, target_actuators)
            self.baseline.set_full_target(target64)
            self.baseline.advance_simulation(10)
        else:
            # Real hardware: send only runtime actuator targets.
            target_actuators = self.mapper.validate_actuator_vector(
                target_actuators, "hardware actuator target"
            )
            self.hardware.write_joint_targets(target_actuators)

            left_strength = 2.0 + 0.45 * action[7]
            right_strength = (
                self._right_strength(action)
                if phase_target.flip
                else 2.0 + 0.45 * action[8]
            )
            self.hardware.write_tip_forces({
                "l": np.asarray([left_strength, left_strength]),
                "r": np.asarray([right_strength, right_strength]),
            })

        return target_actuators, {
            "raw_action": raw_action.tolist(),
            "filtered_action": action.tolist(),
            "target_actuators": target_actuators.tolist(),
        }

    def _right_strength(self, action: np.ndarray) -> float:
        opening = float(np.clip(self.baseline.run.steps / 400.0, 0.0, 1.0))
        return max(
            0.0,
            2.0 * (1.0 - opening)
            + 0.45 * action[8] * (1.0 - opening),
        )


# -----------------------------------------------------------------------------
# 6. Minimal deployment loop
# -----------------------------------------------------------------------------

def deployment_loop(
    runtime: ResidualRuntime,
    phase_target: PhaseTarget,
    gate: EntryGate,
    tail_executor: TailExecutor,
    stop_requested: Callable[[], bool],
) -> dict:
    """Reference loop. Replace live_state assembly with the real robot stack."""
    bridge_pass = False
    full_pass = False

    while not stop_requested():
        live_state = runtime.baseline.run.d if runtime.hardware is None else None
        _, status = runtime.step(live_state, phase_target)

        passed, gate_status = gate.ready()
        if passed:
            bridge_pass = True
            break

    if bridge_pass:
        last_plan = gate.last_plan
        full_pass = bool(tail_executor.execute(last_plan))

    return {
        "bridge_pass": bridge_pass,
        "full_skill_pass": full_pass,
        "gate": gate_status,
        "last_status": status,
    }
