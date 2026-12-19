"""Read one coherent A3 feedback snapshot and build the training observation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Callable, Sequence

import numpy as np

from ._a3 import core
from .action_adapter import A3Layout, LeftWrist
from .bridge import ASSETS
from .cube_tracker import CubeState
from .observation import ObservationInputs, rotation_error_vector
from .robot_state import RobotState
from .safety import SafetyError
from .tactile import TactileSample


@dataclass(frozen=True)
class A3Feedback:
    robot: RobotState
    # Arm, hand and waist receive times in the ADU monotonic clock domain.
    stamps_ns: tuple[int, int, int]


@dataclass(frozen=True, kw_only=True)
class A3TaskFrame:
    """One controller tick. Rule targets are absolute and contain no PPO correction."""
    steps: int
    horizon: int
    reference_target: np.ndarray
    goal_arm: np.ndarray
    cube: CubeState
    nominal: CubeState
    retreat_mm: float
    start: CubeState | None = None
    tactile: TactileSample | None = None
    tactile_timestamp_ns: int | None = None
    expected_grid: str | None = None
    # Physical working face at the start of a 05 turn, in the URFDLB frame.
    working_face: str | None = None
    actuator_names: Sequence[str] | None = None
    left_wrist_jacobian: np.ndarray | None = None
    # Optional maximum over additional sensed joints, e.g. calibrated finger speeds.
    speed_ratio: float = 0.

    def grid_matches(self) -> bool | None:
        if not self.expected_grid or not self.cube.cube_grid:
            return None
        return self.cube.cube_grid == self.expected_grid


def _rotation(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1.e-5)
            or np.linalg.det(matrix) <= 0.):
        raise ValueError("invalid cube rotation matrix")
    return matrix


class A3StateAdapter:
    """A3 measured_sample() omits velocity. Use the node's single locked snapshot."""

    def __init__(self, *, max_age_s: float = .1, now_ns: Callable[[], int] = time.monotonic_ns):
        if not np.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be positive and finite")
        if tuple(core.MODEL_NAMES) != A3Layout.NAMES:
            raise SafetyError("A3 joint order disagrees with the deployment adapter")
        self.max_age_ns = int(max_age_s * 1.e9)
        self.now_ns = now_ns
        path = ASSETS / "sim2real/backend/build/manifest.json"
        limits = json.loads(path.read_text("utf-8"))["limits"]
        self.lower, self.upper, self.vmax = np.array([
            [limits[name][field] for name in core.ARM_NAMES]
            for field in ("lower", "upper", "velocity")
        ], dtype=float)
        if (not np.isfinite([self.lower, self.upper, self.vmax]).all()
                or np.any(self.vmax <= 0.) or np.any(self.upper <= self.lower)):
            raise SafetyError("invalid arm limits in training manifest")

    def fresh(self, *stamps_ns: int) -> None:
        now = self.now_ns()
        for stamp in stamps_ns:
            if (not isinstance(stamp, (int, np.integer)) or stamp <= 0
                    or not 0 <= now - int(stamp) <= self.max_age_ns):
                raise SafetyError("missing, stale or future feedback timestamp")

    def from_arrays(self, qpose, arm_velocity, stamps_ns) -> A3Feedback:
        stamps = tuple(stamps_ns)
        if len(stamps) != 3:
            raise ValueError("expected arm, hand and waist timestamps")
        self.fresh(*stamps)
        # Do not substitute zero velocity when the driver omitted it.
        robot = RobotState(np.array(qpose, dtype=float, copy=True),
                           np.array(arm_velocity, dtype=float, copy=True), min(stamps))
        core.validate_pose(core.Pose.from_state(robot.qpose))
        robot.qpose.setflags(write=False)
        robot.arm_velocity.setflags(write=False)
        return A3Feedback(robot, stamps)

    def read(self, node) -> A3Feedback:
        node.assert_spin_healthy()
        pose, velocity, times = node._measured_snapshot()
        positions = np.concatenate((pose.arm, pose.hand, pose.waist))
        return self.from_arrays(positions, velocity, (round(t * 1.e9) for t in times))

    def inputs(self, sample: A3Feedback, frame: A3TaskFrame, *, stable_ms=0) -> ObservationInputs:
        self.fresh(*sample.stamps_ns)
        robot = sample.robot
        cube, nominal, start = frame.cube, frame.nominal, frame.start or frame.nominal
        if not all(c.valid for c in (cube, nominal, start)):
            raise SafetyError("invalid cube tracking or reference")
        if (not np.isfinite([frame.retreat_mm, frame.speed_ratio, stable_ms]).all()
                or frame.speed_ratio < 0 or stable_ms < 0):
            raise ValueError("invalid task measurements")
        rot, ref, origin = (_rotation(c.rotation) for c in (cube, nominal, start))
        tactile = frame.tactile
        valid = (tactile is not None and isinstance(tactile.contact_valid, (bool, np.bool_))
                 and tactile.contact_valid)
        if valid:
            pads = np.asarray(tactile.pads, dtype=float)
            if (pads.shape != (4,) or not np.isfinite(pads).all() or np.any(pads < 0)
                    or not isinstance(tactile.right_contact, (bool, np.bool_))):
                raise SafetyError("invalid tactile feedback")
        return ObservationInputs(
            q=robot.right_arm, qvel=robot.arm_velocity[7:14].copy(), goal_arm=frame.goal_arm,
            joint_lower=self.lower[7:].copy(), joint_upper=self.upper[7:].copy(),
            cube_position_error_mm=float(np.linalg.norm(cube.position_m - start.position_m) * 1000.),
            cube_rotation_error_deg=float(np.rad2deg(np.linalg.norm(rotation_error_vector(origin, rot)))),
            steps=frame.steps, horizon=frame.horizon, retreat_mm=frame.retreat_mm,
            pos_error_m=ref.T @ (cube.position_m - nominal.position_m),
            rot_error_rad=rotation_error_vector(ref, rot), nominal_rotation=ref,
            cube_linear_velocity_mps=cube.linear_velocity_mps,
            cube_angular_velocity_rps=cube.angular_velocity_rps,
            speed_ratio=max(float(np.max(np.abs(robot.arm_velocity) / self.vmax)), frame.speed_ratio),
            stable_ms=stable_ms, contact_valid=bool(valid),
            pads=pads.copy() if valid else np.full(4, .5),
            right_contact=bool(tactile.right_contact) if valid else False,
        )

    def left_wrist(self, sample: A3Feedback, frame: A3TaskFrame) -> LeftWrist:
        if frame.left_wrist_jacobian is None:
            raise SafetyError("73D control requires the measured left wrist Jacobian")
        return LeftWrist(sample.robot.left_arm, frame.left_wrist_jacobian, frame.cube.rotation,
                         self.lower[:7], self.upper[:7])
