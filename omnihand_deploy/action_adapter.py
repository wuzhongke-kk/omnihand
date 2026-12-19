"""Convert filtered OmniHand residuals into safe A3 37D targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np


class ActionMappingUnavailable(RuntimeError):
    """The required device conversion was not supplied."""


# Per-hand active channels, in left slots 14..23 and right slots 24..33.
_HAND_CHANNELS = (
    ("thumb_roll", "thumb_rotation_0"),
    ("thumb_abad", "thumb_wiggles_1"),
    ("thumb_mcp", "thumb_bent_2"),
    ("index_abad", "index_wiggles_0"),
    ("index_pip", "index_bent_1"),
    ("middle_pip", "middle_bent"),
    ("ring_abad", "ring_wiggles_0"),
    ("ring_pip", "ring_bent_1"),
    ("pinky_abad", "pinky_wiggles_0"),
    ("pinky_pip", "pinky_bent_1"),
)


class A3Layout:
    """Names and slices used by the current A3 37D pose interface."""

    ARM_NAMES = (
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    )
    HAND_NAMES = tuple(
        f"{side}_{channel}" for side in ("left", "right") for _, channel in _HAND_CHANNELS
    )
    WAIST_NAMES = ("waist_roll", "waist_pitch", "waist_yaw")
    NAMES = ARM_NAMES + HAND_NAMES + WAIST_NAMES
    # The bundled model orders each hand like HAND_NAMES. These aliases
    # identify channels only. Position conversion belongs to the device.
    MODEL_HAND_NAMES = tuple(
        f"{side}_{joint}_joint"
        for side in ("L", "R")
        for joint, _ in _HAND_CHANNELS
    )
    MODEL_NAMES = ARM_NAMES + MODEL_HAND_NAMES
    HAND_ALIASES = dict(zip(MODEL_HAND_NAMES, HAND_NAMES, strict=True))


def order_actuators(
    values: Sequence[float],
    names: Sequence[str] = A3Layout.MODEL_NAMES,
) -> np.ndarray:
    """Reorder a complete 34D vector by joint name, preserving source units."""
    positions = np.asarray(values, dtype=np.float64)
    if positions.shape != (34,) or not np.isfinite(positions).all():
        raise ValueError("expected 34 finite actuator positions")
    channels = [A3Layout.HAND_ALIASES.get(name, name) for name in names]
    expected = A3Layout.ARM_NAMES + A3Layout.HAND_NAMES
    if len(channels) != len(expected) or set(channels) != set(expected):
        raise ValueError("expected each of the 14 arm and 20 hand channels exactly once")
    by_name = dict(zip(channels, positions, strict=True))
    return np.array([by_name[name] for name in expected])


def map_34_to_a3(
    positions: Sequence[float],
    waist: Sequence[float],
    *,
    names: Sequence[str] = A3Layout.NAMES[:34],
    hand_to_sdk: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Append a held waist to arm radians and calibrated SDK hand targets."""
    held = np.asarray(waist, dtype=np.float64)
    if held.shape != (3,) or not np.isfinite(held).all():
        raise ValueError("waist must contain finite roll, pitch and yaw")
    ordered = order_actuators(positions, names)
    hand = ordered[14:]
    if hand_to_sdk is not None:
        hand = np.asarray(hand_to_sdk(hand.copy()), dtype=np.float64)
    elif any(name in A3Layout.HAND_ALIASES for name in names):
        raise ActionMappingUnavailable("model hand angles require a calibrated hand_to_sdk converter")
    if hand.shape != (20,) or not np.isfinite(hand).all() or np.any((hand < 0) | (hand > 4095)):
        raise ValueError("expected 20 A3 hand positions in [0,4095] after SDK conversion")
    return np.concatenate((ordered[:14], hand, held)).astype(np.float32)


def map_named_actq_to_a3(
    values: Mapping[str, float],
    *,
    base: np.ndarray | None = None,
    actq_names: Sequence[str] | None = None,
    hand_to_sdk: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Map a full model target or update named A3 positions on a base pose."""
    names = tuple(values if actq_names is None else actq_names)
    if len(names) != len(set(names)):
        raise ValueError("actq names must be unique")
    if not set(values).issubset(names):
        raise ValueError("actuator names differ from the supplied actq_names")
    target = np.zeros(37, dtype=np.float64) if base is None else np.asarray(base, dtype=np.float64).copy()
    if target.shape != (37,) or not np.isfinite(target).all():
        raise ValueError("base target must be finite 37D")
    if len(values) == 34 and not set(values).intersection(A3Layout.WAIST_NAMES):
        if base is None:
            raise ValueError("a 34D target needs a 37D base with the held waist")
        return map_34_to_a3(
            list(values.values()), target[34:], names=tuple(values), hand_to_sdk=hand_to_sdk
        )
    if hand_to_sdk is not None:
        raise ValueError("hand_to_sdk requires a complete 34D reference")
    unknown = sorted(set(values) - set(A3Layout.NAMES))
    if unknown:
        raise ValueError(f"actq contains joints absent from A3 layout: {unknown}")
    index = {name: i for i, name in enumerate(A3Layout.NAMES)}
    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"actq value for {name!r} is not finite")
        target[index[name]] = float(value)
    return target.astype(np.float32)


def map_actuator_vector_to_a3(
    actuator_names: Sequence[str],
    actuator_values: Sequence[float],
    *,
    base: np.ndarray | None = None,
    hand_to_sdk: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Convert a native vector using the calibrated hand converter, or accept A3 units."""
    names = tuple(str(name) for name in actuator_names)
    values = np.asarray(actuator_values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("actuator positions must be a single vector")
    if len(names) != values.size:
        raise ValueError(f"actuator names ({len(names)}) and values ({values.size}) differ")
    return map_named_actq_to_a3(
        dict(zip(names, values, strict=True)), base=base, actq_names=names, hand_to_sdk=hand_to_sdk
    )


@dataclass(frozen=True)
class StrengthReference:
    left: float | None
    right: float | None


@dataclass(frozen=True)
class LeftWrist:
    """Measured left arm and geometric Jacobian, in the same world frame as the cube."""
    q: np.ndarray
    jacobian: np.ndarray
    cube_rotation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def residual(self, left: np.ndarray) -> np.ndarray:
        jac = np.asarray(self.jacobian, dtype=float).copy()
        frame = np.asarray(self.cube_rotation, dtype=float)
        if jac.shape != (6, 7) or not np.isfinite(jac).all() or np.linalg.matrix_rank(jac) == 0:
            raise ValueError("expected a measured left wrist Jacobian [linear; angular] of shape (6,7)")
        if (frame.shape != (3, 3) or not np.isfinite(frame).all()
                or not np.allclose(frame.T @ frame, np.eye(3), atol=1e-5) or np.linalg.det(frame) <= 0):
            raise ValueError("invalid cube rotation")
        jac[3:] *= .1
        target = np.r_[.004 * (frame @ left[:3]), .1 * np.deg2rad(3.) * (frame @ left[3:])]
        return np.clip(jac.T @ np.linalg.solve(jac @ jac.T + 1.e-4 * np.eye(6), target), -.05, .05)


class ActionAdapter:
    STATE_DIM = 37
    RIGHT_ARM = slice(7, 14)
    LEFT_HAND = slice(14, 24)
    RIGHT_HAND = slice(24, 34)
    WAIST = slice(34, 37)

    def __init__(self, *, arm_residual_scale: float = 0.035, strength_mapper: Callable[[float, float, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None) -> None:
        self.arm_residual_scale = float(arm_residual_scale)
        self.strength_mapper = strength_mapper

    @staticmethod
    def ordinary_strengths(filtered_action: np.ndarray) -> StrengthReference:
        action = np.asarray(filtered_action, dtype=np.float64).reshape(-1)
        if action.shape != (9,) or not np.isfinite(action).all():
            raise ValueError("filtered action must be finite 9D")
        return StrengthReference(left=2.0 + 0.45 * float(action[7]), right=2.0 + 0.45 * float(action[8]))

    @staticmethod
    def phase_strengths(filtered_action: np.ndarray, *, phase: str, steps: int = 0) -> StrengthReference:
        """Return the strength parameters from the reference PhaseTarget.

        ``flip`` leaves the left strength under the native Mission controller;
        returning ``None`` makes that dependency explicit.
        """
        action = np.asarray(filtered_action, dtype=np.float64).reshape(-1)
        if action.shape != (9,) or not np.isfinite(action).all():
            raise ValueError("filtered action must be finite 9D")
        if phase == "ordinary":
            return ActionAdapter.ordinary_strengths(action)
        if phase == "rule_reference":
            return StrengthReference(left=4.0 + 0.45 * float(action[7]), right=0.0)
        if phase == "flip":
            opening = float(np.clip(int(steps) / 400.0, 0.0, 1.0))
            return StrengthReference(
                left=None,
                right=max(0.0, 2.0 * (1.0 - opening) + 0.45 * float(action[8]) * (1.0 - opening)),
            )
        raise ValueError(f"unknown controller phase {phase!r}")

    def to_target(
        self,
        reference_target: np.ndarray,
        filtered_action: np.ndarray,
        *,
        phase: str = "ordinary",
        allow_unmapped_strength: bool = False,
    ) -> np.ndarray:
        target = np.asarray(reference_target, dtype=np.float64).copy()
        action = np.asarray(filtered_action, dtype=np.float64).reshape(-1)
        if target.shape != (self.STATE_DIM,):
            raise ValueError("reference target must be 37D")
        if action.shape != (9,) or not np.isfinite(action).all() or not np.isfinite(target).all():
            raise ValueError("reference target and residual must be finite")
        if phase not in {"ordinary", "rule_reference", "flip"}:
            raise ValueError(f"unknown controller phase {phase!r}")
        # The special paths have their own native trajectory and strength
        # formulas.  The caller must provide that trajectory as the reference
        # target; only the documented right-arm residual is added here.
        if phase in {"rule_reference", "flip"}:
            target[self.RIGHT_ARM] += self.arm_residual_scale * action[:7]
            return target.astype(np.float32)
        target[self.RIGHT_ARM] += self.arm_residual_scale * action[:7]
        if self.strength_mapper is not None:
            left, right = self.strength_mapper(float(action[7]), float(action[8]), target)
            target[self.LEFT_HAND] = np.asarray(left, dtype=np.float64)
            target[self.RIGHT_HAND] = np.asarray(right, dtype=np.float64)
        elif not allow_unmapped_strength and np.max(np.abs(action[7:9])) > 1e-8:
            raise ActionMappingUnavailable(
                "OmniHand strength mapping is unavailable; refusing to convert PPO hand residuals to wire positions"
            )
        if target.shape != (self.STATE_DIM,) or not np.isfinite(target).all():
            raise ValueError("adapted target is invalid")
        return target.astype(np.float32)
