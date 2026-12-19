"""A3 37D state adapter used by the additive OmniHand runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


ARM_DIM = 14
HAND_DIM = 20
WAIST_DIM = 3
STATE_DIM = 37


@dataclass(frozen=True)
class RobotState:
    qpose: np.ndarray
    arm_velocity: np.ndarray
    timestamp_ns: int | None = None

    def __post_init__(self) -> None:
        qpose = np.asarray(self.qpose, dtype=np.float64)
        velocity = np.asarray(self.arm_velocity, dtype=np.float64)
        if qpose.shape != (STATE_DIM,):
            raise ValueError(f"qpose must have shape {(STATE_DIM,)}, got {qpose.shape}")
        if velocity.shape != (ARM_DIM,):
            raise ValueError(f"arm_velocity must have shape {(ARM_DIM,)}, got {velocity.shape}")
        if not np.isfinite(qpose).all() or not np.isfinite(velocity).all():
            raise ValueError("robot state contains non-finite values")
        if np.any((qpose[ARM_DIM : ARM_DIM + HAND_DIM] < 0) | (qpose[ARM_DIM : ARM_DIM + HAND_DIM] > 4095)):
            raise ValueError("hand positions must be within SDK range [0,4095]")
        object.__setattr__(self, "qpose", qpose)
        object.__setattr__(self, "arm_velocity", velocity)

    @classmethod
    def from_state(cls, qpose: Sequence[float], arm_velocity: Sequence[float] | None = None, timestamp_ns: int | None = None) -> "RobotState":
        return cls(np.asarray(qpose), np.zeros(ARM_DIM) if arm_velocity is None else np.asarray(arm_velocity), timestamp_ns)

    @property
    def left_arm(self) -> np.ndarray:
        return self.qpose[:7].copy()

    @property
    def right_arm(self) -> np.ndarray:
        return self.qpose[7:14].copy()

    @property
    def left_hand(self) -> np.ndarray:
        return self.qpose[14:24].copy()

    @property
    def right_hand(self) -> np.ndarray:
        return self.qpose[24:34].copy()

    @property
    def waist(self) -> np.ndarray:
        return self.qpose[34:37].copy()

    def as_array(self) -> np.ndarray:
        return self.qpose.astype(np.float32, copy=True)
