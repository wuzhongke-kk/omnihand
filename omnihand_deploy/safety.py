"""Safety gates for offline, shadow, and future real-motion modes."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class SafetyError(RuntimeError):
    pass


@dataclass(frozen=True)
class SafetyPolicy:
    mode: str = "shadow"
    allow_real_motion: bool = False
    tactile_placeholder: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in {"offline", "shadow", "real"}:
            raise ValueError("mode must be offline, shadow, or real")
        if self.mode == "real" and self.allow_real_motion is not True:
            raise SafetyError("real motion is disabled until OmniHand interfaces are verified")

    def require_shadow_or_offline(self) -> None:
        if self.mode == "real":
            raise SafetyError("this runtime only permits offline/shadow execution")

    @staticmethod
    def validate_state(state: np.ndarray) -> None:
        values = np.asarray(state)
        if values.shape != (37,) or not np.isfinite(values).all():
            raise SafetyError("state must be finite 37D")

    @staticmethod
    def validate_target(target: np.ndarray) -> None:
        values = np.asarray(target)
        if values.shape != (37,) or not np.isfinite(values).all():
            raise SafetyError("target must be finite 37D")
