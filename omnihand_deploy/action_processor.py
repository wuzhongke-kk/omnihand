"""Filtering for the nine-dimensional PPO residual action."""

from __future__ import annotations

import numpy as np


class ResidualActionProcessor:
    def __init__(self, *, alpha: float, amplitude: float, action_dim: int = 9) -> None:
        if not 0.0 < alpha <= 1.0 or not np.isfinite(alpha):
            raise ValueError("alpha must be in (0,1]")
        if not np.isfinite(amplitude) or amplitude < 0.0:
            raise ValueError("amplitude must be finite and non-negative")
        self.alpha = float(alpha)
        self.amplitude = float(amplitude)
        self.previous = np.zeros(action_dim, dtype=np.float32)

    def reset(self) -> None:
        self.previous.fill(0.0)

    def update(self, raw_action: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if raw.shape != self.previous.shape or not np.isfinite(raw).all():
            raise ValueError(f"raw action must be finite with shape {self.previous.shape}")
        self.previous = (self.alpha * self.amplitude * raw + (1.0 - self.alpha) * self.previous).astype(np.float32)
        return self.previous.copy()
