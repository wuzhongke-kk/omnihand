"""Explicit-input cube state adapter.

This module does not pretend to implement RGB-D cube perception. A perception
backend must provide the fields consumed by ``CubeTracker.update``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class CubeState:
    position_m: np.ndarray
    rotation: np.ndarray
    linear_velocity_mps: np.ndarray
    angular_velocity_rps: np.ndarray
    cube_grid: str | None = None
    layer_alignment: str | None = None
    timestamp_ns: int | None = None
    valid: bool = True

    def __post_init__(self) -> None:
        position = np.asarray(self.position_m, dtype=np.float64)
        rotation = np.asarray(self.rotation, dtype=np.float64)
        linear = np.asarray(self.linear_velocity_mps, dtype=np.float64)
        angular = np.asarray(self.angular_velocity_rps, dtype=np.float64)
        if position.shape != (3,) or linear.shape != (3,) or angular.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("cube state has invalid vector or rotation shape")
        if not all(np.isfinite(x).all() for x in (position, rotation, linear, angular)):
            raise ValueError("cube state contains non-finite values")
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "linear_velocity_mps", linear)
        object.__setattr__(self, "angular_velocity_rps", angular)


class CubeTracker:
    """Store externally estimated cube state; no fake perception is performed."""

    def __init__(self) -> None:
        self._state: CubeState | None = None

    def update(self, sensor_data: Mapping[str, Any] | CubeState) -> CubeState:
        if isinstance(sensor_data, CubeState):
            state = sensor_data
        else:
            required = ("cube_position", "cube_rotation", "cube_linear_vel", "cube_angular_vel")
            missing = [key for key in required if key not in sensor_data]
            if missing:
                raise ValueError(f"cube perception missing fields: {missing}")
            state = CubeState(
                position_m=sensor_data["cube_position"],
                rotation=sensor_data["cube_rotation"],
                linear_velocity_mps=sensor_data["cube_linear_vel"],
                angular_velocity_rps=sensor_data["cube_angular_vel"],
                cube_grid=sensor_data.get("cube_grid"),
                layer_alignment=sensor_data.get("layer_alignment"),
                timestamp_ns=sensor_data.get("timestamp_ns"),
                valid=bool(sensor_data.get("valid", True)),
            )
        self._state = state
        return state

    @property
    def state(self) -> CubeState:
        if self._state is None:
            raise RuntimeError("cube state has not been provided")
        return self._state

    @property
    def valid(self) -> bool:
        return self._state is not None and self._state.valid

    def require_valid(self) -> CubeState:
        state = self.state
        if not state.valid:
            raise RuntimeError("cube perception state is invalid")
        return state
