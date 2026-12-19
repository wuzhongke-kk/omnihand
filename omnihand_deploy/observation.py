"""Construction of the OmniHand 60-dimensional PPO observation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def _vector(value: Sequence[float], size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,):
        raise ValueError(f"{name} must have shape {(size,)}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


@dataclass
class ObservationInputs:
    q: np.ndarray
    goal_arm: np.ndarray
    qvel: np.ndarray
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    cube_position_error_mm: float = 0.0
    cube_rotation_error_deg: float = 0.0
    steps: int = 0
    horizon: int = 1
    retreat_mm: float = 0.0
    pos_error_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rot_error_rad: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cube_linear_velocity_mps: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cube_angular_velocity_rps: np.ndarray = field(default_factory=lambda: np.zeros(3))
    nominal_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    speed_ratio: float = 0.0
    stable_ms: float = 0.0
    previous_action: np.ndarray = field(default_factory=lambda: np.zeros(9))
    # ``pads`` and ``right_contact`` are raw sensor values.  When
    # ``contact_valid`` is false the builder deliberately replaces both with
    # the requested offline placeholder, so a stale/default value cannot be
    # mistaken for a live contact measurement.
    pads: np.ndarray = field(default_factory=lambda: np.full(4, 0.5))
    right_contact: bool = False
    contact_valid: bool = False


def rotation_matrix_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    """Convert a finite 3x3 rotation matrix to a rotation vector.

    The input is expected to be a proper rotation.  We validate the shape and
    finiteness here, but do not silently orthogonalise a bad calibration.
    """
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("rotation must be a finite 3x3 matrix")
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    skew = np.asarray(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]],
        dtype=np.float64,
    )
    sine = float(np.sin(angle))
    if abs(sine) > 1e-6:
        return skew * (angle / (2.0 * sine))
    # Near pi the skew part loses precision.  Select the dominant diagonal
    # component and recover a stable axis from the symmetric part.
    diagonal = np.maximum(np.diag(matrix) + 1.0, 0.0)
    index = int(np.argmax(diagonal))
    axis = np.zeros(3, dtype=np.float64)
    axis[index] = np.sqrt(diagonal[index]) * 0.5
    other = (index + 1) % 3
    third = (index + 2) % 3
    if abs(axis[index]) > 1e-8:
        axis[other] = (matrix[other, index] + matrix[index, other]) / (4.0 * axis[index])
        axis[third] = (matrix[third, index] + matrix[index, third]) / (4.0 * axis[index])
    return axis * angle


def rotation_error_vector(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return ``log(reference.T @ current)`` as a 3D rotation vector."""
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if reference.shape != (3, 3) or current.shape != (3, 3):
        raise ValueError("reference and current rotations must be 3x3")
    return rotation_matrix_to_rotvec(reference.T @ current)


class ObservationBuilder:
    """Build the exact 60-slot layout documented by the OmniHand asset pack.

    The builder assumes the position/rotation/velocity fields named ``pos``,
    ``rot`` and ``cube_*_velocity`` are already expressed in the nominal
    reference frame.  This keeps the indexing contract explicit: the caller
    is responsible for reproducing ``measures()`` and ``nominal_error()``.
    Use :func:`rotation_error_vector` for the rotation part of that adapter.
    """

    DIM = 60
    CONTACT_PLACEHOLDER = 0.5

    def __init__(self, *, contact_placeholder: float = CONTACT_PLACEHOLDER) -> None:
        if not np.isfinite(contact_placeholder):
            raise ValueError("contact placeholder must be finite")
        self.contact_placeholder = float(contact_placeholder)
        self.last_contact_valid = False
        self.last_contact_source = "placeholder"

    def build(self, values: ObservationInputs) -> np.ndarray:
        q = _vector(values.q, 7, "q")
        goal = _vector(values.goal_arm, 7, "goal_arm")
        qvel = _vector(values.qvel, 7, "qvel")
        lower = _vector(values.joint_lower, 7, "joint_lower")
        upper = _vector(values.joint_upper, 7, "joint_upper")
        pos = _vector(values.pos_error_m, 3, "pos_error_m")
        rot = _vector(values.rot_error_rad, 3, "rot_error_rad")
        linear = _vector(values.cube_linear_velocity_mps, 3, "cube_linear_velocity_mps")
        angular = _vector(values.cube_angular_velocity_rps, 3, "cube_angular_velocity_rps")
        previous = _vector(values.previous_action, 9, "previous_action")
        nominal = np.asarray(values.nominal_rotation, dtype=np.float64)
        if nominal.shape != (3, 3) or not np.isfinite(nominal).all():
            raise ValueError("nominal_rotation must be a finite 3x3 matrix")
        if values.horizon <= 0:
            raise ValueError("horizon must be positive")
        scalar_values = np.asarray(
            [
                values.cube_position_error_mm / 3.0,
                values.cube_rotation_error_deg / 3.0,
                min(max(values.steps, 0) / values.horizon, 1.0),
                values.retreat_mm / 25.0,
            ],
            dtype=np.float64,
        )
        if values.contact_valid:
            pads = _vector(values.pads, 4, "pads")
            right_contact = float(bool(values.right_contact))
            self.last_contact_valid = True
            self.last_contact_source = "sensor"
        else:
            pads = np.full(4, self.contact_placeholder, dtype=np.float64)
            # A placeholder must not look like a true boolean contact flag.
            right_contact = 0.0
            self.last_contact_valid = False
            self.last_contact_source = "placeholder"
        result = np.concatenate(
            [
                q,
                goal - q,
                qvel * 0.2,
                np.minimum(q - lower, upper - q),
                pads / 5.0,
                scalar_values,
                pos / 0.003,
                rot / np.deg2rad(3.0),
                nominal.T @ linear / 0.03,
                nominal.T @ angular / 0.15,
                np.asarray([values.speed_ratio / 0.05, min(max(values.stable_ms, 0.0) / 100.0, 1.0), right_contact]),
                previous,
            ]
        ).astype(np.float32)
        if result.shape != (self.DIM,) or not np.isfinite(result).all():
            raise ValueError(f"constructed observation must be finite {(self.DIM,)}")
        return result
