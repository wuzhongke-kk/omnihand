"""Hardware-neutral adapter for the EgoDex O10 tactile ROS message.

The SDK message contains one uint8 array per region (approximately one gram per
point).  The PPO bridge only has four pad slots, so this adapter exposes the
two specified regions on each hand.  It never marks a sample valid unless the
message explicitly reports an online sensor and contains finite non-empty data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TactileSample:
    pads: np.ndarray
    right_contact: bool
    contact_valid: bool
    source: str


def _region(message: Any, name: str) -> np.ndarray:
    values = np.asarray(getattr(message, name, ()), dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        return np.empty(0, dtype=np.float32)
    return values


def o10_message_to_sample(
    left_message: Any,
    right_message: Any,
    *,
    contact_force_threshold: float = 0.5,
) -> TactileSample:
    """Convert left/right ``TactileSensor`` messages to four pad values.

    Pad values are the maximum point force in ``thumb`` and ``index`` for each
    side.  This is a documented aggregation choice, not a claim that it is the
    training simulator's exact sensor reduction; that equivalence still needs
    the original Sim2Sim sensor code.
    """
    regions = [
        _region(left_message, "thumb"), _region(left_message, "index"),
        _region(right_message, "thumb"), _region(right_message, "index"),
    ]
    # ``omnihand_2025_node_msgs/TactileSensor`` has no online_state field;
    # ``omnihand_pro_2025_node_msgs/TactileSensorData`` does.  Treat the
    # absent field as online and honor it when present.
    online = bool(getattr(left_message, "online_state", 1)) and bool(getattr(right_message, "online_state", 1))
    pads = np.asarray([float(np.max(x)) if x.size else 0.0 for x in regions], dtype=np.float32)
    valid = bool(online and all(x.size for x in regions) and np.isfinite(pads).all())
    right_contact = bool(valid and np.min(pads[2:]) >= float(contact_force_threshold))
    return TactileSample(pads=pads, right_contact=right_contact, contact_valid=valid, source="o10_tactile_sensor")


def o10_training_sample(
    left_message: Any,
    right_message: Any,
    *,
    cube_normal_forces_n: Callable[[str, np.ndarray], np.ndarray] | None,
    right_cube_contact: bool | None,
) -> TactileSample:
    """Produce pad sums in newtons from externally calibrated, cube-only forces.

    An empty calibrated force array denotes a healthy pad with no cube contact.
    The right-side contact flag is supplied separately by the base controller.
    """
    source = "o10_cube_normal_force_sum"
    invalid = TactileSample(np.zeros(4, dtype=np.float32), False, False, source)
    if (
        cube_normal_forces_n is None
        or not isinstance(right_cube_contact, (bool, np.bool_))
        or not getattr(left_message, "online_state", 1)
        or not getattr(right_message, "online_state", 1)
    ):
        return invalid
    totals = []
    for side, message in (("left", left_message), ("right", right_message)):
        for finger in ("thumb", "index"):
            raw = _region(message, finger)
            if not raw.size:
                return invalid
            forces = np.asarray(cube_normal_forces_n(f"{side}_{finger}", raw), dtype=np.float64)
            if forces.ndim != 1 or not np.isfinite(forces).all():
                return invalid
            totals.append(float(np.maximum(forces, 0).sum()))
    if not all(value <= np.finfo(np.float32).max for value in totals):
        return invalid
    return TactileSample(np.asarray(totals, dtype=np.float32), bool(right_cube_contact), True, source)

