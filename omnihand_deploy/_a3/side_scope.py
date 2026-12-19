"""Side-scoped safety rules for A3 37D deployment poses and actions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import Any

import numpy as np

from .core import MODEL_ACTION_DIM
from .core import Pose
from .core import validate_pose


def parse_active_sides(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated A3 side selector in deterministic order."""
    if value is None:
        return ("left", "right")
    requested = {item.strip().lower() for item in value.split(",") if item.strip()}
    if not requested:
        raise ValueError("--active-sides cannot be empty")
    unknown = requested - {"left", "right"}
    if unknown:
        raise ValueError(f"unknown active sides: {sorted(unknown)}")
    return tuple(side for side in ("left", "right") if side in requested)


def _checked_state(values: Sequence[float], label: str) -> np.ndarray:
    state = np.asarray(values, dtype=np.float64)
    if state.shape != (MODEL_ACTION_DIM,) or not np.isfinite(state).all():
        raise ValueError(f"{label} must be finite with shape ({MODEL_ACTION_DIM},), got {state.shape}")
    return state


@dataclass(frozen=True)
class A3SideScope:
    """Hold inactive arm and hand joints at a fixed startup pose when provided."""

    active_sides: tuple[str, ...]
    locked_pose: Pose | None = None

    def __post_init__(self) -> None:
        normalized = parse_active_sides(",".join(self.active_sides))
        object.__setattr__(self, "active_sides", normalized)

    @property
    def inactive_sides(self) -> tuple[str, ...]:
        return tuple(side for side in ("left", "right") if side not in self.active_sides)

    @property
    def is_scoped(self) -> bool:
        return bool(self.inactive_sides)

    def lock_inactive_pose(self, pose: Pose) -> A3SideScope:
        """Freeze inactive joints to the measured startup pose for this run."""
        validate_pose(pose)
        return replace(self, locked_pose=Pose(
            arm=np.array(pose.arm, dtype=np.float64, copy=True),
            hand=np.array(pose.hand, dtype=np.float64, copy=True),
            waist=np.array(pose.waist, dtype=np.float64, copy=True),
        ))

    def _inactive_reference_state(self, live_state: Sequence[float]) -> np.ndarray:
        live = _checked_state(live_state, "live state")
        if self.locked_pose is not None:
            return np.concatenate((self.locked_pose.arm, self.locked_pose.hand, self.locked_pose.waist))
        return live

    def hold_state(self, target: Sequence[float], live_state: Sequence[float]) -> np.ndarray:
        """Replace inactive arm/hand dimensions in one 37D state."""
        target_array = _checked_state(target, "target state").copy()
        live_array = self._inactive_reference_state(live_state)
        if "left" in self.inactive_sides:
            target_array[0:7] = live_array[0:7]
            target_array[14:24] = live_array[14:24]
        if "right" in self.inactive_sides:
            target_array[7:14] = live_array[7:14]
            target_array[24:34] = live_array[24:34]
        return target_array

    def hold_pose(self, target: Pose, live: Pose) -> Pose:
        """Return a pose whose inactive side is measured or startup-locked."""
        validate_pose(target)
        validate_pose(live)
        inactive_reference = self.locked_pose if self.locked_pose is not None else live
        # Pose.state() is float32 for policy transport. Rounding a clipped
        # command through it can move an exact limit outside the safe range.
        arm = np.array(target.arm, dtype=np.float64, copy=True)
        hand = np.array(target.hand, dtype=np.float64, copy=True)
        for side, arm_slice, hand_slice in (
            ("left", slice(0, 7), slice(0, 10)),
            ("right", slice(7, 14), slice(10, 20)),
        ):
            if side in self.inactive_sides:
                arm[arm_slice] = inactive_reference.arm[arm_slice]
                hand[hand_slice] = inactive_reference.hand[hand_slice]
        result = Pose(arm=arm, hand=hand, waist=np.array(target.waist, dtype=np.float64, copy=True))
        validate_pose(result)
        return result

    def hold_actions(self, actions: Any, live_state: Sequence[float]) -> np.ndarray:
        """Apply side holding to every action in a [T,37] chunk."""
        array = np.asarray(actions, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != MODEL_ACTION_DIM or not np.isfinite(array).all():
            raise ValueError(f"actions must be finite with shape [T,{MODEL_ACTION_DIM}], got {array.shape}")
        live = _checked_state(live_state, "live state")
        result = array.copy()
        for index in range(result.shape[0]):
            result[index] = self.hold_state(result[index], live)
        return result

    def validate_server_metadata(
        self, metadata: dict[str, Any], *, init_pose: Pose | None = None, pose_id: str | None = None
    ) -> None:
        """Require the policy server to apply the matching input/output scope."""
        if not self.is_scoped:
            return
        scope = metadata.get("a3_side_scope")
        if not isinstance(scope, dict):
            raise RuntimeError(
                "active-sides requires a scoped A3 policy server; "
                "restart serve_policy.py with --active-sides"
            )
        configured = tuple(scope.get("active_sides", ()))
        if configured != self.active_sides:
            raise RuntimeError(
                f"A3 side scope mismatch: ADU={self.active_sides} server={configured}"
            )
        if scope.get("inactive_input") == "reference_init_pose":
            raise RuntimeError("server still uses a static inactive reference; restart serve_policy.py with the rollout fix")
        if scope.get("inactive_input") == "reference_rollout":
            if (scope.get("inactive_input") == "reference_rollout"
                    and scope.get("progress_protocol") != "openpi.a3.inactive-rollout.v1"):
                raise RuntimeError("unsupported inactive rollout progress protocol")
            reference = scope.get("inactive_reference")
            if not isinstance(reference, dict) or init_pose is None or pose_id is None:
                raise RuntimeError("reference-scoped policy requires a matching ADU initialization pose")
            state = _checked_state(reference.get("state"), "server reference state")
            if reference.get("pose_id") != pose_id or not np.array_equal(state.astype(np.float32), init_pose.state()):
                raise RuntimeError("server inactive-state reference and ADU initialization pose do not match")
        elif scope.get("inactive_input") != "checkpoint_state_mean":
            raise RuntimeError("policy server does not replace inactive inputs with checkpoint constants")
        if scope.get("inactive_output") != "live_request_state":
            raise RuntimeError("policy server does not hold inactive outputs at live request state")
