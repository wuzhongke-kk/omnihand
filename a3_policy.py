import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import einops
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms
from openpi.models import model as _model

A3_ONE_SIDE_ACTION_DIM = 17
A3_BOTH_ACTION_DIM = 37
A3_ACTION_DIM = A3_BOTH_ACTION_DIM
A3_INACTIVE_ROLLOUT_PROTOCOL = "openpi.a3.inactive-rollout.v1"

A3_STATE_NAMES = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
) + tuple(
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("thumb_rotation_0", "thumb_wiggles_1", "thumb_bent_2", "index_wiggles_0", "index_bent_1",
                  "middle_bent", "ring_wiggles_0", "ring_bent_1", "pinky_wiggles_0", "pinky_bent_1")
) + ("waist_roll", "waist_pitch", "waist_yaw")

A3_SIDE_INDICES = {
    "left": np.asarray([*range(7), *range(14, 24)], dtype=np.int64),
    "right": np.asarray([*range(7, 14), *range(24, 34)], dtype=np.int64),
}


def parse_active_sides(value: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated side selector in deterministic model order."""
    if value is None:
        return None
    requested = {item.strip().lower() for item in value.split(",") if item.strip()}
    unknown = requested - A3_SIDE_INDICES.keys()
    if unknown:
        raise ValueError(f"unknown A3 active sides: {sorted(unknown)}")
    if not requested:
        raise ValueError("A3 active sides cannot be empty")
    return tuple(side for side in ("left", "right") if side in requested)


def validate_inactive_sides_frozen(
    active_sides: tuple[str, ...],
    norm_stats: dict[str, transforms.NormStats],
    *,
    use_quantiles: bool,
) -> tuple[str, ...]:
    """Refuse scoping unless every inactive input/output dimension was frozen in training."""
    inactive_sides = tuple(side for side in ("left", "right") if side not in active_sides)
    if not inactive_sides:
        return inactive_sides
    inactive_indices = np.concatenate([A3_SIDE_INDICES[side] for side in inactive_sides])
    for key in ("state", "actions"):
        stats = norm_stats.get(key)
        if stats is None:
            raise ValueError(f"A3 side scoping requires {key!r} normalization statistics")
        frozen = set(transforms.frozen_dim_indices(stats, use_quantiles=use_quantiles).tolist())
        not_frozen = sorted(set(inactive_indices.tolist()) - frozen)
        if not_frozen:
            raise ValueError(
                f"cannot deactivate A3 sides {list(inactive_sides)}: "
                f"checkpoint {key} dimensions are not frozen: {not_frozen}"
            )
    return inactive_sides


@dataclasses.dataclass(frozen=True)
class InactiveStateReference:
    """Explicit reference input for an unexecuted side of a full-state checkpoint."""

    state: np.ndarray
    active_sides: tuple[str, ...]
    pose_id: str
    path: str
    sha256: str

    def metadata(self) -> dict:
        return {"pose_id": self.pose_id, "state": self.state.tolist(), "path": self.path, "sha256": self.sha256}


def load_inactive_state_reference(
    path: str | Path, *, active_sides: tuple[str, ...] | None, pose_id: str | None = None
) -> InactiveStateReference:
    if active_sides not in (("left",), ("right",)):
        raise ValueError("--inactive-state-init-pose requires --active-sides left or right")
    path = Path(path).expanduser().resolve()
    source = path.read_bytes()
    data = json.loads(source)
    model = data.get("model", {})
    if data.get("schema_version") != 2 or model.get("action_dim") != 37 or tuple(model.get("names", ())) != A3_STATE_NAMES:
        raise ValueError("inactive-state reference must be a v2 init pose with the A3 37D joint order")
    selected = pose_id or data.get("default_pose_id")
    candidate = data.get("candidates", {}).get(selected)
    if not isinstance(candidate, dict):
        raise ValueError(f"unknown inactive-state reference pose: {selected!r}")
    declared = candidate.get("active_sides")
    if not isinstance(declared, list) or not all(isinstance(side, str) for side in declared):
        raise ValueError("inactive-state reference needs active_sides metadata")
    if parse_active_sides(",".join(declared)) != active_sides:
        raise ValueError("inactive-state reference active_sides do not match the policy scope")
    state = np.asarray(candidate.get("qpose"), dtype=np.float32)
    if state.shape != (37,) or not np.isfinite(state).all() or np.any((state[14:34] < 0) | (state[14:34] > 4095)):
        raise ValueError("inactive-state reference must contain finite 37D qpose and hand values in [0,4095]")
    return InactiveStateReference(state.copy(), active_sides, selected, str(path), hashlib.sha256(source).hexdigest())


class A3ScopedPolicy(_base_policy.BasePolicy):
    """Use declared inactive model inputs while holding live outputs on that side."""

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        *,
        active_sides: tuple[str, ...],
        training_state: np.ndarray,
        inactive_reference: InactiveStateReference | None = None,
    ) -> None:
        unknown = set(active_sides) - A3_SIDE_INDICES.keys()
        if unknown or not active_sides:
            raise ValueError(f"invalid A3 active sides: {active_sides}")
        training_state = np.asarray(training_state, dtype=np.float32)
        if training_state.shape != (A3_ACTION_DIM,) or not np.isfinite(training_state).all():
            raise ValueError(f"A3 training state must be finite [{A3_ACTION_DIM}], got {training_state.shape}")

        self._policy = policy
        self._active_sides = tuple(side for side in ("left", "right") if side in active_sides)
        self._inactive_sides = tuple(side for side in ("left", "right") if side not in active_sides)
        self._training_state = training_state.copy()
        self._inactive_reference = inactive_reference
        self.reset()
        if inactive_reference is not None:
            if inactive_reference.active_sides != self._active_sides or not self._inactive_sides:
                raise ValueError("inactive-state reference does not match the policy scope")
            if not np.array_equal(training_state, inactive_reference.state):
                raise ValueError("inactive-state reference does not match the supplied model state")
        self._metadata = {
            **getattr(policy, "metadata", {}),
            "a3_side_scope": {
                "active_sides": list(self._active_sides),
                "inactive_sides": list(self._inactive_sides),
                "inactive_input": "reference_rollout" if inactive_reference is not None else "checkpoint_state_mean",
                "inactive_output": "live_request_state",
            },
        }
        if inactive_reference is not None:
            self._metadata["a3_side_scope"]["inactive_reference"] = inactive_reference.metadata()
            self._metadata["a3_side_scope"]["progress_protocol"] = A3_INACTIVE_ROLLOUT_PROTOCOL

    @override
    def reset(self) -> None:
        """Begin a fresh actor connection; validation must not advance execution."""
        self._rollout_state = self._training_state.copy()
        self._pending_actions = None
        self._executed_actions = 0

    def _advance_inactive(self, progress: Any) -> tuple[np.ndarray, int]:
        if not isinstance(progress, dict) or progress.get("protocol") != A3_INACTIVE_ROLLOUT_PROTOCOL:
            raise ValueError("inactive rollout requires execution progress; update the ADU client")
        count = progress.get("executed_actions")
        available = 0 if self._pending_actions is None else len(self._pending_actions)
        if type(count) is not int or not 0 <= count <= available:
            raise ValueError(f"inactive rollout executed_actions must be an integer in [0,{available}]")
        arm_step, hand_step = progress.get("max_arm_step"), progress.get("max_hand_step")
        if not isinstance(arm_step, int | float) or not 0 < arm_step <= 0.02:
            raise ValueError("inactive rollout max_arm_step must be in (0,0.02]")
        if not isinstance(hand_step, int | float) or not 0 < hand_step <= 200:
            raise ValueError("inactive rollout max_hand_step must be in (0,200]")
        state = self._rollout_state.copy()
        limits = np.r_[np.full(14, arm_step), np.full(20, hand_step), np.zeros(3)]
        # Only acknowledged actions affect virtual joints. No prediction is sent to the inactive hardware.
        for action in (() if self._pending_actions is None else self._pending_actions[:count]):
            for side in self._inactive_sides:
                indices = A3_SIDE_INDICES[side]
                state[indices] += np.clip(action[indices] - state[indices], -limits[indices], limits[indices])
            state[14:34] = np.clip(state[14:34], 0, 4095)
        return state, count

    @override
    def infer(self, obs: dict, *, inactive_rollout: Any = None, **kwargs: Any) -> dict:  # type: ignore[misc]
        requested_sides = obs.get("active_sides")
        if requested_sides is not None:
            requested = parse_active_sides(
                ",".join(requested_sides) if isinstance(requested_sides, list | tuple) else str(requested_sides)
            )
            if requested != self._active_sides:
                raise ValueError(f"A3 side scope mismatch: request={requested} server={self._active_sides}")
        live_state = np.asarray(obs.get("state"), dtype=np.float32)
        if live_state.shape != (A3_ACTION_DIM,) or not np.isfinite(live_state).all():
            raise ValueError(f"A3 live state must be finite [{A3_ACTION_DIM}], got {live_state.shape}")

        training_state, executed = self._training_state, 0
        if self._inactive_reference is not None:
            training_state, executed = self._advance_inactive(inactive_rollout)
        model_state = live_state.copy()
        for side in self._inactive_sides:
            indices = A3_SIDE_INDICES[side]
            model_state[indices] = training_state[indices]
        model_obs = {**obs, "state": model_state}

        result = dict(self._policy.infer(model_obs, **kwargs))
        actions = np.asarray(result.get("actions"))
        if actions.ndim != 2 or actions.shape[1] != A3_ACTION_DIM or not np.isfinite(actions).all():
            raise ValueError(f"A3 actions must be finite [T,{A3_ACTION_DIM}], got {actions.shape}")
        if self._inactive_reference is not None:
            self._rollout_state = training_state.copy()
            self._pending_actions = actions.copy()
            self._executed_actions += executed
            result["a3_inactive_rollout"] = {
                "protocol": A3_INACTIVE_ROLLOUT_PROTOCOL,
                "acknowledged_actions": executed,
                "total_executed_actions": self._executed_actions,
            }
        actions = actions.copy()
        for side in self._inactive_sides:
            indices = A3_SIDE_INDICES[side]
            actions[:, indices] = live_state[indices]
        result["actions"] = actions
        result["a3_model_state"] = model_state.tolist()
        return result

    @property
    def metadata(self) -> dict:
        return self._metadata


def make_a3_example() -> dict:
    return {
        "state": np.zeros((A3_ACTION_DIM,), dtype=np.float32),
        "images": {
            "chest_rgb": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class A3Inputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        chest_image = _parse_image(data["images"]["chest_rgb"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                images = {
                    "base_0_rgb": chest_image,
                    "left_wrist_0_rgb": np.zeros_like(chest_image),
                    "right_wrist_0_rgb": np.zeros_like(chest_image),
                }
                image_masks = {
                    "base_0_rgb": np.True_,
                    "left_wrist_0_rgb": np.False_,
                    "right_wrist_0_rgb": np.False_,
                }
            case _model.ModelType.PI0_FAST:
                images = {
                    "base_0_rgb": chest_image,
                    "base_1_rgb": np.zeros_like(chest_image),
                    "wrist_0_rgb": np.zeros_like(chest_image),
                }
                image_masks = {
                    "base_0_rgb": np.True_,
                    "base_1_rgb": np.True_,
                    "wrist_0_rgb": np.True_,
                }
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": np.asarray(data["state"], dtype=np.float32),
            "image": images,
            "image_mask": image_masks,
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class A3Outputs(transforms.DataTransformFn):
    action_dim: int = A3_ACTION_DIM

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
