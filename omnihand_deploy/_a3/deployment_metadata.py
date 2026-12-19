"""ROS/JAX-free A3 deployment metadata contract. Also shipped to the ADU."""
from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
import time

PI05_NAMES = tuple(
    f"{side}_{joint}_joint" for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
) + tuple(
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("thumb_rotation_0", "thumb_wiggles_1", "thumb_bent_2", "index_wiggles_0", "index_bent_1",
                  "middle_bent", "ring_wiggles_0", "ring_bent_1", "pinky_wiggles_0", "pinky_bent_1")
) + ("waist_roll", "waist_pitch", "waist_yaw")
POSE_UNITS = {"arm": "rad", "hand": "sdk_0_4095", "waist": "rad"}


def positive_frequency(value, label="frequency_hz") -> float:
    # JSON strings and booleans are not numeric frequency metadata.
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a finite positive number, got {value!r}")
    if value > 100:
        raise ValueError(f"{label} exceeds the supported 100 Hz command rate")
    return float(value)


def resolve_frequency(metadata=None, requested=None, *, source="checkpoint_asset") -> dict:
    metadata = metadata or {}
    # Validate supplied metadata even when an explicit override is used.
    declared = positive_frequency(metadata["frequency_hz"]) if "frequency_hz" in metadata else None
    rgb = (positive_frequency(metadata["native_rgb_frequency_hz"], "native_rgb_frequency_hz")
           if "native_rgb_frequency_hz" in metadata else None)
    if requested is not None:
        effective, origin = positive_frequency(requested, "requested_frequency_hz"), "cli_override"
    elif declared is not None:
        effective, origin = declared, source
    else:
        effective, origin = 30.0, "legacy_default"
        logging.warning("frequency_hz absent; using 30 Hz; frequency_source=legacy_default")
    return {"frequency_hz": effective, "requested_frequency_hz": requested,
            "effective_frequency_hz": effective, "frequency_source": origin,
            "asset_frequency_hz": declared, "native_rgb_frequency_hz": rgb,
            "period_s": 1.0 / effective}


def read_mean_pose(path: Path, *, asset_id=None, config_name=None, task=None, frequency_hz=None) -> dict:
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text())
    schema = raw.get("schema")
    if schema not in ("a3.init_pose_mean.v1", "a3.init_pose_mean.v2"):
        raise ValueError("unsupported mean init pose schema")
    if tuple(raw.get("joint_names", ())) != PI05_NAMES or raw.get("units") != POSE_UNITS:
        raise ValueError("mean init pose joint order/units do not match physical PI05 37D")
    pose = raw.get("pose")
    if not isinstance(pose, list) or len(pose) != 37 or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in pose
    ):
        raise ValueError("mean init pose must contain 37 finite physical joint values")
    if any(not 0 <= x <= 4095 for x in pose[14:34]):
        raise ValueError("mean init pose hand values outside SDK [0,4095]")
    arm_lower = [-165, -5, -160, -55, -160, -93, -93, -165, -150, -160, -55, -160, -93, -93]
    arm_upper = [165, 150, 160, 100, 160, 93, 93, 165, 5, 160, 100, 160, 93, 93]
    for index, (value, low, high) in enumerate(zip(pose[:14], arm_lower, arm_upper, strict=True)):
        if not math.radians(low) + 0.02 <= value <= math.radians(high) - 0.02:
            raise ValueError(f"mean init pose arm {index} violates physical safety limits")
    for value, low, high in zip(pose[34:], (-28, -20, -150), (24, 20, 150), strict=True):
        if not math.radians(low) + 0.02 <= value <= math.radians(high) - 0.02:
            raise ValueError("mean init pose waist violates physical safety limits")
    count = raw.get("mean_sample_count") if schema == "a3.init_pose_mean.v2" else raw.get("sample_count")
    # Some v1 exports use integer episode_indices instead of legacy episode_ids.
    episode_key = "episode_indices" if schema == "a3.init_pose_mean.v2" or "episode_ids" not in raw else "episode_ids"
    episodes = raw.get(episode_key, ())
    if type(count) is not int or count <= 0:
        raise ValueError("mean init pose requires positive sample_count")
    if len(episodes) != count:
        raise ValueError("mean init pose sample_count does not match episodes")
    if episode_key == "episode_indices" and any(type(index) is not int or index < 0 for index in episodes):
        raise ValueError("mean init pose episode_indices must be nonnegative integers")
    if len(set(episodes)) != count:
        raise ValueError("mean init pose contains duplicate episodes")
    frequency = positive_frequency(raw.get("frequency_hz"))
    for key, expected in (("asset_id", asset_id), ("config_name", config_name), ("task", task),
                          ("frequency_hz", frequency_hz)):
        if expected is not None and raw.get(key) != expected:
            raise ValueError(f"init pose {key} mismatch: {raw.get(key)!r} != {expected!r}")
    return {**raw, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "frequency_hz": frequency, "init_pose_source": "checkpoint_mean"}


def inspect_checkpoint(checkpoint, *, config_name, asset_id, repo_id, action_dim,
                       training_config_name=None, task=None, requested_frequency_hz=None):
    checkpoint = Path(checkpoint).expanduser().resolve()
    assets = (checkpoint / "assets").resolve()
    asset = (assets / asset_id).resolve()
    if not asset.is_relative_to(assets) or (repo_id is not None and repo_id != asset_id):
        raise ValueError("checkpoint repo_id/asset_id/path mismatch")
    norm_path = asset / "norm_stats.json"
    stats = json.loads(norm_path.read_text())["norm_stats"]
    for group in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            values = stats.get(group, {}).get(field)
            if (not isinstance(values, list) or len(values) != action_dim or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
                raise ValueError(f"invalid checkpoint {group}.{field}: expected {action_dim} finite values")
        if any(x < 0 for x in stats[group]["std"]) or any(
            a > b for a, b in zip(stats[group]["q01"], stats[group]["q99"], strict=True)
        ):
            raise ValueError(f"invalid checkpoint {group} normalization range")
    freq_path = asset / "frequency.json"
    freq = json.loads(freq_path.read_text()) if freq_path.exists() else {}
    expected_config = training_config_name or config_name
    if freq:
        for key, expected in (("asset_id", asset_id), ("config_name", expected_config), ("task", task)):
            if expected is not None and freq.get(key) != expected:
                raise ValueError(f"checkpoint frequency {key} mismatch: {freq.get(key)!r} != {expected!r}")
        root_freq = assets / "frequency.json"
        if root_freq.exists() and json.loads(root_freq.read_text()) != freq:
            raise ValueError("checkpoint root and task frequency metadata differ")
    elif training_config_name is not None:
        raise ValueError("next3 checkpoint requires task frequency.json")
    frequency = resolve_frequency(freq, requested_frequency_hz)
    mean_path = asset / "init_pose_mean.json"
    mean = (read_mean_pose(mean_path, asset_id=asset_id, config_name=expected_config,
                           task=task, frequency_hz=freq.get("frequency_hz")) if mean_path.exists() else None)
    if mean is not None:
        root_mean = assets / "init_pose_mean.json"
        if root_mean.exists() and json.loads(root_mean.read_text()) != json.loads(mean_path.read_text()):
            raise ValueError("checkpoint root and task init pose metadata differ")
    result = {"checkpoint_path": str(checkpoint), "config_name": config_name,
              "training_config_name": expected_config, "repo_id": repo_id, "asset_id": asset_id,
              "asset_path": str(asset), "norm_stats_path": str(norm_path),
              "norm_stats_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
              "init_pose_path": str(mean_path) if mean else None,
              "init_pose_sha256": mean["sha256"] if mean else None,
              "init_pose_mean_json": mean_path.read_text() if mean else None,
              "init_pose_source": "checkpoint_mean" if mean else "legacy_init_pose",
              "task": task or freq.get("task"), "validation": "passed", **frequency}
    receipt = checkpoint / "deployment_manifest.json"
    if receipt.exists():
        binding = json.loads(receipt.read_text())
        for key in ("asset_id", "norm_stats_sha256", "init_pose_sha256", "training_config_name", "task"):
            if binding.get(key) != result.get(key):
                raise ValueError(f"deployment manifest {key} mismatch")
    logging.info("A3 deployment preflight: %s", json.dumps(result))
    return result


class ControlClock:
    """One physical action per slot; late ticks never skip actions or catch up in bursts."""
    def __init__(self, frequency_hz, *, clock=time.monotonic, sleep=time.sleep):
        self.period = 1.0 / positive_frequency(frequency_hz)
        self.clock, self.sleep = clock, sleep
        self.deadline = clock()
        self.overruns = 0

    def finish_tick(self):
        self.deadline += self.period
        now = self.clock()
        if now > self.deadline:
            self.overruns += 1
            self.deadline = now
        else:
            self.sleep(self.deadline - now)
