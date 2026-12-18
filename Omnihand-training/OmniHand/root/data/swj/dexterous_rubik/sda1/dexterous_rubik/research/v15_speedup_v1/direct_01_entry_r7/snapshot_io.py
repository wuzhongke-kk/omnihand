"""Lossless simulation/controller snapshot for the F-grasp local window."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np


INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


def integration_state(model, data) -> np.ndarray:
    values = np.empty(mujoco.mj_stateSize(model, INTEGRATION), dtype=np.float64)
    mujoco.mj_getState(model, data, values, INTEGRATION)
    return values


def refresh(model, data, values) -> None:
    """Restore integration state, rebuild derived contact data, keep the saved state."""
    mujoco.mj_setState(model, data, values, INTEGRATION)
    mujoco.mj_forward(model, data)
    mujoco.mj_setState(model, data, values, INTEGRATION)


def save_snapshot(path: Path, arrays: dict, meta: dict) -> dict:
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    payload['meta'] = np.array(json.dumps(meta, ensure_ascii=False, sort_keys=True))
    tmp = Path(path).with_suffix('.partial.npz')
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    return dict(path=str(path), arrays=sorted(arrays), meta=meta)


def load_snapshot(path: Path) -> tuple[dict, dict]:
    with np.load(Path(path), allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files if key != 'meta'}
        meta = json.loads(str(saved['meta']))
    return arrays, meta


def flatten_forces(forces: dict) -> tuple[dict, list[str]]:
    names = sorted(forces)
    arrays = {}
    for index, name in enumerate(names):
        arrays[f'tip_force_{index}'] = np.asarray(forces[name], dtype=np.float64)
    return arrays, names


def unflatten_forces(arrays: dict, names: list[str]) -> dict:
    return {name: np.asarray(arrays[f'tip_force_{index}']) for index, name in enumerate(names)}
