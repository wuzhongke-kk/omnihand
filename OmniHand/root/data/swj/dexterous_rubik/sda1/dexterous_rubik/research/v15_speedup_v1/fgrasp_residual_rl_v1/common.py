"""Shared helpers for the v15 F-grasp residual-RL experiment (sda1)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


PROJECT = Path('/data/sda1/dexterous_rubik')
CODE = PROJECT / 'research/v15_speedup_v1/fgrasp_residual_rl_v1'
RUNS = PROJECT / 'runs/v15_speedup_v1/fgrasp_residual_rl_v1'
EXPERIMENTS = PROJECT / 'experiments/v15_speedup_v1'
STORAGE_CHECK = PROJECT / 'manifests/check_storage.py'

BASELINE_REGISTRATION = EXPERIMENTS / 'baseline_all_occurrences018_registration.json'
BASELINE_RUN = Path('/data/sda4/dexterous_rubik/runs/v15_speedup_v1/baseline_all_occurrences018')
BASELINE_TRACE = BASELINE_RUN / 'trace.npz'
BASELINE_RESULT = BASELINE_RUN / 'result.json'

FROZEN_DIR = PROJECT / 'research/v15_speedup_v1/baseline_integration_r192'
FROZEN_ENTRY = FROZEN_DIR / 'all_occurrences.py'

PYTHON = '/data/sda2/dexterous_rubik/environments/v15_speedup_v1/exact/bin/python'

# Frozen 018 boundary indices for the local F window.
BOUNDARY_ENTRY = 55   # end of interval 55 = F grasp entry
BOUNDARY_GRASP = 56   # end of interval 56 = F grasp complete
BOUNDARY_TURN = 57    # end of interval 57 = F turn complete
BOUNDARY_RELEASE = 58 # end of interval 58 = post-turn unload complete
BOUNDARY_STEPS = {55: 70726, 56: 74448, 57: 75971, 58: 76791}
LOCAL_BASELINE_S = 6.065
LOCAL_LIMIT_S = 6.6715
LOCAL_LIMIT_STEPS = 6671


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def storage_ok() -> dict:
    check = subprocess.run(['python3', str(STORAGE_CHECK)], capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError('storage check failed to run: ' + check.stderr)
    report = json.loads(check.stdout)
    if not report.get('ok'):
        raise RuntimeError('storage check not ok: ' + json.dumps(report))
    return report
