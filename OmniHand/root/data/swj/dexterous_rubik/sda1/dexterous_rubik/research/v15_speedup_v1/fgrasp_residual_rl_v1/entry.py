"""Extract the frozen 018 F-window boundary entry and describe it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common import (BASELINE_TRACE, BASELINE_RESULT, BOUNDARY_ENTRY, BOUNDARY_GRASP,
                    BOUNDARY_RELEASE, BOUNDARY_STEPS, BOUNDARY_TURN, FROZEN_DIR,
                    LOCAL_BASELINE_S, LOCAL_LIMIT_S, LOCAL_LIMIT_STEPS, RUNS,
                    sha256, write_json, read_json)

sys.path.insert(0, str(FROZEN_DIR))
from compact_trace import read_controls  # noqa: E402  (frozen, read-only)

SCRAMBLE = "R U F' L2 D B R' U2 F D'"
HISTORY_AT_ENTRY = SCRAMBLE + " D F' U2 R B' D' L2"
COMPLETED_AT_ENTRY = ['D', "F'", 'U2', 'R', "B'", "D'", 'L2']
REFERENCE_TICK_AT_ENTRY = 101470
TRACE_SHA256 = sha256(BASELINE_TRACE)


def read_boundary(trace_path: Path, interval: int) -> dict:
    step = BOUNDARY_STEPS[interval]
    with np.load(trace_path, allow_pickle=False) as trace:
        positions = np.flatnonzero(trace['boundary_step'] == step)
        if len(positions) != 1:
            raise ValueError(f'boundary step {step} is not unique in {trace_path}')
        index = int(positions[0])
        controls = read_controls(trace)
        return dict(interval=interval, physics_step=step,
                    reference_tick=float(REFERENCE_TICK_AT_ENTRY),
                    qpos64=trace['boundary_qpos64'][index].copy(),
                    qvel64=trace['boundary_qvel64'][index].copy(),
                    ctrl64=trace['boundary_ctrl64'][index].copy(),
                    previous_ctrl64=controls[step - 1].copy(),
                    applied_ctrl64=controls[step].copy(),
                    trace_sha256=TRACE_SHA256)


def describe() -> tuple[dict, dict]:
    result = read_json(BASELINE_RESULT)
    boundaries = {b['interval']: b for b in result['boundaries']}
    entry = read_boundary(BASELINE_TRACE, BOUNDARY_ENTRY)
    states = {key: entry.pop(key) for key in ('qpos64', 'qvel64', 'ctrl64', 'previous_ctrl64', 'applied_ctrl64')}
    entry['physical_s'] = float(boundaries[BOUNDARY_ENTRY]['physical_s'])
    entry['event_kind'] = None
    for event in result['original_events']:
        if abs(float(event['t']) - entry['physical_s']) < 1e-9:
            entry['event_kind'] = event['kind']
            entry['event_passed'] = bool(event.get('passed', True))
    entry['local_window_s'] = float(boundaries[BOUNDARY_RELEASE]['physical_s'] - boundaries[BOUNDARY_ENTRY]['physical_s'])
    entry['local_window_steps'] = BOUNDARY_STEPS[BOUNDARY_RELEASE] - BOUNDARY_STEPS[BOUNDARY_ENTRY]
    entry['stage_steps'] = {
        'grasp': BOUNDARY_STEPS[BOUNDARY_GRASP] - BOUNDARY_STEPS[BOUNDARY_ENTRY],
        'turn': BOUNDARY_STEPS[BOUNDARY_TURN] - BOUNDARY_STEPS[BOUNDARY_GRASP],
        'unload': BOUNDARY_STEPS[BOUNDARY_RELEASE] - BOUNDARY_STEPS[BOUNDARY_TURN],
    }
    entry['stage_seconds'] = {
        'grasp': float(boundaries[BOUNDARY_GRASP]['physical_s'] - boundaries[BOUNDARY_ENTRY]['physical_s']),
        'turn': float(boundaries[BOUNDARY_TURN]['physical_s'] - boundaries[BOUNDARY_GRASP]['physical_s']),
        'unload': float(boundaries[BOUNDARY_RELEASE]['physical_s'] - boundaries[BOUNDARY_TURN]['physical_s']),
    }
    entry['time_gate'] = dict(baseline_s=LOCAL_BASELINE_S, limit_s=LOCAL_LIMIT_S,
                              limit_steps=LOCAL_LIMIT_STEPS,
                              baseline_matches=abs(entry['local_window_s'] - LOCAL_BASELINE_S) < 1e-9)
    entry['history'] = HISTORY_AT_ENTRY
    entry['completed_moves'] = COMPLETED_AT_ENTRY
    entry['seed'] = dict(trace=str(BASELINE_TRACE), step=BOUNDARY_STEPS[BOUNDARY_ENTRY],
                         support_anchor_step=BOUNDARY_STEPS[BOUNDARY_ENTRY],
                         reference_tick=REFERENCE_TICK_AT_ENTRY,
                         support_anchor_reference=REFERENCE_TICK_AT_ENTRY,
                         interval=BOUNDARY_ENTRY + 1, support_hand=0,
                         history=HISTORY_AT_ENTRY, completed_moves=COMPLETED_AT_ENTRY,
                         physical_start_seconds=entry['physical_s'], trace_boundary=True)
    return entry, states


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=RUNS / 'entry_manifest.jsonl')
    ap.add_argument('--summary', type=Path, default=RUNS / 'entry_summary.json')
    ap.add_argument('--states', type=Path, default=RUNS / 'entry_states.npz')
    args = ap.parse_args()
    entry, states = describe()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    line = dict(entry_id='f55_entry_000', group='base',
                parent_trace='baseline_all_occurrences018', disturbance=None, **entry)
    args.out.write_text(json.dumps(line, ensure_ascii=False, sort_keys=True) + '\n')
    np.savez_compressed(args.states, **states)
    write_json(args.summary, line)
    print(json.dumps({key: line[key] for key in ('entry_id', 'physics_step', 'physical_s',
                                                 'local_window_s', 'local_window_steps',
                                                 'stage_steps', 'time_gate')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
