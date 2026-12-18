"""Stage D phase placement: put every failure on the physical event timeline.

For each screened entry and variant this reports the pre-grasp gate, the rate
latch, closing start/finish, first physical contact and the failure step, so a
failure can be labelled as pre-intervention, in-close, or post-close settle.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import RUNS, read_json, write_json
from stage_d import RULES, STAGE, VARIANTS, specs

CONTACT_N = 0.5
CONTACT_STRIDE = 10
OUT_CSV = STAGE / 'failure_states.csv'
OUT_JSON = STAGE / 'failure_states.json'


def close_events(path: Path) -> dict:
    if not path.exists():
        return {}
    trace = np.load(path)['close']
    if trace.size == 0:
        return {}
    progress = trace[:, 2]
    active = trace[:, 3]
    started = np.flatnonzero(progress > 0.)
    finished = np.flatnonzero(progress >= 1.)
    return dict(
        close_start_step=int(trace[started[0], 0]) if started.size else None,
        close_start_tick=float(trace[started[0], 1]) if started.size else None,
        close_end_step=int(trace[finished[0], 0]) if finished.size else None,
        close_end_tick=float(trace[finished[0], 1]) if finished.size else None,
        gate_first_step=int(trace[np.flatnonzero(active > 0.)[0], 0]) if np.any(active > 0.) else None,
        close_steps=int(finished[0] - started[0]) if started.size and finished.size else None,
        progress_final=float(progress[-1]),
    )


def contact_events(path: Path) -> dict:
    if not path.exists():
        return {}
    with np.load(path) as data:
        rows = data['contact_diagnostic']
    if rows.size == 0:
        return {}
    # Columns are [t, phi, L_thumb, L_index, R_thumb, R_index]; the left hand
    # already bears the cube at entry, so contact is detected on the receiver.
    loads = rows[:, 4:6]
    peak = loads.max(axis=1)
    hit = np.flatnonzero(peak >= CONTACT_N)
    return dict(
        first_contact_step=int(hit[0] * CONTACT_STRIDE) if hit.size else None,
        first_contact_tick=float(rows[hit[0], 1]) if hit.size else None,
        first_contact_load_n=float(peak[hit[0]]) if hit.size else None,
        contact_sampling_steps=CONTACT_STRIDE,
        peak_load_n=float(peak.max()) if peak.size else None,
    )


def label(result: dict, events: dict) -> str:
    failure = result.get('failure')
    if not failure:
        return 'passed'
    step = int(result.get('new_physics_steps', 0))
    end = events.get('close_end_step')
    start = events.get('close_start_step')
    gate = events.get('gate_first_step')
    if start is None:
        return 'pre_close_no_ramp'
    if gate is None:
        return 'pre_grasp_gate'
    if step < start:
        return 'pre_close_after_gate'
    if end is None:
        return 'in_close'
    if step > end:
        return 'post_close_settle'
    return 'in_close'


def collect() -> list[dict]:
    rows = []
    for spec in specs():
        for variant in VARIANTS:
            out = RULES / spec['entry_id'] / variant
            result_path = out / 'result.json'
            if not result_path.exists():
                continue
            result = read_json(result_path)
            events = close_events(out / 'close_trace.npz')
            events.update(contact_events(out / 'trace.npz'))
            interface = (result.get('residual_interface') or {}).get('summary') or {}
            release = (result.get('planned_release_endpoints') or {}).get('58') or {}
            row = dict(
                entry_id=spec['entry_id'], family=spec['family'], group=spec['group'],
                variant=variant, axis=spec.get('axis'), amplitude=spec.get('amplitude_deg',
                                                                        spec.get('amplitude_mm',
                                                                                 spec.get('amplitude_pct'))),
                start_ms=spec.get('start_ms'), duration_ms=spec.get('duration_ms'),
                steps=int(result.get('new_physics_steps', 0)),
                window_s=round(float(result.get('physical_s', 0.)) - 70.946, 4),
                failure=result.get('failure'), phase_label=label(result, events),
                latch_tick=interface.get('latch_tick'), latch_step=events.get('gate_first_step'),
                gate_steps=interface.get('gate_steps'), applied_steps=interface.get('applied_steps'),
                closure_rate_scale=interface.get('closure_rate_scale'),
                close_start_step=events.get('close_start_step'),
                close_end_step=events.get('close_end_step'),
                close_steps=events.get('close_steps'),
                first_contact_step=events.get('first_contact_step'),
                first_contact_load_n=events.get('first_contact_load_n'),
                peak_load_n=events.get('peak_load_n'),
                unload_stable_s=release.get('stable_s'),
                unload_angle_error_deg=release.get('angle_error_deg'),
            )
            row['dt_contact_close_start'] = (None if row['first_contact_step'] is None
                                             or row['close_start_step'] is None
                                             else row['first_contact_step'] - row['close_start_step'])
            row['dt_contact_close_end'] = (None if row['first_contact_step'] is None
                                           or row['close_end_step'] is None
                                           else row['first_contact_step'] - row['close_end_step'])
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    rows = collect()
    columns = ['entry_id', 'family', 'group', 'variant', 'axis', 'amplitude', 'start_ms',
               'duration_ms', 'steps', 'window_s', 'phase_label', 'latch_step', 'latch_tick',
               'gate_steps', 'applied_steps', 'closure_rate_scale', 'close_start_step',
               'close_end_step', 'close_steps', 'first_contact_step', 'first_contact_load_n',
               'dt_contact_close_start', 'dt_contact_close_end', 'peak_load_n',
               'unload_stable_s', 'unload_angle_error_deg', 'failure']
    with OUT_CSV.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(key) for key in columns])
    write_json(OUT_JSON, rows)
    counts = {}
    for row in rows:
        counts.setdefault(row['phase_label'], 0)
        counts[row['phase_label']] += 1
    print(json.dumps(dict(runs=len(rows), phases=counts), ensure_ascii=False))


if __name__ == '__main__':
    main()
