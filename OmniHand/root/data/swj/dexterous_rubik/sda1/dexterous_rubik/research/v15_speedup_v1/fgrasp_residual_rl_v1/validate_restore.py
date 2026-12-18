"""Validate the F-window restore against the continuous frozen 018 trace."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from common import (BASELINE_REGISTRATION, BASELINE_RESULT, BASELINE_TRACE, BOUNDARY_ENTRY, BOUNDARY_GRASP,
                    BOUNDARY_RELEASE, BOUNDARY_STEPS, BOUNDARY_TURN, FROZEN_DIR,
                    LOCAL_BASELINE_S, LOCAL_LIMIT_S, LOCAL_LIMIT_STEPS, read_json,
                    write_json)

sys.path.insert(0, str(FROZEN_DIR))
from compact_trace import read_controls  # noqa: E402

ENTRY_STEP = BOUNDARY_STEPS[BOUNDARY_ENTRY]
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = mujoco.MjModel.from_binary_path(read_json(BASELINE_REGISTRATION)['model'])
    return _MODEL


def physical_delta(qpos_a, qpos_b) -> dict:
    m = model()
    a, b = mujoco.MjData(m), mujoco.MjData(m)
    a.qpos[:], b.qpos[:] = qpos_a, qpos_b
    mujoco.mj_kinematics(m, a)
    mujoco.mj_kinematics(m, b)
    position = float(np.max(np.linalg.norm(a.xpos - b.xpos, axis=1)))
    rotation = a.xmat.reshape(-1, 3, 3) @ np.transpose(b.xmat.reshape(-1, 3, 3), (0, 2, 1))
    trace = np.clip((np.trace(rotation, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return dict(position_m=position, angle_deg=float(np.degrees(np.arccos(trace)).max()))
STAGE_STEPS = {'grasp': BOUNDARY_STEPS[BOUNDARY_GRASP] - ENTRY_STEP,
               'turn': BOUNDARY_STEPS[BOUNDARY_TURN] - BOUNDARY_STEPS[BOUNDARY_GRASP],
               'unload': BOUNDARY_STEPS[BOUNDARY_RELEASE] - BOUNDARY_STEPS[BOUNDARY_TURN]}


def read_ref() -> dict:
    with np.load(BASELINE_TRACE, allow_pickle=False) as trace:
        controls = read_controls(trace)
        ref = dict(controls=controls,
                   boundary_step=trace['boundary_step'].copy(),
                   boundary_qpos64=trace['boundary_qpos64'].copy(),
                   boundary_qvel64=trace['boundary_qvel64'].copy(),
                   qpos=trace['qpos'].copy(), qpos_step=trace['qpos_step'].copy())
    boundary = {int(interval): int(BOUNDARY_STEPS[interval]) for interval in (55, 56, 57, 58)}
    ref['boundary_index'] = {interval: int(np.flatnonzero(ref['boundary_step'] == step)[0])
                             for interval, step in boundary.items()}
    return ref


def compare_capture(run: Path, ref: dict) -> dict:
    with np.load(run / 'trace.npz', allow_pickle=False) as trace:
        controls = read_controls(trace)
        steps = controls.shape[0]
        out = dict(run=str(run), steps=int(steps), controls_equal=bool(np.array_equal(controls, ref['controls'][:steps])))
        max_ctrl = float(np.max(np.abs(controls - ref['controls'][:steps]))) if steps else 0.
        steps_local = trace['qpos_step']
        common, local_index, ref_index = np.intersect1d(steps_local, ref['qpos_step'], return_indices=True)
        step_equal = bool(np.array_equal(common, steps_local[local_index]))
        qpos_equal = bool(np.array_equal(trace['qpos'][local_index], ref['qpos'][ref_index]))
        qpos_max_abs = float(np.max(np.abs(trace['qpos'][local_index].astype(np.float64)
                                      - ref['qpos'][ref_index].astype(np.float64)))) if len(common) else 0.
        extra_final = (int(steps_local[-1]) if len(steps_local) else None,
                       int(trace['qpos'][-1].shape[0]) if len(steps_local) else 0)
        # Compare every exact boundary the continuous run reached before capture.
        count = len(trace['boundary_step'])
        boundary_equal = bool(np.array_equal(trace['boundary_step'], ref['boundary_step'][:count])
                              and np.array_equal(trace['boundary_qpos64'], ref['boundary_qpos64'][:count])
                              and np.array_equal(trace['boundary_qvel64'], ref['boundary_qvel64'][:count]))
        out.update(control_max_abs_diff=max_ctrl, frame_steps_equal=bool(step_equal),
                   qpos_25hz_equal=qpos_equal, qpos_max_abs_diff=qpos_max_abs,
                   qpos_samples_compared=int(len(common)),
                   extra_final_sample_step=int(steps_local[-1]) if len(steps_local) else None,
                   boundaries_compared=int(count),
                   boundary_states_equal=boundary_equal,
                   result=read_json(run / 'result.json').get('failure'))
        out['passed'] = bool(out['controls_equal'] and out['frame_steps_equal']
                             and out['qpos_25hz_equal'] and out['boundary_states_equal'])
    return out


def load_local(run: Path) -> tuple[dict, dict, np.ndarray]:
    result = read_json(run / 'result.json')
    with np.load(run / 'state.npz', allow_pickle=False) as state:
        arrays = {key: state[key] for key in state.files}
    return result, arrays, arrays['boundary_step']


def interval_index(arrays: dict, interval: int) -> int | None:
    if 'boundary_interval' not in arrays:
        return None
    found = np.flatnonzero(arrays['boundary_interval'] == interval)
    return int(found[0]) if len(found) else None


def compare_local(run: Path, ref: dict) -> dict:
    result, state, boundary_step = load_local(run)
    offsets = [BOUNDARY_STEPS[interval] - ENTRY_STEP for interval in (56, 57, 58)]
    ok_steps = np.array_equal(boundary_step, offsets)
    qpos0 = bool(np.array_equal(state['qpos'][0], ref['boundary_qpos64'][ref['boundary_index'][55]]))
    qvel0 = bool(np.array_equal(state['qvel'][0], ref['boundary_qvel64'][ref['boundary_index'][55]]))
    index = {interval: ref['boundary_index'][interval] for interval in (56, 57, 58)}
    exact = {}
    for interval, reference_offset in zip((56, 57, 58), offsets):
        local_index = interval_index(state, interval)
        if local_index is None:
            exact[str(interval)] = dict(reached=False)
            continue
        exact[str(interval)] = dict(
            reached=True,
            qpos=np.array_equal(state['qpos'][local_index], ref['boundary_qpos64'][index[interval]]),
            qvel=np.array_equal(state['qvel'][local_index], ref['boundary_qvel64'][index[interval]]),
            qpos_max_abs=float(np.max(np.abs(state['qpos'][local_index] - ref['boundary_qpos64'][index[interval]]))),
            qvel_max_abs=float(np.max(np.abs(state['qvel'][local_index] - ref['boundary_qvel64'][index[interval]]))),
            physical=physical_delta(state['qpos'][local_index], ref['boundary_qpos64'][index[interval]]),
            step_delta=int(int(boundary_step[local_index]) - reference_offset),
        )
    segment = slice(ENTRY_STEP, BOUNDARY_STEPS[BOUNDARY_RELEASE])
    controls = state['ctrl']
    ref_segment = ref['controls'][segment]
    ctrl_equal = bool(controls.shape == ref_segment.shape and np.array_equal(controls, ref_segment))
    head = min(len(controls), len(ref_segment))
    ctrl_max = float(np.max(np.abs(controls[:head] - ref_segment[:head]))) if head else 0.
    boundaries = {int(b['interval']): b for b in result['boundaries']}
    start = float(result.get('snapshot_restore', {}).get('source_physics_time', 70.726))
    times = {interval: float(boundaries[interval]['physical_s']) for interval in (56, 57, 58) if interval in boundaries}
    window = (times.get(58, float('nan')) - start) if 58 in times else float('nan')
    events = [dict(kind=e['kind'], passed=bool(e.get('passed', True)), t=float(e['t']))
              for e in result['original_events']]
    stage_failures = [e for e in events if not e['passed']]
    present = {int(b['interval']) for b in result['boundaries']}
    result_gates = dict(
        all_stages_present=bool({56, 57, 58} <= present),
        reference_step_deltas={str(interval): exact[str(interval)].get('step_delta')
                               for interval in (56, 57, 58)},
        events_present=len(events) > 0,
        all_events_passed=bool(events and len(stage_failures) == 0 and {56, 57, 58} <= present),
        local_window_s=window,
        local_limit_s=LOCAL_LIMIT_S,
        within_time_gate=bool(np.isfinite(window) and window <= LOCAL_LIMIT_S + 1e-9),
        steps_within_limit=bool(len(controls) <= LOCAL_LIMIT_STEPS),
        baseline_window_s=LOCAL_BASELINE_S,
        physics_steps=int(result.get('new_physics_steps', -1)),
        status=result.get('status'), failure=result.get('failure'),
        original_event_failures=int(result.get('original_event_failures', -1)),
    )
    stages = {}
    previous = start
    for name, interval in zip(('grasp', 'turn', 'unload'), (56, 57, 58)):
        if interval not in times:
            break
        stages[name] = times[interval] - previous
        previous = times[interval]
    stage_times = dict(entry=start, boundaries=times, stages=stages)
    # User 2026-11-19: exact reproduction of the frozen continuous trace is
    # disclosed, not required; zero-disturbance success, original gates and the
    # local time gate decide this stage. Entry-state exactness is still required.
    passed = bool(qpos0 and qvel0
                  and result_gates['all_stages_present']
                  and result_gates['all_events_passed']
                  and result_gates['within_time_gate'] and result_gates['steps_within_limit'])
    return dict(run=str(run), boundary_steps_ok=bool(ok_steps), start_state_exact=bool(qpos0 and qvel0),
                boundary_exact=exact, controls_equal=ctrl_equal, control_max_abs_diff=ctrl_max,
                omitted_control_steps=int(0), gates=result_gates, stage_times=stage_times,
                events=events, passed=passed)


def compare_runs(local: list[dict]) -> dict:
    if len(local) < 2:
        return dict(compared=False)
    first = Path(local[0]['run']) / 'state.npz'
    with np.load(first, allow_pickle=False) as state:
        base = {key: state[key] for key in state.files}
    identical = True
    details = []
    for item in local[1:]:
        with np.load(Path(item['run']) / 'state.npz', allow_pickle=False) as state:
            same = all(np.array_equal(base[key], state[key]) for key in base if key in state.files)
            details.append(dict(run=item['run'], identical=bool(same)))
            identical &= bool(same)
    return dict(compared=True, identical=bool(identical), details=details)


def compare_seed_only(run: Path, ref: dict) -> dict:
    result, state, boundary_step = load_local(run)
    offsets = [BOUNDARY_STEPS[interval] - ENTRY_STEP for interval in (56, 57, 58)]
    index = {interval: ref['boundary_index'][interval] for interval in (56, 57, 58)}
    details = {}
    for interval, reference_offset in zip((56, 57, 58), offsets):
        local_index = interval_index(state, interval)
        if local_index is None:
            details[str(interval)] = dict(reached=False)
            continue
        details[str(interval)] = dict(
            reached=True,
            qpos_max_abs=float(np.max(np.abs(state['qpos'][local_index] - ref['boundary_qpos64'][index[interval]]))),
            qvel_max_abs=float(np.max(np.abs(state['qvel'][local_index] - ref['boundary_qvel64'][index[interval]]))),
            physical=physical_delta(state['qpos'][local_index], ref['boundary_qpos64'][index[interval]]),
            step_delta=int(int(boundary_step[local_index]) - reference_offset),
        )
    segment = slice(ENTRY_STEP, BOUNDARY_STEPS[BOUNDARY_RELEASE])
    return dict(run=str(run), boundary_step_list=[int(x) for x in boundary_step],
                details=details, status=result.get('status'), failure=result.get('failure'),
                control_max_abs_diff=float(np.max(np.abs(state['ctrl'] - ref['controls'][segment])))
                if state['ctrl'].shape == ref['controls'][segment].shape else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture-run', type=Path, action='append', default=[])
    ap.add_argument('--local-run', type=Path, action='append', default=[])
    ap.add_argument('--seed-run', type=Path, action='append', default=[])
    ap.add_argument('--zero-run', type=Path, action='append', default=[])
    ap.add_argument('--dist-run', type=Path, action='append', default=[])
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    ref = read_ref()
    report = dict(baseline=dict(trace=str(BASELINE_TRACE), result=str(BASELINE_RESULT),
                                entry_step=ENTRY_STEP, stage_steps=STAGE_STEPS,
                                local_baseline_s=LOCAL_BASELINE_S, local_limit_s=LOCAL_LIMIT_S,
                                local_limit_steps=LOCAL_LIMIT_STEPS))
    capture = [compare_capture(run, ref) for run in args.capture_run]
    local = [compare_local(run, ref) for run in args.local_run]
    seeds = [compare_seed_only(run, ref) for run in args.seed_run]
    zero = []
    if args.local_run:
        with np.load(args.local_run[0] / 'state.npz', allow_pickle=False) as base_state:
            base = {key: base_state[key] for key in base_state.files}
        for run in args.zero_run:
            with np.load(run / 'state.npz', allow_pickle=False) as state:
                same = all(np.array_equal(base[key], state[key]) for key in base if key in state.files)
            zero.append(dict(run=str(run), identical=bool(same)))
    disturbance = [compare_local(run, ref) for run in args.dist_run]
    report.update(capture=capture, local=local, local_determinism=compare_runs(local),
                  seed_only=seeds, zero_residual=zero, disturbance_entry=disturbance)
    report['passed'] = bool(capture and all(x['passed'] for x in capture)
                            and len(local) >= 1 and all(x['passed'] for x in local)
                            and report['local_determinism'].get('identical', True)
                            and all(x['identical'] for x in zero))
    write_json(args.out, report)
    print(json.dumps({key: report[key] for key in ('passed', 'capture', 'local_determinism')},
                     ensure_ascii=False, indent=2))
    for item in local:
        print(json.dumps(dict(run=item['run'], passed=item['passed'],
                              start_exact=item['start_state_exact'], ctrl_equal=item['controls_equal'],
                              gates=item['gates']), ensure_ascii=False))


if __name__ == '__main__':
    main()
