"""Stage C: gated two-dimensional action probes for the F grasp window.

The adapter is active only while the receive state machine reports that the
pre-grasp gate has passed and the closing ramp is running for the *current*
physics step. Dimension 1 stretches the closing ramp span before finger
targets are generated; dimension 2 offsets the thumb/index split.

Analysis reports physical step numbers for gate opening, first non-zero
application, closing start/end and first contact, plus measured closing rate
and pad loads.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from common import CODE, PYTHON, RUNS, read_json, sha256, storage_ok, write_json
from screen36 import BASE_REGISTRATION as BASE_RESTORE_REGISTRATION
from screen36 import ENTRY_STEPS, classify, source_identity

PROBE = RUNS / 'probe_stage_c_v2'
RULES = PROBE / 'rules'
LOGS = PROBE / 'logs'
REGISTRATIONS = PROBE / 'registrations'
CONFIGS = PROBE / 'configs'
STOP_FILE = PROBE / 'stop_requested.json'
SCREEN_ENTRIES = RUNS / 'screen36' / 'entries'

CLOSE_TICK = 102270
PHASE_END_TICK = 103290


def probes() -> list[dict]:
    out = [dict(name='dist_018_zero', entry_id='dist_018', action=(0., 0.), role='control_zero'),
           dict(name='dist_027_zero', entry_id='dist_027', action=(0., 0.), role='control_zero')]
    for a in (0.25, 0.5, 1.0):
        for sign in (1., -1.):
            tag = f"dim1_{'pos' if sign > 0 else 'neg'}_{a:g}"
            out.append(dict(name=f'dist_018_{tag}', entry_id='dist_018',
                            action=(sign * a, 0.), role='dim1_closure'))
    out.append(dict(name='dist_027_dim1_pos_0.5', entry_id='dist_027',
                    action=(0.5, 0.), role='dim1_closure'))
    out.append(dict(name='dist_027_dim2_pos_0.05', entry_id='dist_027',
                    action=(0., 0.05), role='dim2_split'))
    for b in (0.02, 0.05, 0.1):
        for sign in (1., -1.):
            tag = f"dim2_{'pos' if sign > 0 else 'neg'}_{b:g}"
            out.append(dict(name=f'dist_018_{tag}', entry_id='dist_018',
                            action=(0., sign * b), role='dim2_split'))
    out.append(dict(name='dist_018_latch_switch', entry_id='dist_018', action=(0.5, 0.),
                    role='latency_check',
                    switch=dict(at_progress=0.5, action=[-1.0, 0.0])))
    out.append(dict(name='dist_017_zero', entry_id='dist_017', action=(0., 0.), role='unload_diagnostic'))
    out.append(dict(name='dist_017_dim1_pos_0.5', entry_id='dist_017', action=(0.5, 0.),
                    role='unload_diagnostic'))
    out.append(dict(name='dist_017_dim1_neg_0.5', entry_id='dist_017', action=(-0.5, 0.),
                    role='unload_diagnostic'))
    out.append(dict(name='dist_017_dim1_pos_1.0', entry_id='dist_017', action=(1.0, 0.),
                    role='unload_diagnostic'))
    return out


def register_batch() -> dict:
    for path in (PROBE, RULES, LOGS, REGISTRATIONS, CONFIGS):
        path.mkdir(parents=True, exist_ok=True)
    report = storage_ok()
    sda1 = next(item for item in report['partitions'] if item['partition'] == 'sda1')
    specs = probes()
    cfg = dict(
        experiment='v15_fgrasp_residual_rl', attempt='fgrasp_rl_probe_stage_c_v2',
        status='registered', dynamic_launch_allowed=True,
        authorization=('用户 2026-11-20 放行阶段 C：先修动作门并验证零残差，再分别标定两维；'
                       '单线程 CPU，未授权训练。'),
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        storage_check=dict(ok=bool(report['ok']), sda1_free_bytes=sda1['free_bytes'],
                           output_partition='sda1', sda4_policy='read-only'),
        identity=source_identity(), specs=specs,
        budget=dict(physics_steps=len(specs) * ENTRY_STEPS, wall_seconds=3600.0,
                    cpu_threads=1, gpu_bytes=0, training_steps=0,
                    output_max_bytes=268435456, free_floor_bytes=2147483648, preroll_steps=0),
        gate=dict(kind='state_machine_pre_grasp_passed_and_closing',
                  start_tick=CLOSE_TICK, phase_end_tick=PHASE_END_TICK,
                  requires_current_step_close_state=True,
                  progress_bounds=[0., 1.]),
        amplitudes=dict(dim1=[0.25, 0.5, 1.0], dim2=[0.02, 0.05, 0.1], split_bound_rad=0.05),
    )
    write_json(PROBE / 'batch_registration.json', cfg)
    return cfg


def residual_config(probe: dict) -> Path:
    path = CONFIGS / f"{probe['name']}.json"
    cfg = dict(action=list(probe['action']), enabled=True, interval=56,
               start_tick=CLOSE_TICK, phase_end_tick=PHASE_END_TICK)
    if probe.get('switch'):
        cfg.update(switch_at_progress=probe['switch']['at_progress'],
                   switch_action=probe['switch']['action'])
    write_json(path, cfg)
    return path


def probe_registration(probe: dict) -> Path:
    snapshot = SCREEN_ENTRIES / probe['entry_id'] / 'entry_snapshot.npz'
    cfg = read_json(BASE_RESTORE_REGISTRATION)
    name = f"fgrasp_rl_probe2_{probe['name']}"
    cfg.update(dict(
        run=name, attempt=name, status='registered', output=str(RULES / probe['name']),
        diagnostic_seed=read_json(RUNS / 'entry_summary.json')['seed'],
        authorization=('用户 2026-11-20 放行阶段 C 修正后探测；单线程 CPU，未授权训练。'),
        purpose=(f"阶段 C v2 探测 {probe['role']}：入口 {probe['entry_id']}，"
                 f"动作 {list(probe['action'])}，完整 F 窗口。"),
        U2_same_grip_quarters=False, L2_same_grip_quarters=False,
        batch_stop_file=str(STOP_FILE),
        budget=dict(new_physics_steps=ENTRY_STEPS, new_wall_seconds=300.0,
                    output_max_bytes=67108864, free_floor_bytes=2147483648,
                    cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                    training_steps=0),
    ))
    identity = dict(cfg['identity'])
    identity.update(source_identity())
    identity[str(snapshot)] = sha256(snapshot)
    cfg['identity'] = identity
    path = REGISTRATIONS / f'{name}_registration.json'
    write_json(path, cfg)
    return path


def run_probe(probe: dict, force: bool = False) -> bool:
    out = RULES / probe['name']
    snapshot = SCREEN_ENTRIES / probe['entry_id'] / 'entry_snapshot.npz'
    if not force and (out / 'result.json').exists() and (out / 'state.npz').exists():
        return True
    if out.exists():
        if not force:
            raise RuntimeError(f'{out} exists without complete result; inspect before --force')
        quarantine = PROBE / 'quarantine'
        quarantine.mkdir(parents=True, exist_ok=True)
        out.rename(quarantine / f"{probe['name']}_{int(time.time())}")
    registration = probe_registration(probe)
    config = residual_config(probe)
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"run {probe['name']} action={list(probe['action'])}", flush=True)
    with (LOGS / f"{probe['name']}.log").open('w') as log:
        rc = subprocess.call([PYTHON, str(CODE / 'frozen_local_runner.py'),
                              '--registration', str(registration),
                              '--restore-snapshot', str(snapshot),
                              '--residual-config', str(config),
                              '--close-trace-out', str(out / 'close_trace.npz'),
                              '--state-out', str(out / 'state.npz')],
                             stdout=log, stderr=subprocess.STDOUT)
    print(f"run {probe['name']} rc={rc}", flush=True)
    return (out / 'result.json').exists()


def _finger_indices(model):
    motors = []
    joints = []
    for i in range(model.nu):
        name = model.actuator(i).name or ''
        if name.startswith(('R_thumb_', 'R_index_')):
            motors.append(i)
    for j in range(model.njnt):
        name = model.joint(j).name or ''
        if name.startswith(('R_thumb_', 'R_index_')):
            joints.append(int(model.jnt_qposadr[j]))
    return np.asarray(motors, dtype=int), sorted(joints)


def analyze(probe: dict, model) -> dict:
    out = RULES / probe['name']
    result = read_json(out / 'result.json')
    with np.load(out / 'state.npz', allow_pickle=False) as state:
        qpos = state['qpos']
        ctrl = state['ctrl']
        bstep = state['boundary_step']
        bint = state['boundary_interval']
    with np.load(SCREEN_ENTRIES / probe['entry_id'] / 'entry_snapshot.npz', allow_pickle=False) as snap:
        meta = json.loads(str(snap['meta']))
    motors, joint_adr = _finger_indices(model)
    steps = len(qpos)
    end56 = int(bstep[bint == 56][0]) if np.any(bint == 56) else steps
    if end56 <= 0 or end56 > steps:
        end56 = steps
    end56 = min(end56, len(ctrl))
    actual = qpos[:end56][:, joint_adr]

    dq = np.abs(np.diff(actual, axis=0)).max(axis=1) if len(actual) > 1 else np.zeros(1)
    smooth_dq = np.convolve(dq, np.ones(50) / 50., mode='same')
    tail = smooth_dq[min(500, len(smooth_dq)):]
    floor = 0.15 * float(np.max(tail)) if len(tail) else 0.
    active = np.flatnonzero(smooth_dq >= floor)
    active = active[active >= 500]
    seg_start = int(active[0]) if len(active) else None
    seg_end = int(active[-1]) if len(active) else None
    travel = float(np.sum(dq[seg_start:seg_end])) if seg_start is not None else None
    span_ms = (seg_end - seg_start) if seg_start is not None else None
    rate = (travel / (span_ms / 1000.)) if span_ms else None

    t0 = float(meta['physics_time'])
    close_rows = None
    if (out / 'close_trace.npz').exists():
        with np.load(out / 'close_trace.npz', allow_pickle=False) as ct:
            close_rows = ct['close']
    close_open_step = close_close_step = close_rise_ms = None
    if close_rows is not None and len(close_rows):
        active_rows = close_rows[close_rows[:, 3] > 0.5]
        if len(active_rows):
            seg_start = seg_end = travel = span_ms = rate = None
            close_open_step = int(active_rows[0, 0])
            close_close_step = int(active_rows[-1, 0])
            lo, hi = active_rows[0, 0], active_rows[-1, 0]
            seg = close_rows[(close_rows[:, 0] >= lo) & (close_rows[:, 0] <= hi)]
            prog = seg[:, 2]
            if len(prog) > 2 and prog[-1] > prog[0]:
                def cross(x):
                    idx = np.flatnonzero(prog >= x)
                    return float(seg[idx[0], 0]) if len(idx) else None
                a, b = cross(0.1), cross(0.9)
                close_rise_ms = None if a is None or b is None else float(b - a)
    with np.load(out / 'trace.npz', allow_pickle=False) as trace:
        contact = trace['contact_diagnostic']
    loads = contact[:, 4:6]
    times = contact[:, 0]
    ticks = contact[:, 1]

    def step_of_tick(tick):
        if tick is None or not len(times):
            return None
        return int(round((float(np.interp(tick, ticks, times)) - t0) / 1e-3))

    hit = np.flatnonzero(loads.max(axis=1) >= 0.5) if len(loads) else np.array([], int)
    first_contact = int(hit[0]) if len(hit) else None
    seg_t0 = t0 + seg_start * 1e-3 if seg_start is not None else None
    window = (times >= seg_t0) & (times <= seg_t0 + 0.8) if seg_t0 is not None else np.zeros(len(times), bool)
    split = float(np.mean(loads[window, 0] - loads[window, 1])) if window.any() else None
    last = slice(max(0, len(loads) - 10), len(loads))
    residual = result.get('residual_interface') or {}
    summary = residual.get('summary') or {}
    return dict(
        probe=probe['name'], entry_id=probe['entry_id'], role=probe['role'],
        action=list(probe['action']),
        status=result.get('status'), failure=result.get('failure'),
        steps=int(result.get('new_physics_steps', 0)),
        reference_tick=float(result.get('reference_tick', 0.)),
        physical_s=float(result.get('physical_s', 0.)),
        pad_fit_error_mm=(result.get('F_live_pad_fit') or {}).get('error_mm'),
        close_start_step=seg_start, close_end_step=seg_end,
        gate_close_start_step=close_open_step, gate_close_end_step=close_close_step,
        close_rise_10_90_ms=close_rise_ms,
        close_start_tick=(None if seg_start is None else float(np.interp(t0 + seg_start * 1e-3, times, ticks))),
        close_end_tick=(None if seg_end is None else float(np.interp(t0 + seg_end * 1e-3, times, ticks))),
        close_span_ms=span_ms, close_travel_rad=travel, close_rate_rad_s=rate,
        first_contact_step=(None if first_contact is None
                            else int(round((float(times[first_contact]) - t0) / 1e-3))),
        first_contact_tick=(float(ticks[first_contact]) if first_contact is not None else None),
        first_contact_s=(float(times[first_contact]) if first_contact is not None else None),
        gate_open_tick=summary.get('gate_open_tick'),
        gate_open_step=step_of_tick(summary.get('gate_open_tick')),
        gate_open_progress=summary.get('gate_open_progress'),
        first_applied_tick=summary.get('first_applied_tick'),
        first_applied_step=step_of_tick(summary.get('first_applied_tick')),
        first_applied_progress=summary.get('first_applied_progress'),
        gate_steps=summary.get('gate_steps'),
        applied_steps=summary.get('applied_steps'),
        no_close_state_steps=summary.get('no_close_state_steps'),
        closure_rate_scale=summary.get('closure_rate_scale'),
        offset_absmax=summary.get('offset_absmax'),
        ctrl_delta_absmax=summary.get('ctrl_delta_absmax'),
        predicted_speed_peak_ratio=summary.get('predicted_speed_peak_ratio'),
        tail_R_thumb_N=float(np.mean(loads[last, 0])) if len(loads) else None,
        tail_R_index_N=float(np.mean(loads[last, 1])) if len(loads) else None,
        load_split_N=split,
    )


def summarize(model) -> dict:
    rows = []
    for probe in probes():
        if not (RULES / probe['name'] / 'result.json').exists():
            rows.append(dict(probe=probe['name'], entry_id=probe['entry_id'],
                             action=list(probe['action']), status='missing'))
            continue
        row = analyze(probe, model)
        with np.load(SCREEN_ENTRIES / probe['entry_id'] / 'entry_snapshot.npz', allow_pickle=False) as snap:
            meta = json.loads(str(snap['meta']))
        screen = classify(read_json(RULES / probe['name'] / 'result.json'), float(meta['physics_time']))
        row.update(failure_class=screen['failure_class'], failure_stage=screen['failure_stage'],
                   all_three_reached=screen['all_three_reached'],
                   events_passed=screen['events_passed'],
                   within_time_gate=screen['within_time_gate'], window_s=screen['window_s'])
        rows.append(row)
    zero_by_entry = {r['entry_id']: r for r in rows if str(r.get('probe', '')).endswith('_zero')}
    for row in rows:
        zero = zero_by_entry.get(row.get('entry_id'))
        if zero is None or row is zero or row.get('status') == 'missing':
            continue
        for key in ('close_span_ms', 'close_rate_rad_s', 'load_split_N',
                    'tail_R_thumb_N', 'tail_R_index_N'):
            base = zero.get(key)
            row[f'{key}_vs_zero'] = (None if base is None or row.get(key) is None
                                     else float(row[key] - base))
        base = zero.get('close_span_ms')
        row['close_span_pct_vs_zero'] = (None if base in (None, 0) or row.get('close_span_ms') is None
                                         else float(100. * (row['close_span_ms'] - base) / base))
    columns = ['probe', 'entry_id', 'role', 'action', 'status', 'failure_class', 'failure_stage',
               'steps', 'window_s', 'pad_fit_error_mm',
               'gate_open_tick', 'gate_open_step', 'gate_open_progress',
               'gate_close_start_step', 'gate_close_end_step', 'close_rise_10_90_ms',
               'first_applied_tick', 'first_applied_step', 'first_applied_progress',
               'close_start_step', 'close_start_tick', 'close_end_step', 'close_end_tick',
               'first_contact_step', 'first_contact_tick',
               'close_span_ms', 'close_span_pct_vs_zero', 'close_travel_rad', 'close_rate_rad_s',
               'load_split_N', 'load_split_N_vs_zero',
               'tail_R_thumb_N', 'tail_R_thumb_N_vs_zero', 'tail_R_index_N', 'tail_R_index_N_vs_zero',
               'gate_steps', 'applied_steps', 'no_close_state_steps', 'closure_rate_scale',
               'offset_absmax', 'ctrl_delta_absmax', 'predicted_speed_peak_ratio', 'failure']
    with (PROBE / 'probe_table.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(key) for key in columns])
    summary = dict(entries=len(rows), completed=sum(r.get('status') != 'missing' for r in rows),
                   gate_tick=[CLOSE_TICK, PHASE_END_TICK],
                   amplitudes=dict(dim1=[0.25, 0.5, 1.0], dim2=[0.02, 0.05, 0.1]),
                   rows=rows)
    write_json(PROBE / 'probe_summary.json', summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--only', default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if not (args.run or args.summarize):
        ap.error('choose --run and/or --summarize')
    if args.run:
        register_batch()
        for probe in probes():
            if args.only and probe['name'] != args.only:
                continue
            if not run_probe(probe, force=args.force):
                print(f"FAILED {probe['name']}", flush=True)
    if args.summarize:
        import mujoco
        model = mujoco.MjModel.from_binary_path(read_json(BASE_RESTORE_REGISTRATION)['model'])
        report = summarize(model)
        print(json.dumps({k: report[k] for k in ('entries', 'completed')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
