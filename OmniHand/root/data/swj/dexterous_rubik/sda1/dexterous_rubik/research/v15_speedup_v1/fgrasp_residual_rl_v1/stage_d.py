"""Stage D: phase-delayed disturbance programs on the 018 mother trajectory.

A disturbance is a bounded ctrl offset applied for a fixed number of physics
steps starting at a fixed local step. Every variant (rule, zero residual, fast,
slow) runs from the same frozen F entry and receives the identical injection at
the identical physical step. Holdout programs are sealed and not screened.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common import CODE, PYTHON, RUNS, read_json, sha256, storage_ok, write_json
from screen36 import BASE_REGISTRATION as BASE_RESTORE_REGISTRATION
from screen36 import ENTRY_STEPS, classify, source_identity

STAGE = RUNS / 'stage_d'
RULES = STAGE / 'rules'
LOGS = STAGE / 'logs'
REGISTRATIONS = STAGE / 'registrations'
CONFIGS = STAGE / 'configs'
PROGRAMS = STAGE / 'programs'
ENTRIES = STAGE / 'entries'
PREROLL_DIR = STAGE / 'preroll'
PREROLL_TRACE = PREROLL_DIR / 'base018_ctrl.npz'
PARENT = RUNS / 'capture018_f55' / 'entry_f55_snapshot.npz'
STOP_FILE = STAGE / 'stop_requested.json'
BASE = read_json(BASE_RESTORE_REGISTRATION)
CLOSE_TICK = 102270
PHASE_END_TICK = 103290
AXES = {'approach': 2, 'lateral_x': 0, 'lateral_y': 1}
ROT_AXES = {'grasp_x': 0, 'grasp_y': 1}
VARIANTS = ('rule', 'zero', 'fast', 'slow', 'fast1')


def specs() -> list[dict]:
    out = []

    def add(family, kind, group, **kw):
        item = dict(entry_id=f'dist_{37 + len(out):03d}', family=family, kind=kind,
                    group=group, duration_ms=60)
        item.update(kw)
        out.append(item)

    left = [(-10., 2600), (-5., 2600), (5., 2600), (10., 2600),
            (-10., 2900), (-5., 2900), (5., 2900), (10., 2900)]
    for i, (amp, start) in enumerate(left):
        group = 'train' if i < 5 else 'monitor' if i < 7 else 'holdout'
        add('L_closing', 'left_load', group, amplitude_pct=amp, start_ms=start)
    trans = [(-1.0, 2900), (-0.5, 2900), (0.5, 2900), (1.0, 2900)]
    for i, (amp, start) in enumerate(trans):
        group = 'train' if i < 2 else 'monitor' if i < 3 else 'holdout'
        add('T_closing', 'wrist_translation', group, axis='approach',
            amplitude_mm=amp, start_ms=start, duration_ms=50)
    rot = [(-0.5, 2900), (0.5, 2900)]
    for i, (amp, start) in enumerate(rot):
        group = 'train' if i == 0 else 'holdout'
        add('R_closing', 'wrist_rotation', group, axis='grasp_x',
            amplitude_deg=amp, start_ms=start, duration_ms=50)
    # Phase 2: dist_017-like boundary grid. Entry-time disturbance, aimed at
    # entries that pass grasp and turn but sit on the unload stability gate.
    grid = [('grasp_y', -2.25, 'train'), ('grasp_y', -2.5, 'train'),
            ('grasp_y', -2.75, 'train'), ('grasp_y', -3.0, 'monitor'),
            ('grasp_x', -2.5, 'train'), ('grasp_x', 2.5, 'holdout')]
    for axis, amp, group in grid:
        add('R_unload', 'wrist_rotation', group, axis=axis, amplitude_deg=amp,
            start_ms=0, duration_ms=120)
    for axis, amp, group in (('grasp_y', -2.6, 'train'), ('grasp_x', -2.75, 'train')):
        add('R_unload', 'wrist_rotation', group, axis=axis, amplitude_deg=amp,
            start_ms=0, duration_ms=120)
    # Phase 3: separate "amplitude too large" from "injection too early".
    # Small-amplitude variants of the three 5258-step settle failures.
    small = [('L_closing', 'left_load', dict(amplitude_pct=2.), 60),
             ('L_closing', 'left_load', dict(amplitude_pct=4.), 60),
             ('T_closing', 'wrist_translation', dict(axis='approach', amplitude_mm=-0.25), 50),
             ('T_closing', 'wrist_translation', dict(axis='approach', amplitude_mm=-0.5), 50),
             ('R_closing', 'wrist_rotation', dict(axis='grasp_x', amplitude_deg=-0.15), 50),
             ('R_closing', 'wrist_rotation', dict(axis='grasp_x', amplitude_deg=-0.25), 50)]
    for family, kind, kw, duration in small:
        add(family, kind, 'train', start_ms=2900, duration_ms=duration, **kw)
    # Translation dose-response at entry, using the snapshot mechanism that
    # actually propagates (the mid-close ctrl offset for T_closing is corrected
    # by the wrist controller: every amplitude fails at the same 5,258 step).
    for axis, amp, group in (('approach', -0.5, 'train'), ('approach', -1.0, 'train'),
                             ('approach', -2.0, 'train'), ('lateral_x', 1.0, 'monitor')):
        add('T_unload', 'wrist_translation', group, axis=axis, amplitude_mm=amp,
            start_ms=0, duration_ms=120)
    # Phase E monitor set: two new grasp_y amplitudes to retest cross-amplitude
    # recovery, plus two entry-state entries from other families where the
    # frozen rule must select the zero action.
    for axis, amp in (('grasp_y', -2.55), ('grasp_y', -2.7)):
        add('R_unload', 'wrist_rotation', 'monitor', axis=axis, amplitude_deg=amp,
            start_ms=0, duration_ms=120)
    add('T_unload', 'wrist_translation', 'monitor', axis='approach', amplitude_mm=-0.75,
        start_ms=0, duration_ms=120)
    add('R_unload', 'wrist_rotation', 'monitor', axis='grasp_x', amplitude_deg=2.0,
        start_ms=0, duration_ms=120)
    return out


def program(spec: dict) -> dict:
    import mujoco
    from scipy.spatial.transform import Rotation
    from a3_rubik.control import Controller
    from snapshot_io import load_snapshot, refresh

    model = mujoco.MjModel.from_binary_path(BASE['model'])
    data = mujoco.MjData(model)
    arrays, meta = load_snapshot(PARENT)
    refresh(model, data, arrays['integration'])
    data.ctrl[:] = arrays['ctrl_current']
    ctrl = data.ctrl.copy()
    controller = Controller(model, data)
    controller.command[:] = arrays['command']
    from a3_rubik.cube import CubeState
    root = CubeState(model).root
    wrist = model.body('r_wrist').id
    names = [model.joint(int(model.actuator_trnid[m][0])).name for m in range(model.nu)]
    arms = np.array([i for i, n in enumerate(names)
                     if n.startswith(('right_shoulder', 'right_elbow', 'right_wrist'))], dtype=int)
    cube_p = data.xpos[root].copy()
    cube_R = data.xmat[root].reshape(3, 3).copy()
    wrist_p = data.xpos[wrist].copy()
    wrist_R = data.xmat[wrist].reshape(3, 3).copy()
    delta = np.zeros(model.nu)
    kind = spec['kind']
    if kind == 'left_load':
        with np.load(BASE['motion'], allow_pickle=False) as motion:
            pinch = motion['finger_pinch'].copy()
        index = int(np.clip(round(float(meta.get('phi', 101470)) / 10), 0, len(pinch) - 1))
        direction = pinch[index]
        for prefix in ('L_thumb_', 'L_index_'):
            motors = np.array([i for i, n in enumerate(names) if n.startswith(prefix)], dtype=int)
            scale = float(np.max(np.abs(direction[motors])))
            delta[motors] = (spec['amplitude_pct'] / 100.) * 0.02 * direction[motors] / scale
    else:
        target_p, target_R = wrist_p.copy(), wrist_R.copy()
        if kind == 'wrist_translation':
            axis = cube_R @ np.eye(3)[AXES[spec['axis']]]
            target_p = target_p + axis * (spec['amplitude_mm'] * 1e-3)
        else:
            axis = cube_R @ np.eye(3)[ROT_AXES[spec['axis']]]
            rotation = Rotation.from_rotvec(axis * np.deg2rad(spec['amplitude_deg'])).as_matrix()
            target_p = cube_p + rotation @ (target_p - cube_p)
            target_R = rotation @ target_R
        arm_q, _, _ = controller.arm_ik('r', target_p, target_R, data.qpos[controller.armq['r']])
        delta[arms] = arm_q - ctrl[arms]
    return dict(entry_id=spec['entry_id'], start_step=int(round(spec['start_ms'] * 1e-3 / model.opt.timestep)),
                duration_steps=int(round(spec['duration_ms'] * 1e-3 / model.opt.timestep)),
                delta=delta.tolist(), delta_absmax=float(np.max(np.abs(delta))),
                model_nu=int(model.nu))


def plan() -> dict:
    for path in (STAGE, RULES, LOGS, REGISTRATIONS, CONFIGS, PROGRAMS):
        path.mkdir(parents=True, exist_ok=True)
    specs_ = specs()
    doc = dict(
        experiment='v15_fgrasp_residual_rl', attempt='fgrasp_rl_stage_d',
        status='registered', dynamic_launch_allowed=True,
        authorization='用户 2026-11-20 批准阶段 D 入口设计与固定规则摸底；训练未授权。',
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        mother_trajectory='018', split_label='018 同母轨迹内划分',
        grouping_rule='同一扰动家族的幅值/时长变体不跨集合',
        parent_snapshot=dict(path=str(PARENT), sha256=sha256(PARENT)),
        identity=source_identity(), specs=specs_,
        groups={g: [s['entry_id'] for s in specs_ if s['group'] == g]
                for g in ('train', 'monitor', 'holdout')},
        sealed=[s['entry_id'] for s in specs_ if s['group'] == 'holdout'],
        budget=dict(screen_steps=(len(specs_) - 3) * ENTRY_STEPS, contrast_steps=0,
                    cpu_threads=1, gpu_bytes=0, training_steps=0, preroll_steps=0),
        storage_check=dict(ok=bool(storage_ok()['ok']), output_partition='sda1', sda4_policy='read-only'),
    )
    write_json(STAGE / 'entry_plan.json', doc)
    for spec in specs_:
        write_json(PROGRAMS / f"{spec['entry_id']}.json", program(spec))
    return doc


def build_preroll(force: bool = False) -> bool:
    """Clean 018 F-window run from the parent snapshot; its ctrl is the replay source."""
    if PREROLL_TRACE.exists() and not force:
        return True
    PREROLL_DIR.mkdir(parents=True, exist_ok=True)
    out = PREROLL_DIR / 'run'
    if out.exists():
        shutil.rmtree(out)
    cfg = read_json(BASE_RESTORE_REGISTRATION)
    name = 'fgrasp_rl_stage_d_preroll_base018'
    cfg.update(dict(run=name, attempt=name, status='registered', output=str(out),
                    diagnostic_seed=read_json(RUNS / 'entry_summary.json')['seed'],
                    authorization='用户 2026-11-20 批准阶段 D 入口设计/摸底；训练未授权。',
                    purpose='阶段 D 后移注入的预滚控制源：018 F 窗口无扰动运行。',
                    U2_same_grip_quarters=False, L2_same_grip_quarters=False,
                    batch_stop_file=str(STOP_FILE),
                    budget=dict(new_physics_steps=ENTRY_STEPS, new_wall_seconds=300.0,
                                output_max_bytes=67108864, free_floor_bytes=2147483648,
                                cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                                training_steps=0)))
    identity = dict(cfg['identity'])
    identity.update(source_identity())
    identity[str(PARENT)] = sha256(PARENT)
    cfg['identity'] = identity
    registration = REGISTRATIONS / f'{name}_registration.json'
    write_json(registration, cfg)
    print('preroll run base018', flush=True)
    with (LOGS / 'preroll_base018.log').open('w') as log:
        subprocess.call([PYTHON, str(CODE / 'frozen_local_runner.py'),
                         '--registration', str(registration),
                         '--restore-snapshot', str(PARENT),
                         '--state-out', str(PREROLL_DIR / 'base018_state.npz')],
                        stdout=log, stderr=subprocess.STDOUT)
    with np.load(out / 'trace.npz') as trace:
        ctrl = np.asarray(trace['ctrl'])
    with np.load(PARENT) as snap:
        meta = json.loads(str(snap['meta']))
    step0 = int(meta['step']) + 1
    np.savez_compressed(PREROLL_TRACE, ctrl=ctrl, step0=np.int64(step0))
    return PREROLL_TRACE.exists() and (out / 'result.json').exists()


def capture_at(spec: dict, target: Path) -> bool:
    """Capture the closed-loop, unperturbed 018 state at the injection step."""
    scratch = ENTRIES / '_capture' / f"{spec['entry_id']}_run"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    cfg = read_json(BASE_RESTORE_REGISTRATION)
    name = f"fgrasp_rl_stage_d_capture_{spec['entry_id']}"
    cfg.update(dict(run=name, attempt=name, status='registered', output=str(scratch),
                    diagnostic_seed=read_json(RUNS / 'entry_summary.json')['seed'],
                    authorization='用户 2026-11-20 批准阶段 D 入口设计/摸底；训练未授权。',
                    purpose=f"阶段 D 入口捕获：{spec['entry_id']} 在物理步 {spec['start_ms']} 的无扰动状态。",
                    U2_same_grip_quarters=False, L2_same_grip_quarters=False,
                    batch_stop_file=str(STOP_FILE),
                    budget=dict(new_physics_steps=ENTRY_STEPS, new_wall_seconds=300.0,
                                output_max_bytes=67108864, free_floor_bytes=2147483648,
                                cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                                training_steps=0)))
    identity = dict(cfg['identity'])
    identity.update(source_identity())
    identity[str(PARENT)] = sha256(PARENT)
    cfg['identity'] = identity
    registration = REGISTRATIONS / f'{name}_registration.json'
    write_json(registration, cfg)
    print(f"capture {spec['entry_id']} at step {spec['start_ms']}", flush=True)
    with (LOGS / f"capture_{spec['entry_id']}.log").open('w') as log:
        rc = subprocess.call([PYTHON, str(CODE / 'frozen_local_runner.py'),
                              '--registration', str(registration),
                              '--restore-snapshot', str(PARENT),
                              '--capture-at-step', str(int(spec['start_ms'])),
                              '--capture-out', str(target)],
                             stdout=log, stderr=subprocess.STDOUT)
    return rc == 0 and target.exists()


def generate_entry(spec: dict, force: bool = False) -> bool:
    out = ENTRIES / spec['entry_id']
    if not force and (out / 'disturbance_record.json').exists():
        return True
    ENTRIES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"generate {spec['entry_id']}", flush=True)
    source, injected = PARENT, dict(spec)
    if spec.get('start_ms'):
        # Mid-phase injections are applied to a closed-loop capture of the
        # unperturbed 018 run taken at the requested step, not to an open-loop
        # ctrl replay: the baseline trace has no ctrl array and a replay of
        # ~3,000 steps cannot be shown to stay on the rule trajectory.
        captured = ENTRIES / '_capture' / f"{spec['entry_id']}.npz"
        if force or not captured.exists():
            if not capture_at(spec, captured):
                return False
        source = captured
        injected = dict(spec, start_ms=0, injected_at_ms=spec['start_ms'])
    with (LOGS / f"generate_{spec['entry_id']}.log").open('w') as log:
        rc = subprocess.call([PYTHON, str(CODE / 'disturbance.py'), '--apply-json',
                              json.dumps(injected), '--spec', spec['entry_id'],
                              '--snapshot', str(source), '--out', str(out),
                              '--preroll-trace', str(PREROLL_TRACE)],
                             stdout=log, stderr=subprocess.STDOUT)
    return rc == 0 and (out / 'disturbance_record.json').exists()


def run_one(spec: dict, variant: str = 'rule', force: bool = False) -> bool:
    out = RULES / spec['entry_id'] / variant
    out.parent.mkdir(parents=True, exist_ok=True)
    if force and out.exists():
        target = RULES / spec['entry_id'] / f'{variant}_prev_{int(time.time())}'
        out.rename(target)
        out = RULES / spec['entry_id'] / variant
    if not force and (out / 'result.json').exists():
        return True
    cfg = read_json(BASE_RESTORE_REGISTRATION)
    name = f"fgrasp_rl_stage_d_{spec['entry_id']}_{variant}"
    cfg.update(dict(run=name, attempt=name, status='registered', output=str(out),
                    diagnostic_seed=read_json(RUNS / 'entry_summary.json')['seed'],
                    authorization='用户 2026-11-20 批准阶段 D 摸底/对照；训练未授权。',
                    purpose=f"阶段 D {variant}：入口 {spec['entry_id']}（{spec['family']}）。",
                    U2_same_grip_quarters=False, L2_same_grip_quarters=False,
                    batch_stop_file=str(STOP_FILE),
                    budget=dict(new_physics_steps=ENTRY_STEPS, new_wall_seconds=300.0,
                                output_max_bytes=67108864, free_floor_bytes=2147483648,
                                cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                                training_steps=0)))
    snapshot = ENTRIES / spec['entry_id'] / 'entry_snapshot.npz'
    source = snapshot if snapshot.exists() else PARENT
    identity = dict(cfg['identity'])
    identity.update(source_identity())
    identity[str(source)] = sha256(source)
    cfg['identity'] = identity
    registration = REGISTRATIONS / f'{name}_registration.json'
    write_json(registration, cfg)
    cmd = [PYTHON, str(CODE / 'frozen_local_runner.py'), '--registration', str(registration),
           '--restore-snapshot', str(source),
           '--close-trace-out', str(out / 'close_trace.npz'),
           '--state-out', str(out / 'state.npz')]
    if not snapshot.exists():
        cmd += ['--disturbance-json', str(PROGRAMS / f"{spec['entry_id']}.json")]
    if variant != 'rule':
        action = {'zero': 0.0, 'fast': 0.5, 'slow': -0.5, 'fast1': 1.0}[variant]
        config = CONFIGS / f"{spec['entry_id']}_{variant}.json"
        write_json(config, dict(action=[action, 0.], enabled=True, interval=56,
                                start_tick=CLOSE_TICK, phase_end_tick=PHASE_END_TICK))
        cmd += ['--residual-config', str(config)]
    print(f"run {spec['entry_id']} {variant}", flush=True)
    with (LOGS / f"run_{spec['entry_id']}_{variant}.log").open('w') as log:
        subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    return (out / 'result.json').exists()


def summarize() -> dict:
    rows = []
    for spec in specs():
        row = dict(entry_id=spec['entry_id'], family=spec['family'], group=spec['group'],
                   kind=spec['kind'], start_ms=spec['start_ms'], duration_ms=spec['duration_ms'],
                   sealed=bool(spec['group'] == 'holdout'))
        if (PROGRAMS / f"{spec['entry_id']}.json").exists():
            prog = read_json(PROGRAMS / f"{spec['entry_id']}.json")
            row.update(program_delta_absmax=prog['delta_absmax'], start_step=prog['start_step'])
        for variant in VARIANTS:
            path = RULES / spec['entry_id'] / variant / 'result.json'
            if not path.exists():
                continue
            result = read_json(path)
            screen = classify(result, 70.946)
            row[f'{variant}_class'] = screen['failure_class']
            row[f'{variant}_stage'] = screen['failure_stage']
            row[f'{variant}_steps'] = screen['steps']
            row[f'{variant}_window_s'] = screen['window_s']
            inj = result.get('disturbance_injection') or {}
            row[f'{variant}_injected_steps'] = inj.get('applied_steps')
        rows.append(row)
    STAGE.mkdir(parents=True, exist_ok=True)
    columns = ['entry_id', 'family', 'group', 'kind', 'start_ms', 'duration_ms', 'sealed',
               'start_step', 'program_delta_absmax']
    for variant in VARIANTS:
        columns += [f'{variant}_class', f'{variant}_stage', f'{variant}_steps',
                    f'{variant}_window_s', f'{variant}_injected_steps']
    with (STAGE / 'screen_table.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(key) for key in columns])
    with (STAGE / 'entry_manifest.jsonl').open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
    summary = dict(entries=len(rows), sealed=int(sum(r['sealed'] for r in rows)),
                   by_group={g: sum(r['group'] == g for r in rows) for g in ('train', 'monitor', 'holdout')},
                   screened=sum('rule_class' in r for r in rows), rows=rows)
    write_json(STAGE / 'screen_summary.json', summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--build-preroll', action='store_true')
    ap.add_argument('--screen', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--variants', default='rule')
    ap.add_argument('--only', default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.plan:
        print(json.dumps(plan()['groups'], ensure_ascii=False))
    if args.build_preroll:
        print(json.dumps({'preroll_ok': build_preroll(force=args.force)}))
    if args.screen:
        variants = args.variants.split(',')
        for spec in specs():
            if spec['group'] == 'holdout' and 'rule' in variants:
                continue
            if args.only and spec['entry_id'] != args.only:
                continue
            for variant in variants:
                run_one(spec, variant, force=args.force)
    if args.summarize:
        print(json.dumps({k: v for k, v in summarize().items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
