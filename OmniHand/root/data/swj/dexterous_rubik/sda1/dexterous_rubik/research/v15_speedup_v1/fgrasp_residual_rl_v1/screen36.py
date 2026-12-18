"""Generate and run the 36-entry fixed-rule disturbance screening."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import (BASELINE_REGISTRATION, CODE, EXPERIMENTS, LOCAL_LIMIT_S,
                    LOCAL_LIMIT_STEPS, PYTHON, RUNS, read_json, sha256,
                    storage_ok, write_json)
from disturbance import build_specs


SCREEN = RUNS / 'screen36'
ENTRIES = SCREEN / 'entries'
RULES = SCREEN / 'rules'
LOGS = SCREEN / 'logs'
REGISTRATIONS = SCREEN / 'registrations'
QUARANTINE = SCREEN / 'quarantine'
PARENT_SNAPSHOT = RUNS / 'capture018_f55/entry_f55_snapshot.npz'
BATCH_STATUS = SCREEN / 'batch_status.json'
STOP_FILE = SCREEN / 'stop_requested.json'
ENTRY_STEPS = LOCAL_LIMIT_STEPS
SETTLE_MS = 100
BASE_REGISTRATION = EXPERIMENTS / 'fgrasp_rl_local_restore010_registration.json'


def spec_map() -> dict[str, dict]:
    return {spec['entry_id']: spec for spec in build_specs()}


def source_identity() -> dict:
    paths = [CODE / 'frozen_local_runner.py', CODE / 'snapshot_io.py',
             CODE / 'disturbance.py', CODE / 'manifest.py', CODE / 'screen36.py',
             CODE / 'entry_schema.json', CODE / 'residual.py']
    return {str(path): sha256(path) for path in paths}


def generation_steps(spec: dict) -> int:
    return int(spec['duration_ms']) + SETTLE_MS


def register_batch() -> dict:
    specs = build_specs()
    report = storage_ok()
    sda1 = next(item for item in report['partitions'] if item['partition'] == 'sda1')
    sda4 = next(item for item in report['partitions'] if item['partition'] == 'sda4')
    generation = sum(generation_steps(spec) for spec in specs)
    rule_steps = len(specs) * ENTRY_STEPS
    common = dict(
        experiment='v15_fgrasp_residual_rl', attempt='fgrasp_rl_screen36',
        status='registered', dynamic_launch_allowed=True,
        authorization='用户 2026-11-20 批准执行 36 个扰动入口的固定规则摸底；单线程 CPU，未授权训练。',
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        parent_snapshot=dict(path=str(PARENT_SNAPSHOT), sha256=sha256(PARENT_SNAPSHOT)),
        storage_check=dict(ok=bool(report['ok']), sda1_free_bytes=sda1['free_bytes'],
                           sda4_free_bytes=sda4['free_bytes'],
                           sda4_above_floor_bytes=sda4['free_bytes'] - sda4['basic_floor_bytes'],
                           output_partition='sda1', sda4_policy='read-only baseline evidence; no new writes'),
        identity=source_identity(), specs=specs,
        output_estimate=dict(per_rule_entry_bytes=16777216, rule_entries=len(specs),
                             total_rule_bytes=len(specs) * 16777216,
                             snapshot_bytes=len(specs) * 32768,
                             log_and_manifest_bytes=33554432,
                             total_budget_bytes=1073741824),
    )
    generation_cfg = dict(common, kind='disturbance_generation',
                          output_root=str(ENTRIES),
                          budget=dict(physics_steps=generation, wall_seconds=1200,
                                      cpu_threads=1, gpu_bytes=0, training_steps=0,
                                      output_max_bytes=67108864,
                                      free_floor_bytes=2147483648),
                          purpose='在冻结入口快照上生成 36 个有界物理扰动入口；含 100 ms 稳定段。')
    rules_cfg = dict(common, kind='fixed_rule_screen',
                     output_root=str(RULES), entry_steps=ENTRY_STEPS,
                     local_limit_s=LOCAL_LIMIT_S, local_limit_steps=LOCAL_LIMIT_STEPS,
                     budget=dict(physics_steps=rule_steps, wall_seconds=5400,
                                 cpu_threads=1, gpu_bytes=0, training_steps=0,
                                 output_max_bytes=1073741824,
                                 free_floor_bytes=2147483648),
                     purpose='对 36 个扰动入口逐一运行冻结规则 F 窗口；超过 6,671 步即按超时终止。')
    batch = dict(common, kind='screen36_batch',
                 generation_registration='fgrasp_rl_disturbance36_registration.json',
                 rules_registration='fgrasp_rl_screen36_rules_registration.json',
                 budget=dict(generation_physics_steps=generation,
                             rule_physics_steps=rule_steps,
                             preroll_physics_steps=0,
                             total_physics_steps=generation + rule_steps,
                             wall_seconds=7200, cpu_threads=1, gpu_bytes=0,
                             training_steps=0, output_max_bytes=1073741824))
    write_json(EXPERIMENTS / 'fgrasp_rl_disturbance36_registration.json', generation_cfg)
    write_json(EXPERIMENTS / 'fgrasp_rl_screen36_rules_registration.json', rules_cfg)
    write_json(EXPERIMENTS / 'fgrasp_rl_screen36_batch_registration.json', batch)
    write_json(SCREEN / 'batch_registration.json', batch)
    return batch


def snapshot_ok(entry_dir: Path, spec: dict) -> bool:
    record_path = entry_dir / 'disturbance_record.json'
    snapshot = entry_dir / 'entry_snapshot.npz'
    if not (record_path.exists() and snapshot.exists()):
        return False
    try:
        record = read_json(record_path)
        return (record.get('spec', {}).get('entry_id') == spec['entry_id']
                and record.get('entry_snapshot_sha256') == sha256(snapshot))
    except (ValueError, KeyError, json.JSONDecodeError):
        return False


def quarantine(path: Path, label: str) -> None:
    if not path.exists():
        return
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    target = QUARANTINE / f'{label}_{time.strftime("%Y%m%dT%H%M%S")}'
    path.rename(target)


def run_logged(cmd: list[str], log: Path) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1')
    with log.open('a') as handle:
        handle.write('$ ' + ' '.join(cmd) + '\n')
        handle.flush()
        return subprocess.run(cmd, cwd=CODE, env=env, stdout=handle,
                              stderr=subprocess.STDOUT).returncode


def generate_one(spec: dict, force: bool = False) -> bool:
    entry_id = spec['entry_id']
    out = ENTRIES / entry_id
    if not force and snapshot_ok(out, spec):
        return True
    if out.exists():
        quarantine(out, entry_id + '_partial')
    print(f'generate {entry_id}', flush=True)
    rc = run_logged([PYTHON, str(CODE / 'disturbance.py'), '--spec', entry_id,
                     '--snapshot', str(PARENT_SNAPSHOT), '--out', str(out)],
                    LOGS / f'generate_{entry_id}.log')
    if rc or not snapshot_ok(out, spec):
        print(f'generate failed {entry_id} rc={rc}', flush=True)
        return False
    return True


def entry_registration(spec: dict) -> Path:
    entry_id = spec['entry_id']
    cfg = read_json(BASE_REGISTRATION)
    name = f'fgrasp_rl_screen36_{entry_id}'
    out = RULES / entry_id
    seed = read_json(RUNS / 'entry_summary.json')['seed']
    cfg.update(dict(
        run=name, attempt=name, status='registered', output=str(out),
        authorization='用户 2026-11-20 批准 36 入口固定规则摸底；单线程 CPU，未授权训练。',
        purpose=f'36 入口正式摸底：从 {entry_id} 扰动快照恢复并运行冻结规则 F 窗口。',
        end_tick=106055, diagnostic_seed=seed,
        U2_same_grip_quarters=False, L2_same_grip_quarters=False,
        batch_stop_file=str(STOP_FILE),
        budget=dict(new_physics_steps=ENTRY_STEPS, new_wall_seconds=300.0,
                    output_max_bytes=33554432, free_floor_bytes=2147483648,
                    cpu_threads=1, host_memory_bytes=3221225472, gpu_bytes=0,
                    training_steps=0),
    ))
    identity = dict(cfg['identity'])
    identity.update(source_identity())
    identity[str(PARENT_SNAPSHOT)] = sha256(PARENT_SNAPSHOT)
    cfg['identity'] = identity
    path = REGISTRATIONS / f'{name}_registration.json'
    write_json(path, cfg)
    return path


def run_one(spec: dict, force: bool = False) -> bool:
    entry_id = spec['entry_id']
    snapshot = ENTRIES / entry_id / 'entry_snapshot.npz'
    out = RULES / entry_id
    if not snapshot.exists():
        print(f'skip run: missing snapshot {entry_id}', flush=True)
        return False
    if not force and (out / 'result.json').exists() and (out / 'state.npz').exists():
        return True
    if out.exists():
        quarantine(out, entry_id + '_rule_partial')
    out.parent.mkdir(parents=True, exist_ok=True)
    registration = entry_registration(spec)
    print(f'run {entry_id}', flush=True)
    rc = run_logged([PYTHON, str(CODE / 'frozen_local_runner.py'),
                     '--registration', str(registration),
                     '--restore-snapshot', str(snapshot),
                     '--state-out', str(out / 'state.npz')],
                    LOGS / f'rule_{entry_id}.log')
    ok = (out / 'result.json').exists()
    print(f'run {entry_id} rc={rc} result={ok}', flush=True)
    return ok


def classify(result: dict, entry_time: float) -> dict:
    boundaries = {int(row['interval']): row for row in result.get('boundaries') or []}
    events = result.get('original_events') or []
    failure = result.get('failure')
    steps = int(result.get('new_physics_steps', 0))
    window_s = float(result.get('physical_s', entry_time)) - float(entry_time)
    all_three = bool({56, 57, 58} <= set(boundaries))
    events_ok = bool(events and all(bool(event.get('passed', True)) for event in events))
    within_time = steps <= LOCAL_LIMIT_STEPS and window_s <= LOCAL_LIMIT_S + 1e-9
    release = (result.get('planned_release_endpoints') or {}).get('58') or {}
    unload_stable_s = float(release.get('stable_s', 0.) or 0.) if release else None
    if all_three and events_ok and within_time and failure is None:
        failure_stage = 'none'
        failure_class = 'passed'
    elif all_three and events_ok:
        failure_stage = 'post_unload_timeout'
        failure_class = 'timeout'
    elif 56 not in boundaries:
        text = str(failure or '').lower()
        if 'speed_envelope' in text or 'predictive_velocity' in text:
            failure_stage = 'safety'
            failure_class = 'generation_protection'
        elif ('overlap receive' in text or 'regrasp' in text or 'grasp' in text
              or 'approach' in text or float(result.get('reference_tick', 0.)) < 103290):
            failure_stage = 'grasp'
            failure_class = 'grasp_failure'
        else:
            failure_stage = 'unknown'
            failure_class = 'runtime_failure'
    elif 57 not in boundaries:
        failure_stage = 'turn'
        failure_class = 'turn_failure'
    elif 58 not in boundaries:
        failure_stage = 'unload_timeout'
        failure_class = 'unload_failure'
    else:
        failure_stage = 'unknown'
        failure_class = 'event_failure'
    if failure and 'registered cumulative attempt budget' in str(failure) and steps >= LOCAL_LIMIT_STEPS:
        failure_class = 'timeout'
        near_completion = bool(
            int(result.get('interval', -1)) == 58
            and float(result.get('reference_tick', 0.)) >= 106054
            and not result.get('pending_settle')
        )
        if near_completion:
            failure_stage = 'unload_settle_timeout'
        if not all_three:
            failure_stage = failure_stage if failure_stage != 'unknown' else 'grasp'
    return dict(failure_stage=failure_stage, failure_class=failure_class,
                all_three_reached=all_three, events_passed=events_ok,
                within_time_gate=within_time, window_s=window_s, steps=steps,
                unload_stable_s=unload_stable_s,
                unload_gate_s=(0.1 if unload_stable_s is not None else None),
                unload_shortfall_ms=(round((0.1 - unload_stable_s) * 1000., 1)
                                     if unload_stable_s is not None else None),
                near_completion=bool(failure and 'registered cumulative attempt budget' in str(failure)
                                     and int(result.get('interval', -1)) == 58
                                     and float(result.get('reference_tick', 0.)) >= 106054),
                boundary_steps=[int(boundaries[i]['physics_step']) for i in sorted(boundaries)],
                failure=failure, status=result.get('status'))


def summarize() -> dict:
    specs = build_specs()
    rows = []
    for spec in specs:
        entry_id = spec['entry_id']
        entry_dir = ENTRIES / entry_id
        rule_dir = RULES / entry_id
        record_path = entry_dir / 'disturbance_record.json'
        result_path = rule_dir / 'result.json'
        if not record_path.exists():
            rows.append(dict(entry_id=entry_id, kind=spec['kind'], spec=spec,
                             generation='missing', rule='missing'))
            continue
        record = read_json(record_path)
        with np.load(entry_dir / 'entry_snapshot.npz', allow_pickle=False) as snapshot:
            meta = json.loads(str(snapshot['meta']))
        if not result_path.exists():
            rows.append(dict(entry_id=entry_id, kind=spec['kind'], spec=spec,
                             generation='ok', rule='missing', actual=record,
                             snapshot=dict(path=str(entry_dir / 'entry_snapshot.npz'),
                                           sha256=record['entry_snapshot_sha256'])))
            continue
        result = read_json(result_path)
        screen = classify(result, float(meta['physics_time']))
        loads_before = np.asarray(record['loads_before'], dtype=float)
        loads_after = np.asarray(record['loads_after'], dtype=float)
        actual = dict(
            wrist_local_delta_mm=record['wrist_local_delta_mm'],
            wrist_local_velocity_mps=record.get('wrist_local_velocity_mps'),
            cube_displacement_mm=record['cube_displacement_mm'],
            cube_rotation_deg=record['cube_rotation_deg'],
            cube_linear_velocity_mps=record.get('cube_linear_velocity_mps'),
            cube_angular_velocity_radps=record.get('cube_angular_velocity_radps'),
            loads_before=record['loads_before'], loads_after=record['loads_after'],
            load_order=record.get('load_order'),
            load_delta_N=(loads_after - loads_before).tolist(),
            wrist_delta_norm_mm=float(np.linalg.norm(record['wrist_local_delta_mm'])),
        )
        rows.append(dict(entry_id=entry_id, kind=spec['kind'], spec=spec,
                         generation='ok', rule='ok', actual=actual,
                         snapshot=dict(path=str(entry_dir / 'entry_snapshot.npz'),
                                       sha256=record['entry_snapshot_sha256'],
                                       source_step=int(meta['step']),
                                       source_physics_time=float(meta['physics_time'])),
                         screen=screen, result=dict(path=str(result_path),
                                                    new_wall_seconds=result.get('new_wall_seconds')),
                         trace=dict(path=str(rule_dir / 'trace.npz'),
                                    state=str(rule_dir / 'state.npz'))))

    SCREEN.mkdir(parents=True, exist_ok=True)
    manifest_path = SCREEN / 'screen_manifest.jsonl'
    manifest_path.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
                                     for row in rows))
    columns = ['entry_id', 'kind', 'duration_ms', 'wrist_delta_norm_mm', 'cube_displacement_mm',
               'cube_rotation_deg', 'left_thumb_load_delta_N', 'left_index_load_delta_N',
               'failure_class', 'failure_stage', 'all_three_reached', 'events_passed',
               'within_time_gate', 'window_s', 'steps', 'unload_stable_s',
               'unload_shortfall_ms', 'failure']
    table_path = SCREEN / 'screen_table.csv'
    with table_path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            screen = row.get('screen') or {}
            actual = row.get('actual') or {}
            delta = actual.get('load_delta_N') or [[0, 0], [0, 0]]
            writer.writerow([row['entry_id'], row['kind'], row['spec']['duration_ms'],
                             actual.get('wrist_delta_norm_mm'), actual.get('cube_displacement_mm'),
                             actual.get('cube_rotation_deg'), delta[0][0], delta[0][1],
                             screen.get('failure_class'), screen.get('failure_stage'),
                             screen.get('all_three_reached'), screen.get('events_passed'),
                             screen.get('within_time_gate'), screen.get('window_s'),
                             screen.get('steps'), screen.get('unload_stable_s'),
                             screen.get('unload_shortfall_ms'), screen.get('failure')])

    classes = ('passed', 'timeout', 'grasp_failure', 'turn_failure', 'unload_failure',
               'generation_protection', 'runtime_failure', 'event_failure', 'missing')
    kinds = sorted({row['kind'] for row in rows})
    type_counts = defaultdict(Counter)
    stage_counts = defaultdict(list)
    for row in rows:
        screen = row.get('screen') or {}
        failure_class = screen.get('failure_class', 'missing')
        stage = screen.get('failure_stage', 'missing')
        type_counts[row['kind']][failure_class] += 1
        stage_counts[stage].append(row['entry_id'])
    by_type = SCREEN / 'screen_by_disturbance.csv'
    with by_type.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['kind', 'entries', *classes])
        for kind in kinds:
            writer.writerow([kind, sum(type_counts[kind].values()),
                             *[type_counts[kind][name] for name in classes]])
    by_stage = SCREEN / 'screen_by_failure.csv'
    with by_stage.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['failure_stage', 'entries', 'entry_ids'])
        for stage in sorted(stage_counts):
            writer.writerow([stage, len(stage_counts[stage]), ' '.join(stage_counts[stage])])
    representative = {}
    for stage, entry_ids in stage_counts.items():
        representative[stage] = dict(entry_id=entry_ids[0],
                                     trace=str(RULES / entry_ids[0] / 'trace.npz'),
                                     state=str(RULES / entry_ids[0] / 'state.npz'))
    summary = dict(entries=len(rows), generated=sum(row.get('generation') == 'ok' for row in rows),
                   rules_complete=sum(row.get('rule') == 'ok' for row in rows),
                   failure_classes={name: sum((row.get('screen') or {}).get('failure_class') == name
                                              for row in rows) for name in classes},
                   failure_stages={stage: len(entry_ids) for stage, entry_ids in sorted(stage_counts.items())},
                   by_disturbance={kind: dict(type_counts[kind]) for kind in kinds},
                   representative=representative,
                   manifest_sha256=sha256(manifest_path), table_sha256=sha256(table_path),
                   by_disturbance_sha256=sha256(by_type), by_failure_sha256=sha256(by_stage),
                   budget=dict(rule_steps=len(rows) * ENTRY_STEPS,
                               generation_steps=sum(generation_steps(row['spec']) for row in rows),
                               preroll_steps=0))
    write_json(SCREEN / 'screen_summary.json', summary)
    write_json(SCREEN / 'representative_entries.json', representative)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--generate', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--max-entries', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if not any((args.generate, args.run, args.summarize, args.all)):
        args.all = True
    batch = register_batch()
    specs = batch['specs'][:args.max_entries] if args.max_entries else batch['specs']
    status = dict(stage='starting', completed=0, total=len(specs),
                  generation_ok=0, rules_ok=0, started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write_json(BATCH_STATUS, status)
    if args.all or args.generate:
        for index, spec in enumerate(specs, 1):
            if STOP_FILE.exists():
                status['stage'] = 'stop_requested'
                break
            ok = generate_one(spec, args.force)
            status['generation_ok'] += int(ok)
            status.update(stage='generating', completed=index, current=spec['entry_id'])
            write_json(BATCH_STATUS, status)
    if (args.all or args.run) and not STOP_FILE.exists():
        for index, spec in enumerate(specs, 1):
            if STOP_FILE.exists():
                status['stage'] = 'stop_requested'
                break
            ok = run_one(spec, args.force)
            status['rules_ok'] += int(ok)
            status.update(stage='running', completed=index, current=spec['entry_id'],
                          last_wall_seconds=time.time())
            write_json(BATCH_STATUS, status)
    if args.all or args.summarize:
        status['stage'] = 'summarizing'
        write_json(BATCH_STATUS, status)
        summary = summarize()
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    status['stage'] = 'complete' if not STOP_FILE.exists() else 'stopped'
    status['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    write_json(BATCH_STATUS, status)


if __name__ == '__main__':
    main()
