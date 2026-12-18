"""Build and validate the F-window entry manifest and rule-screen table."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import LOCAL_LIMIT_S, LOCAL_LIMIT_STEPS, RUNS, sha256, write_json


REQUIRED_ENTRY_FIELDS = (
    'entry_id', 'group', 'parent_trace', 'kind', 'disturbance', 'seed',
    'source', 'snapshot', 'actual', 'controller', 'rule_screen',
)
REQUIRED_SNAPSHOT_FIELDS = ('path', 'sha256', 'source_step', 'source_physics_time')
REQUIRED_SCREEN_FIELDS = ('status', 'passed', 'failure_class', 'failures', 'stages',
                          'window_s', 'steps', 'within_time_gate', 'all_events_passed')


def snapshot_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
    return meta


def rule_screen(result: dict, entry_physics_time: float) -> dict:
    boundaries = result.get('boundaries') or []
    events = result.get('original_events') or []
    failure = result.get('failure')
    stages = [int(row['physics_step']) for row in boundaries]
    all_events = len(boundaries) == 3 and len(events) > 0 and all(
        bool(event.get('passed', True)) for event in events
    )
    window_s = float(result['physical_s']) - float(entry_physics_time)
    steps = int(result.get('new_physics_steps', 0))
    within_time = steps <= LOCAL_LIMIT_STEPS and window_s <= LOCAL_LIMIT_S + 1e-9
    if failure:
        text = str(failure).lower()
        if 'speed_envelope' in text or 'predictive_velocity' in text:
            failure_class = 'generation_protection'
        elif 'overlap receive' in text or 'regrasp' in text or 'grasp' in text:
            failure_class = 'grasp_failure'
        elif 'layer' in text or 'turn' in text:
            failure_class = 'turn_failure'
        elif 'release' in text or 'unload' in text:
            failure_class = 'unload_failure'
        else:
            failure_class = 'runtime_failure'
    elif not all_events:
        failure_class = 'event_failure'
    elif not within_time:
        failure_class = 'timeout'
    else:
        failure_class = 'passed'
    return dict(status=result.get('status'), passed=failure_class == 'passed',
                failure_class=failure_class, failures=int(result.get('original_event_failures', 0)),
                stages=stages, window_s=window_s, steps=steps,
                within_time_gate=bool(within_time), all_events_passed=bool(all_events),
                failure=failure)


def base_entry() -> dict:
    summary = json.loads((RUNS / 'entry_summary.json').read_text())
    snapshot = RUNS / 'capture018_f55/entry_f55_snapshot.npz'
    meta = snapshot_meta(snapshot)
    result = json.loads((RUNS / 'local_restore010/result.json').read_text())
    return dict(
        entry_id=summary['entry_id'], group='base', parent_entry=None,
        parent_trace=summary['parent_trace'], kind=None, disturbance=None,
        seed=summary['seed'], source=dict(physics_step=int(meta['step']),
                                          reference_tick=float(meta['phi']),
                                          completed_moves=meta['completed']),
        snapshot=dict(path=str(snapshot), sha256=sha256(snapshot),
                      source_step=int(meta['step']),
                      source_physics_time=float(meta['physics_time'])),
        actual=None,
        controller=dict(command_source='frozen 018 rule controller', mode='fixed_rule', steps=0),
        rule_screen=rule_screen(result, float(meta['physics_time'])),
    )


def disturbance_entry(dist_dir: Path, local_dir: Path) -> dict:
    record = json.loads((dist_dir / 'disturbance_record.json').read_text())
    snapshot = dist_dir / 'entry_snapshot.npz'
    meta = snapshot_meta(snapshot)
    result = json.loads((local_dir / 'result.json').read_text())
    spec = record['spec']
    return dict(
        entry_id=spec['entry_id'], group='disturbance_smoke', parent_entry='f55_entry_000',
        parent_trace='baseline_all_occurrences018', kind=spec['kind'], disturbance=spec,
        seed=None,
        source=dict(physics_step=int(meta['step']), reference_tick=float(meta['phi']),
                    completed_moves=meta['completed']),
        snapshot=dict(path=str(snapshot), sha256=record['entry_snapshot_sha256'],
                      parent_sha256=record['parent_snapshot_sha256'],
                      source_step=int(meta['step']),
                      source_physics_time=float(meta['physics_time'])),
        actual=dict(wrist_local_delta_mm=record['wrist_local_delta_mm'],
                    wrist_local_velocity_mps=record.get('wrist_local_velocity_mps'),
                    cube_displacement_mm=record['cube_displacement_mm'],
                    cube_rotation_deg=record['cube_rotation_deg'],
                    cube_linear_velocity_mps=record.get('cube_linear_velocity_mps'),
                    cube_angular_velocity_radps=record.get('cube_angular_velocity_radps'),
                    loads_before=record['loads_before'], loads_after=record['loads_after'],
                    load_order=record.get('load_order'),
                    requested_mm=record['requested_mm'],
                    load_fraction=record.get('load_fraction'),
                    load_command_offset_max=record.get('load_command_offset_max'),
                    max_arm_command_delta=record['max_arm_command_delta'],
                    controller_state=record.get('controller_state')),
        controller=dict(command_source='parent snapshot command',
                        mode='bounded ctrl offset; settled', steps=record['steps']),
        rule_screen=rule_screen(result, float(meta['physics_time'])),
    )


def entries() -> list[dict]:
    result = [base_entry()]
    smoke = RUNS / 'disturbance_smoke'
    for dist_dir in sorted(smoke.glob('dist_[0-9][0-9][0-9]')):
        local_dir = RUNS / f'local_{dist_dir.name.replace("_", "")}'
        if not local_dir.exists():
            continue
        result.append(disturbance_entry(dist_dir, local_dir))
    return result


def validate(items: list[dict]) -> None:
    seen = set()
    for item in items:
        missing = [key for key in REQUIRED_ENTRY_FIELDS if key not in item]
        if missing:
            raise ValueError(f"{item.get('entry_id')}: missing {missing}")
        if item['entry_id'] in seen:
            raise ValueError('duplicate entry_id ' + item['entry_id'])
        seen.add(item['entry_id'])
        missing = [key for key in REQUIRED_SNAPSHOT_FIELDS if key not in item['snapshot']]
        if missing:
            raise ValueError(f"{item['entry_id']}: missing snapshot {missing}")
        if not Path(item['snapshot']['path']).exists():
            raise ValueError('missing snapshot ' + item['snapshot']['path'])
        if sha256(Path(item['snapshot']['path'])) != item['snapshot']['sha256']:
            raise ValueError('snapshot hash mismatch ' + item['entry_id'])
        missing = [key for key in REQUIRED_SCREEN_FIELDS if key not in item['rule_screen']]
        if missing:
            raise ValueError(f"{item['entry_id']}: missing rule_screen {missing}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, default=RUNS / 'entry_manifest.jsonl')
    ap.add_argument('--screen', type=Path, default=RUNS / 'rule_screen.csv')
    ap.add_argument('--summary', type=Path, default=RUNS / 'entry_manifest_summary.json')
    ap.add_argument('--schema', type=Path, default=Path(__file__).with_name('entry_schema.json'))
    args = ap.parse_args()
    items = entries()
    validate(items)
    if args.schema:
        import jsonschema
        schema = json.loads(args.schema.read_text())
        for item in items:
            jsonschema.validate(item, schema)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(''.join(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n'
                                     for item in items))
    with args.screen.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['entry_id', 'group', 'kind', 'disturbance', 'passed', 'failure_class',
                         'stages', 'window_s', 'steps', 'failures'])
        for item in items:
            screen = item['rule_screen']
            writer.writerow([item['entry_id'], item['group'], item['kind'] or 'none',
                             json.dumps(item['disturbance'], ensure_ascii=False, sort_keys=True)
                             if item['disturbance'] else 'none',
                             screen['passed'], screen['failure_class'],
                             '/'.join(str(step) for step in screen['stages']) or '-',
                             f"{screen['window_s']:.3f}", screen['steps'], screen['failures']])
    summary = dict(entries=len(items), manifest_sha256=sha256(args.manifest),
                   screen_sha256=sha256(args.screen), schema_sha256=sha256(args.schema),
                   passed=sum(item['rule_screen']['passed'] for item in items),
                   failures={name: sum(item['rule_screen']['failure_class'] == name for item in items)
                             for name in ('passed', 'timeout', 'grasp_failure', 'turn_failure',
                                          'unload_failure', 'event_failure', 'runtime_failure',
                                          'generation_protection')})
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
