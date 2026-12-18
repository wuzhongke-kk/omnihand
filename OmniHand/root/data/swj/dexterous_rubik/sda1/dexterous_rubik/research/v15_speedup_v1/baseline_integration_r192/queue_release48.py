"""Run the registered, paired one-decision handover pilot on a single CPU."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from learn_release48 import accepted, fit


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('registration', type=Path)
    cfg = json.loads(ap.parse_args().registration.read_text())
    for path, sha in cfg['identity'].items():
        if digest(path) != sha:
            raise ValueError(f'frozen pilot input changed: {path}')
    root = Path(cfg['output'])
    storage = cfg['storage_check']
    assert json.loads(subprocess.check_output(['python3', storage]))['ok']
    assert shutil.disk_usage(root.parent).free >= cfg['free_floor_bytes']+cfg['delivery_reserve_bytes']+cfg['output_cap_bytes']
    root.mkdir(exist_ok=False)
    cases_path = Path(cfg['episode_registrations'])
    cases_path.mkdir(exist_ok=False)
    stop = root/'stop_requested.json'
    report = dict(status='running', actual_physics_steps=0,
                  active=None, cases=[], policy=None, eval_summary=None)
    engine = Path(__file__).with_name('all_occurrences.py')
    begin = time.monotonic()

    def write_state():
        report['wall_seconds'] = time.monotonic()-begin
        report['output_bytes'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        save(root/'queue_status.json', report)

    def run(case, label, control):
        if stop.exists():
            raise InterruptedError('safe boundary stop before next case')
        if not json.loads(subprocess.check_output(['python3', storage]))['ok']:
            raise RuntimeError('storage guard')
        allocated = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        available = shutil.disk_usage(root).free
        if (allocated+cfg['episode_output_cap_bytes'] > cfg['output_cap_bytes']
                or available < cfg['free_floor_bytes']+cfg['delivery_reserve_bytes']+cfg['episode_output_cap_bytes']):
            raise RuntimeError('pilot output reservation unavailable')
        raw = copy.deepcopy(cfg['worker_template'])
        name = f"{case['id']}_{label}"
        out = root/name
        path = cases_path/(name+'.json')
        raw.update(run=name, attempt=name, output=str(out), diagnostic_seed=cfg['seeds'][case['seed']],
                   release48_entry=case['entry'], batch_stop_file=str(stop),
                   diagnostic_metrics_only=True)
        raw['budget']['output_max_bytes'] = cfg['episode_output_cap_bytes']
        raw['identity'][raw['diagnostic_seed']['trace']] = cfg['identity'][raw['diagnostic_seed']['trace']]
        if control is not None:
            raw['release48_control'] = control
        else:
            raw.pop('release48_control', None)
        policy_path = root/'policy.json'
        if control and control['mode'] == 'policy':
            raw['identity'][str(policy_path)] = digest(policy_path)
        save(path, raw)
        report['active'] = name
        write_state()
        finished = subprocess.run([sys.executable, str(engine), '--registration', str(path)], check=False)
        if finished.returncode or not (out/'result.json').exists():
            raise RuntimeError(f'episode did not save a terminal result: {name}')
        data = json.loads((out/'result.json').read_text())
        passed = accepted(data)
        report['cases'].append(dict(
            case=case['id'], split=case['split'], label=label,
            result=str(out/'result.json'), result_sha256=digest(out/'result.json'),
            passed=passed, elapsed_s=data['new_physics_steps']/1000, failure=data['failure'],
            actual_phase=data['interval'],
            release_s=(data['boundaries'][0]['physical_s']-raw['diagnostic_seed']['physical_start_seconds']
                       if data['boundaries'] else None),
            native_speed_peak=data['native_speed_peak'],
            decision=data.get('release48_decision', {}).get('action'),
            terminal_angle_deg=data.get('planned_turn_endpoints', {}).get('50', {}).get('angle_error_deg')))
        report['actual_physics_steps'] += data['new_physics_steps']
        report['active'] = None
        write_state()
        if stop.exists():
            raise InterruptedError('safe boundary stop after saved episode')
        return data

    write_state()
    try:
        actions = cfg['actions']
        training = [dict(results={action: run(case, action, {'mode':'fixed', 'profile':action})
                                  for action in actions}) for case in cfg['training']]
        policy = fit(training, actions)
        save(root/'policy.json', policy)
        report['policy'] = {'sha256': digest(root/'policy.json'),
                            'gradient_updates': policy['offline_gradient_updates'],
                            'physical_decisions_in_training_data': policy['physical_decisions_in_training_data'],
                            'train_greedy_actions': policy['train_greedy_actions']}
        comparisons = []
        for case in cfg['holdout']:
            group = [run(case,'reference',None),
                     run(case,'guarded',{'mode':'fixed','profile':cfg['fixed_comparator']}),
                     run(case,'rl',policy)]
            comparisons.append(group)
        counts = [sum(accepted(x[i]) for x in comparisons) for i in range(3)]
        all_pass = all(count == len(comparisons) for count in counts)
        guard_deltas = [(d[1]['new_physics_steps']-d[2]['new_physics_steps'])/1000
                        for d in comparisons if accepted(d[1]) and accepted(d[2])]
        times = [sorted(d[i]['new_physics_steps']/1000 for d in comparisons if accepted(d[i]))
                 for i in range(3)]
        report['eval_summary'] = dict(
            columns=['reference','guarded','rl'], n=len(comparisons), passes=counts,
            medians_s=[statistics.median(t) if t else None for t in times],
            p90_nearest_rank_s=[t[math.ceil(.9*len(t))-1] if t else None for t in times],
            paired_guarded_minus_rl_s=guard_deltas,
            qualified_in_pilot=bool(all_pass and min(guard_deltas) >= 0.
                                    and statistics.median(guard_deltas) >= .05))
        report['status'] = 'finished'
    except InterruptedError as exc:
        report.update(status='stopped_at_boundary', error=str(exc))
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    write_state()
    save(root/'result.json', report)


if __name__ == '__main__':
    main()
