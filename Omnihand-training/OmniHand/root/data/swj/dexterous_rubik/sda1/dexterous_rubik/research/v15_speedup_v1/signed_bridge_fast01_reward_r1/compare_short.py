"""Compare deterministic checkpoint rollouts on identical inputs and physical ticks."""
import argparse
import json
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('registration', type=Path)
parser.add_argument('--save', type=Path)
args = parser.parse_args()
config = json.loads(args.registration.read_text())
output = Path(config['output'])
final_count = config['decisions_per_case']
expected = set(range(0, final_count, config['eval_every'])) | {final_count}
groups = {}
states = {}
physical_fields = ('train_physics', 'train_tail_physics', 'evaluation_physics', 'evaluation_tail_physics')
physical = dict.fromkeys(physical_fields, 0)
for group in config['cases']:
    path = output / group / 'status.json'
    if not path.is_file():
        states[group] = {'state': 'missing'}
        continue
    status = json.loads(path.read_text())
    states[group] = {k: status[k] for k in ('state', 'decisions', 'ppo_rollouts')}
    for name in physical_fields:
        physical[name] += status[name]
    checkpoints = {e['decisions']: e['rows'] for e in status['evaluations']}
    if status['state'] == 'short_complete' and (status['decisions'] != final_count or set(checkpoints) != expected):
        raise ValueError(f'Incomplete checkpoint history for {group}')
    if 0 not in checkpoints:
        continue
    pairs = []
    for step, arms in checkpoints.items():
        if not step:
            continue
        for base, actor in zip(checkpoints[0], arms, strict=True):
            if base['variant'] != actor['variant']:
                raise ValueError(f'Variant changed in {group} at step {step}')
            common = {}
            before = {s['ms']: s for s in base['same_time']}
            after = {s['ms']: s for s in actor['same_time']}
            fields = ('angle_deg', 'position_mm', 'layer_alignment_deg', 'stable_ms', 'left_pad_n', 'right_pad_n')
            for tick in sorted(before.keys() & after.keys()):
                common[tick] = {k: after[tick][k] - before[tick][k] for k in fields}
            pairs.append(dict(checkpoint=step, variant=base['variant'], common=common,
                              full_before=base['full_skill_pass'], full_after=actor['full_skill_pass'],
                              bridge_before=base['bridge_pass'], bridge_after=actor['bridge_pass'],
                              reward_delta=actor['discounted_reward'] - base['discounted_reward'],
                              initial=base, trained=actor))
    groups[group] = dict(pairs=pairs, evaluated=sorted(checkpoints),
                         initial_success=sum(r['full_skill_pass'] for r in checkpoints[0]),
                         train_tail_physics=status['train_tail_physics'])
complete = sum(s['state'] == 'short_complete' for s in states.values())
summary = {}
for checkpoint in sorted(expected - {0}):
    pairs = [p for group in groups.values() for p in group['pairs'] if p['checkpoint'] == checkpoint]
    common = [(p, p['common'][100]) for p in pairs if 100 in p['common']]
    deltas = {}
    for metric in ('angle_deg', 'position_mm', 'layer_alignment_deg', 'stable_ms'):
        deltas[metric] = Counter(
            'increase' if values[metric] > 1e-6 else 'decrease' if values[metric] < -1e-6 else 'tie'
            for _, values in common)
    summary[checkpoint] = dict(
        pairs=len(pairs), with_100ms=len(common), deltas_100ms=deltas,
        passed_before=sum(p['full_before'] for p in pairs), passed_after=sum(p['full_after'] for p in pairs),
        recovered=sum(p['full_after'] and not p['full_before'] for p in pairs),
        regressed=sum(p['full_before'] and not p['full_after'] for p in pairs),
        higher_reward_worse_pose=sum(p['reward_delta'] > 0 and
                                   (values['angle_deg'] > 1e-6 or values['position_mm'] > 1e-6)
                                   for p, values in common))
result = dict(run=config['run'], groups_complete=complete, physical=physical, checkpoints=summary, status=states)
if args.save:
    if complete != len(states):
        raise ValueError('Wait for all registered groups before freezing the report')
    with args.save.open('x') as stream:
        json.dump(dict(result, groups=groups), stream, indent=2)
print(json.dumps(result))
