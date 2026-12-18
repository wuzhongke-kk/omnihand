import hashlib
import json
from pathlib import Path
from reward_progress import supported_progress

here = Path(__file__).resolve().parent
cfg = json.loads((here/'registration.json').read_text())
for path, expected in cfg['identity'].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f'Identity mismatch: {path}')
tracks = json.loads(Path(cfg['records']).read_text())


def candidate(row, previous):
    count = row['integrated']
    free = (row['right_free_steps'] - previous['right_free_steps']) / count
    left_held = row['left_hold_steps'] - previous['left_hold_steps'] == count
    displacement, angle = row['position_error_mm'], row['orientation_error_deg']
    valid = left_held and row['facelets_match'] and displacement <= 3. and angle <= 3.
    release, retreat = supported_progress(valid_hold=valid, right_pads_n=sum(row['pads_n'][2:]),
        right_free_fraction=free, retreat_mm=row['right_retreat_mm'], cube_displacement_mm=displacement)
    terms = row['current_terms']
    return row['old'] - terms['supported_unload'] - terms['retreat'] + release + retreat


def terms(valid=True, pressure=0., free=1., retreat=20., displacement=0.):
    return supported_progress(valid_hold=valid, right_pads_n=pressure, right_free_fraction=free,
                              retreat_mm=retreat, cube_displacement_mm=displacement)


assert terms(valid=False) == (0., 0.)
assert terms(displacement=20.)[1] == 0.
assert terms(pressure=6., free=0.) == (0., 0.)
assert terms(retreat=-5.)[1] == 0.
assert 0 < terms(retreat=5.)[1] < terms(retreat=10.)[1] < terms()[1] == terms(retreat=25.)[1]

out = {}
for horizon in (320, 500, 700, 900, 980):
    table = {}
    out[str(horizon)] = table
    for name, rows in tracks.items():
        total_old = total_new = 0.
        previous = {'right_free_steps': 0, 'left_hold_steps': 0}
        for i, row in enumerate(rows):
            if row['step'] > horizon:
                break
            discount = .995**i
            total_old += discount * row['old']
            total_new += discount * candidate(row, previous)
            previous = row
            if row['step'] == horizon:
                table[name] = dict(old=total_old, candidate=total_new,
                    right_free_ms=row['right_free_steps'], retreat_mm=row['right_retreat_mm'],
                    cube_displacement_mm=row['position_error_mm'], cube_angle_deg=row['orientation_error_deg'])
    assert len(table) == len(tracks)
for horizon in ('500','700','900','980'):
    t = out[horizon]
    scores = [t[a]['candidate'] for a in ('hold','release','release_slow_retreat','release_retreat')]
    assert scores == sorted(scores) and len(set(scores)) == 4, (horizon, scores)
for horizon in ('700','900','980'):
    t = out[horizon]
    assert t['retreat_gripped']['candidate'] < t['hold']['candidate']
    assert t['release_approach']['candidate'] < t['release']['candidate']

result = dict(discount_gamma=.995, paired_prefixes=out, physical_steps=0, training_steps=0,
              checked='in-sample reward rescore on 6 frozen counterfactual trajectories; no PPO and no independent validation',
              first_replay_attempt=cfg['parent_run'])
Path(cfg['output']).write_text(json.dumps(result,indent=2))
for end in ('500','700','900','980'):
    print(end, {k:round(v['candidate'],5) for k,v in out[end].items()})

