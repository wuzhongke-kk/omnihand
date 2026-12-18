"""Reuse a calibrated two-hand regrasp between symmetry-related cube faces."""
import json
import numpy as np

from .mission import PlanningFailure


def transfer(mission, token, source):
    with np.load(source, allow_pickle=False) as record:
        start = record['initial']
        targets, loads, centers = (record[key] for key in ('targets', 'loads', 'center'))
        meta = json.loads(str(record['metadata']))
    if not all(mission.closed.values()) or mission.cube.decode(mission.d)[0] != mission.expected():
        raise PlanningFailure('calibrated regrasp requires a verified bilateral starting grasp')
    if targets.shape != (len(targets), len(mission.c.actq)) or loads.shape != (len(targets), 4) or centers.shape != (len(targets), 3):
        raise ValueError('invalid calibrated regrasp channel dimensions')
    delta = mission.d.qpos[mission.c.actq] - start
    if np.max(np.abs(delta)) > np.radians(2):
        raise PlanningFailure('starting joints outside calibrated regrasp neighborhood')
    stages = {int(k): v for k, v in meta['stages'].items()}
    checks = {int(k): v for k, v in meta['checks'].items()}
    if not checks or not checks.get(len(targets), '').startswith('layer '):
        raise ValueError('calibrated regrasp must end with a verified layer turn')
    face = token[0]
    for i, (target, load, center) in enumerate(zip(targets, loads, centers, strict=True)):
        if i in stages:
            mission.stage(stages[i].format(face=face))
        # Ease out the initial joint offset over 0.8 s. The normal servo and
        # live opposed fingertip force controller drive every physics step.
        mission.target[mission.c.actq] = target + delta * np.exp(-i / 800.)
        mission.strength = dict(zip('lr', load[:2]))
        mission.weight = dict(zip('lr', load[2:]))
        mission.closed = {s: bool(mission.strength[s] or mission.weight[s]) for s in 'lr'}
        mission.ctx.workspace_center(center)
        mission.advance(1)
        check = checks.get(i + 1)
        if check:
            layer = check.startswith('layer ')
            history = mission.history + ' ' + token if layer else mission.history
            mission.expect('layer ' + token if layer else check, history=history, seconds=.4)
            if layer:
                mission.history = history
    mission.top = mission.right_face = face
    for key, value in meta['final'].items():
        setattr(mission, key, value)
