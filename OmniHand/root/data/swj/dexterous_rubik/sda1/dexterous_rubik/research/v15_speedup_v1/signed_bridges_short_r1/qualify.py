"""Qualify signed edges using the actual previous skill integration state."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

config = json.loads(Path(sys.argv[1]).read_text())
edge = sys.argv[2]
label = sys.argv[3]
root = Path(config['output'])
arm = config['cases'][edge][label]
output = root/edge/label
for file, digest in config['identity'].items():
    with open(file, 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise RuntimeError(f'Frozen input changed: {file}')

baseline = Path(config['baseline'])
ns = {'__file__': str(baseline)}
exec(compile(baseline.read_text().split('\nrun=Baseline()')[0], str(baseline), 'exec'), ns)
ns['cfg'] = {**ns['cfg'], 'output': str(output), 'budget': {'physics_cap': config['case_physics_max']}}
run = ns['Baseline']()
snapshot, meta = ns['load_snapshot'](Path(arm['source']))
m, d, c = run.m, run.d, run.c
ns['refresh'](m, d, snapshot['integration'])
c.command[:] = snapshot['command']
run.target[:] = d.qpos
run.target[c.actq] = c.command
mujoco.mj_forward(m,d)
if not np.array_equal(d.qpos,snapshot['qpos64']) or not np.array_equal(d.qvel,snapshot['qvel64']):
    raise RuntimeError('Failed exact restoration of signed source')
run.qtrace[0] = d.qpos.copy()
run.frozen_root = np.r_[d.xpos[run.cube.root],d.xquat[run.cube.root]]
mission = run.mission
mission.history = meta['chest_history']
mission.closed_hand = {s:run.target[c.handq[s]].copy() for s in ('l','r')}
mission.right_face = arm['face']
mission.right_spin = float('nan')
mission.station = mission.frame(arm['face'])
expected = ns['stickers'](mission.history)
token = arm['face'] + ('' if arm['next_sign']=='+' else "'")
clockwise = arm['next_sign']=='+'
run.active_stage = edge
run.first_command_start = 0
target = None
reason = None
status = 'passed'

try:
    if run.cube.decode(d)[0] != expected:
        raise ns['ExperimentStop']('source cube does not match its frozen history')
    run.port('bridge_source',label,expected)
    try:
        path = mission.stroke_path(arm['face'],clockwise)
        target = 'zero_bridge'
    except ns['PlanningFailure'] as direct_error:
        run.stages.append(dict(stage='direct_arc_rejected',reason=str(direct_error),step=0))
        mission.right_ready(arm['face'],clockwise)
        run.stable(expected,'dual')
        path = mission.prepare_stroke(arm['face'],clockwise)
        target = 'native_regrasp'
    run.stages.append(dict(stage='admitted_arc',method=target,step=run.steps,samples=len(path)))
    mission.stroke_path = lambda *_args, **_kwargs: path
    run.turn(token, ns['stickers'](mission.history+' '+token))
except (ns['ExperimentStop'], ns['PlanningFailure'], RuntimeError, ValueError) as error:
    status,reason='failed',str(error)
finally:
    if run.trace_steps[-1]!=run.steps:
        run.trace_steps.append(run.steps)
        run.qtrace.append(run.d.qpos.copy())
    np.savez_compressed(output/'trace.npz',qpos=np.asarray(run.qtrace),steps=np.asarray(run.trace_steps))
    (output/'events.json').write_text(json.dumps(run.events,indent=2)+'\n')
    run.publish(status,reason)
