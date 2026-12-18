"""Exercise one signed command from its archived full integration entry."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

root = Path('/data/sda1/dexterous_rubik')
research = root/'research/v15_speedup_v1'
old = research/'standard_01_05_chain_r1'
signed = json.loads((root/'experiments/v15_speedup_v1/signed_01_05_ports_freeze001_registration.json').read_text())
registration = json.loads(Path(sys.argv[1]).read_text())
command = sys.argv[2]
arm = registration['arms'][command]
for file, digest in registration['identity'].items():
    with open(file, 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise RuntimeError(f'Frozen input changed: {file}')

baseline_path = old/'baseline.py'
baseline = baseline_path.read_text().split('\nrun=Baseline()')[0]
ns = {'__file__': str(baseline_path)}
exec(compile(baseline, str(baseline_path), 'exec'), ns)
ns['cfg'] = {**ns['cfg'], 'output': arm['output'], 'budget': {'physics_cap': arm['max_steps']}}
run = ns['Baseline']()
snapshot, meta = ns['load_snapshot'](Path(arm['source']))
ns['refresh'](run.m, run.d, snapshot['integration'])
run.c.command[:] = snapshot['command']
run.target[:] = run.d.qpos
run.target[run.c.actq] = run.c.command
mujoco.mj_forward(run.m, run.d)
run.qtrace[0] = run.d.qpos.copy()
run.frozen_root = np.r_[run.d.xpos[run.cube.root],run.d.xquat[run.cube.root]]
mission = run.mission
mission.history = meta.get('chest_history', arm.get('history'))
mission.closed_hand = {s:run.target[run.c.handq[s]].copy() for s in ('l','r')}
face = arm['face']
expected = ns['stickers'](mission.history)
run.active_stage = command
run.first_command_start = 0

def run_turn():
    mission.station = mission.frame(face)
    mission.right_ready(face, True)
    run.stable(expected, 'dual')
    run.stages.append(dict(stage='native_right_regrasp', step=run.steps, spin_deg=mission.right_spin))
    path = mission.prepare_stroke(face, True)
    run.stages.append(dict(stage='native_ready', step=run.steps, samples=len(path)))
    np.savez_compressed(run.out/'selected_path.npz', q=path)
    mission.stroke_path = lambda *_args, **_kw: path
    run.turn(face, ns['stickers'](mission.history+' '+face))


state = 'passed'
reason = None
try:
    if run.cube.decode(run.d)[0] != expected:
        raise ns['ExperimentStop']('archived entry grid mismatch')
    run_turn()
except (ns['ExperimentStop'], ns['PlanningFailure'], RuntimeError, ValueError) as exc:
    state, reason = 'failed', str(exc)
finally:
    result = run.publish(state, reason)
    if run.trace_steps[-1] != run.steps:
        run.trace_steps.append(run.steps)
        run.qtrace.append(run.d.qpos.copy())
    np.savez_compressed(run.out/'trace.npz', qpos=np.asarray(run.qtrace), steps=np.asarray(run.trace_steps))
    (run.out/'events.json').write_text(json.dumps(run.events, indent=2)+'\n')
    print(json.dumps(result), flush=True)
