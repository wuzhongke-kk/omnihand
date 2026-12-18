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
    token = face
    center, _ = mission.cube_pose()
    axis = mission.frame(face)[:, 2]
    p0, r0 = mission.wrist('r')
    angle = -np.pi/2

    def goals(t):
        rotation = Rotation.from_rotvec(axis*angle*t).as_matrix()
        return {'r': (center+rotation@(p0-center), rotation@r0)}

    original_ik = run.c.arm_ik
    lo, hi = run.c.qbounds(run.c.armq['r'])
    names = [run.m.joint(int(joint)).name for joint in run.c.armj['r']]

    def screen(label, samples, tolerance, retries):
        nodes = []

        def observe_ik(side, position, rotation, seed):
            result = original_ik(side, position, rotation, seed)
            alternatives = [result]
            if retries and (result[1]>.0005 or result[2]>tolerance):
                alternatives.append(original_ik(side, position, rotation, seed, attempts=8))
            def usable(r):
                return r[1]<=.0005 and r[2]<=tolerance and (not nodes or np.max(np.abs(r[0]-seed))<=.25)
            result = min(alternatives, key=lambda r:(not usable(r), 50*r[1]+2*r[2]))
            q, ep, er = result
            margins = np.minimum(q-lo, hi-q)
            low = int(np.argmin(margins))
            nodes.append(dict(position_m=ep, orientation_rad=er, minimum_joint_margin_rad=float(margins[low]),
                              limiting_joint=names[low], retry_used=len(alternatives)>1))
            return result

        run.c.arm_ik = observe_ik
        path = None
        reason = None
        try:
            path = mission.plan(goals, ['r'], layer=(face, angle), samples=samples, tolerance=(.0005,tolerance))
        except ns['PlanningFailure'] as exc:
            reason = str(exc)
        finally:
            run.c.arm_ik = original_ik
        if not nodes:
            raise RuntimeError('No arc nodes were evaluated')
        out = dict(label=label,samples=samples,orientation_tolerance_rad=tolerance,
                   position_tolerance_m=.0005,passed=path is not None,reason=reason,
                   last_tested_fraction=(len(nodes)-1)/(samples-1),nodes=nodes)
        run.stages.append({k:v for k,v in out.items() if k!='nodes'})
        (run.out/f'{label}.json').write_text(json.dumps(out,indent=2)+'\n')
        run.publish('running')
        return path

    # Reproduce the original first failure, then change sampling and IK seeding
    # under the same tolerances before testing the looser orientation-only gate.
    native = screen('original',49,.005,False)
    if native is not None:
        selected = native
        label = 'original'
    else:
        selected = screen('dense_strict',97,.005,True)
        label = 'dense_strict'
        if selected is None:
            selected = screen('dense_relaxed',97,.010,True)
            label = 'dense_relaxed'
    if selected is None:
        raise ns['ExperimentStop']('No complete verified arc at either orientation tolerance')
    np.savez_compressed(run.out/'selected_path.npz',q=selected)
    mission.stroke_path = lambda *_args, **_kw: selected
    run.stages.append(dict(selected_plan=label,joint_samples=len(selected)))
    run.turn(token,ns['stickers'](mission.history+' '+token))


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
