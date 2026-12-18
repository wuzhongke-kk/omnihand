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
from retime import install
install(mission,registration["retiming"])
mission.history = meta.get('chest_history', arm.get('history'))
mission.closed_hand = {s:run.target[run.c.handq[s]].copy() for s in ('l','r')}
from a3_rubik.cube import FACES, NORMALS
target_rot = np.asarray(meta['target_rotation'])
current_rot = run.d.xmat[run.cube.root].reshape(3,3)
work_axis = current_rot @ NORMALS[FACES.index(arm['from_face'])]
face = FACES[int(np.argmax(NORMALS @ target_rot.T @ work_axis))]

expected = ns['stickers'](mission.history)
run.active_stage = command
run.first_command_start = 0

def run_turn():
    clockwise = command.endswith('+')
    token = face + ('' if clockwise else "'")
    mission.station = mission.frame(face)
    run.turn(token, ns['stickers'](mission.history+' '+token))

def run_flip():
    mission.closed['r'] = False
    mission.strength['l'] = 4.
    mission.weight['l'] = .92
    run.stable(expected, 'left')
    run.port('01_entrance', command, expected)
    center, mat = mission.cube_pose()
    initial = Rotation.from_matrix(mat)
    goal = dict(snapshot=arm['closed_snapshot'], cube_world_rotation=meta['target_rotation'],
                cube_center_m=meta['target_center'])
    with np.load(goal['snapshot'], allow_pickle=False) as closed_reference:
        mission.closed_hand = {side: closed_reference['qpos64'][run.c.handq[side]].copy()
                               for side in ('l', 'r')}
    target = Rotation.from_matrix(goal['cube_world_rotation'])
    target_center = np.asarray(goal['cube_center_m'])
    wrist, wrist_mat = mission.wrist('l')
    relative = initial.inv().apply(wrist-center)
    relative_rotation = initial.inv()*Rotation.from_matrix(wrist_mat)
    arc = (target*initial.inv()).as_rotvec()

    def pose(t):
        return center+(target_center-center)*t, Rotation.from_rotvec(arc*t)*initial

    def wrist_goals(t):
        p, r = pose(t)
        return {'l': (p+r.apply(relative), (r*relative_rotation).as_matrix())}

    def object_goal(t):
        p,r = pose(t)
        return p,r.as_matrix()

    run.active_native = 'signed single-hand carry'
    path = mission.plan(wrist_goals,['l'],object_goal=object_goal,samples=41)
    mission.execute(path,['l'],seconds=5.)
    run.stable(expected,'left')
    p,r = mission.cube_pose()
    angle = float((target*Rotation.from_matrix(r).inv()).magnitude()*180/np.pi)
    distance = float(np.linalg.norm(p-target_center)*1000)
    run.stages.append(dict(stage='carry',position_mm=distance,angle_deg=angle,step=run.steps))
    if distance>3 or angle>3:
        raise ns['ExperimentStop']('carry endpoint outside tolerance')
    mission.station = mission.frame(face)
    mission.right_face = face
    mission.right_spin = mission.approach('r',face,(180.,90.,0.,270.))
    mission.regrip_left(face)
    run.stable(expected,'dual')
    p,r = mission.cube_pose()
    angle = float((target*Rotation.from_matrix(r).inv()).magnitude()*180/np.pi)
    distance = float(np.linalg.norm(p-target_center)*1000)
    run.stages.append(dict(stage='regrasp',position_mm=distance,angle_deg=angle,step=run.steps))
    if distance>3 or angle>3:
        raise ns['ExperimentStop']('regrasp endpoint outside tolerance')
    run.port('01_exit',command,expected)

state = 'passed'
reason = None
try:
    if run.cube.decode(run.d)[0] != expected:
        raise ns['ExperimentStop']('archived entry grid mismatch')
    (run_flip if command.startswith('01') else run_turn)()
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
