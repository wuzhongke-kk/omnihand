"""Generate measured contact perturbations using physics from real skill exits."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

config = json.loads(Path(sys.argv[1]).read_text())
label, variant = sys.argv[2:]
arm = config['sources'][label]
output = Path(config['output'])/label/variant
if (output.parent.parent/'stop_requested.json').exists():
    raise SystemExit(0)
for name, expected in config['identity'].items():
    with open(name,'rb') as file:
        if hashlib.file_digest(file,'sha256').hexdigest()!=expected:
            raise RuntimeError(f'Frozen perturbation input changed: {name}')
file = Path(config['baseline'])
ns={'__file__':str(file)}
exec(compile(file.read_text().split('\nrun=Baseline()')[0],str(file),'exec'),ns)
ns['cfg']={**ns['cfg'],'output':str(output),'budget':{'physics_cap':config['steps_per_case']}}
run=ns['Baseline']()
loaded,meta=ns['load_snapshot'](Path(arm['source']))
m,d,c=run.m,run.d,run.c
ns['refresh'](m,d,loaded['integration'])
c.command[:]=loaded['command']
run.target[:]=d.qpos
run.target[c.actq]=c.command
mujoco.mj_forward(m,d)
mission=run.mission
mission.history=meta['chest_history']
expected=ns['stickers'](mission.history)
run.active_stage='physics_perturbation'
run.first_command_start=0
start_center,start_orientation=mission.cube_pose()
start_wrist,wrist_orientation=mission.wrist('r')
start_pads,_=run.contacts()
base_target=run.target.copy()
base_right=run.target[c.armq['r']].copy()
mark='not_yet_perturbed'
reason=None
try:
    if run.cube.decode(d)[0]!=expected:
        raise ns['ExperimentStop']('wrong entry grid')
    if variant in ('pose_plus','pose_minus'):
        mission.station=mission.frame(arm['face'])
        delta=(.003 if variant=='pose_plus' else -.003)*mission.station[:,0]
        q,dp,dR=c.arm_ik('r',start_wrist+delta,wrist_orientation,d.qpos[c.armq['r']])
        if dp>.0005 or dR>.005 or np.max(np.abs(q-base_right))>.035:
            raise ns['ExperimentStop']('small wrist target not admitted')
        for i in range(4):
            run.target[c.armq['r']]=base_right+(q-base_right)*(i+1)/4
            mission.advance(20)
        mission.advance(60)
    elif variant=='load':
        mission.strength['l']*=.925
        mission.advance(80)
        mission.strength['l']=mission.force
    elif variant=='time_control':
        mission.advance(80)
    else:
        raise ValueError(variant)
    run.target[:]=base_target
    mission.advance(20)
    center,orientation=mission.cube_pose()
    pads,_=run.contacts()
    end_wrist,_=mission.wrist('r')
    mark='candidate'
    if run.cube.decode(d)[0]!=expected:
        raise ns['ExperimentStop']('perturbation invalidated original 54-grid gate')
    if min(pads[:2])<.5:
        raise ns['ExperimentStop']('left support insufficient at perturbation endpoint')
    run.port('perturbed_source',label,expected)
except (ns['ExperimentStop'],ns['PlanningFailure'],RuntimeError,ValueError) as exc:
    mark='rejected'
    reason=str(exc)
finally:
    end_center,end_rot=mission.cube_pose()
    end_wrist,_=mission.wrist('r')
    end_pads,_=run.contacts()
    run.stages.append(dict(kind=variant,mother=arm['source'],work_face=arm['face'],decision='generation_only',
        cube_displacement_mm=float(np.linalg.norm(end_center-start_center)*1000.),
        cube_rotation_deg=float(Rotation.from_matrix(end_rot@start_orientation.T).magnitude()*180/np.pi),
        right_wrist_displacement_mm=float(np.linalg.norm(end_wrist-start_wrist)*1000.),
        initial_pad_n=start_pads.tolist(),terminal_pad_n=end_pads.tolist()))
    run.publish('passed' if mark=='candidate' else 'failed',reason)
