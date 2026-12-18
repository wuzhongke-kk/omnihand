import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

p=Path(__file__).resolve().parent
reg=json.loads((p/'strict_B_registration.json').read_text())
for path,expected in reg['identity'].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise RuntimeError(f'Input changed: {path}')
cfg=reg['baseline_config']
sys.path[:0]=[cfg['backend']+'/src',cfg['snapshot_module']]
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState
from a3_rubik.mission import SolveMission, PlanningFailure, face_frames
from a3_rubik.passive import install_detents
from snapshot_io import load_snapshot,refresh
from strict_joint_path import joint_path
SolveMission.joint_path=joint_path

out=Path(reg['output'])
out.mkdir(exist_ok=False)
m=mujoco.MjModel.from_binary_path(cfg['model'])
d=mujoco.MjData(m)
c=Controller(m,d)
install_detents(m,c.cfg['passive_detent'],guide_stiffness=c.cfg['passive_axis_guide'])
with np.load(cfg['initial']) as init:
    for side in ('l','r'):
        for name,point in zip(('thumb','index'),init[f'{side}_contact_sites']):
            m.site_pos[m.site(f'{side}_{name}_grip').id]=point
cube=CubeState(m)
src,meta=load_snapshot(Path(reg['source']))
target,_=load_snapshot(Path(reg['target']))
target_data=mujoco.MjData(m)
target_data.qpos[:]=target['qpos64']
mujoco.mj_kinematics(m,target_data)
reference_center=target_data.xpos[cube.root].copy()
reference_R=target_data.xmat[cube.root].reshape(3,3).copy()
station=min((reference_R@basis for basis in face_frames('B')),
            key=lambda frame:Rotation.from_matrix(frame).magnitude())
start=time.monotonic()
result={'physical_steps':0,'candidates':[],'passed':False}
def save():
    partial=out/'result.tmp'
    partial.write_text(json.dumps(result,indent=2))
    partial.replace(out/'result.json')
def stop():
    return (out/'stop_requested.json').exists() or time.monotonic()-start>=reg['budget']['wall_s']

for mode in ('parked_geometry_only','exact_01_entrance'):
    if stop() or result['passed']:break
    refresh(m,d,src['integration'])
    if mode=='parked_geometry_only':
        with np.load(reg['parked_trace']) as trace:
            d.qpos[:]=trace['qpos'][-1]
        mujoco.mj_forward(m,d)
    mission=SolveMission(SimpleNamespace(m=m,d=d,control=c,cube=cube,target=d.qpos.copy()),None)
    mission.closed['r']=False
    mission.station=station
    initial_pos,initial_R=mission.cube_pose()
    initial_R=Rotation.from_matrix(initial_R)
    wp,wR=mission.wrist('l')
    local_pos=initial_R.inv().apply(wp-initial_pos)
    local_R=initial_R.inv()*Rotation.from_matrix(wR)
    options=[]
    for face_rotation in face_frames('B'):
        final_R=Rotation.from_matrix(station@face_rotation.T)
        arc=(final_R*initial_R.inv()).as_rotvec()
        for offset in ((0.,0.,0.),(-.015,0.,0.),(.015,0.,0.),(0.,-.025,0.),(0.,.025,0.),(0.,-.060,0.),(-.025,-.050,-.025),(-.020,-.025,-.06),
                       (0.,0.,-.03),(0.,0.,.02)):
            if stop():break
            goal=reference_center+offset
            q,error,rotation_error=c.arm_ik('l',goal+final_R.apply(local_pos),
                            (final_R*local_R).as_matrix(),d.qpos[c.armq['l']],attempts=8)
            if error>.0025 or rotation_error>.025:continue
            options.append((float(np.linalg.norm(arc)+np.linalg.norm(q-d.qpos[c.armq['l']])),goal,final_R,arc,q))
    for _,goal,final_R,arc,qgoal in sorted(options,key=lambda r:r[0])[:16]:
        if stop():break
        candidate={'mode':mode,'goal_center':goal.tolist(),'goal_R':final_R.as_matrix().tolist(),
                   'target_left_arm':qgoal[mission.c.armq['l']].tolist()}
        try:
            path,center_goal=mission.joint_path('l',qgoal[mission.c.armq['l']],carried=True)
            candidate['nodes']=len(path)
            result['passed']=True
            result['selected']=candidate.copy()
        except PlanningFailure as exc:
            candidate['first_rejection']=str(exc)
        result['candidates'].append(candidate)
        save()
        if result['passed']:break
    result.setdefault('reachable_endpoint_counts',{})[mode]=len(options)
result.update(stopped=stop(),elapsed_s=time.monotonic()-start)
save()
print(json.dumps(result),flush=True)
