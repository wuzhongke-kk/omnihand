"""Zero-integration geometry screen for L2 without an intermediate regrasp."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def main(registration, archive):
    cfg = json.loads(Path(registration).read_text())
    sys.path.insert(0, cfg['backend']+'/src')
    from a3_rubik.control import Controller
    from a3_rubik.cube import CubeState
    from a3_rubik.mission import PlanningFailure, SolveMission

    model = mujoco.MjModel.from_binary_path(cfg['model'])
    data = mujoco.MjData(model)
    with np.load(cfg['initial']) as start:
        for side in ('l','r'):
            for finger, point in zip(('thumb','index'),start[f'{side}_contact_sites']):
                model.site_pos[model.site(f'{side}_{finger}_grip').id] = point
    with np.load(archive, allow_pickle=False) as d:
        data.qpos[:] = d['milestone_qpos64']
        data.qvel[:] = d['milestone_qvel64']
        data.ctrl[:] = d['milestone_ctrl64']
        checkpoint_step = int(d['milestone_step'])
    mujoco.mj_forward(model,data)
    control = Controller(model,data)
    cube = CubeState(model)
    ctx = SimpleNamespace(m=model,d=data,control=control,cube=cube,target=data.qpos.copy())
    mission = SolveMission(ctx,None)
    axis = mission.frame('L')[:,2]
    ctr,_ = mission.cube_pose()
    p_right,r_right = mission.wrist('r')
    p_left,r_left = mission.wrist('l')
    cases = []
    for clearance in (cfg['L_fast_turn_clearance_m'],.009,.012):
        base = data.qpos.copy()
        goal, pe, re = control.arm_ik('l',p_left-clearance*axis,r_left,base[control.armq['l']])
        if pe > .0005 or re > .005:
            cases.append(dict(clearance_m=clearance,pass_geometry=False,rejected='support wrist shift IK'))
            continue
        base[control.armq['l']] = goal
        def wrist_goal(t):
            rot = Rotation.from_rotvec(-np.pi*t*axis).as_matrix()
            return {'r':(ctr+rot@(p_right-ctr),rot@r_right)}
        try:
            route = mission.plan(wrist_goal,['r'],base=base,layer=('L',-np.pi),
                                 samples=193,tolerance=(.0005,.005))
        except PlanningFailure as exc:
            cases.append(dict(clearance_m=clearance,pass_geometry=False,rejected=str(exc)))
        else:
            cases.append(dict(clearance_m=clearance,pass_geometry=True,nodes=len(route)))
    print(json.dumps(dict(checkpoint_step=checkpoint_step,physics_steps=0,cases=cases)))


if __name__ == '__main__':
    main(*sys.argv[1:])
