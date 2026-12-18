"""Four physical ports, with native rules acting on one live integration."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from types import SimpleNamespace

here = Path(__file__).resolve().parent
cfg = json.loads((here/'physical_up_registration.json').read_text())
for path, expected in cfg['identity'].items():
    with open(path, 'rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
            raise RuntimeError(f'Frozen file changed: {path}')
sys.path[:0] = [cfg['backend']+'/src',cfg['snapshot_module']]
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState, facelets, logical_cubies
from a3_rubik.mission import SolveMission, PlanningFailure, face_frames
from scipy.spatial.transform import Rotation
from a3_rubik.passive import install_detents
from snapshot_io import integration_state, load_snapshot, refresh, save_snapshot
from strict_joint_path import joint_path
SolveMission.joint_path=joint_path
from release_with_upward_option import release
SolveMission.release=release


class ExperimentStop(RuntimeError):
    pass


def stickers(history):
    return facelets(logical_cubies(history))[0]


class Baseline:
    def __init__(self):
        self.out=Path(cfg['output'])
        self.out.mkdir(exist_ok=False)
        self.m=m=mujoco.MjModel.from_binary_path(cfg['model'])
        self.d=d=mujoco.MjData(m)
        self.c=c=Controller(m,d)
        self.cube=CubeState(m)
        install_detents(m,c.cfg['passive_detent'],guide_stiffness=c.cfg['passive_axis_guide'])
        with np.load(cfg['initial']) as calibration:
            for s in ('l','r'):
                for name,point in zip(('thumb','index'),calibration[f'{s}_contact_sites']):
                    m.site_pos[m.site(f'{s}_{name}_grip').id]=point
        entry, meta = load_snapshot(Path(cfg['source']))
        refresh(m,d,entry['integration'])
        self.initial_history=meta['chest_history']
        self.c.command[:]=entry['command']
        self.target=d.qpos.copy()
        self.target[c.actq]=c.command
        mujoco.mj_forward(m,d)
        if self.cube.decode(d,tolerance_deg=3.)[0]!=stickers(self.initial_history):
            raise ValueError('Time-zero scramble does not match the frozen plan')
        clock=float(m.opt.timestep)
        if abs(clock-.001)>1e-9:
            raise ValueError('Tick must be one millisecond')
        self.steps=0
        self.qtrace=[d.qpos.copy()]
        self.trace_steps=[0]
        self.events=[]
        self.ports=[]
        self.stages=[]
        self.pads=np.zeros(4)
        self.active_stage='initial'
        self.peak_speed=self.peak_penetration=0.
        self.active_native=None
        self.worst_first_step=[]
        keys=list(c.limits)
        self.joint_names=keys
        self.qi=[m.joint(k).qposadr[0] for k in keys]
        self.vi=[m.joint(k).dofadr[0] for k in keys]
        self.vmax=np.asarray([c.limits[k]['velocity'] for k in keys])
        self.lower=np.asarray([c.limits[k]['lower'] for k in keys])
        self.upper=np.asarray([c.limits[k]['upper'] for k in keys])
        names=[m.body(int(b)).name or '' for b in m.geom_bodyid]
        self.cube_geom=np.asarray([name.startswith('cube:') for name in names])
        self.robot_geom=(m.geom_bodyid!=0)&~self.cube_geom
        self.wrist_ids=[m.body(s+'_wrist').id for s in ('l','r')]
        labels=('L_thumb_','L_index_','R_thumb_','R_index_')
        self.pad_geom=np.array([next((i for i,label in enumerate(labels) if n.startswith(label)),-1) for n in names])
        self.is_right=np.array([n.startswith(('R_','right_')) for n in names])
        self.shoulder=np.mean([d.xanchor[m.joint(f'{s}_shoulder_pitch_joint').id]
                               for s in ('left','right')],axis=0)
        ctx=SimpleNamespace(m=m,d=d,control=c,cube=self.cube,target=self.target,
              events=self.events,workspace_center=lambda _:None,forces=self.set_forces,
              advance=self.advance,stage=self.event)
        self.mission=SolveMission(ctx,None)
        self.mission.history=self.initial_history
        self.mission.closed['r']=False
        self.mission.strength['r']=0.
        self.mission.weight={'l':.92,'r':0.}
        self.mission.station=self.mission.frame('R')
        self.mission.top='R'
        self.mission.right_face='R'
        self.mission.right_spin=90.
        self.mission.closed_hand={s:d.qpos[c.handq[s]].copy() for s in ('l','r')}
        self.frozen_root=np.r_[d.xpos[self.cube.root],d.xquat[self.cube.root]]

    def set_forces(self,forces):
        self.c.tip_forces=forces

    def publish(self,state,reason=None):
        current,angle=self.cube.decode(self.d,tolerance_deg=3.)
        result=dict(state=state,active_stage=self.active_stage,reason=reason,physics=self.steps,
                    initial_root_pose=self.frozen_root.tolist(),resets_after_start=0,scramble=cfg['plan']['scramble'],
                    training_decisions=0,peak_speed=self.peak_speed,peak_penetration_mm=self.peak_penetration*1000.,
                    active_native=self.active_native,gates=self.stages,ports=self.ports,
                    current_facelets=current,current_alignment_deg=angle,
                    solved=current==cfg['plan']['goal_facelets'],first_commands=self.worst_first_step)
        temp=self.out/'result.tmp'
        temp.write_text(json.dumps(result,indent=2))
        temp.replace(self.out/'result.json')
        return result

    def event(self,label):
        self.events.append(dict(step=self.steps,subphase=label))
        self.active_native=label
        self.publish('running')
        print(self.steps,self.active_stage,label,flush=True)

    def advance(self,n):
        for _ in range(n):
            if (self.out/'stop_requested.json').exists():
                raise ExperimentStop('stop_requested')
            if self.steps>=cfg['budget']['physics_cap']:
                raise ExperimentStop('physics_record_limit')
            prev=self.d.ctrl.copy() if self.steps==self.first_command_start else None
            self.c.step(self.target)
            self.steps+=1
            if prev is not None:
                delta=np.abs(self.d.ctrl-prev)
                j=int(np.argmax(delta))
                self.worst_first_step.append(dict(stage=self.active_stage,step=self.steps,
                    joint=self.m.joint(int(self.c.actj[j])).name,delta=float(delta[j])))
            if self.steps%40==0:
                self.trace_steps.append(self.steps)
                self.qtrace.append(self.d.qpos.copy())
            mujoco.mj_forward(self.m,self.d)
            ratio=np.abs(self.d.qvel[self.vi])/self.vmax
            self.speed_ratio=float(np.max(ratio))
            self.peak_speed=max(self.peak_speed,self.speed_ratio)
            q=self.d.qpos[self.qi]
            if not np.all(np.isfinite(q)) or self.speed_ratio>1. or np.any(q<self.lower-.01) or np.any(q>self.upper+.01):
                raise ExperimentStop(f'native_joint_limit:{self.joint_names[int(np.argmax(ratio))]}:{self.speed_ratio:.6f}')
            a=self.d.xpos[self.cube.root]-self.shoulder
            if not (.18<=a[0]<=.46 and abs(a[1])<=.12 and -.205<=a[2]<=-.045):
                raise ExperimentStop('workspace')
            for con in self.d.contact:
                if all(self.robot_geom[g] for g in con.geom):
                    self.peak_penetration=max(self.peak_penetration,-float(con.dist))
            if self.peak_penetration>.002:
                raise ExperimentStop('robot_penetration')

    def contacts(self):
        pads=np.zeros(4)
        right_contact=False
        force=np.zeros(6)
        for i, con in enumerate(self.d.contact):
            a,b=con.geom
            if self.cube_geom[a]==self.cube_geom[b]:continue
            g=b if self.cube_geom[a] else a
            right_contact|=bool(self.is_right[g])
            idx=self.pad_geom[g]
            if idx>=0:
                mujoco.mj_contactForce(self.m,self.d,i,force)
                pads[idx]+=max(0.,force[0])
        return pads,right_contact

    def port(self,name,token,expected):
        pads,right_contact=self.contacts()
        state,angle=self.cube.decode(self.d,tolerance_deg=3.)
        if state!=expected:
            raise ExperimentStop(f'{name}: facelets mismatch')
        info=dict(interface=name,token=token,step=self.steps,facelets=state,
                  alignment_deg=angle,pads_n=pads.tolist(),right_contact=right_contact)
        arrays=dict(integration=integration_state(self.m,self.d),qpos64=self.d.qpos.copy(),
                    qvel64=self.d.qvel.copy(),command=self.c.command.copy(),ctrl_current=self.d.ctrl.copy(),
                    wrist_xyz=self.d.xpos[self.wrist_ids].copy(),cube_xyz=self.d.xpos[self.cube.root].copy(),
                    cube_xquat=self.d.xquat[self.cube.root].copy())
        filename=f'{len(self.ports):02d}_{name}.npz'
        save_snapshot(self.out/filename,arrays,{**info,'chest_history':self.mission.history})
        self.ports.append(dict(info,path=filename))

    def stable(self,expected,mode='dual'):
        good=0
        for _ in range(1000):
            self.mission.advance(1)
            pads,right=self.contacts()
            correct=self.cube.decode(self.d,tolerance_deg=3.)[0]==expected
            grasp=(min(pads)>=.5 if mode=='dual' else min(pads[:2])>=.5 and not right)
            good=good+1 if correct and grasp and self.speed_ratio<=.05 else 0
            if good==100:return
        raise ExperimentStop(f'{mode}_stable_100ms_not_met')

    def stage(self,name,fn):
        self.active_stage=name
        self.active_native=None
        self.first_command_start=self.steps
        start=self.steps
        self.publish('running')
        fn()
        next_state,angle=self.cube.decode(self.d,tolerance_deg=3.)
        self.stages.append(dict(stage=name,first=start,last=self.steps,physics=self.steps-start,
                                facelets=next_state,angle_deg=angle,passed=True))
        self.publish('running')

    def turn(self,token,expected):
        face=token[0]
        self.mission.stroke_path(face,not token.endswith("'"))
        self.port('05_entrance',token,stickers(self.mission.history))
        self.mission.quarter(face,not token.endswith("'"))
        self.stable(expected)
        self.port('05_exit',token,expected)

    def same(self,token):
        face=token[0]
        clockwise=not token.endswith("'")
        expected=stickers(self.mission.history)
        try:
            self.mission.stroke_path(face,clockwise)
        except PlanningFailure:
            self.mission.release('r')
            spin=self.mission.approach('r',face,(180.,) if clockwise else (90.,))
            self.mission.right_face,self.mission.right_spin=face,spin
            self.mission.regrip_left(face)
        self.stable(expected)
        self.mission.stroke_path(face,clockwise)

    def to_flip(self,dest):
        expected=stickers(self.mission.history)
        self.mission.release('r')
        self.stable(expected,'left')
        self.port('01_entrance',dest,expected)

    def flip(self,dest,clockwise):
        expected=stickers(self.mission.history)
        self.mission.orient(dest)
        spins=(180.,90.,0.,270.) if clockwise else (90.,180.,0.,270.)
        spin=self.mission.approach('r',dest,spins)
        self.mission.right_face,self.mission.right_spin=dest,spin
        self.mission.regrip_left(dest)
        self.stable(expected)
        self.port('01_exit',dest,expected)

    def to_turn(self,token):
        # This physical stabilization belongs to the bridge, before the shared 05 rule.
        self.stable(stickers(self.mission.history))
        self.mission.stroke_path(token[0],not token.endswith("'"))

    def run(self):
        plan=cfg['plan']
        for i,(token,expected) in enumerate(zip(plan['expanded'],plan['steps_facelets'])):
            if i:
                last=plan['expanded'][i-1]
                if last[0]==token[0]:
                    self.stage(f'05_to_05_{last}_{token}',lambda:self.same(token))
                else:
                    self.stage(f'05_to_01_{last}_{token[0]}',lambda:self.to_flip(token[0]))
                    self.stage(f'01_flip_{token[0]}',lambda:self.flip(token[0],not token.endswith("'")))
                    self.stage(f'01_to_05_{token}',lambda:self.to_turn(token))
            self.stage(f'05_turn_{i+1}_{token}',lambda:self.turn(token,expected))
        final=plan['final_work_face']
        self.stage(f'05_to_01_solved_{final}',lambda:self.to_flip(final))
        self.stage(f'01_flip_solved_{final}',lambda:self.flip(final,True))
        if self.cube.decode(self.d,tolerance_deg=3.)[0]!=plan['goal_facelets']:
            raise ExperimentStop('final_solved_state_changed')


def carry_and_regrasp():
    mission=run.mission
    expected=stickers(mission.history)
    run.event('park right hand')
    mission.park_free_arm('r')
    reference=cfg['selection']
    goal_R=np.asarray(reference['goal_R'])
    goal_center=np.asarray(reference['goal_center'])
    pos,root=mission.cube_pose()
    R=Rotation.from_matrix(root)
    wp,wR=mission.wrist('l')
    local_p=R.inv().apply(wp-pos)
    local_R=R.inv()*Rotation.from_matrix(wR)
    goal=Rotation.from_matrix(goal_R)
    goal_q,err,rot_err=run.c.arm_ik('l',goal_center+goal.apply(local_p),
                            (goal*local_R).as_matrix(),run.d.qpos[run.c.armq['l']],attempts=8)
    if err>.0025 or rot_err>.025:
        raise PlanningFailure(f'D endpoint IK rejected: {err}, {rot_err}')
    path,center=mission.joint_path('l',goal_q[run.c.armq['l']],carried=True)
    run.event(f'D live joint-space carry, {len(path)} nodes')
    mission.execute(path,['l'],8.,center_goal=center)
    actual_pos,actual_R=mission.cube_pose()
    rotation_error=float(np.degrees(Rotation.from_matrix(goal_R@actual_R.T).magnitude()))
    position_error=float(np.linalg.norm(goal_center-actual_pos)*1000)
    run.events.append(dict(step=run.steps,rotation_error_deg=rotation_error,position_error_mm=position_error))
    if rotation_error>3. or position_error>3.:
        raise ExperimentStop(f'D carry endpoint: {position_error:.3f} mm, {rotation_error:.3f} deg')
    run.stable(expected,'left')
    mission.station=min((goal_R@b for b in face_frames('D')),key=lambda R:Rotation.from_matrix(R).magnitude())
    mission.top='D'
    reference,_=load_snapshot(Path(cfg["closed_hand_reference"]))
    for side in ("l","r"):
        mission.closed_hand[side]=reference["qpos64"][run.c.handq[side]].copy()
    spin=mission.approach('r','D',(180.,90.,0.,270.))
    mission.right_face,mission.right_spin='D',spin
    mission.regrip_left('D')
    run.stable(expected)
    run.port('01_exit','D',expected)


run=Baseline()
try:
    run.stage('01_flip_D',carry_and_regrasp)
    run.stage('01_to_05_D',lambda:run.to_turn('D'))
    next_stickers=stickers(run.mission.history+' D')
    run.stage('05_turn_D',lambda:run.turn('D',next_stickers))
    result=run.publish('passed')
except (ExperimentStop,PlanningFailure,RuntimeError,ValueError) as exc:
    result=run.publish('failed',str(exc))
if run.trace_steps[-1]!=run.steps:
    run.trace_steps.append(run.steps);run.qtrace.append(run.d.qpos.copy())
np.savez_compressed(run.out/'trace.npz',qpos=np.asarray(run.qtrace),steps=np.asarray(run.trace_steps))
(run.out/'events.json').write_text(json.dumps(run.events,indent=2))
print(json.dumps(result),flush=True)
