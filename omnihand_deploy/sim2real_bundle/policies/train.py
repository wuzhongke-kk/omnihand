"""One conditional-direction PPO probe. Physics stays on CPU and weights on GPU."""
import hashlib
import json
from pathlib import Path
import sys
import time

import gymnasium as gym
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import reward as dense
import importlib.util
config_file=Path(sys.argv[1])
legacy_file=Path(json.loads(config_file.read_text())['old_reward'])
spec=importlib.util.spec_from_file_location('legacy_bridge_geometry',legacy_file)
reward=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)

cfg = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0,cfg['fast01_module'])
from fast_tail import fixed_fast_01
from reference import setup
key = sys.argv[2]
case = cfg['cases'][key]
out = Path(cfg['output'])/key
out.mkdir(exist_ok=False)
start = time.monotonic()
for path, sha in cfg['identity'].items():
    with open(path,'rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
            raise RuntimeError(f'Input identity mismatch: {path}')
torch.set_num_threads(1)
audit_only=cfg['mode']=='audit'
if not audit_only:
    if not torch.cuda.is_available(): raise RuntimeError('Assigned GPU is unavailable')
    torch.cuda.set_per_process_memory_fraction(.025)
base = Path(cfg['baseline'])
ns = {'__file__':str(base)}
exec(compile(base.read_text().split('\nrun=Baseline()')[0],str(base),'exec'),ns)
sys.path.insert(0,cfg['relative_module'])
from relative_target import relative_delta,signed_goal
from a3_rubik.cube import FACES,NORMALS
references = json.loads(Path(cfg['signed_ports']).read_text())['references']
delta = relative_delta(references['F'],references['U'])
sign = case['next_sign']
flip = case['edge'].endswith('_01')
stride = cfg['stride']

def stopped():
    return (out/'stop_requested.json').exists() or (out.parent/'stop_requested.json').exists()

def audit_record(info, decisions):
    # SB3 inserts its terminal observation into info after the environment returns.
    filtered = {k:v for k,v in info.items() if k != 'terminal_observation'}
    return json.dumps(dict(decisions=int(decisions), **filtered),
                      default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist())


def write(name, value):
    path=out/name
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)

class Bridge(gym.Env):
    def __init__(self, output):
        self.output=output
        self.native_namespace=ns
        self.case=case
        self.rule_reference=case.get('rule_reference',False)
        self.is_training=output.name=='train_native'
        self.audit_rng=np.random.default_rng(case['seed']+319)
        ns['cfg']={**ns['cfg'],'output':str(output),'budget':{'physics_cap':80000}}
        self.run=ns['Baseline']()
        self.m,self.d,self.c=self.run.m,self.run.d,self.run.c
        self.mission=self.run.mission
        native_advance=self.mission.ctx.advance
        def guarded_advance(ticks):
            if stopped(): raise ns['ExperimentStop']('stop_requested')
            native_advance(ticks)
        self.mission.ctx.advance=guarded_advance
        self.raw,self.meta=ns['load_snapshot'](Path(case['source']))
        self.original=self.raw
        self.pad_goal=np.ones(4)
        self.source_info=[]
        for name in case.get('variants',[]):
            raw,meta=ns['load_snapshot'](Path(name))
            if meta['chest_history']==self.meta['chest_history']:
                self.source_info.append((raw,meta))
        self.physical=0
        self.tail_physical=0
        self.index=0
        self.track=None
        if case.get('profile') and case['bridge_ticks']>0:
            with np.load(case['profile'],allow_pickle=False) as z:
                selection=z['steps']<case['bridge_ticks']
                self.time=np.r_[z['steps'][selection],case['bridge_ticks']]
                endpoint,_=ns['load_snapshot'](Path(case['target']))
                self.track=np.vstack([z['qpos'][selection],endpoint['qpos64']])[:,self.c.actq]
                self.bridge_ticks=case['bridge_ticks']
        if case.get('target'):
            self.goal_snapshot,_=ns['load_snapshot'](Path(case['target']))
        else: self.goal_snapshot=self.raw
        self.arm=self.c.armq['r']
        self.action_space=gym.spaces.Box(-1.,1.,shape=(9,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=(60,),dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        nominal=bool((options or {}).get('nominal',False))
        variant=(options or {}).get('variant')
        raw=self.original
        if variant is not None:
            raw=self.source_info[variant][0]
        elif not nominal and self.index%2 and self.source_info:
            raw,_=self.source_info[(self.index//2)%len(self.source_info)]
        self.index+=1
        ns['refresh'](self.m,self.d,raw['integration'])
        self.c.command[:]=raw['command']
        self.run.target[:]=self.d.qpos
        self.run.target[self.c.actq]=self.c.command
        self.base_target=self.run.target.copy()
        mujoco.mj_forward(self.m,self.d)
        self.run.steps=0
        self.run.qtrace=[self.d.qpos.copy()]
        self.run.trace_steps=[0]
        self.run.peak_speed=self.run.peak_penetration=0.
        self.run.active_stage='ppo_bridge'
        self.run.active_native=None
        self.run.first_command_start=-1
        self.run.speed_ratio=0.
        self.mission.history=self.meta['chest_history']
        self.mission.closed={'r':True,'l':True}
        self.mission.strength={'r':2.,'l':2.}
        self.mission.weight={'r':.46,'l':.46}
        self.mission.station=self.mission.frame(case['face'])
        self.mission.right_face=case['face']
        self.mission.right_spin=float('nan')
        self.mission.closed_hand={s:self.goal_snapshot['qpos64'][self.c.handq[s]].copy() for s in ('l','r')}
        self.expected=ns['stickers'](self.mission.history)
        if self.run.cube.decode(self.d)[0]!=self.expected: raise RuntimeError('Source grid mismatch')
        self.center,self.rotation=self.mission.cube_pose()
        self.right_start,rot=self.mission.wrist('r')
        self.arm_start=self.base_target[self.arm].copy()
        self.right_grip=self.base_target[self.c.handq['r']].copy()
        self.goal_arm=self.goal_snapshot['command'][[int(np.where(self.c.actq==j)[0][0]) for j in self.arm]]
        self.bridge_ticks=self.time[-1] if self.track is not None else 0
        self.ik_ok=True
        if flip:
            outward=self.right_start-self.center
            outward/=np.linalg.norm(outward)
            self.outward=outward
            self.goal_arm,e,er=self.c.arm_ik('r',self.right_start+.027*outward,rot,self.d.qpos[self.arm],attempts=3)
            self.ik_ok=e<=.0025 and er<=.025
            p0,p1=[self.d.site_xpos[self.m.site(f'r_{f}_grip').id].copy() for f in ('thumb','index')]
            axis=p0-p1;axis/=max(np.linalg.norm(axis),1.e-9)
            q,_=self.c.fit_points('r',[p0+.008*axis,p1-.008*axis],self.d.qpos.copy(),arm=False)
            self.open_grip=q[self.c.handq['r']]
            self.bridge_ticks=1800
            self.carry_center,self.carry_rot=signed_goal(self.center,Rotation.from_matrix(self.rotation),delta,sign)
        self.horizon=int(self.bridge_ticks)+1600
        self.stable=0
        self.applied_action=np.zeros(9,dtype=np.float32)
        self.longest_stable=0
        self.gate_resets={}
        self.plan_checks=0
        self.last_plan=None
        self.last_plan_step=-200
        self.safe_reason=None
        self.geometry=self.action_cost=0.
        self.action_count=0
        self.probe_goal=None
        self.pads,self.right_contact=self.run.contacts()
        scratch=mujoco.MjData(self.m)
        scratch.qpos[:]=self.original['qpos64']
        mujoco.mj_kinematics(self.m,scratch)
        self.nominal_xyz=scratch.xpos[self.run.cube.root].copy()
        self.nominal_rot=scratch.xmat[self.run.cube.root].reshape(3,3).copy()
        self.dense_path=None
        self.probes=[]
        self.timeline={}
        self.probe_ticks={40,80,200,800}
        if self.horizon>2000:self.probe_ticks.add(int(self.bridge_ticks)//10*10)
        # The approach stays on the fixed reference until the control window.
        self.control_start = 0
        if self.rule_reference:
            prefix, self.reference_plan=setup(self,cfg,stopped,fixed_fast_01)
            prefix()
            self.physical+=self.run.steps
            self.control_start=self.run.steps
            self.horizon=self.control_start+1600
            self.base_target=self.run.target.copy()
            self.goal_arm=self.base_target[self.arm].copy()
            self.pads,self.right_contact=self.run.contacts()
        elif case.get('controlled_lead_ms') is not None:
            self.control_start = max(0, ((self.bridge_ticks-case['controlled_lead_ms'])//stride)*stride)
        while self.run.steps < self.control_start:
            _,_,done,_,info = self.step(np.zeros(9,dtype=np.float32))
            if done:
                raise RuntimeError(f"Fixed prefix terminated at {self.run.steps}: {info['reason']}")
        return self.obs(),{}

    def measures(self):
        xyz,rot=self.mission.cube_pose()
        wrist,_=self.mission.wrist('r')
        dx=float(np.linalg.norm(xyz-self.center)*1000)
        dr=float(Rotation.from_matrix(rot@self.rotation.T).magnitude()*180/np.pi)
        wrist_err=float(np.linalg.norm(self.d.qpos[self.arm]-self.goal_arm))
        retreat=float((wrist-self.right_start)@self.outward)*1000 if flip else 0.
        return dx,dr,wrist_err,retreat

    def obs(self):
        dx,dr,e,retreat=self.measures()
        q=self.d.qpos[self.arm]
        lo,hi=self.c.qbounds(self.arm)
        velocities=self.d.qvel[self.m.jnt_dofadr[self.c.armj['r']]]
        pos, ori = self.nominal_error()
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.m,self.d,mujoco.mjtObj.mjOBJ_BODY,self.run.cube.root,velocity,0)
        return np.r_[q,self.goal_arm-q,velocities*.2,np.minimum(q-lo,hi-q),
            self.pads/5.,[dx/3.,dr/3.,min(self.run.steps/self.horizon,1.),retreat/25.],
            pos/.003,ori/np.deg2rad(3.),self.nominal_rot.T@velocity[3:]/.03,
            self.nominal_rot.T@velocity[:3]/.15,
            [self.run.speed_ratio/.05,min(self.stable/100.,1.),float(self.right_contact)],
            self.applied_action].astype(np.float32)

    def nominal_error(self):
        pos, rot = self.mission.cube_pose()
        return self.nominal_rot.T@(pos-self.nominal_xyz), Rotation.from_matrix(self.nominal_rot.T@rot).as_rotvec()

    def potential(self):
        dx,dr,e,retreat=self.measures()
        return reward.phi(case['edge'],dx,dr,e,min(self.pads[:2]),min(self.pads[2:]),retreat,self.geometry)

    def process_values(self):
        xyz,rot=self.mission.cube_pose()
        dx=np.linalg.norm(xyz-self.nominal_xyz)*1000.
        dr=Rotation.from_matrix(rot@self.nominal_rot.T).magnitude()*180./np.pi
        _,_,wrist,retreat=self.measures()
        return reward.process_values(case['edge'],dx,dr,wrist,self.pads,self.right_contact,
                                     retreat,self.geometry,self.stable)

    def enable_left_probe(self,sign):
        wrist,orientation=self.mission.wrist('l')
        axis=self.rotation[:,1]
        q,e,er=self.c.arm_ik('l',wrist+sign*.001*axis,orientation,self.d.qpos[self.c.armq['l']])
        if e>.0005 or er>.005:
            return False
        self.probe_goal=q
        return True

    def phase_target(self,action):
        r=self.run
        r.target[:]=self.base_target
        if self.track is not None:
            ticks=min(self.run.steps,self.time[-1])
            r.target[self.c.actq]=[np.interp(ticks,self.time,self.track[:,i]) for i in range(self.track.shape[1])]
        if self.rule_reference:
            self.mission.strength['r']=0.
            self.mission.strength['l']=4.+.45*action[7]
            r.target[self.arm]+=.035*action[:7]
            return
        if flip:
            phase=float(np.clip((r.steps-240)/1350,0.,1.))
            opening=float(np.clip(r.steps/400,0.,1.))
            r.target[self.arm]=self.arm_start+phase*(self.goal_arm-self.arm_start)
            r.target[self.c.handq['r']]=self.right_grip+opening*(self.open_grip-self.right_grip)
            self.mission.strength['r']=max(0.,2.*(1.-opening)+.45*action[8]*(1.-opening))
            self.mission.weight['r']=.46*(1.-opening)
            self.mission.weight['l']=.92-self.mission.weight['r']
        else:
            self.mission.strength['r']=2.+.45*action[8]
        r.target[self.arm]+=.035*action[:7]
        self.mission.strength['l']=2.+.45*action[7]
        if self.probe_goal is not None:
            ids=self.c.armq['l']
            r.target[ids]=self.base_target[ids]+min(1.,r.steps/500.)*(self.probe_goal-self.base_target[ids])

    def plan(self):
        self.plan_checks+=1
        if self.rule_reference:return self.reference_plan()
        if not flip:
            return self.mission.stroke_path(case['face'],sign=='+')
        start,rot=self.mission.cube_pose()
        initial=Rotation.from_matrix(rot)
        wrist,wrot=self.mission.wrist('l')
        relative=initial.inv().apply(wrist-start)
        rel_rot=initial.inv()*Rotation.from_matrix(wrot)
        arc=(self.carry_rot*initial.inv()).as_rotvec()
        def pose(t):
            return start+(self.carry_center-start)*t,Rotation.from_rotvec(arc*t)*initial
        def goals(t):
            pos,rotation=pose(t)
            return {'l':(pos+rotation.apply(relative),(rotation*rel_rot).as_matrix())}
        def object_goal(t):
            pos,rotation=pose(t)
            return pos,rotation.as_matrix()
        closed=self.mission.closed['r']
        self.mission.closed['r']=False
        try: return self.mission.plan(goals,['l'],object_goal=object_goal,samples=41)
        finally: self.mission.closed['r']=closed

    def step(self,action):
        prior_stable = self.stable
        alpha = case['action_filter_alpha']
        self.applied_action = (alpha*case['action_amplitude']*np.asarray(action)+(1.-alpha)*self.applied_action).astype(np.float32)
        action = self.applied_action
        self.dense_terms={}
        reason=None
        bridge_pass=False
        old=self.run.steps
        self.action_cost+=float(np.square(action).mean())
        self.action_count+=1
        for _ in range(stride//10):
            if stopped():reason='stop_requested';break
            self.phase_target(action)
            try:self.mission.advance(10)
            except (RuntimeError,ns['ExperimentStop']) as err:
                reason=str(err);break
            self.pads,self.right_contact=self.run.contacts()
            grid=self.run.cube.decode(self.d)[0]
            if grid is not None and grid!=self.expected:
                reason='unintended_grid_change';break
            dx,dr,e,retreat=self.measures()
            healthy=min(self.pads[:2])>=.5 and dx<=3. and dr<=3. and self.run.speed_ratio<=.05 and grid==self.expected
            ready=(not self.right_contact and retreat>=20.) if flip else (min(self.pads[2:])>=.5 and e<=.12)
            if self.stable and not (healthy and ready):
                failed = dict(left_contact=min(self.pads[:2]) < .5,
                              right_contact=self.right_contact if flip else min(self.pads[2:]) < .5,
                              position=dx > 3., angle=dr > 3., joint_speed=self.run.speed_ratio > .05,
                              wrist=retreat < 20. if flip else e > .12, grid=grid != self.expected)
                for name, condition in failed.items():
                    if condition:
                        self.gate_resets[name] = self.gate_resets.get(name, 0) + 1
            self.stable=self.stable+10 if healthy and ready else 0
            self.longest_stable = max(self.longest_stable, self.stable)
            observe_dense(self)
            if self.stable>=100 and self.run.steps-self.last_plan_step>=200:
                self.last_plan_step=self.run.steps
                try:
                    self.last_plan=self.plan()
                    self.geometry=1.
                    bridge_pass=True;reason='entry_passed';break
                except ns['PlanningFailure'] as ex:
                    self.safe_reason=str(ex)
                    self.geometry=reward.score_geometry(self.safe_reason)
        spent=self.run.steps-old
        self.physical+=spent
        if reason is None and self.run.steps>=self.horizon:reason='timeout'
        dx,dr,e,retreat=self.measures()
        entered_at=self.run.steps
        obs=self.obs()
        dense_end=sample(self,entered_at)
        final_reason=reason
        tail_error=None
        tail_start=self.run.steps
        full=None
        audited=bridge_pass and (not self.is_training or self.audit_rng.random()<cfg['audit_fraction'])
        if audited and not stopped():
            full=False
            try:
                if flip:
                    with fixed_fast_01(self.mission,cfg['fast01_parameters']):
                        self.execute_tail()
                else:
                    self.execute_tail()
                full=True
            except (RuntimeError,ValueError,ns['PlanningFailure'],ns['ExperimentStop']) as err:
                tail_error=str(err)
                final_reason=tail_error
        tail=self.run.steps-tail_start
        self.tail_physical+=tail
        interrupted=stopped() or final_reason=='stop_requested'
        unsafe=any(key in (final_reason or '') for key in ('native_joint_limit','robot_penetration','workspace','unintended_grid_change'))
        actual=self.run.cube.decode(self.d)[0]
        allowed={None,self.expected}
        if bridge_pass and not flip:
            token=case['face']+('' if sign=='+' else "'")
            allowed.add(ns['stickers'](self.meta['chest_history']+' '+token))
        if actual not in allowed:
            unsafe=True
        term='unsafe' if unsafe else 'passed' if (bridge_pass if self.is_training else full) else 'failed' if reason is not None else None
        values={**self.dense_terms,
                **dense.terminal_terms(term,entered_at/self.horizon,self.action_cost/self.action_count,
                     dense.Measurements(**{name:dense_end[name] for name in dense.Measurements.__annotations__}))}
        values['stability_progress'] = dense.stability_progress(prior_stable,self.stable,reason is not None)
        if interrupted:
            values={name:0. for name in values}
        return obs,sum(values.values()),reason is not None or interrupted,False,dict(reason=reason,bridge_pass=bridge_pass,
            full_skill_pass=full,tail_audited=audited,unsafe=unsafe,tail_error=tail_error,tail_physics=tail,time_ms=entered_at,physical=spent,
            peak_speed=self.run.peak_speed,peak_penetration_mm=self.run.peak_penetration*1000.,
            position_mm=dx,rotation_deg=dr,wrist_error_rad=e,stable_ms=self.stable,retreat_mm=retreat,
            plan_error=self.safe_reason,terms=values,terminal_label=None if interrupted else term,
            nominal_angle_deg=dense_end['angle_deg'],nominal_position_mm=dense_end['position_mm'],
            layer_alignment_deg=dense_end['layer_alignment_deg'],longest_stable_ms=self.longest_stable,
            gate_resets=dict(self.gate_resets))

    def execute_tail(self):
        """Use the current integrated state directly after the entry gate."""
        if not flip:
            token=case['face']+('' if sign=='+' else "'")
            fn=self.mission.stroke_path
            self.mission.stroke_path=lambda *_args,**_kwargs:self.last_plan
            try:
                self.mission.quarter(case['face'],sign=='+')
                self.run.stable(ns['stickers'](self.mission.history))
            finally: self.mission.stroke_path=fn
            return 'quarter'
        start,rot=self.mission.cube_pose()
        initial=Rotation.from_matrix(rot)
        arc=(self.carry_rot*initial.inv()).as_rotvec()
        self.mission.closed['r']=False
        self.mission.strength['l']=4.
        self.mission.weight.update(l=.92,r=0.)
        self.mission.execute(self.last_plan,['l'],seconds=5.)
        self.run.stable(self.expected,'left')
        world=initial.apply(NORMALS[FACES.index(case['face'])])
        face=FACES[int(np.argmax(NORMALS@self.carry_rot.inv().apply(world)))]
        self.mission.station=self.mission.frame(face)
        self.mission.right_face=face
        self.mission.right_spin=self.mission.approach('r',face,(180.,90.,0.,270.))
        self.mission.regrip_left(face)
        self.run.stable(self.expected)
        pos,rot=self.mission.cube_pose()
        if np.linalg.norm(pos-self.carry_center)>.003 or (self.carry_rot*Rotation.from_matrix(rot).inv()).magnitude()>np.deg2rad(3):
            raise ns['ExperimentStop']('relative flip target missed after regrasp')
        return 'flip'

def sample(test, elapsed):
    data=test.d
    pos_error,rot_error=test.nominal_error()
    left,right=map(float,(min(test.pads[:2]),min(test.pads[2:])))
    left_gap=max(0., .5-left)/.5
    if flip:
        right_gap=0. if elapsed<400 else max(
            min(1.,sum(test.pads[2:])/2.),float(test.right_contact))
        contact=(left_gap+right_gap)*.5
    else:
        contact=max(left_gap,max(0., .5-right)/.5)
    vel=np.zeros(6)
    mujoco.mj_objectVelocity(test.m,data,mujoco.mjtObj.mjOBJ_BODY,test.run.cube.root,vel,0)
    motion=max(np.linalg.norm(vel[3:])/.03,np.linalg.norm(vel[:3])/.15,
               0.)
    grid,layer=test.run.cube.decode(data)
    return dict(ms=int(elapsed),
        angle_deg=float(np.linalg.norm(rot_error)*180/np.pi),
        position_mm=float(np.linalg.norm(pos_error)*1000),
        contact_deficit=float(contact),motion_error=float(motion),path_error=test.dense_path,
        left_pad_n=left,right_pad_n=right,stable_ms=test.stable,
        linear_mps=float(np.linalg.norm(vel[3:])),angular_radps=float(np.linalg.norm(vel[:3])),
        layer_alignment_deg=float(layer),grid_valid=grid==test.expected)


def early_probe(test):
    try:
        test.plan()
        score,reason=0.,None
    except ns['PlanningFailure'] as err:
        reason=str(err)
        score=1.-reward.score_geometry(reason)
    test.dense_path=score
    test.probes.append(dict(ms=test.run.steps,path_error=score,reason=reason))


def observe_dense(test):
    tick=test.run.steps
    raw=sample(test,tick)
    m=dense.Measurements(**{field:raw[field] for field in dense.Measurements.__annotations__})
    _,_,wrist,retreat = test.measures()
    phase_tick = tick-test.control_start
    terms = {}
    if phase_tick>0:
        active=dense.flip_terms if flip else dense.entry_terms
        terms=active(m,10,test.horizon-test.control_start,phase_tick,test.run.speed_ratio,
                     retreat if flip else wrist,test.stable)
    for name,value in terms.items():
        test.dense_terms[name]=test.dense_terms.get(name,0.)+value
    if tick in (40,80,100,200,400,800,1600,3000,6000,12000,14000):
        test.timeline[tick]=raw

test=Bridge(out/'eval_native')
history=[]

def evaluate(model, mode, variant=None, tail=True):
    phys=test.physical
    obs,_=test.reset(options={'nominal':True,'variant':variant})
    if mode.startswith('left_') and not test.enable_left_probe(1. if mode=='left_plus' else -1.):
        return dict(mode=mode,variant=variant,reason='probe_left_ik_unavailable',bridge_pass=False,full_skill_pass=False)
    totals={}
    start_tail=test.tail_physical
    done=False
    info=dict(reason='stop_requested',bridge_pass=False,full_skill_pass=False)
    discount=1.
    discounted=0.
    while not done and not stopped():
        if mode=='actor':action=model.predict(obs,deterministic=True)[0]
        elif mode=='zero' or mode.startswith('left_'):action=np.zeros(9,dtype=np.float32)
        else:
            direction=1 if mode=='toward' else -1
            action=np.r_[direction*np.clip((test.goal_arm-test.d.qpos[test.arm])/.035,-1.,1.),
                         .25*direction,(-.25 if flip else .25)*direction].astype(np.float32)
        obs,scalar,done,_,info=test.step(action)
        discounted+=discount*scalar
        discount*=reward.GAMMA
        for name,value in info['terms'].items():totals[name]=totals.get(name,0.)+value
    return dict(info,mode=mode,variant=variant,reward_terms=totals,reward=sum(totals.values()),
                discounted_reward=discounted,bridge_physics=test.physical-phys,
                tail_physics=test.tail_physical-start_tail,same_time=list(test.timeline.values()))

if audit_only:
    rows=[]
    probes=['zero','toward','away']
    if case['edge']=='05_to_01' and sign=='+':
        probes.extend(['left_plus','left_minus'])
    for mode in probes:
        if stopped():break
        rows.append(evaluate(None,mode))
        write('reward_direction.json',rows)
        write('status.json',dict(state='audit_running',cases_done=len(rows),physics=test.physical,tail_physics=test.tail_physical))
    if test.source_info and not stopped():
        rows.append(evaluate(None,'zero',variant=0))
        write('reward_direction.json',rows)
    write('status.json',dict(state='audit_stopped' if stopped() else 'audit_complete',
        cases_done=len(rows),physics=test.physical,tail_physics=test.tail_physical,decisions=0,
        wall_seconds=time.monotonic()-start))
    raise SystemExit(0)

train=Bridge(out/'train_native')
model=PPO('MlpPolicy',train,device='cuda',seed=case['seed'],verbose=0,n_steps=250,batch_size=125,n_epochs=4,
          learning_rate=3e-4,gamma=dense.GAMMA,gae_lambda=.98,policy_kwargs=dict(log_std_init=-.8))
if case.get('resume_model'):
    model=PPO.load(case['resume_model'],env=train,device='cuda')
else:
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
prior_optimized = case['prior_optimized_decisions']
prior_updates = model._n_updates
class Record(BaseCallback):
    def __init__(self):
        super().__init__()
        self.training_episodes = 0
        self.training_success = 0
        self.training_entries = 0
        self.audit_failed = 0
        self.training_tail_episodes = 0
        self.training_gate_resets = {}
        self.training_longest_stable_ms = 0

    def status(self,name):
        write('status.json',dict(state=name,decisions=self.model.num_timesteps,
            cumulative_optimized_decisions=prior_optimized+((self.model._n_updates-prior_updates)//self.model.n_epochs)*self.model.n_steps,
            prior_billed_decisions=case['prior_billed_decisions'],
            ppo_rollouts=(self.model._n_updates-prior_updates)//self.model.n_epochs,
            train_physics=train.physical,train_tail_physics=train.tail_physical,evaluation_physics=test.physical,evaluation_tail_physics=test.tail_physical,wall_seconds=time.monotonic()-start,
            evaluations=history,training_episodes=self.training_episodes,
            training_entries=self.training_entries,audit_failed=self.audit_failed,
            training_success=self.training_success,training_tail_episodes=self.training_tail_episodes,
            training_gate_resets=self.training_gate_resets,
            training_longest_stable_ms=self.training_longest_stable_ms))
    def assess(self):
        count=prior_optimized+self.model.num_timesteps
        rows=[evaluate(self.model,'actor',tail=True)]
        for index in range(len(test.source_info)):
            if stopped():return
            rows.append(evaluate(self.model,'actor',variant=index,tail=True))
        if stopped():return
        quality=(not any(bool(r.get('unsafe')) for r in rows),sum(r['full_skill_pass'] is True for r in rows),
                 -sum(r.get('time_ms',0) for r in rows if r['full_skill_pass'] is True))
        if getattr(self,'best_quality',None) is None or quality>self.best_quality:
            self.best_quality=quality
            self.model.save(str(out/'best'))
        if any(r.get('unsafe') for r in rows):
            write('stop_requested.json',dict(reason='evaluation_native_safety_violation'))
        history.append(dict(decisions=count,rows=rows))
        self.model.save(str(out/f'policy_{count:06d}'))
        self.status('running')
    def _on_training_start(self):
        self.status('initial_evaluation')
    def _on_rollout_start(self):
        if not stopped() and (prior_optimized+self.num_timesteps)%cfg['eval_every']==0:self.assess()
    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos'], strict=True):
            if done and info.get('terminal_label') is not None:
                self.training_episodes += 1
                self.training_entries += int(info['bridge_pass'])
                self.training_success += info['full_skill_pass'] is True
                self.audit_failed += info['tail_audited'] and info['full_skill_pass'] is False
                if info['tail_audited']:
                    with (out/'tail_audits.jsonl').open('a') as f:
                        f.write(audit_record(info,self.num_timesteps)+'\n')
                    if info['unsafe']:
                        write('stop_requested.json',dict(reason='audited_tail_native_safety_violation'))
                self.training_tail_episodes += int(info['tail_audited'])
                self.training_longest_stable_ms = max(self.training_longest_stable_ms,info['longest_stable_ms'])
                for name,count in info['gate_resets'].items():
                    self.training_gate_resets[name] = self.training_gate_resets.get(name,0) + count
        if self.num_timesteps in (1,8,16,32) or self.num_timesteps%64==0:self.status('running')
        return not stopped()

record=Record()
failure=None
try:
    model.learn(total_timesteps=case['remaining_decisions'],callback=record)
    if not stopped():record.assess()
except Exception as error:
    if not stopped():
        failure=error
        write('failure.json',dict(type=type(error).__name__,error=str(error),decisions=model.num_timesteps))
finally:
    model.save(str(out/'latest'))
    record.status('failed' if failure else 'stopped' if stopped() else 'long_complete')
if failure:
    raise failure
