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
import importlib.util
spec=importlib.util.spec_from_file_location('dense_physical_reward',Path(__file__).with_name('reward.py'))
dense=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=dense
spec.loader.exec_module(dense)
sys.path.insert(0,str(Path(cfg_path := sys.argv[1]).parent))
old_reward_path=Path(json.loads(Path(cfg_path).read_text())['old_reward'])
spec=importlib.util.spec_from_file_location('legacy_physical_reward',old_reward_path)
reward=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)

cfg = json.loads(Path(sys.argv[1]).read_text())
key = sys.argv[2]
case = cfg['cases'][key]
out = Path(cfg['output'])/key
out.mkdir(exist_ok=False)
start = time.monotonic()
for path, sha in cfg['identity'].items():
    with open(path,'rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
            raise RuntimeError(f'Input identity mismatch: {path}')
audit_only=cfg['mode']=='audit'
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

def write(name, value):
    path=out/name
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)

class Bridge(gym.Env):
    def __init__(self, output):
        self.output=output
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
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=(36,),dtype=np.float32)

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
        self.process=reward.ProcessCredit(case['edge'],self.process_values())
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
        return np.r_[q,self.goal_arm-q,velocities*.2,np.minimum(q-lo,hi-q),
            self.pads/5.,[dx/3.,dr/3.,min(self.run.steps/self.horizon,1.),retreat/25.]].astype(np.float32)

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
        before=self.potential()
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
            self.stable=self.stable+10 if healthy and ready else 0
            advance_dense_audit(self)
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
        stage_values=self.process_values()
        final_reason=reason
        tail_error=None
        tail_start=self.run.steps
        full=False
        if bridge_pass and not stopped() and cfg.get('execute_full_next_skill',True):
            try:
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
        term='passed' if full else 'unsafe' if unsafe else 'failed' if reason is not None else None
        if bridge_pass and not cfg.get('execute_full_next_skill',True):term=None
        values=reward.terms(before,self.potential(),term,entered_at/self.horizon,self.action_cost/self.action_count,
                            self.geometry if reason=='timeout' else 0.)
        if not unsafe:
            values.update(self.process.update(stage_values))
        if interrupted:
            values={name:0. for name in values}
        return obs,sum(values.values()),reason is not None or interrupted,False,dict(reason=reason,bridge_pass=bridge_pass,
            full_skill_pass=full,tail_error=tail_error,tail_physics=tail,time_ms=entered_at,physical=spent,
            position_mm=dx,rotation_deg=dr,wrist_error_rad=e,stable_ms=self.stable,retreat_mm=retreat,
            plan_error=self.safe_reason,terms=values,terminal_label=None if interrupted else term)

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
    xyz,rot=test.mission.cube_pose()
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
               test.run.speed_ratio/.05)
    grid,layer=test.run.cube.decode(data)
    return dict(ms=int(elapsed),
        angle_deg=float(Rotation.from_matrix(rot@test.nominal_rot.T).magnitude()*180/np.pi),
        position_mm=float(np.linalg.norm(xyz-test.nominal_xyz)*1000),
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


def advance_dense_audit(test):
    if test.run.steps in test.probe_ticks:
        early_probe(test)
    test.trace.append(sample(test,test.run.steps))


def command_for(test,mode):
    if mode=='zero':
        return np.zeros(9,dtype=np.float32)
    side=1 if mode=='correct' else -1
    if flip:
        j=np.clip((test.goal_arm-test.d.qpos[test.arm])/.035,-1.,1.)
        return np.r_[side*j,.25*side,-.25*side].astype(np.float32)
    pos,rot=test.mission.cube_pose()
    angular=Rotation.from_matrix(test.nominal_rot@rot.T).as_rotvec()
    dx=test.nominal_xyz-pos
    jx=np.zeros((3,test.m.nv))
    jw=np.zeros_like(jx)
    mujoco.mj_jacBody(test.m,test.d,jx,jw,test.m.body('r_wrist').id)
    indices=test.m.jnt_dofadr[test.c.armj['r']]
    jac=np.vstack([jx[:,indices],.06*jw[:,indices]])
    wanted=np.r_[np.clip(dx,-.002,.002),.06*np.clip(angular,-.025,.025)]
    j=jac.T@np.linalg.solve(jac@jac.T+.0003*np.eye(6),wanted)
    return np.r_[side*np.clip(j/.035,-.5,.5),.15*side,.15*side].astype(np.float32)


def audit(test,mode,variant):
    test.reset(options={'nominal':True,'variant':variant})
    test.trace=[]
    test.probes=[]
    test.probe_ticks={40,80,200,800}
    if test.horizon>2000:
        test.probe_ticks.add(int(test.bridge_ticks)//10*10)
    test.dense_path=None
    test.trace.append(sample(test,0))
    terms={}
    old_return=0.
    new_return=0.
    discount=1.
    result={}
    done=False
    while not done and not stopped():
        before=len(test.trace)
        _,old,done,_,result=test.step(command_for(test,mode))
        dense_terms={}
        for row in test.trace[before:]:
            measurement=dense.Measurements(**{key:row[key] for key in dense.Measurements.__annotations__})
            for name,value in dense.process_terms(case['edge'],measurement,10,test.horizon).items():
                dense_terms[name]=dense_terms.get(name,0.)+value
        if result['terminal_label']:
            dense_terms.update(dense.terminal_terms(result['terminal_label'],result['time_ms']/test.horizon,
                                                  test.action_cost/test.action_count))
        if stopped():
            break
        for name,value in dense_terms.items():terms[name]=terms.get(name,0.)+value
        old_return+=discount*old
        new_return+=discount*sum(dense_terms.values())
        discount*=dense.GAMMA
    return dict(mode=mode,variant=variant,old_discounted=old_return,new_discounted=new_return,
                dense_terms=terms,probes=test.probes,series=test.trace,result=result,horizon_ms=test.horizon)


test=Bridge(out/'eval_native')
rows=[]
for variant in (None,0):
    for mode in ('zero','correct','opposite'):
        if stopped():break
        row=audit(test,mode,variant)
        label='nominal' if variant is None else 'perturbed'
        trace_file=f'{label}_{mode}.json'
        write(trace_file,row)
        rows.append({**{key:value for key,value in row.items() if key!='series'},'trace':trace_file})
        write('status.json',dict(state='running',rows=rows,bridge_physics=test.physical,
            tail_physics=test.tail_physical,wall_seconds=time.monotonic()-start))
write('status.json',dict(state='stopped' if stopped() else 'complete',rows=rows,bridge_physics=test.physical,
    tail_physics=test.tail_physical,wall_seconds=time.monotonic()-start,ppo_steps=0))
