"""Six signed short trials with an added left-wrist action channel."""
from pathlib import Path
import sys
import time
import json

import gymnasium as gym
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from stable_baselines3 import PPO

here=Path(__file__).resolve().parent
registration=json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0,registration['core_parent'])
namespace={'__file__':str(here/'bridge_core.py')}
exec(compile((here/'bridge_core.py').read_text(),namespace['__file__'],'exec'),namespace)
Bridge=namespace['Bridge']
case=namespace['case']
out=namespace['out']
flip=namespace['flip']
stopped=namespace['stopped']
write=namespace['write']
ns=namespace['ns']
setup=namespace['setup']
fixed_fast_01=namespace['fixed_fast_01']
ExperimentStop=ns['ExperimentStop']


class BimanualBridge(Bridge):
    def __init__(self, output):
        super().__init__(output)
        self.action_space=gym.spaces.Box(-1.,1.,shape=(15,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=(73,),dtype=np.float32)
        self.left=np.zeros(6,dtype=np.float32)
        self.last_joint_delta=np.zeros(7)
        self.pending_prefix=False
        self.left_peak=0.
        self.left_xyz_peak=0.
        self.left_rot_peak=0.
        self.actual_physics=0
        delegate=self.mission.ctx.advance
        def counted(ticks):
            before=self.run.steps
            try:
                if self.actual_physics+ticks>registration['budget']['physics_per_group']:
                    raise ExperimentStop('short_physics_budget')
                delegate(ticks)
            finally:
                self.actual_physics+=self.run.steps-before
        self.mission.ctx.advance=counted

    def reset(self,**kwargs):
        reference=self.rule_reference
        self.rule_reference=False
        self.pending_prefix=False
        self.left.fill(0.)
        self.last_joint_delta.fill(0.)
        self.left_peak=self.left_xyz_peak=self.left_rot_peak=0.
        try:
            super().reset(**kwargs)
        finally:
            self.rule_reference=reference
        if reference:
            self.control_start=0
            self.horizon=6120
            self.pending_prefix=True
        xyz,rot=self.mission.wrist('l')
        cube,frame=self.mission.cube_pose()
        self.initial_left_xyz=frame.T@(xyz-cube)
        self.initial_left_rot=frame.T@rot
        return self.obs(),{}

    def obs(self):
        return np.r_[super().obs(),self.d.qpos[self.c.armq['l']],self.left].astype(np.float32)

    def relative_motion(self):
        xyz,rot=self.mission.wrist('l')
        cube,frame=self.mission.cube_pose()
        return float(np.linalg.norm(frame.T@(xyz-cube)-self.initial_left_xyz)*1000),float(np.rad2deg(
            Rotation.from_matrix(frame.T@rot@self.initial_left_rot.T).magnitude()))

    def left_joint_residual(self):
        if not np.any(self.left):
            return np.zeros(7)
        _,frame=self.mission.cube_pose()
        ids=self.m.jnt_dofadr[self.c.armj['l']]
        jac_xyz=np.zeros((3,self.m.nv))
        jac_rot=np.zeros_like(jac_xyz)
        mujoco.mj_jacBody(self.m,self.d,jac_xyz,jac_rot,self.m.body('l_wrist').id)
        jac=np.vstack((jac_xyz[:,ids],.1*jac_rot[:,ids]))
        target=np.r_[.004*(frame@self.left[:3]), .1*np.deg2rad(3.)*(frame@self.left[3:])]
        delta=jac.T@np.linalg.solve(jac@jac.T+1.e-4*np.eye(6),target)
        return np.clip(delta,-.05,.05)

    def phase_target(self,action):
        super().phase_target(action)
        if self.pending_prefix or self.run.steps<=self.control_start or not hasattr(self,'initial_left_xyz'):
            return
        self.left_peak=max(self.left_peak,float(np.max(np.abs(self.last_joint_delta))))
        ids=self.c.armq['l']
        low,high=self.c.qbounds(ids)
        if np.any(self.last_joint_delta):
            self.run.target[ids]=np.clip(self.run.target[ids]+self.last_joint_delta,low,high)

    def prefix(self):
        prefix,self.reference_plan=setup(self,registration,stopped,fixed_fast_01)
        original=self.mission.grasp_goal
        def goal(side,face,spin):
            xyz,rot=original(side,face,spin)
            if side!='l' or not np.any(self.left):
                return xyz,rot
            _,frame=self.mission.cube_pose()
            adjustment=Rotation.from_rotvec(np.deg2rad(3.)*(frame@self.left[3:])).as_matrix()
            return xyz+.004*(frame@self.left[:3]),adjustment@rot
        self.mission.grasp_goal=goal
        try:
            prefix()
        finally:
            self.mission.grasp_goal=original
        self.physical+=self.run.steps
        self.control_start=self.run.steps
        self.horizon=self.control_start+1600
        self.base_target=self.run.target.copy()
        self.goal_arm=self.base_target[self.arm].copy()
        self.pads,self.right_contact=self.run.contacts()

    def step(self,action):
        if len(action)==9:
            # Native profile pre-roll passes the original zero action.
            return super().step(action)
        self.left=.55*self.left+.45*np.asarray(action[9:],dtype=np.float32)
        if self.pending_prefix:
            self.pending_prefix=False
            try:
                self.prefix()
            except (RuntimeError,ValueError) as exc:
                message=str(exc)
                self.pads,self.right_contact=self.run.contacts()
                unsafe=any(item in message for item in ('native_joint_limit','robot_penetration','workspace','unintended_grid_change'))
                term=None if stopped() else 'unsafe' if unsafe else 'failed'
                val=0. if term is None else -4. if unsafe else -2.
                xyz,rot=self.relative_motion()
                return self.obs(),val,True,False,dict(reason=message,plan_error=message,terms={'completion':val},
                    bridge_pass=False,full_skill_pass=False,tail_audited=False,unsafe=unsafe,
                    time_ms=self.run.steps,tail_physics=0,terminal_label=term,longest_stable_ms=0,
                    left_actual_xyz_mm=xyz,left_actual_rotation_deg=rot,left_cmd_peak=float(np.max(np.abs(self.left))))
        self.last_joint_delta=self.left_joint_residual()
        obs,value,done,truncated,info=super().step(action[:9])
        xyz,rot=self.relative_motion()
        self.left_xyz_peak=max(self.left_xyz_peak,xyz)
        self.left_rot_peak=max(self.left_rot_peak,rot)
        info.update(left_q_residual_peak_rad=self.left_peak,left_actual_xyz_mm=self.left_xyz_peak,
                    left_actual_rotation_deg=self.left_rot_peak,left_cmd_peak=float(np.max(np.abs(self.left))))
        return obs,value,done,truncated,info


test=BimanualBridge(out/'eval_native')
train=BimanualBridge(out/'train_native')
namespace['test']=test
evaluate=namespace['evaluate']

if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    raise RuntimeError('Expected one assigned CUDA GPU')
torch.cuda.set_per_process_memory_fraction(.003,device=0)
previous=case['warm_start']
model=PPO.load(previous['checkpoint'],env=train,device='cuda:0',n_steps=250,batch_size=125)
assert model.action_space.shape==(15,) and model.observation_space.shape==(73,)
assert next(model.policy.parameters()).is_cuda
model.num_timesteps=0
prior_optimizer_epochs=model._n_updates

history=[]
started=time.monotonic()
phase='starting'
failure=None

def status(name):
    complete=((model._n_updates-prior_optimizer_epochs)//model.n_epochs)*model.n_steps
    write('status.json',dict(state=name,phase=phase,device=str(next(model.policy.parameters()).device),
         gpu=registration['gpu_uuid'],decisions=model.num_timesteps,
         optimized_decisions=complete,cumulative_optimized_decisions=previous['optimized']+complete,
         previous=previous,train_physics=train.actual_physics,eval_physics=test.actual_physics,
         wall_seconds=time.monotonic()-started,checkpoints=history))

def check():
    rows=[]
    for variant in [None]+list(range(len(test.source_info))):
        if stopped():
            return
        rows.append(evaluate(model,'actor',variant=variant,tail=True))
    if stopped():
        return
    if len(rows)!=1+len(test.source_info):
        raise RuntimeError('Incomplete deterministic assessment')
    history.append(dict(decisions=model.num_timesteps,rows=rows))
    model.save(str(out/f'policy_{model.num_timesteps:06d}'))
    if any(r.get('unsafe') for r in rows):
        write('stop_requested.json',dict(reason='evaluation_native_safety_violation'))
    status('running')

from stable_baselines3.common.callbacks import BaseCallback
class Record(BaseCallback):
    def _on_rollout_start(self):
        if stopped():
            return
        count=self.model.num_timesteps
        if count%1000==0:
            self.model.save(str(out/'latest'))
        status('running')

    def _on_step(self):
        if self.num_timesteps in (1,16,64) or self.num_timesteps%128==0:
            status('running')
        return not stopped()

try:
    phase='training'
    status('running')
    for _ in range(case['remaining_decisions']//registration['eval_every']):
        if stopped():
            break
        model.learn(total_timesteps=registration['eval_every'],reset_num_timesteps=False,callback=Record())
        if stopped():
            break
        phase='deterministic_evaluation'
        status('running')
        check()
        phase='training'
except Exception as exc:
    if not stopped():
        failure=exc
        write('failure.json',dict(error=str(exc),type=type(exc).__name__,decisions=model.num_timesteps))
finally:
    model.save(str(out/'latest'))
    status('failed' if failure else 'stopped' if stopped() else 'long_complete')
if failure:
    raise failure
