"""Bounded phase residuals; time scaling and solver state stay continuous."""
import json
from pathlib import Path
import numpy as np
import gymnasium as gym
from scipy.spatial.transform import Rotation
from environment_base import TransitBaseEnv

class StageEnv(TransitBaseEnv):
 def __init__(self,cfg,output,entry_group='training'):
  self.task=cfg['task'];self.residual_target=np.zeros(34);self.residual_velocity=np.zeros(34);self.alpha_acceleration=0.;self.accel_limit=10.;self.jerk_limit=200.;self.entry_group=entry_group;self.forced_entry=None;self.residual_action=np.zeros(cfg['action_dimension']);self.max_residual=0.
  super().__init__(cfg,output)
  self.action_space=gym.spaces.Box(-1.,1.,shape=(cfg['action_dimension'],),dtype=np.float32)
  self.robot_joint_names=[self.m.joint(int(self.m.actuator_trnid[i,0])).name for i in range(self.m.nu)]
  self.right_fingers=[i for i,n in enumerate(self.robot_joint_names) if n.startswith('R_')];self.left_fingers=[i for i,n in enumerate(self.robot_joint_names) if n.startswith('L_')]
  self.closing=self.a.q[7405]-self.a.q[6500];self.release=self.a.q[7814]-self.a.q[7405]
  self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=self._obs().shape,dtype=np.float32)
 def _obs(self):return np.r_[super()._obs(),self.residual_target,self.residual_velocity,self.alpha_acceleration,self.residual_action,min(getattr(self,'stable',0.)/.1,1.)].astype(np.float32)
 def reset(self,seed=None,options=None):
  # Let Gym seed the generator before selecting the entry. Parent reset receives the same seed.
  gym.Env.reset(self,seed=seed)
  group=self.cfg[self.entry_group+'_entries'];key=(options or {}).get('entry_id',self.forced_entry)
  if key is None:key=str(self.np_random.choice(group))
  if key!='nominal' and key not in group:raise ValueError('Entry outside registered split: '+key)
  self.snapshot=self.baseline/'entries'/f'{key}.npz';self.entry_id=key
  self.residual_target[:]=0;self.residual_velocity[:]=0;self.alpha_acceleration=0.;self.residual_action[:]=0;self.max_residual=0.;self.independent_support_s=0.
  return super().reset(seed=seed,options=options)
 def next_alpha(self,requested,previous):
  if self.task!='transit_acceleration':return float(np.clip(requested,previous-.1,previous+.1))
  wanted=np.clip((requested-previous)/.01,-self.accel_limit,self.accel_limit)
  acc=float(np.clip(wanted,self.alpha_acceleration-self.jerk_limit*.01,self.alpha_acceleration+self.jerk_limit*.01));self.alpha_acceleration=acc
  value=previous+.01*acc
  return float(min(value,requested) if requested>=previous else max(value,requested))
 def _wrist_residual(self,action):
  offset=np.r_[np.asarray(action[:3])*.002,np.asarray(action[3:6])*np.deg2rad(1)]
  k=min(round(self.phi/10),len(self.a.jac)-1)
  out=np.zeros(self.m.nu);out[self.a.arms[1]]=np.clip(self.a.jac[k,1]@offset,-.03,.03);return out
 def _finger_residual(self,out,values):
  groups=[[i for i in self.right_fingers if 'thumb' in self.robot_joint_names[i]],[i for i in self.right_fingers if 'index' in self.robot_joint_names[i]],[i for i in self.right_fingers if 'thumb' not in self.robot_joint_names[i] and 'index' not in self.robot_joint_names[i]]]
  for ids,val in zip(groups,values):
   direction=self.closing[ids];direction=direction/max(float(np.max(abs(direction),initial=0)),1e-8);out[ids]+=.05*float(val)*direction
 def step(self,action):
  act=np.clip(np.asarray(action,dtype=float),-1,1)
  if act.shape!=self.action_space.shape:raise ValueError('Action shape')
  self.residual_action[:]=act;desired=np.zeros(self.m.nu)
  if self.task=='transit_acceleration':self.accel_limit=10+5*act[1];self.jerk_limit=200+150*act[2]
  else:
   desired=self._wrist_residual(act[1:7])
   if self.task=='grasp':self._finger_residual(desired,act[7:10])
   if self.task=='handover':
    self._finger_residual(desired,[act[7]]*3)
    ids=self.left_fingers;direction=self.release[ids];direction=direction/max(float(np.max(abs(direction),initial=0)),1e-8);desired[ids]+=.05*act[8]*direction
    # A bounded advance/delay of the existing left release trajectory, without changing the global clock.
    i=min(int(self.phi),len(self.a.q)-101);shift=int(round(100*act[9]));j=max(self.start,min(i+shift,self.end-1));desired[ids]+=np.clip(self.a.q[j,ids]-self.a.q[i,ids],-.05,.05)
   # Blend residuals back to zero across the last100 reference ms; downstream controller is unchanged.
   desired*=np.clip((self.goal-self.phi)/100,0,1)
  previous=self.residual_target.copy();self.residual_target+=np.clip(desired-previous,-.002,.002);self.residual_target[:]=np.clip(self.residual_target,-.05,.05);self.residual_velocity[:]=(self.residual_target-previous)/.01;self.max_residual=max(self.max_residual,float(np.max(abs(self.residual_target))))
  obs,reward,term,trunc,info=super().step(np.array([act[0]],np.float32))
  # Base observation has already included the residual state through dynamic dispatch.
  p,R=self._relative(self.d);info.update(entry_id=self.entry_id,max_residual_joint_rad=self.max_residual,end_after_handoff_position_error_m=float(np.linalg.norm(p-self.target_p)),end_after_handoff_orientation_error_deg=float(np.linalg.norm(Rotation.from_matrix(R@self.target_R.T).as_rotvec())*180/np.pi))
  if self.task=='handover' and self.phi>=self.goal:
   f=self._contacts();self.independent_support_s=self.independent_support_s+.01 if f[0]<.1 and f[1]>.1 and self.stable>=.1 else 0.
   info['independent_support_s']=self.independent_support_s
  if self.task in ('grasp','handover') and (term or trunc):
   f=self._contacts();info['terminal_hand_contact_normal_force_n']=f.tolist()
   # Independent support must be observed after the original release, not mere earlier two-hand contact.
   if self.task=='handover':
    base_success=info['is_success'];info['support_released']=bool(f[0]<.1 and f[1]>.1 and self.independent_support_s>=.1);info['is_success']=bool(base_success and info['support_released']);reward-=40. if base_success and not info['is_success'] else 0.
    if not info['is_success'] and info['failure'] is None:info['failure']='handover_support_not_released_or_unstable' if not info['support_released'] else 'not_settled_before_handoff'
  reward-=.001*float(np.square(act).sum())
  self.last_info=info;return obs,reward,term,trunc,info
