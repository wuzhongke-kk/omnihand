"""Preparation only: spatial residuals around a registered fast fixed command."""
import gymnasium as gym
import numpy as np
class FastSpatialResidual(gym.ActionWrapper):
 def __init__(self,env,reference_multiplier,spatial_scale=.25):
  super().__init__(env)
  if not 0<spatial_scale<=1:raise ValueError('Invalid spatial scale')
  if float(env.specs['alpha_max'])!=float(reference_multiplier):raise ValueError('Reference must be configured and registered first')
  self.reference_multiplier=float(reference_multiplier);self.spatial_scale=float(spatial_scale)
  self.action_space=gym.spaces.Box(-1.,1.,shape=(env.action_space.shape[0]-1,),dtype=np.float32)
 def action(self,action):
  a=np.asarray(action,dtype=np.float32)
  if a.shape!=self.action_space.shape or not np.isfinite(a).all():raise ValueError('Invalid spatial action')
  if float(self.env.specs['alpha_max'])!=self.reference_multiplier:raise RuntimeError('Frozen reference changed')
  out=np.zeros(self.env.action_space.shape,dtype=np.float32);out[0]=1.;out[1:]=self.spatial_scale*np.clip(a,-1.,1.)
  return out
