"""Retime the measured skill with the same collision-checked joint path."""
import numpy as np
from math import ceil,pi,sin


def install(mission, cfg):
    native_hold=mission.hold
    speed=cfg['speed_fraction']
    minimum_scale=cfg['minimum_scale']
    hold_scale=cfg['hold_scale']

    def smooth(t):
        return t*t*t*(10+t*(-15+6*t))

    # Smooth raised-cosine ramps with a constant-rate midsection.
    ramp=cfg['arm_ramp_fraction']
    peak=1./(1.-ramp)

    def arm_progress(t):
        if t>=1.-ramp:
            return 1.-arm_progress(1.-t)
        if t<=ramp:
            return .5*(t-ramp/pi*sin(pi*t/ramp))*peak
        return (t-.5*ramp)*peak

    def rate_for(ids):
        index=[int(np.flatnonzero(mission.c.actq==j)[0]) for j in ids]
        return mission.c.rate[index]*speed

    def execute(path,moving,seconds=3.,center_goal=None,free=False):
        ids=np.concatenate([mission.c.armq[s] for s in moving])
        dist=np.max(np.abs(np.diff(path,axis=0))/rate_for(ids),axis=1)
        # Include nominal progress in this metric so Cartesian timing stays
        # defined if several consecutive IK nodes share joint positions.
        u=np.r_[0.,np.cumsum(dist+1.e-8)]
        progress=np.linspace(0,1,len(path))
        duration=max(minimum_scale*seconds,peak*u[-1])
        blocks=max(1,ceil(duration/.02))
        mission.ctx.events.append(dict(t=float(mission.d.time),kind='retimed motor trajectory',
            hands=moving,free=free,duration=.02*blocks,nodes=len(path)))
        for i in range(blocks):
            along=arm_progress((i+1)/blocks)*u[-1]
            mission.target[ids]=[np.interp(along,u,axis) for axis in path.T]
            if center_goal is not None:mission.ctx.workspace_center(center_goal(np.interp(along,u,progress)))
            mission.advance()
        native_hold(cfg['arm_settle_s'])

    def fingers(side,goal,seconds=1.):
        ids=mission.c.handq[side]
        start=mission.target[ids].copy()
        trip=float(np.max(np.abs(goal-start)/rate_for(ids)))
        blocks=max(1,ceil(max(minimum_scale*seconds,1.875*trip)/.02))
        mission.ctx.events.append(dict(t=float(mission.d.time),kind='retimed fingers',hands=[side],duration=.02*blocks))
        for i in range(blocks):
            mission.target[ids]=start+(goal-start)*smooth((i+1)/blocks)
            mission.advance()
        native_hold(cfg['finger_settle_s'])

    def hold(seconds):
        native_hold(max(.02,seconds*hold_scale))

    mission.execute=execute
    mission.finger_move=fingers
    mission.hold=hold
