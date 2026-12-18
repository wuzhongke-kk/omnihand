"""Bounded potential shaping and physical completion reward for signed bridges."""
import re
import numpy as np

GAMMA=.995
CLEARANCE=re.compile(r',\s*(-?[\d.]+) mm')
REACH=re.compile(r'unreachable at ([\d.]+): ([\d.]+) mm / ([\d.]+) rad')


def score_geometry(message):
    if message is None:
        return 0.
    if match := CLEARANCE.search(message):
        return float(np.clip(1.+float(match[1])/5.,0.,.8))
    if match := REACH.search(message):
        fraction, mm, rad = map(float,match.groups())
        pose_quality = .30*min(.5/max(mm,1.e-6),1.)+.70*min(.025/max(rad,1.e-6),1.)
        return float(np.clip(fraction*pose_quality,0.,.8))
    return 0.


def phi(kind, dx, dr, joint_error, left_load, right_load, retreat, geometry):
    pose = (.5*np.clip(dx/3.,0.,1.)+.5*np.clip(dr/3.,0.,1.))
    left = np.clip((.5-left_load)/.5,0.,1.)
    right = np.clip((.5-right_load)/.5,0.,1.)
    if kind == '01_to_01':
        loss=.36*pose+.18*left+.12*np.clip(1.-retreat/20.,0.,1.)+.34*(1.-geometry)
    elif kind == '05_to_01':
        loss=.36*pose+.18*left+.08*np.clip(1.-retreat/20.,0.,1.)+.38*(1.-geometry)
    elif kind == '01_to_05':
        wrist=np.clip((joint_error-.025)/.15,0.,1.)
        loss=.40*pose+.25*max(left,right)+.20*wrist+.15*(1.-geometry)
    elif kind == '05_to_05':
        wrist=np.clip((joint_error-.025)/.15,0.,1.)
        loss=.40*pose+.20*max(left,right)+.17*wrist+.23*(1.-geometry)
    else:
        raise ValueError(kind)
    return -.30*float(np.clip(loss,0.,1.))


def terms(before, after, terminal, duration_fraction, effort, failure_quality=0.):
    if terminal not in (None,'passed','failed','unsafe'):
        raise ValueError(terminal)
    score={None:0.,'passed':4.,'failed':-2.,'unsafe':-4.}[terminal]
    progress=GAMMA*(after if terminal is None else 0.)-before
    # Compare speed and action cost after full physical success.
    quality=-.10*float(np.clip(duration_fraction,0.,1.))-.05*float(np.clip(effort,0.,1.)) if terminal=='passed' else 0.
    margin = .20*float(np.clip(failure_quality,0.,1.)) if terminal=='failed' else 0.
    return dict(progress=progress,completion=score,quality_cost=quality,failure_margin=margin)
