"""Bounded profiles for the handover after the first L quarter."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    opening_delay: float
    unload_duration: float
    opening_scale: float
    receiving_pinch: float


PROFILES = {
    'reference': Profile(.20, .30, 1., 4.5),
    'guarded': Profile(.14, .26, .90, 4.55),
    'early_open': Profile(.10, .25, .90, 4.55),
    'short_ramp': Profile(.14, .24, .85, 4.65),
    'firmer_receive': Profile(.14, .28, .90, 4.80),
}


def features(pads, pose):
    """Fixed scaling for the live, receiving-hand-relative measurements."""
    return np.array([
        *(np.clip(np.asarray(pads).ravel(), 0., 12.) / 6.),
        min(pose['position_m'] / .003, 2.),
        min(pose['angle_deg'] / 3., 2.),
        min(pose['linear_mps'] / .03, 2.),
        min(pose['angular_radps'] / .15, 2.),
        1.,
    ])


def select_profile(config, observation):
    mode = config['mode']
    if mode == 'fixed':
        name = config['profile']
        return name, None
    if mode != 'policy':
        raise ValueError(f'Unknown release-48 controller mode {mode}')
    names = config['actions']
    weights = np.asarray(config['weights'], dtype=float)
    if not names or len(set(names)) != len(names) or not set(names) <= PROFILES.keys():
        raise ValueError('Release-48 policy actions must be registered profiles')
    if weights.shape != (len(names), len(observation)) or not np.isfinite(weights).all():
        raise ValueError('Release-48 policy weights invalid')
    scores = weights @ observation
    return names[int(np.argmax(scores))], scores.tolist()
