"""Score simultaneous support, release, relative retreat and pose recovery."""
from entry_reward import GAMMA

SHAPING_SCALE = 1.1


def unit(value):
    return min(1., max(0., float(value)))


def quality(*, left_load_n, supported_fraction, right_load_n, free_fraction,
            retreat_mm, cube_displacement_mm, angle_deg, stable_ms):
    support = unit(left_load_n/.5)*unit(supported_fraction)
    unload = .5 * (1. - unit(right_load_n/6.)) + .5 * unit(free_fraction)
    clearance = unit((retreat_mm-cube_displacement_mm)/20.)
    position_excess = max(0., cube_displacement_mm-3.)/3.
    angle_excess = max(0., angle_deg-3.)/3.
    pose = 1. / (1. + position_excess**2 + angle_excess**2)
    parts = dict(unload=.16*support*unload, retreat=.30*support*unload*clearance,
                 pose_recovery=.38*support*unload*clearance*pose,
                 dwell=.16*support*unit(stable_ms/100.))
    return parts


def progress_reward(old, new):
    return {name: SHAPING_SCALE*(GAMMA*new[name]-old[name]) for name in new}
