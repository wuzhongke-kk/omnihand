"""Candidate process reward for the 05-to-01 transition, without changing its gate."""
def supported_progress(*, valid_hold, right_pads_n, right_free_fraction,
                       retreat_mm, cube_displacement_mm):
    if not valid_hold:
        return 0., 0.
    unload = 1. - min(max(right_pads_n / 6., 0.), 1.)
    free = min(max(right_free_fraction, 0.), 1.)
    # A conservative lower bound on retreat relative to the cube.
    progress = min(max((retreat_mm - cube_displacement_mm) / 20., 0.), 1.)
    return .002 * unload + .001 * free, .012 * unload**2 * progress
