"""A measured rigid displacement expressed in the live cube frame."""
import numpy as np
from scipy.spatial.transform import Rotation


def relative_delta(reference_start, reference_end):
    source = np.asarray(reference_start['cube_world_rotation'])
    target = np.asarray(reference_end['cube_world_rotation'])
    displacement = (np.asarray(reference_end['cube_center_m']) -
                    np.asarray(reference_start['cube_center_m']))
    return source.T @ displacement, source.T @ target


def signed_goal(position, orientation, plus, sign):
    shift, rotation = plus
    if sign == '-':
        rotation = rotation.T
        shift = -rotation @ shift
    elif sign != '+':
        raise ValueError(f'Invalid flip direction {sign!r}')
    return (position + orientation.apply(shift),
            orientation * Rotation.from_matrix(rotation))
