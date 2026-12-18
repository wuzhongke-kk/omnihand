"""Bounded Cartesian feedback through robot joints, never cube forces."""
import numpy as np
from scipy.spatial.transform import Rotation


def limited(vector, norm):
    v=np.asarray(vector,dtype=float)
    return v*min(1.,norm/max(float(np.linalg.norm(v)),1e-12))


def wrist_delta(mode, reference_center, reference_rotation, actual_center,
                actual_rotation, reference_wrist, actual_wrist):
    if mode == 'incoming':
        delta=actual_rotation@reference_rotation.T
        translation=actual_center+delta@(reference_wrist-reference_center)-reference_wrist
        rotation=Rotation.from_matrix(delta).as_rotvec()
    elif mode == 'support':
        rotation=.8*Rotation.from_matrix(reference_rotation@actual_rotation.T).as_rotvec()
        translation=.8*(reference_center-actual_center)+np.cross(rotation,actual_wrist-actual_center)
    else:
        raise ValueError('unknown Cartesian role')
    return np.r_[limited(translation,.008),limited(rotation,np.deg2rad(5))]
