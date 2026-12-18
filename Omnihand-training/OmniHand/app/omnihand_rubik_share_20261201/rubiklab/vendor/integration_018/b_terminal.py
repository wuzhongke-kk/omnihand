"""Replay data and contact observations for the seeded B-prime terminal window."""
from pathlib import Path
import shutil

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
PLAN_ARRAYS = ('target', 'stroke', 'knots', 'native_timing_knots')
PLAN_SCALARS = ('prep_steps', 'stroke_steps', 'duration', 'native_timing_ramp', 'reference_tick')


def integration(model, data):
    values = np.empty(mujoco.mj_stateSize(model, INTEGRATION))
    mujoco.mj_getState(model, data, values, INTEGRATION)
    return values


def refresh(model, data, values):
    """Rebuild derived contact observations from the same saved integration state."""
    mujoco.mj_setState(model, data, values, INTEGRATION)
    mujoco.mj_forward(model, data)
    mujoco.mj_setState(model, data, values, INTEGRATION)


def save_checkpoint(path, arrays, free_floor):
    # The whole snapshot is capped well below the remaining diagnostic allowance.
    from io import BytesIO
    buf = BytesIO()
    np.savez_compressed(buf, **arrays)
    if buf.tell() > 96 * 1024 or shutil.disk_usage(path.parent).free - buf.tell() < free_floor:
        raise RuntimeError('B terminal checkpoint storage guard')
    path.write_bytes(buf.getbuffer())


def read_checkpoint(path):
    with np.load(Path(path), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


class BContact:
    fingers = ('L_thumb_', 'L_index_', 'R_thumb_', 'R_index_')

    def __init__(self, model, cube, links, axis, target_rotations):
        self.model = model
        self.root = cube.root
        self.links = links
        self.axis = axis
        self.target_rotations = target_rotations
        self.body_finger = {}
        self.cube_bodies = set()
        for body in range(model.nbody):
            name = model.body(body).name or ''
            for idx, prefix in enumerate(self.fingers):
                if name.startswith(prefix):
                    self.body_finger[body] = idx
            if name.startswith('cube:'):
                self.cube_bodies.add(body)

    def observe(self, data):
        loads = np.zeros(4)
        slip = np.zeros(4)
        jac_f = np.zeros((3, self.model.nv))
        jac_c = np.zeros_like(jac_f)
        force = np.zeros(6)
        for idx, contact in enumerate(data.contact):
            a, b = self.model.geom_bodyid[contact.geom]
            if a in self.cube_bodies:
                a, b = b, a
            if b not in self.cube_bodies or a not in self.body_finger:
                continue
            mujoco.mj_contactForce(self.model, data, idx, force)
            if force[0] <= 0.:
                continue
            finger = self.body_finger[a]
            loads[finger] += force[0]
            mujoco.mj_jac(self.model, data, jac_f, None, contact.pos, int(a))
            mujoco.mj_jac(self.model, data, jac_c, None, contact.pos, int(b))
            relative = (jac_f - jac_c) @ data.qvel
            tangential = contact.frame.reshape(3, 3)[1:] @ relative
            slip[finger] = max(slip[finger], np.linalg.norm(tangential))
        root = data.xmat[self.root].reshape(3, 3)
        current = root.T @ data.xmat[self.links].reshape(-1, 3, 3)
        error = Rotation.from_matrix(current @ self.target_rotations.transpose(0, 2, 1)).as_rotvec()
        # Positive means the actual layer is ahead of its target about the B axis.
        signed_deg = np.rad2deg(error @ self.axis)
        return np.r_[loads, slip, signed_deg.mean(), np.abs(signed_deg).max()]
