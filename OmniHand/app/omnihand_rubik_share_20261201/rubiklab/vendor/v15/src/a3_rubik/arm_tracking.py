"""Robot motor feedback for the smoothed, chest-height arm trajectory."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import rotation_error
from .cube import FACES, NORMALS


class ArmTracking:
    def __init__(self, source, model, data, arm_indices):
        self.model = model
        self.data = data
        self.arms = np.asarray(arm_indices)
        self.fingers = np.setdiff1d(np.arange(model.nu), self.arms.ravel())
        self.q_addr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.v_addr = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.damping = -model.actuator_biasprm[:, 2] / model.actuator_gainprm[:, 0]
        self.low, self.high = model.actuator_ctrlrange.T
        self.q = source['joint_position']
        self.v = source['joint_velocity']
        self.body = source['contact_body']
        self.pos = source['contact_pos']
        self.rot = source['contact_rot']
        self.rad = source['wrist_offset']
        self.jac = source['jacobian']
        self.loaded = source['loaded']
        self.thumb = source['thumb_advance']
        self.pinch = source['finger_pinch']
        self.right_pinch = source['right_pinch']
        self.adjust = np.zeros(model.nu)
        self.schedule = []
        count = len(self.q)
        knots = count // 10 + 1
        if self.q.shape != (count, model.nu) or self.v.shape != self.q.shape or (
            self.body.shape != (knots, 2) or self.pos.shape != (knots, 2, 3) or
            self.rot.shape != (knots, 2, 3, 3) or self.rad.shape != self.pos.shape or
            self.jac.shape != (knots, 2, 7, 6) or self.loaded.shape != self.body.shape or
            self.thumb.shape != (knots, model.nu) or self.pinch.shape != self.thumb.shape
            or self.right_pinch.shape != self.thumb.shape
        ):
            raise ValueError('inconsistent arm smoothing reference dimensions')
        if not np.isfinite(self.q).all() or not np.isfinite(self.v).all():
            raise ValueError('nonfinite arm tracking setpoint')

    def add_interval(self, cfg):
        arm_p, arm_d = cfg['arm_pd']
        finger_p, finger_d = cfg['finger_pd']
        frames = np.asarray(cfg['grasp_gains'], dtype=float)
        response = cfg['response']
        axial = np.asarray(cfg['wrist_axial_mm'], dtype=float)
        thumb = cfg['thumb_advance_mm']
        left_force, right_force = cfg['extra_pinch_n']
        values = [arm_p, arm_d, finger_p, finger_d, response, thumb, left_force, right_force]
        if (axial.shape != (2,) or frames.shape != (2, 2)
            or not np.isfinite(np.r_[values, axial, frames.ravel()]).all() or not 0 < response <= 1):
            raise ValueError('invalid arm feedback calibration')
        pg = np.full(self.model.nu, finger_p, dtype=float)
        dg = np.full(self.model.nu, finger_d, dtype=float)
        pg[self.arms], dg[self.arms] = arm_p, arm_d
        axis = NORMALS[FACES.index(cfg['axis_face'])] if cfg['axis_face'] else np.zeros(3)
        self.schedule.append((pg, dg * self.damping, frames, response, axial, axis, thumb, left_force, right_force))

    def step(self, i, phase, start, feedforward, cube_quat):
        data = self.data
        pg, vg, frames, response, axial, axis, thumb, left_force, right_force = self.schedule[phase]
        if i == start or i % 10 == 0:
            mujoco.mj_kinematics(self.model, data)
            k = min(round(i / 10), len(self.body) - 1)
            adjustment = np.zeros(self.model.nu)
            if np.any(frames) or np.any(axial):
                world_axis = Rotation.from_quat(cube_quat, scalar_first=True).apply(axis) if np.any(axial) else None
                for side, motors in enumerate(self.arms):
                    body = self.body[k, side]
                    angle = rotation_error(data.xmat[body].reshape(3, 3) @ self.rot[k, side].T)
                    error = data.xpos[body] - self.pos[k, side] + np.cross(angle, self.rad[k, side])
                    gain = frames[side, 0 if self.loaded[k, side] else 1]
                    dx = gain * error
                    if axial[side]:
                        dx = dx + world_axis * (axial[side] * .001)
                    adjustment[motors] = np.clip(self.jac[k, side] @ np.r_[dx, gain * angle], -.12, .12)
            if thumb or left_force:
                f = self.fingers
                adjustment[f] = thumb * self.thumb[k, f] + left_force * self.pinch[k, f]
            if right_force:
                f = self.fingers
                adjustment[f] += right_force * self.loaded[k, 1] * self.right_pinch[k, f]
            self.adjust += response * (adjustment - self.adjust)
        target = feedforward + pg * (self.q[i] - data.qpos[self.q_addr]) + vg * (self.v[i] - data.qvel[self.v_addr])
        target += self.adjust
        data.ctrl[:] = np.clip(target, self.low, self.high)
        mujoco.mj_step(self.model, data)
