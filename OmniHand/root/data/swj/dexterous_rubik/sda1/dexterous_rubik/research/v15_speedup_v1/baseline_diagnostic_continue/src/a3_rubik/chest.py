"""Measured grasp feedback for the fixed chest-height Rubik's cube routine."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import rotation_error
from .cube import FACES, NORMALS, SCRAMBLE, facelets, inverse, logical_cubies


class ChestMotion:
    def __init__(self, path, model, data, cube, moves):
        self.model, self.data, self.cube = model, data, cube
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
        self.arm_tracking = None
        with np.load(Path(path), allow_pickle=False) as source:
            self.meta = json.loads(str(source['metadata']))
            self.arm_indices = [[names.index(j) for j in arm] for arm in self.meta['arm_joints']]
            keys = ('command', 'center', 'cube_quat')
            if self.meta.get('controller') == 'smoothed_arms':
                from .arm_tracking import ArmTracking
                self.arm_tracking = ArmTracking(source, model, data, self.arm_indices)
            else:
                keys += ('jacobian', 'pinch', 'gravity', 'span', 'contact_body', 'wrist_offset',
                         'contact_rot', 'contact_pos', 'loaded')
            for key in keys:
                setattr(self, key, source[key])
        count = len(self.command)
        if names != self.meta['actuated_joints'] or self.command.shape != (count, model.nu):
            raise ValueError('chest trajectory does not match robot actuators')
        if model.opt.timestep != self.meta['timestep'] or not np.isfinite(self.command).all():
            raise ValueError('invalid chest motor reference or timestep')
        self.marks = {row['step']: row for row in self.meta['milestones']}
        self.phases = {step: label for step, label in self.meta['phases']}
        intervals = self.meta['intervals']
        self.frame_tracking = {}
        self.approaches = {}
        ref_start = step_start = 0
        for interval in intervals:
            first, last = interval['reference']
            elapsed = interval['end'] - step_start
            if first != ref_start or last <= first or elapsed < last - first or interval['end'] not in self.marks:
                raise ValueError('discontinuous chest motion or missing milestone')
            if self.arm_tracking is not None:
                if first != step_start or last != interval['end'] or len(self.arm_tracking.q) != count:
                    raise ValueError('arm smoothing requires a reference for each physical step')
                self.arm_tracking.add_interval(interval['feedback'])
                ref_start, step_start = last, interval['end']
                continue
            if len(interval['settings']) != 10 or not np.isfinite(interval['settings']).all():
                raise ValueError('invalid chest feedback gains')
            if 'frame_tracking' in interval:
                tracking = interval['frame_tracking']
                weights = np.asarray(tracking['weights'], dtype=float)
                offsets = np.asarray(tracking['cube_offsets_mm'], dtype=float) * .001
                if weights.shape != (2,) or offsets.shape != (2, 3) or not (
                    np.isfinite(weights).all() and np.isfinite(offsets).all()
                ):
                    raise ValueError('invalid wrist tracking calibration')
                self.frame_tracking[step_start] = weights, offsets
            if 'approach_clearance' in interval:
                clearance = interval['approach_clearance']
                hand = ('left', 'right').index(clearance['hand'])
                opening, withdrawal = clearance['opening_mm'], clearance['withdrawal_mm']
                if not np.isfinite([opening, withdrawal]).all() or min(opening, withdrawal) < 0:
                    raise ValueError('invalid pinch approach clearance')
                self.approaches[step_start] = hand, opening, withdrawal * .001
            ref_start, step_start = last, interval['end']
        if ref_start != count or len(self.center) != count + 1 or len(self.cube_quat) != count + 1:
            raise ValueError('inconsistent chest motion reference length')
        self.steps = step_start
        if moves < 10:
            self.steps = next(row['step'] for row in self.marks.values() if row.get('completed') == moves)
        self.history = SCRAMBLE
        self.solution = inverse(SCRAMBLE).split()
        self.correction = np.zeros(model.nu)
        self.interval = 0
        self.start = 0
        self.last_command = None
        self.release_offset = None

    def step(self, tick):
        model, data = self.model, self.data
        interval = self.meta['intervals'][self.interval]
        ref_start, ref_end = interval['reference']
        i = ref_start + tick - self.start
        self.reference_tick = min(i, ref_end)
        if self.arm_tracking is not None:
            self.arm_tracking.step(i, self.interval, self.start, self.command[i], self.cube_quat[i])
            return
        if i >= ref_end:
            if i == ref_end:
                self.last_command = data.ctrl.copy()
            opened = np.clip((i - ref_end - 125) / 450., 0., 1.)
            self.release_offset = self.span[self.feedback_index, 1] * opened * 2.3 + self.span[self.feedback_index, 0] * opened * .5
            command = self.last_command + self.release_offset
            data.ctrl[:] = np.clip(command, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            mujoco.mj_step(model, data)
            return
        if i % 10 == 0 or i == ref_start:
            self.feedback_index = min(round(i / 10), len(self.contact_body) - 1)
            gains = interval['settings']
            if any(gains[:9]) or self.start in self.frame_tracking or self.start in self.approaches:
                adjustment = self._grasp_feedback(i, interval)
            else:
                adjustment = 0.
            self.correction += .155 * (adjustment - self.correction)
        data.ctrl[:] = np.clip(self.command[i] + self.correction,
                               model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)

    def _grasp_feedback(self, i, interval):
        model, data = self.model, self.data
        ref_start, ref_end = interval['reference']
        mujoco.mj_kinematics(model, data)
        k = self.feedback_index
        center = self.center[i]
        measured = data.xpos[self.cube.root]
        displacement = measured - center
        ref = Rotation.from_quat(np.roll(self.cube_quat[i], -1)).as_matrix()
        cube_angle = rotation_error(data.xmat[self.cube.root].reshape(3, 3) @ ref.T)
        hold, free, force, twist, left, right, gravity, ls, rs, late = interval['settings']
        face = interval['face']
        axis = ref @ NORMALS[FACES.index(face)] if face else ref[:, 2]
        tracking = self.frame_tracking.get(self.start)
        if tracking is not None:
            # Track the cube while leaving rotation about the working axis to the fingertips.
            frame_angle = cube_angle - axis * (cube_angle @ axis) if face else cube_angle
            weights, offsets = tracking
        approach = self.approaches.get(self.start)
        if approach is not None:
            incoming, opening, withdrawal = approach
            fraction = (i - ref_start) / (ref_end - ref_start)
            rise = np.clip(fraction / .20, 0., 1.)
            fall = np.clip((fraction - .64) / .32, 0., 1.)
            clearance = rise * rise * (3. - 2. * rise) * (1. - fall * fall * (3. - 2. * fall))
        progress = min(1., (i - ref_start) / max(180., .65 * (ref_end - ref_start))) if face else 1.
        adjust = np.zeros(model.nu)
        for hand, arm in enumerate(self.arm_indices):
            loaded = self.loaded[k, hand]
            radius = self.wrist_offset[k, hand]
            if loaded:
                body = self.contact_body[k, hand]
                angle = rotation_error(data.xmat[body].reshape(3, 3) @ self.contact_rot[k, hand].T)
                point = self.contact_pos[k, hand]
                position = data.xpos[body] - point + np.cross(angle, radius + center - point)
                dx, dr = -hold * position, -hold * angle
            else:
                dx, dr = free * (displacement + np.cross(cube_angle, radius)), free * cube_angle
            if tracking is not None:
                gain = weights[hand]
                dx = (1 - gain) * dx + gain * (displacement + np.cross(frame_angle, radius)) + ref @ offsets[hand]
                dr = (1 - gain) * dr + gain * frame_angle
            if approach is not None and hand == incoming:
                dx += withdrawal * clearance * radius / np.linalg.norm(radius)
                adjust += opening * clearance * self.span[k, hand]
            turn = np.radians((right if hand else left) + (twist if hand and face else 0)) * axis
            dr += turn * progress
            dx += np.cross(turn, radius) * progress
            adjust[arm] += np.clip(self.jacobian[k, hand] @ np.r_[dx, dr], -.14, .14)
            adjust += loaded * (self.pinch[k, hand] * force +
                                self.gravity[k, hand] * gravity / max(1, self.loaded[k].sum()))
            blend = np.clip(((i - ref_start) / (ref_end - ref_start) - late) / .16, 0., 1.)
            adjust += self.span[k, hand] * (rs if hand else ls) * blend
        return adjust

    def observe(self, tick, events, completed):
        mark = self.marks.get(tick)
        if mark is None:
            return
        for label in mark['checks']:
            if label.startswith('layer '):
                self.history += ' ' + label.split()[1]
            expected = facelets(logical_cubies(self.history))[0]
            actual, error = self.cube.decode(self.data)
            event = dict(t=float(self.data.time), kind=label, expected=expected,
                         actual=actual, angle_error_deg=error, passed=actual == expected)
            if 'hand' in mark:
                event['hand'] = mark['hand']
            events.append(event)
            if actual != expected:
                event['diagnostic_continued'] = True
                print(json.dumps(dict(diagnostic_alignment_failure=True, t=event['t'], kind=label, angle_error_deg=error)), flush=True)
        if mark.get('completed'):
            token = self.solution[len(completed)]
            if mark['completed'] != len(completed) + 1 or mark['move'] != token:
                raise ValueError('invalid move order in chest trajectory')
            completed.append(token)
            events.append(dict(t=float(self.data.time), kind='completed move', move=token, completed=len(completed)))
        if self.release_offset is not None:
            self.correction += self.release_offset
            self.release_offset = None
        self.start = tick
        self.interval += 1
