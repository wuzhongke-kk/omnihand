"""All original regrasp/release occurrences, continuous time-zero evaluation.

No training, physical state injection or new scramble. Native speed excursions are logged under the explicitly registered diagnostic envelope.
Frozen reference contact mode selects approach/grasp; actual contact brakes
approach. End-of-interval settling consumes real physical time and budget.
"""
import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cartesian import limited


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                             default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())+'\n')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registration', required=True)
    cfg = json.loads(Path(ap.parse_args().registration).read_text())
    started = time.monotonic()
    if not cfg.get('dynamic_launch_allowed', False):
        raise RuntimeError('Prepared only: full-run resource approval not registered')
    check = subprocess.run(['python3', cfg['storage_check']], capture_output=True, text=True)
    if check.returncode or not json.loads(check.stdout)['ok']:
        raise RuntimeError('storage check failed')
    for path, expected in cfg['identity'].items():
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise RuntimeError('identity changed: '+path)
    out = Path(cfg['output'])
    out.mkdir(exist_ok=False)
    lock = open(out.parent/'all_occurrences.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, cfg['backend']+'/src')
    from a3_rubik.chest import ChestMotion
    from a3_rubik.control import Controller, rotation_error
    from a3_rubik.cube import CubeState, FACES, NORMALS, facelets, logical_cubies
    from a3_rubik.passive import install_detents

    tree = ast.parse(Path(cfg['kernel_source']).read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'TransitBaseEnv')
    fun = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_warp_step')
    ns = dict(np=np, mujoco=mujoco, Rotation=Rotation, rotation_error=rotation_error)
    exec(compile(ast.Module(body=[fun], type_ignores=[]), cfg['kernel_source'], 'exec'), ns)
    class Adapter:
        _warp_step = ns['_warp_step']
    e = Adapter()
    mujoco.set_mjcb_passive(None)
    e.m = mujoco.MjModel.from_binary_path(cfg['model'])
    e.d = mujoco.MjData(e.m)
    with np.load(cfg['initial']) as initial:
        e.d.qpos[:] = initial['qpos']
        for side in ['l', 'r']:
            for finger, point in zip(['thumb', 'index'], initial[f'{side}_contact_sites']):
                e.m.site_pos[e.m.site(f'{side}_{finger}_grip').id] = point
    c = Controller(e.m, e.d)
    e.cube = CubeState(e.m)
    e.chest = ChestMotion(cfg['motion'], e.m, e.d, e.cube, 10)
    e.a = e.chest.arm_tracking
    e.dt = e.m.opt.timestep
    assert e.dt == .001
    e.acc = np.gradient(e.a.v, e.dt, axis=0)
    e.scratch = mujoco.MjData(e.m)
    e.M = np.empty((e.m.nv, e.m.nv))
    e.residual_target = np.zeros(e.m.nu)
    e.residual_velocity = np.zeros(e.m.nu)
    e.last_feedback_interval = -1
    e.phi = 0.
    install_detents(e.m, c.cfg['passive_detent'], guide_stiffness=c.cfg['passive_axis_guide'])
    mujoco.mj_forward(e.m, e.d)
    e.d.ctrl[:] = e.d.qpos[c.actq]
    names = list(c.limits)
    joints = np.array([e.m.joint(n).id for n in names])
    rq, rv = e.m.jnt_qposadr[joints], e.m.jnt_dofadr[joints]
    limits = np.array([[c.limits[n]['lower'], c.limits[n]['upper']] for n in names])
    speeds = np.array([c.limits[n]['velocity'] for n in names])
    robot_geom = np.array([e.m.geom_bodyid[g] != 0 and not
        (e.m.body(int(e.m.geom_bodyid[g])).name or '').startswith('cube:') for g in range(e.m.ngeom)])
    shoulders = [e.m.joint(f'{s}_shoulder_pitch_joint').id for s in ['left', 'right']]
    shoulder_center = e.d.xanchor[shoulders].mean(axis=0)
    mapping = json.loads(Path(cfg['mapping']).read_text())['intervals']
    wrists = [e.m.body(f'{s}_wrist').id for s in ['l', 'r']]

    def relative(data, wrist):
        rot = data.xmat[e.cube.root].reshape(3, 3)
        return rot.T @ (data.xpos[wrist]-data.xpos[e.cube.root]), rot.T @ data.xmat[wrist].reshape(3, 3)

    targets = {}
    with np.load(cfg['baseline_raw']) as raw:
        reference_q = raw['qpos'].copy()
        reference_v = raw['qvel'].copy()
        reference_ctrl = raw['ctrl'].copy()
        assert np.array_equal(e.d.qpos, reference_q[0])
        for row in mapping:
            if row['segments']:
                side = row.get('incoming', row.get('support'))
                wrist = wrists[['l', 'r'].index(side)]
                e.scratch.qpos[:] = reference_q[row['end']]
                mujoco.mj_forward(e.m, e.scratch)
                targets[row['interval']] = (wrist, *relative(e.scratch, wrist))

    # Recorded states are desired servo references only; never assign them to e.d.
    aq, av = e.a.q_addr, e.a.v_addr
    desired_acc = np.gradient(reference_v[:, av], e.dt, axis=0)
    reference_data = mujoco.MjData(e.m)
    e.cartesian_delta = np.zeros(e.m.nu)
    e.cartesian_velocity = np.zeros(e.m.nu)
    e.cartesian_target = np.zeros(e.m.nu)
    e.support_frames = [None, None]
    e.support_anchor_bodies = [None, None]
    e.pinch_assist = np.zeros(2)
    e.incoming_pressure = np.zeros(2)
    speed_excess_streak = np.zeros(len(names))
    speed_excess_total = np.zeros(len(names))
    e.cartesian_joint_saturated = False
    e.cartesian_pose_saturated = False
    if cfg.get('diagnostic_seed'):
        seed=cfg['diagnostic_seed']
        with np.load(seed['trace']) as saved:
            e.d.qpos[:]=saved['qpos'][seed['step']];mujoco.mj_normalizeQuat(e.m,e.d.qpos);e.d.qvel[:]=saved['qvel'][seed['step']];e.d.ctrl[:]=saved['ctrl'][seed['step']-1]
            e.scratch.qpos[:]=saved['qpos'][seed['support_anchor_step']];mujoco.mj_normalizeQuat(e.m,e.scratch.qpos);mujoco.mj_forward(e.m,e.scratch)
        anchor_actual=e.scratch.xmat[e.cube.root].reshape(3,3).copy();anchor_center=e.scratch.xpos[e.cube.root].copy()
        reference_data.qpos[:]=reference_q[seed['support_anchor_reference']];mujoco.mj_forward(e.m,reference_data)
        frame=anchor_actual@reference_data.xmat[e.cube.root].reshape(3,3).T
        e.support_frames[seed.get('support_hand',1)]=(frame,anchor_center-frame@reference_data.xpos[e.cube.root])
        e.d.time=seed['step']*e.dt;mujoco.mj_forward(e.m,e.d);e.phi=float(seed['reference_tick']);e.chest.interval=seed['interval'];e.chest.start=seed['reference_tick'];e.chest.history=seed['history']
        arms=e.a.arms.ravel();e.cartesian_delta[arms]=np.clip(e.d.qpos[aq[arms]]-reference_q[seed['reference_tick'],aq[arms]],-.35,.35);e.cartesian_target[:]=e.cartesian_delta
    patch = cfg.get('carry_tracking_patch')
    if patch:
        with np.load(patch['trace']) as pr:
            patch_q,patch_v,patch_ctrl = pr['qpos'].copy(),pr['qvel'].copy(),pr['ctrl'].copy()
        patch_acc = np.gradient(patch_v[patch['source_steps'][0]:patch['source_steps'][1]+1,av].astype(float),e.dt,axis=0)
        patch_before = {tuple(x['c']):x['R'] for x in logical_cubies(patch['before_turn_history'])}
        patch_axis = NORMALS[FACES.index('B')]
        patch_cubies = [(bid,patch_before[tuple(coord)]) for bid,coord in e.cube.items if np.dot(patch_before[tuple(coord)]@coord,patch_axis)>.9]
    receive_fingers = np.array([
        motor for motor in e.a.fingers
        if e.m.joint(int(e.m.actuator_trnid[motor, 0])).name.startswith('R_')
    ], dtype=int)
    receive_pinch_motors = [
        np.array([motor for motor in receive_fingers
                  if e.m.joint(int(e.m.actuator_trnid[motor, 0])).name.startswith(prefix)], dtype=int)
        for prefix in ('R_thumb_', 'R_index_')
    ]
    assert all(len(motors) for motors in receive_pinch_motors)
    finger_opening = np.zeros(2)

    def recorded_step(rate, rate_derivative):
        i = min(int(e.phi), len(reference_ctrl)-1)
        hi = min(i+1, len(reference_ctrl)-1)
        fraction = e.phi-i
        mix = lambda arr: (1-fraction)*arr[i]+fraction*arr[hi]
        qref = mix(reference_q)[aq]
        vref = mix(reference_v)[av]
        if patch and e.chest.interval in [34,35] and patch['reference_ticks'][0] <= e.phi <= patch['reference_ticks'][1]:
            parent_phase = patch['source_steps'][0]+e.phi-patch['reference_ticks'][0]
            pi = min(int(parent_phase),patch['source_steps'][1]); ph = min(pi+1,patch['source_steps'][1]); fraction_p = parent_phase-pi
            pmix = lambda arr:(1-fraction_p)*arr[pi]+fraction_p*arr[ph]
            pq,pv,command = pmix(patch_q)[aq],pmix(patch_v)[av],pmix(patch_ctrl)
            hold_patch = e.chest.interval == 35 and e.phi >= patch['reference_ticks'][1]
            patch_rate = 0. if hold_patch else 1.
            if hold_patch:
                mujoco.mj_fullM(e.m,e.d,e.M); da=np.zeros(e.m.nv);da[av]=-patch_acc[-1]
                command = command-e.a.damping*pv+(e.M@da)[av]/e.m.actuator_gainprm[:,0]
            command += .5*np.clip(pq-e.d.qpos[aq],-.05,.05)+.5*e.a.damping*np.clip(patch_rate*pv-e.d.qvel[av],-.5,.5)
            e.d.ctrl[:] = np.clip(command,e.a.low,e.a.high)
            e.chest.reference_tick = i
            mujoco.mj_step(e.m,e.d)
            arms=e.a.arms.ravel();e.cartesian_delta[:]=0.;e.cartesian_delta[arms]=np.clip(pq[arms]-qref[arms],-.35,.35)
            e.cartesian_target[:]=e.cartesian_delta;e.cartesian_velocity[:]=0.
            if not hold_patch:e.cartesian_velocity[arms]=np.clip(pv[arms]-vref[arms],-.3,.3)
            result['carry_tracking_patch_steps']=result.get('carry_tracking_patch_steps',0)+1
            return
        ff = mix(reference_ctrl)
        if cfg.get('enable_retime', True):
            if e.chest.interval <= 6:
                e.scratch.qpos[:] = e.d.qpos
                e.scratch.qvel[:] = e.d.qvel
                mujoco.mj_forward(e.m, e.scratch)
                mujoco.mj_fullM(e.m, e.scratch, e.M)
            else:
                # Read the mass matrix already computed by native dynamics.
                # No second physics integration or change to model parameters.
                mujoco.mj_fullM(e.m, e.d, e.M)
            da = np.zeros(e.m.nv)
            da[av] = (rate*rate-1)*mix(desired_acc)+rate_derivative*vref
            ff = ff+e.a.damping*(rate-1)*vref+(e.M@da)[av]/e.m.actuator_gainprm[:, 0]
        if cfg.get('enable_retime', True) and e.chest.interval > 8:
            if round(e.d.time/e.dt)%10 == 0:
                reference_data.qpos[:] = mix(reference_q)
                mujoco.mj_normalizeQuat(e.m, reference_data.qpos)
                mujoco.mj_kinematics(e.m, reference_data)
                mujoco.mj_copyData(e.scratch, e.m, e.d)
                mujoco.mj_forward(e.m, e.scratch)
                row_now = mapping[e.chest.interval]
                controller_debug = []
                forces = contacts()
                targets_delta = np.zeros(e.m.nu)
                e.cartesian_joint_saturated = False
                e.cartesian_pose_saturated = False
                k = min(round(e.phi/10), len(e.a.loaded)-1)
                rc = reference_data.xpos[e.cube.root]
                rr = reference_data.xmat[e.cube.root].reshape(3,3)
                ac = e.scratch.xpos[e.cube.root]
                ar = e.scratch.xmat[e.cube.root].reshape(3,3)
                for hand in [0,1]:
                    side = ['l','r'][hand]
                    mode = None
                    if row_now.get('incoming') == side:
                        mode = 'incoming'
                    elif row_now.get('incoming') and row_now['incoming'] != side:
                        mode = 'support'
                    elif row_now.get('support') == side:
                        mode = 'support'
                    elif e.a.loaded[k,hand] and forces[hand] > .1:
                        mode = 'support'
                    if mode != 'support':
                        e.support_frames[hand] = None
                        e.support_anchor_bodies[hand] = None
                    if mode is None:
                        continue
                    wrist = wrists[hand]
                    if mode == 'support':
                        # Preserve the world-frame transform acquired at grasp.
                        # Do not reverse the incoming correction on load transfer.
                        anchor_body=int(e.a.body[k,hand])
                        late_anchor=row_now['interval']>=40 and not row_now.get('incoming')
                        if e.support_frames[hand] is None or late_anchor and e.support_anchor_bodies[hand]!=anchor_body:
                            if late_anchor:
                                frame_rotation=e.scratch.xmat[anchor_body].reshape(3,3)@reference_data.xmat[anchor_body].reshape(3,3).T
                                frame_translation=e.scratch.xpos[anchor_body]-frame_rotation@reference_data.xpos[anchor_body]
                            else:
                                frame_rotation=ar@rr.T;frame_translation=ac-frame_rotation@rc
                            e.support_frames[hand]=(frame_rotation,frame_translation)
                        e.support_anchor_bodies[hand]=anchor_body
                        frame_rotation, frame_translation = e.support_frames[hand]
                        target_center = frame_translation+frame_rotation@rc
                        target_rotation = frame_rotation@rr
                        if row_now['interval'] == 44 and side == 'l':
                            # Move the supported cube toward its original world pose
                            # before the receiver contacts it. Keep the grasp frame.
                            progress = float(np.clip((e.phi - row_now['start']) / 1400, 0., 1.))
                            blend = progress**2 * (3. - 2. * progress)
                            target_center += blend * limited(rc - target_center, .016)
                            correction = Rotation.from_matrix(rr @ target_rotation.T).as_rotvec()
                            target_rotation = Rotation.from_rotvec(blend * limited(correction, np.deg2rad(8))).as_matrix() @ target_rotation
                        if row_now['interval'] >= 39 and row_now.get('incoming') and row_now['interval'] != 44:
                            target_center=target_center+.5*limited(ac-target_center,.006)
                            rot_error=Rotation.from_matrix(ar@target_rotation.T).as_rotvec()
                            target_rotation=Rotation.from_rotvec(.5*limited(rot_error,np.deg2rad(4))).as_matrix()@target_rotation
                    else:
                        target_center, target_rotation = ac, ar
                        if row_now['interval'] >= 39 and cfg.get('blend_late_incoming',False):
                            p=float(np.clip((e.phi-row_now['start'])/max(1,row_now.get('split_tick',row_now['end'])-row_now['start']),0,1))
                            weight=p*p*p*(10+p*(-15+6*p))
                            target_center=rc+weight*(ac-rc)
                            target_rotation=Rotation.from_rotvec(weight*Rotation.from_matrix(ar@rr.T).as_rotvec()).as_matrix()@rr
                    frame = target_rotation@rr.T
                    desired_position = target_center+frame@(reference_data.xpos[wrist]-rc)
                    desired_rotation = frame@reference_data.xmat[wrist].reshape(3,3)
                    twist = np.r_[limited(desired_position-e.scratch.xpos[wrist],.025),limited(Rotation.from_matrix(desired_rotation@e.scratch.xmat[wrist].reshape(3,3).T).as_rotvec(),np.deg2rad(20))]
                    jp,jr = np.zeros((3,e.m.nv)),np.zeros((3,e.m.nv))
                    mujoco.mj_jacBody(e.m,e.scratch,jp,jr,wrist)
                    motors = e.a.arms[hand]
                    jac = np.vstack([jp[:,av[motors]],jr[:,av[motors]]])
                    dq = jac.T@np.linalg.solve(jac@jac.T+1e-4*np.eye(6),twist)
                    dq += e.scratch.qpos[aq[motors]]-qref[motors]
                    delta_limit=.5 if row_now['interval']>=39 else .35
                    bounded_dq = np.clip(dq,-delta_limit,delta_limit)
                    e.cartesian_joint_saturated |= bool(np.any(np.abs(dq)>delta_limit))
                    e.cartesian_pose_saturated |= bool(np.linalg.norm(twist[:3])>=.025*(1-1e-9) or np.linalg.norm(twist[3:])>=np.deg2rad(20)*(1-1e-9))
                    motor_joints = e.m.actuator_trnid[motors,0]
                    for n,joint in enumerate(motor_joints):
                        if e.m.jnt_limited[joint]:
                            lo,hi=e.m.jnt_range[joint]
                            bounded_dq[n] = np.clip(qref[motors[n]]+bounded_dq[n],lo+.002,hi-.002)-qref[motors[n]]
                    targets_delta[motors] = bounded_dq
                    controller_debug.append(dict(side=side,mode=mode,actual_target_position_error_m=float(np.linalg.norm(desired_position-e.scratch.xpos[wrist])),actual_target_angle_error_deg=float(np.rad2deg(Rotation.from_matrix(desired_rotation@e.scratch.xmat[wrist].reshape(3,3).T).magnitude())),requested_joint_offset_absmax=float(np.max(np.abs(dq)))))
                if row_now['interval'] >= 39:
                    tip_forces=pinch_contacts()
                    for hand in [0,1]:
                        side=['l','r'][hand]
                        supporting=(row_now.get('incoming') and row_now['incoming']!=side) or row_now.get('support')==side
                        requested=float(np.clip(4.-np.min(tip_forces[hand]),0.,2.)) if supporting else 0.
                        e.pinch_assist[hand]+=.1*(requested-e.pinch_assist[hand])
                    if row_now['interval']>=44:
                        for hand in [0,1]:
                            is_incoming=row_now.get('incoming')==['l','r'][hand]
                            requested=-float(np.clip(np.max(tip_forces[hand])-4.,0.,12.)) if is_incoming else 0.
                            e.incoming_pressure[hand]+=.3*(requested-e.incoming_pressure[hand])
                        result['incoming_pressure_request_n']=e.incoming_pressure.tolist()
                        result['pinch_contact_peak_n']=max(result.get('pinch_contact_peak_n',0.),float(tip_forces.max()))
                    result['pinch_assist_n']=e.pinch_assist.tolist()
                e.cartesian_target[:] = targets_delta
                result['controller_debug'] = controller_debug
            # Smooth at each physical millisecond; never turn a 10ms target
            # update into a held, discontinuous velocity feedforward command.
            desired_velocity = np.clip(12.*(e.cartesian_target-e.cartesian_delta),-.3,.3)
            e.cartesian_velocity += np.clip(desired_velocity-e.cartesian_velocity,-2.*e.dt,2.*e.dt)
            e.cartesian_delta += e.dt*e.cartesian_velocity
            e.cartesian_delta[:] = np.clip(e.cartesian_delta,-(.5 if e.chest.interval>=39 else .35),(.5 if e.chest.interval>=39 else .35))
            qref = qref+e.cartesian_delta
            vref = vref+e.cartesian_velocity/max(rate,.1)
            ff = ff+e.cartesian_delta+e.a.damping*e.cartesian_velocity
        error = np.clip(qref-e.d.qpos[aq], -.05, .05)
        velocity_error = np.clip(rate*vref-e.d.qvel[av], -.5, .5)
        command = ff+cfg['tracking_position_gain']*error+cfg['tracking_velocity_gain']*e.a.damping*velocity_error
        if e.chest.interval >= 39:
            k=min(round(e.phi/10),len(e.a.loaded)-1)
            right_pressure = 0. if e.chest.interval == 44 else e.incoming_pressure[1]
            command += (e.pinch_assist[0]+e.incoming_pressure[0])*e.a.pinch[k]+(e.pinch_assist[1]+right_pressure)*e.a.right_pinch[k]
        if e.chest.interval == 44 and e.phi >= mapping[44]['split_tick'] - 200:
            motors = receive_fingers
            gain = e.m.actuator_gainprm[motors, 0]
            bias = e.m.actuator_biasprm[motors]
            neutral = -(bias[:, 0] + bias[:, 1] * e.d.actuator_length[motors]) / gain
            command[motors] = neutral + np.clip(command[motors] - neutral, -.055, .055)
            if round(e.d.time/e.dt) % 10 == 0:
                peak_finger_force = pinch_contacts()[1]
                wanted_opening = np.clip(2. * (peak_finger_force - 2.5), 0., 12.)
                finger_opening[:] += .5 * (wanted_opening - finger_opening)
            for opening, motors in zip(finger_opening, receive_pinch_motors):
                command[motors] -= opening * e.a.right_pinch[k, motors]
            result['receiving_finger_opening_request'] = finger_opening.tolist()
        command = np.clip(command, e.a.low, e.a.high)
        if cfg.get('enable_retime', True) and 6 < e.chest.interval <= 8:
            row_now = mapping[e.chest.interval]
            kind = next((seg['name'] for seg in row_now['segments'] if seg['start'] <= e.phi < seg['end']), None)
            if kind in ['grasp', 'handover']:
                # Forward acceleration prediction only, never integrate or copy
                # the scratch state back. Select a bounded motor command.
                brake = np.clip(e.d.qpos[aq]-.5*e.a.damping*e.d.qvel[av], e.a.low, e.a.high)
                selected = None
                for weight in [1., .75, .5, .25, 0.]:
                    candidate = weight*command+(1-weight)*brake
                    mujoco.mj_copyData(e.scratch, e.m, e.d)
                    e.scratch.ctrl[:] = candidate
                    mujoco.mj_forward(e.m, e.scratch)
                    predicted = e.d.qvel[rv]+e.dt*e.scratch.qacc[rv]
                    if np.all(np.abs(predicted) <= .98*speeds):
                        selected = candidate
                        if weight < 1.:
                            result['predictive_brake_steps'] = result.get('predictive_brake_steps', 0)+1
                        break
                if selected is None:
                    raise RuntimeError('predictive_velocity_uncontrollable')
                command = selected
        if e.chest.interval > 8:
            result['control_step_change_peak_rad'] = max(result.get('control_step_change_peak_rad',0.),float(np.max(np.abs(command-e.d.ctrl))))
        e.d.ctrl[:] = command
        e.chest.reference_tick = i
        mujoco.mj_step(e.m, e.d)

    def contacts():
        forces = np.zeros(2)
        force = np.zeros(6)
        for i, con in enumerate(e.d.contact):
            bodies = [e.m.body(int(e.m.geom_bodyid[g])).name or '' for g in con.geom]
            if not any(n.startswith('cube:') for n in bodies):
                continue
            mujoco.mj_contactForce(e.m, e.d, i, force)
            for h, prefix in enumerate(['L_', 'R_']):
                if any(n.startswith(prefix) for n in bodies):
                    forces[h] += max(0., force[0])
        return forces

    def pinch_contacts():
        forces = np.zeros((2,2))
        f = np.zeros(6)
        for i, con in enumerate(e.d.contact):
            bodies = [e.m.body(int(e.m.geom_bodyid[g])).name or '' for g in con.geom]
            if not any(n.startswith('cube:') for n in bodies):
                continue
            mujoco.mj_contactForce(e.m,e.d,i,f)
            for hand, prefix in enumerate(['L_','R_']):
                for finger, label in enumerate(['thumb','index']):
                    if any(n.startswith(prefix+label+'_') for n in bodies):
                        forces[hand,finger] += max(0.,f[0])
        return forces

    def quality(target):
        wrist, tp, tr = target
        p, rot = relative(e.d, wrist)
        pe = float(np.linalg.norm(p-tp))
        re = float(Rotation.from_matrix(rot@tr.T).magnitude())
        jp, jr, cp, cr = [np.zeros((3, e.m.nv)) for _ in range(4)]
        mujoco.mj_jacBody(e.m, e.d, jp, jr, wrist)
        mujoco.mj_jacBody(e.m, e.d, cp, cr, e.cube.root)
        v = float(np.linalg.norm((jp-cp)@e.d.qvel-np.cross(cr@e.d.qvel, e.d.xpos[wrist]-e.d.xpos[e.cube.root])))
        w = float(np.linalg.norm((jr-cr)@e.d.qvel))
        return dict(position_m=pe, angle_deg=float(np.rad2deg(re)), linear_mps=v, angular_radps=w), pe <= .003 and re <= np.deg2rad(3) and v <= .03 and w <= .15

    qrec, vrec, crec = [e.d.qpos.copy()], [e.d.qvel.copy()], []
    events, completed, boundaries, trace = [], list(cfg.get('diagnostic_seed',{}).get('completed_moves',[])), [], []
    result = dict(status='running', pid=os.getpid(), training_steps=0,
                  prior=cfg['prior'], new_physics_steps=0, scope=('seeded_contact_regrasp_diagnostic' if cfg.get('diagnostic_seed') else 'all20 regrasp/all20 release intervals'),
                  state_resets_after_time0=(1 if cfg.get('diagnostic_seed') else 0), diagnostic_seeded=bool(cfg.get('diagnostic_seed')), safety_limits_changed=True, native_speed_compliant=True)
    contact_trace = []
    step = 0
    alpha = 1.
    governor_acceleration = 0.
    stable = hold = 0.
    pending = False
    relaxed_stable = 0.
    expected_prefix_cache = None
    carry_end_hold_steps = 0
    max_ratio = max_pen = 0.
    failure = None
    diagnostic = None
    try:
        while pending or e.phi < cfg.get('end_tick', 136760):
            if step % 20 == 0 and (out/'stop_requested.json').exists():
                result['safe_boundary_stop_requested']=True
                raise InterruptedError('requested safe boundary stop; preserve costs and partial trace')
            step_limit = cfg['budget']['new_physics_steps']
            if (step_limit is not None and step >= step_limit) or time.monotonic()-started >= cfg['budget']['new_wall_seconds']:
                raise RuntimeError('registered cumulative attempt budget')
            row = mapping[e.chest.interval]
            requires_gate = row['interval'] in cfg.get('mandatory_stage_gates', [5, 6])
            spec = next((s for s in row['segments'] if s['start'] <= e.phi < s['end']), None)
            requested = spec['multiplier'] if spec else 1.
            if not cfg.get('enable_retime', True):
                requested = 1.
            if spec and spec['name'] == 'approach' and contacts()[['l', 'r'].index(row['incoming'])] > .1:
                requested = 1.
            if cfg.get('enable_retime', True) and row['interval'] > 6 and spec:
                if spec['name'] == 'approach':
                    if spec['end']-e.phi <= 600 and row['interval'] > 8 or spec['end']-e.phi <= 500 and row['interval'] <= 8:
                        requested = min(requested, 1.)
                elif spec['name'] == 'grasp':
                    requested = min(requested, 1.5)
                qi = min(int(e.phi), len(reference_q)-1)
                tracking_error = float(np.max(np.abs(reference_q[qi, aq]+e.cartesian_delta-e.d.qpos[aq])))
                if tracking_error > .01:
                    requested = min(requested, max(.4, .01/tracking_error))
                root_q = int(e.m.jnt_qposadr[int(e.m.body(e.cube.root).jntadr[0])])
                object_error = float(np.linalg.norm(e.d.qpos[root_q:root_q+3]-reference_q[qi, root_q:root_q+3]))
                object_angle = float((Rotation.from_quat(e.d.qpos[root_q+3:root_q+7], scalar_first=True)*Rotation.from_quat(reference_q[qi, root_q+3:root_q+7], scalar_first=True).inv()).magnitude())
                if row['interval'] <= 8:
                    # Preserve the entire qualified D/F-prime chain exactly.
                    if object_error > .0015 or object_angle > np.deg2rad(1):
                        requested = min(requested, .7)
                else:
                    if object_error > .005 or object_angle > np.deg2rad(3):
                        requested = min(requested, 1.)
                    if object_error > .025 or object_angle > np.deg2rad(10):
                        result['reference_tracking_warning_seconds'] = result.get('reference_tracking_warning_seconds',0.)+e.dt
                        result['reference_position_error_peak_m'] = max(result.get('reference_position_error_peak_m',0.),object_error)
                        result['reference_angle_error_peak_deg'] = max(result.get('reference_angle_error_peak_deg',0.),float(np.rad2deg(object_angle)))
            # Brake before real contact/goal instead of entering the next motion fast.
            if row['segments'] and row['end']-e.phi <= cfg['brake_guard_ticks']:
                requested = 1.
            if cfg.get('enable_retime', True):
                i = min(int(e.phi), len(reference_v)-1)
                speed_ratio = float(np.max(np.abs(reference_v[i:min(i+101, len(reference_v)), rv])/speeds))
                requested = min(requested, cfg['reference_speed_margin']/max(speed_ratio, .01))
            if row.get('incoming') and row['interval'] >= 39 and cfg.get('blend_late_incoming',False):
                for dbg in result.get('controller_debug',[]):
                    if dbg['mode']=='incoming':
                        if dbg['actual_target_position_error_m']>.02 or dbg['actual_target_angle_error_deg']>20:requested=min(requested,.25)
                        elif dbg['actual_target_position_error_m']>.01 or dbg['actual_target_angle_error_deg']>10:requested=min(requested,1.)
            if row['interval']>=44 and row.get('incoming'):
                incoming_hand=['l','r'].index(row['incoming'])
                if np.max(pinch_contacts()[incoming_hand])>8.:
                    requested=min(requested,.2)
                    result['contact_pressure_braking_seconds']=result.get('contact_pressure_braking_seconds',0.)+e.dt
            if row['interval'] == 44 and e.phi >= row['split_tick'] - 200:
                requested = min(requested, .55)
            if patch and row['interval'] in [34,35]:requested=1.
            old_alpha = alpha
            if row['interval'] > 8 and cfg.get('enable_retime', True):
                actual_ratio = float(np.max(np.abs(e.d.qvel[rv])/speeds))
                if actual_ratio > .8:
                    requested = min(requested, max(.4, alpha*.8/actual_ratio))
                wanted_acceleration = float(np.clip((requested-alpha)/.02,-10.,10.))
                governor_acceleration = float(np.clip(wanted_acceleration,governor_acceleration-.4,governor_acceleration+.4))
                candidate_alpha = alpha+e.dt*governor_acceleration
                alpha = float(min(candidate_alpha,requested) if requested>=alpha else max(candidate_alpha,requested))
            else:
                alpha = float(np.clip(requested, alpha-.01, alpha+.01))
            adot = (alpha-old_alpha)/e.dt
            if pending:
                e.phi = float(row['end']-1)
                actual_alpha, actual_adot = 0., 0.
            else:
                actual_alpha, actual_adot = alpha, adot
            if patch and row['interval']==35 and e.phi >= patch['reference_ticks'][1]:
                actual_alpha,actual_adot=0.,0.
            old_phi = e.phi
            recorded_step(actual_alpha, actual_adot)
            step += 1
            if e.cartesian_joint_saturated:
                result['cartesian_joint_limit_seconds'] = result.get('cartesian_joint_limit_seconds',0.)+e.dt
            if e.cartesian_pose_saturated:
                result['cartesian_pose_limit_seconds'] = result.get('cartesian_pose_limit_seconds',0.)+e.dt
            result['cartesian_joint_delta_absmax'] = max(result.get('cartesian_joint_delta_absmax',0.),float(np.max(np.abs(e.cartesian_delta))))
            if not pending:
                e.phi = min(float(row['end']), old_phi+actual_alpha)
            if step % 20 == 0:
                mujoco.mj_forward(e.m, e.d)
            else:
                mujoco.mj_kinematics(e.m, e.d)
            ratio = float(np.max(np.abs(e.d.qvel[rv])/speeds))
            max_ratio = max(max_ratio, ratio)
            pairs = e.d.contact.geom
            pen = -float(e.d.contact.dist[robot_geom[pairs].all(axis=1)].min(initial=0.))
            max_pen = max(max_pen, pen)
            qrec.append(e.d.qpos.copy()); vrec.append(e.d.qvel.copy()); crec.append(e.d.ctrl.copy())
            if cfg.get('verified_prefix') and step == cfg['verified_prefix']['steps']:
                with np.load(cfg['verified_prefix']['trace']) as frozen:
                    for key, values in [('qpos', qrec), ('qvel', vrec), ('ctrl', crec)]:
                        if not np.array_equal(np.asarray(values), frozen[key][:len(values)]):
                            raise RuntimeError('full run differs from qualified prefix: '+key)
                result['qualified_prefix_exactly_reproduced'] = True
            if not np.isfinite(e.d.qpos).all() or not np.isfinite(e.d.qvel).all() or any(w.number for w in e.d.warning):
                raise RuntimeError('numerical')
            if np.any(e.d.qpos[rq] < limits[:, 0]-.01) or np.any(e.d.qpos[rq] > limits[:, 1]+.01):
                raise RuntimeError('joint_position')
            excess = np.abs(e.d.qvel[rv]) > speeds+.03
            speed_excess_total[:] += excess*e.dt
            speed_excess_streak[:] = np.where(excess,speed_excess_streak+e.dt,0.)
            result['native_speed_excess_joint_seconds'] = {n:float(t) for n,t in zip(names,speed_excess_total) if t>0}
            result['native_speed_excess_streak_peak_s'] = max(result.get('native_speed_excess_streak_peak_s',0.),float(speed_excess_streak.max()))
            if np.any(excess):
                result['native_speed_compliant'] = False
            envelope = cfg['diagnostic_speed_envelope']
            hard = np.abs(e.d.qvel[rv]) > envelope['max_ratio']*speeds+.03
            persistent = speed_excess_streak > envelope['max_continuous_seconds']+1e-12
            if np.any(hard | persistent):
                k = int(np.argmax(np.maximum(np.abs(e.d.qvel[rv])/(envelope['max_ratio']*speeds+.03),speed_excess_streak/(envelope['max_continuous_seconds']+1e-12))))
                raise RuntimeError('diagnostic_speed_envelope:'+names[k])
            if pen > .002:
                raise RuntimeError('robot_collision')
            center = e.d.xpos[e.cube.root]
            offset = center-shoulder_center
            if offset[0]<.18 or offset[0]>.46 or offset[2]<-.205 or offset[2]>-.045:
                raise RuntimeError('workspace_xz')
            if abs(offset[1])>.12:
                loaded_grasp=bool(np.any(np.all(pinch_contacts()>=.5,axis=1)))
                if abs(offset[1])>cfg.get('loaded_workspace_y_hard',.12) or not loaded_grasp:raise RuntimeError('workspace_y')
                result['workspace_soft_warning_seconds']=result.get('workspace_soft_warning_seconds',0.)+e.dt
                result['original_workspace_compliant']=False
                result['workspace_original_max_excess_y_m']=max(result.get('workspace_original_max_excess_y_m',0.),float(abs(offset[1])-.12))
            expected = e.chest.center[int(old_phi)]
            if center[2] < expected[2]-.08 or np.linalg.norm(center-expected) > .12:
                raise RuntimeError('drop_or_displacement')
            diagnostic = None
            if row['segments'] and cfg.get('enable_retime', True):
                diagnostic, ok = quality(targets[row['interval']])
                stable = stable+e.dt if ok else 0.
                relaxed_eligible = False
                if row.get('incoming') and row['interval'] > 8:
                    pins = pinch_contacts()
                    incoming_hand = ['l','r'].index(row['incoming'])
                    relaxed_eligible = (diagnostic['position_m'] <= .015 and diagnostic['angle_deg'] <= 5.
                        and diagnostic['linear_mps'] <= .03 and diagnostic['angular_radps'] <= .15
                        and np.all(pins[incoming_hand] >= .5) and pins[1-incoming_hand].sum() >= 1.)
                    needs_two_hands=False
                    if row['interval']>=39:
                        for future in mapping[row['interval']+1:]:
                            if any(x.startswith('layer ') for x in future['checks']):needs_two_hands=True;break
                            if future.get('released') or future.get('incoming'):break
                        support_load=float(pins[1-incoming_hand].sum())
                        hand_contact_ready=bool(np.all(pins[incoming_hand]>=.5) and (support_load>=1. or not needs_two_hands and pins[incoming_hand].sum()>=2.))
                        relaxed_eligible=(diagnostic['position_m']<=.015 and diagnostic['angle_deg']<=5. and diagnostic['linear_mps']<=.03 and diagnostic['angular_radps']<=.15 and hand_contact_ready)
                        result['next_layer_two_hand_contact_ready']=hand_contact_ready
                    expected_state = actual_state = None
                    if relaxed_eligible:
                        if expected_prefix_cache is None or expected_prefix_cache[0] != e.chest.history:
                            expected_prefix_cache = (e.chest.history,facelets(logical_cubies(e.chest.history))[0])
                        expected_state = expected_prefix_cache[1]
                        actual_state = e.cube.decode(e.d)[0]
                        prefix_ok=actual_state==expected_state
                        if not prefix_ok and row['interval']>=39:
                            soft_state,soft_error=e.cube.decode(e.d,tolerance_deg=5)
                            if soft_state==expected_state:
                                prefix_ok=True
                                result['prefix_alignment_soft_warning_seconds']=result.get('prefix_alignment_soft_warning_seconds',0.)+e.dt
                                result['prefix_alignment_soft_error_peak_deg']=max(result.get('prefix_alignment_soft_error_peak_deg',0.),float(soft_error))
                        relaxed_eligible=prefix_ok
                relaxed_stable = relaxed_stable+e.dt if relaxed_eligible else 0.
                if pending:
                    hold += e.dt
                    settle_limit = .8 if requires_gate else cfg['maximum_settle_seconds']
                    if hold > settle_limit:
                        raise RuntimeError('settle_timeout_interval_'+str(row['interval']))
            at_end = pending or e.phi == row['end']
            if at_end and patch and row['interval']==35:
                if old_phi >= row['end']:carry_end_hold_steps+=1
                result['carry_patch_hold_steps']=carry_end_hold_steps
                if carry_end_hold_steps < round(patch['end_hold_seconds']/e.dt):
                    at_end=False
                else:
                    rootrot=e.d.xmat[e.cube.root].reshape(3,3)
                    rel=np.array([(rootrot.T@e.d.xmat[bid].reshape(3,3))@rot.T for bid,rot in patch_cubies])
                    angles=np.rad2deg(Rotation.from_matrix(rel).as_rotvec()@patch_axis)
                    result['post_carry_B_angle_median_deg']=float(np.median(angles))
                    if abs(float(np.median(angles))-90)>10:raise RuntimeError('completed_B_turn_unwound_during_carry')
            if at_end:
                side = row.get('incoming', row.get('support'))
                force_ok = True if not row['segments'] else contacts()[['l', 'r'].index(side)] > .1
                receive_geometry = True
                if row.get('incoming') and row['interval'] > 8 and cfg.get('enable_retime', True):
                    receive_geometry = diagnostic['position_m'] <= .003 and diagnostic['angle_deg'] <= 3 and force_ok
                    if row['interval']>=39 and needs_two_hands:
                        receive_geometry=bool(receive_geometry and hand_contact_ready and relaxed_stable>=.1)
                    if not receive_geometry and relaxed_stable >= .1 and not requires_gate:
                        receive_geometry = True
                        result.setdefault('relaxed_receive_gates',[]).append(dict(interval=row['interval'],physical_s=float(e.d.time),diagnostic=diagnostic,pinch_contacts_n=pins.tolist(),stable_s=relaxed_stable,expected_state=expected_state,actual_state=actual_state))
                if row['segments'] and cfg.get('enable_retime', True) and ((requires_gate and not (stable >= .1 and force_ok)) or not receive_geometry):
                    pending = True
                else:
                    e.phi = float(row['end'])
                    e.chest.observe(row['end'], events, completed)
                    boundaries.append(dict(interval=row['interval'], reference_tick=row['end'], physical_s=float(e.d.time),
                                           extra_settle_s=hold, stable_s=stable, diagnostic=diagnostic,
                                           contact_force_n=contacts().tolist(), accelerated_segments=row['segments']))
                    pending = False
                    stable = hold = 0.
                    relaxed_stable = 0.
                    alpha = 1.
                    governor_acceleration = 0.
            if step % 10 == 0:
                if row.get('incoming') and row['interval'] >= 44:
                    incoming = next((x for x in result.get('controller_debug', []) if x['mode'] == 'incoming'), {})
                    contact_trace.append([e.d.time, e.phi, *pinch_contacts().ravel(),
                                          incoming.get('actual_target_position_error_m', np.nan),
                                          incoming.get('actual_target_angle_error_deg', np.nan),
                                          *e.incoming_pressure])
                trace.append([e.d.time, e.phi, actual_alpha, stable, hold, ratio])
            if step % 200 == 0:
                result.update(new_physics_steps=step, new_wall_seconds=time.monotonic()-started,
                              reference_tick=e.phi, physical_s=float(e.d.time), completed_moves=completed,
                              interval=row['interval'], pending_settle=pending)
                write(out/'status.json', result)
                import shutil
                if shutil.disk_usage(out).free < cfg['budget']['free_floor_bytes']:
                    raise RuntimeError('disk free guard')
    except BaseException as exc:
        failure = type(exc).__name__+': '+str(exc)
    finally:
        equivalence = None
        if not cfg.get('enable_retime', True):
            equivalence = {k: bool(np.array_equal(np.asarray(v), ref[:len(v)])) for k, v, ref in [('qpos', qrec, reference_q), ('qvel', vrec, reference_v), ('ctrl', crec, reference_ctrl)]}
            if not all(equivalence.values()):
                failure = 'recorded_control_equivalence_failed'
        state = e.cube.decode(e.d)[0]
        solved = e.phi == 136760 and state == ''.join(f*9 for f in FACES) and len(completed) == 10
        result.update(status=('equivalence_passed' if equivalence and all(equivalence.values()) and failure is None else 'physically_solved' if solved and failure is None else 'stopped_for_diagnosis'),
                      zero_retime_equivalence=equivalence,
                      failure=failure, new_physics_steps=step, new_wall_seconds=time.monotonic()-started,
                      physical_s=float(e.d.time), reference_tick=e.phi, completed_moves=completed,
                      final_state=state, physical_full_solve=bool(solved), boundaries=boundaries,
                      original_events=events, original_event_failures=sum(not x.get('passed', True) for x in events),
                      native_speed_peak=max_ratio, robot_penetration_peak_m=max_pen,
                      strict_acceptance='not claimed before independent replay and layer audit',
                      final_diagnostic=diagnostic, final_pinch_contacts_n=pinch_contacts().tolist(),
                      saved_seconds=136.76-float(e.d.time) if solved else None)
        qr,vr,cr = np.asarray(qrec),np.asarray(vrec),np.asarray(crec)
        qf,vf = qr.astype(np.float32),vr.astype(np.float32)
        result['trace_state_precision'] = 'intermediate qpos/qvel float32 only; simulation, controls and endpoint states float64'
        result['trace_max_abs_rounding'] = dict(qpos=float(np.max(np.abs(qr-qf))),qvel=float(np.max(np.abs(vr-vf))))
        np.savez_compressed(out/'trace.npz',qpos=qf,qvel=vf,ctrl=cr,diagnostic=np.asarray(trace),contact_diagnostic=np.asarray(contact_trace),initial_qpos64=qr[0],initial_qvel64=vr[0],final_qpos64=qr[-1],final_qvel64=vr[-1])
        result['output_bytes'] = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if result['output_bytes'] > cfg['budget']['output_max_bytes']:
            result['status'] = 'output_budget_exceeded'
        result['cumulative_physics_steps'] = cfg['prior']['physics_steps']+step
        result['cumulative_wall_seconds'] = cfg['prior']['wall_seconds']+result['new_wall_seconds']
        write(out/'result.json', result)
        write(out/'status.json', result)
        mujoco.set_mjcb_passive(None)
    print(json.dumps({k:result[k] for k in ['status','failure','physical_s','reference_tick','completed_moves','saved_seconds']}))


if __name__ == '__main__':
    main()
