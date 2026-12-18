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
# [fgrasp-rl] frozen sibling modules stay read-only in r192; hooks live here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fgrasp_residual_rl_v1'))
sys.path.insert(0, '/data/sda1/dexterous_rubik/research/v15_speedup_v1/baseline_integration_r192')
from snapshot_io import (integration_state, refresh as snapshot_refresh, save_snapshot,
                         load_snapshot, flatten_forces, unflatten_forces)
from scipy.spatial.transform import Rotation
from cartesian import limited
from compact_trace import write_compact_trace
from receiver_hold import step_with_support_hold
from b_terminal import BContact, PLAN_ARRAYS, PLAN_SCALARS, integration, read_checkpoint, refresh, save_checkpoint
from release48 import PROFILES, features, select_profile


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                             default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())+'\n')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registration', required=True)
    # [fgrasp-rl] snapshot hooks; absent for plain frozen-entry runs.
    ap.add_argument('--capture-at-step', type=int, default=None)
    ap.add_argument('--capture-out', type=Path, default=None)
    ap.add_argument('--restore-snapshot', type=Path, default=None)
    ap.add_argument('--state-out', type=Path, default=None)
    ap.add_argument('--residual-config', type=Path, default=None)
    ap.add_argument('--close-trace-out', type=Path, default=None)
    ap.add_argument('--disturbance-json', type=Path, default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.registration).read_text())
    if args.capture_at_step is not None and args.capture_out is None:
        raise ValueError('capture requires --capture-out')
    phase_rates = {int(k): float(v) for k, v in cfg.get('ppo_phase_rates', {}).items()}
    if any(k not in range(cfg['source_interval']+1,cfg['turn_interval']) or not .8 <= v <= 1.65 for k,v in phase_rates.items()):
        raise ValueError('invalid PPO phase speed')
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

    def stop_requested():
        return (out/'stop_requested.json').exists() or (
            bool(cfg.get('batch_stop_file')) and Path(cfg['batch_stop_file']).exists()
        )

    lock = open(out.parent/'all_occurrences.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, cfg['backend']+'/src')
    from a3_rubik.chest import ChestMotion
    from a3_rubik.control import Controller, rotation_error
    from a3_rubik.cube import CubeState, FACES, NORMALS, facelets, logical_cubies
    from a3_rubik.passive import install_detents
    from a3_rubik.mission import PlanningFailure, SolveMission, smooth
    from types import SimpleNamespace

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
    residual_adapter = None
    if args.residual_config is not None:
        # [fgrasp-rl] two-dimensional residual interface; zero action is identity.
        from residual import load_adapter, install as install_residual
        residual_adapter = install_residual(e.m, load_adapter(e.m, args.residual_config, c))
    injector = None
    if args.disturbance_json is not None:
        from inject import load as load_injector
        injector = load_injector(e.m, e.d, args.disturbance_json)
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
    if cfg.get('diagnostic_seed') and args.restore_snapshot is None:
        seed=cfg['diagnostic_seed']
        with np.load(seed['trace']) as saved:
            if seed.get('trace_boundary'):
                found = np.flatnonzero(saved['boundary_step']==seed['step'])
                if len(found)!=1 or seed['support_anchor_step']!=seed['step']:
                    raise ValueError('seed does not match an exact saved boundary')
                i = int(found[0])
                qpos = saved['boundary_qpos64'][i]
                qvel = saved['boundary_qvel64'][i]
                ctrl = saved['boundary_ctrl64'][i]
                anchor_qpos = qpos
            elif seed.get('trace_checkpoint'):
                checkpoint = int(saved['milestone_step'])
                if (seed['step'], seed['support_anchor_step']) != (checkpoint, checkpoint):
                    raise ValueError('compact checkpoint must match seed and support anchor')
                qpos, qvel = saved['milestone_qpos64'], saved['milestone_qvel64']
                anchor_qpos = qpos
                ctrl = saved['milestone_ctrl64']
            elif 'qpos_step' in saved:
                final_step = int(saved['qpos_step'][-1])
                if (seed['step'] != final_step or seed['support_anchor_step'] != final_step
                        or final_step == 0):
                    raise ValueError('compact diagnostic seed must use its saved final state')
                qpos, qvel = saved['final_qpos64'], saved['final_qvel64']
                anchor_qpos = qpos
                ctrl = saved['ctrl'][final_step-1] if 'ctrl' in saved else saved['last_ctrl64']
            else:
                qpos = saved['qpos'][seed['step']]
                qvel = saved['qvel'][seed['step']]
                anchor_qpos = saved['qpos'][seed['support_anchor_step']]
                ctrl = saved['ctrl'][seed['step']-1] if 'ctrl' in saved else saved['last_ctrl64']
            e.d.qpos[:] = qpos
            e.d.qvel[:] = qvel
            e.d.ctrl[:] = ctrl
            mujoco.mj_normalizeQuat(e.m, e.d.qpos)
            e.scratch.qpos[:] = anchor_qpos
            mujoco.mj_normalizeQuat(e.m, e.scratch.qpos)
            mujoco.mj_forward(e.m, e.scratch)
        anchor_actual=e.scratch.xmat[e.cube.root].reshape(3,3).copy();anchor_center=e.scratch.xpos[e.cube.root].copy()
        reference_data.qpos[:]=reference_q[seed['support_anchor_reference']];mujoco.mj_forward(e.m,reference_data)
        frame=anchor_actual@reference_data.xmat[e.cube.root].reshape(3,3).T
        e.support_frames[seed.get('support_hand',1)]=(frame,anchor_center-frame@reference_data.xpos[e.cube.root])
        e.d.time=seed.get('physical_start_seconds',seed['step']*e.dt);mujoco.mj_forward(e.m,e.d);e.phi=float(seed['reference_tick']);e.chest.interval=seed['interval'];e.chest.start=seed['reference_tick'];e.chest.history=seed['history']
        arms=e.a.arms.ravel();e.cartesian_delta[arms]=np.clip(e.d.qpos[aq[arms]]-reference_q[seed['reference_tick'],aq[arms]],-.35,.35);e.cartesian_target[:]=e.cartesian_delta
    patch = cfg.get('carry_tracking_patch')
    if patch:
        with np.load(patch['trace']) as pr:
            patch_q,patch_v,patch_ctrl = pr['qpos'].copy(),pr['qvel'].copy(),pr['ctrl'].copy()
        patch_acc = np.gradient(patch_v[patch['source_steps'][0]:patch['source_steps'][1]+1,av].astype(float),e.dt,axis=0)
        patch_before = {tuple(x['c']):x['R'] for x in logical_cubies(patch['before_turn_history'])}
        patch_axis = NORMALS[FACES.index('B')]
        patch_cubies = [(bid,patch_before[tuple(coord)]) for bid,coord in e.cube.items if np.dot(patch_before[tuple(coord)]@coord,patch_axis)>.9]
    finger_motors = [
        [np.array([motor for motor in e.a.fingers
                   if e.m.joint(int(e.m.actuator_trnid[motor, 0])).name.startswith(f'{side}_{finger}_')], dtype=int)
         for finger in ('thumb', 'index')]
        for side in ('L', 'R')
    ]
    assert all(len(motors) for hand in finger_motors for motors in hand)
    hand_motors = [
        np.array([motor for motor in e.a.fingers
                  if e.m.joint(int(e.m.actuator_trnid[motor, 0])).name.startswith(f'{side}_')], dtype=int)
        for side in ('L', 'R')
    ]
    finger_opening = np.zeros(2)
    index_trim = [0.]

    planned_turn = {}
    direct_L2 = cfg.get('L2_same_grip_quarters', False)
    direct_U2 = cfg.get('U2_same_grip_quarters', False)
    recorded_U_first = direct_U2 and cfg.get('U2_same_grip_recorded_first', False)
    if direct_U2 and (cfg.get('end_tick',136760)>28100
                      or not (cfg.get('diagnostic_seed') or recorded_U_first)):
        raise ValueError('same-grip U2 requires the registered prefix or a seeded diagnostic')
    timezero_chain = cfg.get('sub100_timezero_chain',False)
    if timezero_chain and args.restore_snapshot is None and (cfg.get('diagnostic_seed') or not cfg.get('verified_prefix')):
        raise ValueError('the time-zero chain requires the qualified initial prefix')
    if direct_L2 and (not cfg.get('L_fast_quarters') or
                      not timezero_chain and (not cfg.get('diagnostic_seed') or cfg.get('end_tick',136760)>105645)):
        raise ValueError('same-grip L2 requires the registered local continuation or time-zero chain')
    b_cfg = cfg.get('B_terminal_study')
    b_mode = b_cfg.get('mode') if b_cfg else None
    b_profile = b_cfg.get('profile', 'original') if b_cfg else 'original'
    if b_mode not in (None, 'capture', 'replay') or b_profile not in ('original', 'slower', 'stronger', 'feedback', 'support', 'less_turner'):
        raise ValueError('invalid B terminal study settings')
    if b_mode and (not cfg.get('diagnostic_seed') or cfg.get('end_tick') != 57330 or not cfg.get('B_turn_preserve_support')):
        raise ValueError('B terminal study requires a seeded B-prime-only diagnostic')
    b_obs = None
    b_start = None
    b_prefix_step = 0
    b_entry_obs = None
    b_records = []
    b_thumb_audit = cfg.get('B_support_thumb_audit', False)
    thumb_audit_done = False

    def b_thumb_observation(after_turn):
        body = e.m.body('cube:cubelet:neg_y_neg_z').id
        axis = NORMALS[FACES.index('B')]
        move_history = e.chest.history + (" B'" if after_turn else '')
        expected = next(x['R'] for x in logical_cubies(move_history)
                        if tuple(x['c']) == (0, -1, -1))
        root = e.d.xmat[e.cube.root].reshape(3,3)
        actual = root.T @ e.d.xmat[body].reshape(3,3)
        rot = Rotation.from_matrix(actual @ expected.T).as_rotvec()
        observed = [e.m.body(int(v)).name
                    for pair in e.d.contact.geom
                    for v in e.m.geom_bodyid[pair]
                    if body in e.m.geom_bodyid[pair] and v != body]
        return dict(neighbor_rotation_error_deg=float(np.rad2deg(np.linalg.norm(rot))),
                    neighbor_axis_error_deg=float(np.rad2deg(np.dot(rot, axis))),
                    neighbor_left_thumb_contact=any(n.startswith('L_thumb_') for n in observed),
                    pad_loads_N=pinch_contacts().tolist())
    b_tape = []
    b_balance = 0.

    def make_b_observation():
        before = logical_cubies(e.chest.history)
        after = logical_cubies(e.chest.history + " B'")
        axis = NORMALS[FACES.index('B')]
        lookup_before = {tuple(x['c']): x['R'] for x in before}
        lookup_after = {tuple(x['c']): x['R'] for x in after}
        links, orientations = [], []
        for body, coord in e.cube.items:
            q = tuple(coord)
            if (lookup_before[q] @ coord) @ axis > .9:
                links.append(body)
                orientations.append(lookup_after[q])
        return BContact(e.m, e.cube, links, axis, np.asarray(orientations))

    def physical_layer_stroke(row):
        move = {15:"U",18:"U",25:'R',33:"B'",40:"D'",47:"L",50:'L',57:'F',65:"U'",72:"R'"}[row['interval']]
        face = move[0]
        stroke_key = {25:'R_early_stroke_command_rate',40:'D_prime_stroke_command_rate',
                      47:'L_quarter_stroke_command_rate',50:'L_quarter_stroke_command_rate',
                      57:'F_stroke_command_rate',
                      65:'U_prime_stroke_command_rate',72:'R_prime_stroke_command_rate'}.get(row['interval'])
        stroke_rate = cfg.get(stroke_key) if stroke_key else None
        if stroke_rate is not None and not 1.2 < stroke_rate <= 1.8:
            raise ValueError('turn command rate outside diagnostic range')
        clearance = cfg['L2_clearance_m'] if face == 'L' else 0.
        if face == 'B':
            clearance = cfg.get('B_turn_clearance_m', 0.)
        elif cfg.get('L_fast_quarters') and face == 'L':
            clearance = cfg['L_fast_turn_clearance_m']
        elif face == 'U':
            clearance = cfg.get('U_left_stage_clearance_m', 0.)
        preserve_support = (face == 'B' and cfg.get('B_turn_preserve_support')
                            or row['interval'] == 65 and cfg.get('U_keep_left_grip')
                            or row['interval'] == 72 and cfg.get('R_tail_keep_left_grip'))
        continuing_L = direct_L2 and row['interval'] == 50
        preserve_L_grip = row['interval'] == 50 and cfg.get('L_second_preserve_grip', False)
        continuing_U = direct_U2 and row['interval'] == 18
        if continuing_L or continuing_U:
            clearance = 0.
        thumb_shift = cfg.get('U_left_thumb_shift_m', 0.) if face == 'U' else 0.
        if continuing_U:
            thumb_shift = 0.
        if not planned_turn:
            target = e.d.qpos.copy()
            if preserve_support:
                left = np.r_[c.armq['l'], c.handq['l']]
                target[left] = support_wrist_hold['target'][left]
            if preserve_L_grip:
                fingers = np.r_[c.handq['l'], c.handq['r']]
                target[fingers] = L_turn_grip['target'][fingers]
            if continuing_L:
                target[c.armq['l']] = L_turn_grip['target'][c.armq['l']]
            if continuing_U:
                kept = np.r_[c.armq['l'],c.handq['l'],c.handq['r']]
                target[kept] = same_U_targets['target'][kept]
            ctx = SimpleNamespace(m=e.m, d=e.d, control=c, cube=e.cube, target=target,
                                  forces=lambda forces: setattr(c, 'tip_forces', forces))
            mission = SolveMission(ctx, None, force=2.)
            if preserve_support:
                mission.weight = {'l': .84, 'r': .08}
                mission.strength['l'] = 3.1
            if preserve_L_grip:
                mission.weight = {'l': .78, 'r': .14}
            position, rotation = mission.wrist('l')
            axis = mission.frame(face)[:,2]
            arm = c.armq['l']
            goal, pe, re = c.arm_ik('l', position - clearance*axis, rotation, target[arm])
            if pe > .0005 or re > .005:
                raise RuntimeError('left clearance shift unreachable')
            if preserve_support and clearance:
                goal = target[arm] + goal - e.d.qpos[arm]
            if not continuing_L and not continuing_U:
                c.command[:] = target[c.actq]
            planned_turn.update(mission=mission, target=target, left_start=target[arm].copy(),
                                left_goal=goal, prep_steps=0, stroke_steps=0)
            if thumb_shift:
                thumb = c.fingerq['l']['thumb']
                site = e.m.site('l_thumb_grip').id
                opposite = e.m.site('l_index_grip').id
                outward = e.d.site_xpos[site] - e.d.site_xpos[opposite]
                outward /= max(np.linalg.norm(outward), 1e-9)
                opening = cfg.get('U_thumb_radial_open_m', 0.)
                position = e.d.site_xpos[site][None, :] - thumb_shift*axis + opening*outward
                fitted, residual = c.fit_points('l', position, e.d.qpos, arm=False,
                                                 fingers=('thumb',), max_nfev=60)
                if residual > .0005:
                    raise PlanningFailure('U support thumb adjustment not reachable')
                start = target[thumb].copy()
                goal = start + fitted[thumb] - e.d.qpos[thumb]
                planned_turn['thumb_targets'] = (thumb, start, goal)
                result['U_support_thumb_trim'] = dict(request_m=thumb_shift,
                                                       max_joint_change_rad=float(np.max(np.abs(goal-start))))
        b = planned_turn
        mission = b['mission']
        target = b['target']
        prep = b['prep_steps'] * e.dt
        trim_loaded_U = face == 'U' and clearance > 0.
        preparation_s = 0. if (continuing_L or continuing_U) else .48 if trim_loaded_U or thumb_shift else .9 if clearance else .08
        if prep < preparation_s:
            if preserve_L_grip:
                mission.strength['r'] = 2.6 + 2.4*smooth(min(1., prep/.65))
            if not preserve_support or trim_loaded_U:
                duration = .35 if trim_loaded_U else .65
                target[c.armq['l']] = b['left_start'] + smooth(min(1., prep/duration))*(b['left_goal']-b['left_start'])
            if thumb_shift:
                thumb, start, goal = b['thumb_targets']
                target[thumb] = start + smooth(min(1., prep/.35))*(goal-start)
                mission.strength['r'] = 3.8
            b['prep_steps'] += 1
        else:
            if 'stroke' not in b:
                native_timing = (face == 'F' and cfg.get('overlap_second_pair')
                                 or row['interval'] in (15, 18, 25, 33, 40)
                                 or row['interval'] in (65, 72) and cfg.get('tail_native_stroke_timing')
                                 or face == 'L' and cfg.get('L_fast_quarters'))
                if native_timing:
                    center,_ = mission.cube_pose()
                    axis = mission.frame(face)[:,2]
                    p0,R0 = mission.wrist('r')
                    angle = (-1 if len(move) == 1 else 1) * np.pi/2
                    def goals(t):
                        rotation = Rotation.from_rotvec(axis*angle*t).as_matrix()
                        return {'r': (center+rotation@(p0-center), rotation@R0)}
                    path = mission.plan(goals,['r'],layer=(face,angle),samples=97,tolerance=(.0005,.005))
                    # Keep the last quarter of the path on the original speed profile.
                    boosted_segments = 3*(len(path)-1)//4 if stroke_rate else 0
                    knots,ramp = ramped_path_clock(path,c.armq['r'],.83,.37,
                                                    free_edges=boosted_segments,free_rate=stroke_rate)
                    if boosted_segments:
                        motors = np.flatnonzero(np.isin(c.actq,c.armq['r']))
                        native = [c.limits[e.m.joint(int(c.actj[j])).name]['velocity'] for j in motors]
                        b['stroke_rate'] = (knots[boosted_segments], motors, np.minimum(stroke_rate,native))
                    duration = knots[-1]+ramp
                    b.update(native_timing_knots=knots, native_timing_ramp=ramp)
                else:
                    path = mission.stroke_path(face, len(move) == 1)
                    max_slope = np.max(np.abs(np.diff(path, axis=0)))*(len(path)-1)
                    rates = c.rate[np.isin(c.actq, c.armq['r'])]
                    duration = max(3.0, 1.9*float(max_slope)/min(.9, float(rates.min())))
                b.update(stroke=path,duration=duration,knots=np.linspace(0.,1.,len(path)))
                result.setdefault('planned_strokes',{})[str(row['interval'])] = dict(nodes=len(path),duration_s=duration,clearance_m=clearance)
            b['stroke_steps'] += 1
            elapsed = b['stroke_steps']*e.dt
            pinch_ramp = smooth(min(1., elapsed/.6))
            mission.strength['l'] = 3.1 if preserve_support else 2. + (cfg['L2_support_pinch_N'] - 2.)*pinch_ramp
            mission.strength['r'] = 5. if preserve_L_grip else 2. + (cfg['L2_turn_pinch_N'] - 2.)*pinch_ramp
            progress = smooth(min(1., elapsed/b['duration']))
            if 'native_timing_knots' in b:
                knots = b['native_timing_knots']
                t = ramped_progress(elapsed,knots[-1],b['native_timing_ramp'])
                progress = float(np.interp(t,knots,b['knots']))
            endpoint_relaxation = cfg['L2_terminal_relax_fraction'] if face == 'L' else 0.
            motor_progress = progress - endpoint_relaxation * smooth(float(np.clip((elapsed - b['duration']) / .45, 0., 1.)))
            target[c.armq['r']] = [np.interp(motor_progress, b['knots'], column) for column in b['stroke'].T]
            b['reference_tick'] = float(row['start'] + (row['end']-row['start'])*progress)
            expected, error = e.cube.decode(e.d, tolerance_deg=3)
            if elapsed >= b['duration']:
                if preserve_support:
                    age = elapsed-b['duration']
                    ramp, right_target, left_delta = .25, 1.8, 0.
                    if face == 'B' and 'B_terminal_support_target_N' in cfg:
                        left_target = cfg['B_terminal_support_target_N']
                        if not 2. <= left_target <= 3.8:
                            raise ValueError('B terminal support pressure outside diagnostic range')
                        left_delta = left_target - 3.1
                    if face == 'B' and b_start is not None:
                        if b_profile == 'slower':
                            ramp = .40
                        elif b_profile == 'stronger':
                            right_target = 2.25
                        elif b_profile == 'feedback':
                            ramp = .40
                            right_target = 1.8+b_balance
                            left_delta = -.5*b_balance
                        elif b_profile == 'support':
                            left_delta = .35
                        elif b_profile == 'less_turner':
                            right_target = 1.55
                    fraction = smooth(float(np.clip(age/ramp,0.,1.)))
                    mission.strength['r'] += (right_target-mission.strength['r'])*fraction
                    mission.strength['l'] += left_delta*fraction
                elif preserve_L_grip:
                    fraction = smooth(float(np.clip((elapsed-b['duration'])/.45,0.,1.)))
                    mission.strength['r'] += (2.8-mission.strength['r'])*fraction
                elif expected != expected_L2 and not (direct_U2 and row['interval'] in (15,18)):
                    mission.strength['r'] = .45
            if elapsed > b['duration'] + 2.5:
                raise RuntimeError(f'planned {face} stroke did not align: {error:.3f} deg')
        mission.pressure()
        if thumb_shift and 'l_thumb_grip' in c.tip_forces:
            minimum = cfg.get('U_left_thumb_hold_fraction', 1.)
            fraction = smooth(min(1., prep/.28))
            c.tip_forces['l_thumb_grip'] *= 1. - fraction*(1. - minimum)
        if 'stroke_rate' in b and t < b['stroke_rate'][0]:
            _, motors, rate = b['stroke_rate']
            old_rate = c.rate[motors].copy()
            c.rate[motors] = np.maximum(old_rate,rate)
            try:
                c.step(target)
            finally:
                c.rate[motors] = old_rate
        else:
            c.step(target)

    planned_carry = {}
    def path_duration(path, side, minimum):
        slope = np.max(np.abs(np.diff(path, axis=0)))*(len(path)-1)
        rate = c.rate[np.isin(c.actq, c.armq[side])].min()
        return max(minimum, 1.90*float(slope)/min(.9, float(rate)))
    def ramped_path_clock(path, joints, margin, ramp, free_edges=0, free_rate=None, free_columns=None):
        # Match each path column to its actual actuator, including arm order.
        mapping_to_actuator = {position: act for act, position in enumerate(c.actq)}
        rates = np.minimum(cfg.get('overlap_rate_ceiling',.9), c.rate[[mapping_to_actuator[j] for j in joints]])
        segment_rates = np.broadcast_to(rates, (len(path)-1, len(rates))).copy()
        if free_edges and free_rate is not None:
            physical = np.array([c.limits[e.m.joint(int(c.actj[mapping_to_actuator[j]])).name]['velocity']
                                 for j in joints])
            boosted = np.minimum(np.asarray(free_rate, dtype=float), physical)
            if free_columns is not None:
                boosted = np.where(free_columns, boosted, rates)
            taper_count = min(free_edges, 9)
            gain = np.ones(free_edges)
            gain[-taper_count:] = np.linspace(1., 0., taper_count)
            segment_rates[:free_edges] += gain[:,None]*np.maximum(boosted-rates,0.)
        segments = np.max(np.abs(np.diff(path,axis=0))/segment_rates,axis=1)/margin
        knots = np.r_[0.,np.cumsum(np.maximum(segments,1e-6))]
        return knots, min(ramp, knots[-1])

    def ramped_progress(elapsed, effective_duration, ramp):
        total = effective_duration + ramp
        t = float(np.clip(elapsed, 0., total))
        if t < ramp:
            return .5*t*t/ramp
        if t <= total-ramp:
            return t-.5*ramp
        return effective_duration-.5*(total-t)**2/ramp

    def has_retreat_clearance(mission, free, margin, qpos=None):
        model = mission.clearance_model
        probe = mission.k
        probe.qpos[:] = e.d.qpos if qpos is None else qpos
        mujoco.mj_kinematics(model,probe)
        mujoco.mj_comPos(model,probe)
        mujoco.mj_collision(model,probe)
        prefix = ('L_', 'left_') if free == 'l' else ('R_', 'right_')
        for contact in probe.contact:
            bodies = model.geom_bodyid[contact.geom]
            if 0 in bodies:
                continue
            matches = [(model.body(int(body)).name or '').startswith(prefix) for body in bodies]
            if any(matches) and not all(matches) and contact.dist < margin:
                return False
        return True

    def independent_release(bearer, free):
        bearing = 0 if bearer == 'l' else 1
        return min(pinch_contacts()[bearing]) >= .5 and contacts()[1-bearing] <= .1

    def retreated_target(b, target, free, elapsed):
        if 'retreat_knots' in b:
            knots, ramp = b['retreat_knots'], b['retreat_ramp']
            progress = ramped_progress(elapsed,knots[-1],ramp)
        else:
            knots = np.linspace(0.,1.,len(b['retreat']))
            progress = smooth(min(1.,elapsed/b['retreat_time']))
        target[c.armq[free]] = [np.interp(progress,knots,col) for col in b['retreat'].T]

    def joint_space_f_staging(mission,bearer,free,row,receive,empty_rate,loaded_rate):
        # Plan the free arm in the final holder configuration, then check the
        # entire synchronized path against the moving cube and both robot arms.
        held = serial_holder_path(mission,bearer,row)
        center,root = mission.cube_pose()
        probe = e.scratch
        probe.qpos[:] = reference_q[row['end']]
        mujoco.mj_kinematics(e.m,probe)
        end_center = probe.xpos[e.cube.root].copy()
        end_root = probe.xmat[e.cube.root].reshape(3,3).copy()
        cube_rotation = Rotation.from_matrix(end_root@root.T).as_rotvec()
        probe.qpos[:] = reference_q[receive['end']]
        mujoco.mj_kinematics(e.m,probe)
        wrist = wrists[1]
        align = end_root @ probe.xmat[e.cube.root].reshape(3,3).T
        reach = end_center + align@(probe.xpos[wrist]-probe.xpos[e.cube.root])
        orientation = align@probe.xmat[wrist].reshape(3,3)
        outward = reach-end_center
        outward /= max(np.linalg.norm(outward),1e-9)
        root_q = e.m.joint('cube:cube:rot').qposadr[0]
        translations = [e.m.joint('cube:cube:t'+axis).qposadr[0] for axis in 'xyz']
        static_center = e.m.body_pos[e.cube.root]
        arms = np.r_[c.armq[bearer],c.armq[free]]
        initial = e.d.qpos.copy()
        final_geometry = initial.copy()
        final_geometry[c.armq[bearer]] = held[-1]
        final_geometry[root_q:root_q+4] = Rotation.from_matrix(end_root).as_quat(scalar_first=True)
        final_geometry[translations] = end_center-static_center
        def interpolate(path,t):
            clock = np.linspace(0.,1.,len(path))
            return np.array([np.interp(t,clock,col) for col in path.T])
        best = None
        trials = result.setdefault('F_joint_staging_screen',[])
        for gap in (.052,.065,.042):
            if stop_requested():
                raise InterruptedError('requested safe stop during F joint waypoint planning')
            q,pe,re = c.arm_ik(free,reach+gap*outward,orientation,reference_q[receive['end'],c.armq[free]],attempts=8)
            if pe>.001 or re>.012:
                trials.append(dict(gap_m=gap,rejected='unreachable staging endpoint'))
                continue
            try:
                approach,_ = mission.joint_path(free,q,carried=False,max_nodes=520,base=final_geometry)
            except PlanningFailure as exc:
                trials.append(dict(gap_m=gap,rejected=str(exc)))
                continue
            for delay in (.25,.45,.6,.75):
                if stop_requested():
                    raise InterruptedError('requested safe stop during F path synchronization')
                planned = []
                for t in np.linspace(0.,1.,121):
                    f = smooth(float(np.clip((t-delay)/(1.-delay),0.,1.)))
                    h = interpolate(held,t)
                    p = interpolate(approach,f)
                    state = initial.copy()
                    state[arms] = np.r_[h,p]
                    state[root_q:root_q+4] = Rotation.from_matrix(Rotation.from_rotvec(cube_rotation*t).as_matrix()@root).as_quat(scalar_first=True)
                    state[translations] = center+t*(end_center-center)-static_center
                    if not has_retreat_clearance(mission,free,.003,state):
                        break
                    planned.append(state[arms])
                if len(planned) != 121:
                    trials.append(dict(gap_m=gap,delay=delay,rejected='moving clearance',fraction=float(t)))
                    continue
                path = np.asarray(planned)
                if np.max(np.abs(np.diff(path,axis=0))) > .045:
                    trials.append(dict(gap_m=gap,delay=delay,rejected='synchronized node spacing'))
                    continue
                boost = np.r_[np.full(len(c.armq[bearer]),loaded_rate or 0.),np.full(len(c.armq[free]),empty_rate or 0.)]
                knots,ramp = ramped_path_clock(path,arms,cfg['overlap_rate_fraction'],.38,
                                               free_edges=len(path)-1,free_rate=boost)
                duration = float(knots[-1]+ramp)
                trials.append(dict(gap_m=gap,delay=delay,planned_s=duration))
                if best is None or duration<best['duration']:
                    best = dict(carry=path,joints=arms,knots=knots,ramp=ramp,duration=duration)
        return best

    def overlapping_carry(row, lead_override=None):
        interval = row['interval']
        # face, reference orientation interval, pregrasp interval, lead, candidates, result name
        carry_phases = {
            27: ('B', 27, 28, 'overlap_B_lead_s', 'overlap_B_candidates', 'B'),
            31: ('B',31,31,'B_left_pre_carry_retreat_s' if cfg.get('B_left_pre_carry_retreat_s') else None,'B_left_carry_options','B_left'),
            35: ('D', 36, 37, 'D_overlap_retreat_lead_s', 'D_overlap_candidates', 'D'),
            39: ('D', 39, 39, 'D_left_retreat_lead_s', 'D_left_carry_options', 'D_left'),
            42: ('L', 43, 44, 'L_overlap_retreat_lead_s', 'L_overlap_candidates', 'L'),
            59: ('U', 59, 60, 'U_overlap_retreat_lead_s', 'U_overlap_candidates', 'U'),
            63: ('U', 63, 63, None, 'U_left_carry_options', 'U_left'),
            67: ('R', 68, 69, 'R_tail_overlap_retreat_lead_s', 'R_tail_overlap_candidates', 'R_tail'),
            71: ('R', 71, 71, 'R_tail_left_retreat_lead_s', 'R_tail_left_carry_options', 'R_tail_left'),
        }
        if cfg.get('R_early_second_transfer_options'):
            carry_phases[23] = ('R', 23, 24, 'overlap_second_lead_s', 'R_early_second_transfer_options', 'R_early_second')
        if cfg.get('F_after_L2_options'):
            carry_phases[52] = ('F', 52, 53, 'overlap_retreat_lead_s', 'F_after_L2_options', 'F_entry')
        if cfg.get('F_second_transfer_options'):
            carry_phases[55] = ('F', 55, 56, 'overlap_second_lead_s', 'F_second_transfer_options', 'F_second')
        rate_keys = {
            20: 'R_early_empty_arm_command_rate', 23: 'R_early_empty_arm_command_rate',
            27: 'B_empty_arm_command_rate', 31: 'B_empty_arm_command_rate',
            35: 'D_loaded_transfer_empty_arm_rate', 39: 'D_loaded_transfer_empty_arm_rate',
            42: 'L_carry_empty_arm_command_rate',
            52: 'F_empty_arm_command_rate', 55: 'F_empty_arm_command_rate',
            59: 'U_empty_arm_command_rate', 63: 'U_empty_arm_command_rate',
            67: 'R_tail_empty_arm_command_rate', 71: 'R_tail_empty_arm_command_rate',
        }
        empty_rate = cfg.get(rate_keys.get(interval, ''))
        if empty_rate is not None and not 1.2 < empty_rate <= 2.:
            raise ValueError('free-arm command rate outside diagnostic range')
        first = interval in (20, 31, 39, 52, 63, 71)
        bearer, free = ('r','l') if first else ('l','r')
        profile = carry_phases.get(interval)
        combined_carry = profile is not None
        if profile:
            face, center_interval, receive_interval, lead_key, candidate_key, result_name = profile
            lead = cfg.get(lead_key, .55) if lead_key else 0.
        else:
            face = 'R' if interval in (20, 23) else 'F'
            center_interval, receive_interval = interval, interval + 1
            lead = cfg['overlap_retreat_lead_s'] if first else cfg['overlap_second_lead_s']
        if interval == 20:
            lead = cfg.get('R_early_first_retreat_lead_s',lead)
        if lead_override is not None:
            lead = lead_override
        receive = mapping[receive_interval]
        b = planned_carry
        if not b:
            target = e.d.qpos.copy()
            ctx = SimpleNamespace(m=e.m,d=e.d,control=c,cube=e.cube,target=target,
                                  forces=lambda forces: setattr(c,'tip_forces',forces))
            mission = SolveMission(ctx,None,force=3.)
            mission.closed[free] = False
            mission.weight[bearer] = .92
            lp,lr = mission.wrist(free)
            center,_ = mission.cube_pose()
            radial = lp-center
            radial /= max(np.linalg.norm(radial),1e-9)
            b.update(mission=mission, target=target, steps=0, carry_steps=0)
            if lead:
                distance = cfg.get('F_second_retreat_distance_m', .055) if interval == 55 else .055
                offset = distance*radial
                if interval == 27:
                    height = cfg.get('B_initial_retreat_height_m',0.)
                    if not -.035 <= height <= .035:
                        raise ValueError('B initial retreat height outside diagnostic range')
                    offset = offset + np.array([0.,0.,height])
                    separation = cfg.get('B_initial_thumb_separation_m',0.)
                    if not 0. <= separation <= .05:
                        raise ValueError('B thumb separation retreat outside diagnostic range')
                    if separation:
                        between = (e.d.xpos[e.m.body('R_thumb_dip').id]-
                                   e.d.xpos[e.m.body('L_thumb_pip').id])
                        offset += separation*between/max(np.linalg.norm(between),1e-9)
                retreat_profile = {20: ('R_early_overlap_retreat_offsets', 'R_early'),
                                   23: ('R_early_second_retreat_offsets', 'R_early_second'),
                                   55: ('F_second_overlap_retreat_offsets', 'F_second')}.get(interval)
                options = cfg.get(retreat_profile[0]) if retreat_profile else None
                if options:
                    retreat_name = retreat_profile[1]
                    screen_exit = interval in cfg.get('clearance_ranked_retreat_phases', [])
                    available = []
                    for radius, side_shift, height, roll_deg, pitch_deg in options:
                        if stop_requested():
                            raise InterruptedError('requested safe boundary stop during retreat screening')
                        lateral = np.cross([0.,0.,1.], radial)
                        lateral /= max(np.linalg.norm(lateral), 1e-9)
                        trial = radius*radial + side_shift*lateral + np.array([0.,0.,height])
                        rotation = np.deg2rad(roll_deg)*radial + np.deg2rad(pitch_deg)*lateral
                        record = dict(radial_m=radius, lateral_m=side_shift, height_m=height,
                                      roll_deg=roll_deg, pitch_deg=pitch_deg)
                        def retreat_goal(t):
                            rotation_fraction = smooth(float(np.clip((t-.15)/.85,0.,1.)))
                            return {free:(lp+t*trial,Rotation.from_rotvec(rotation_fraction*rotation).as_matrix()@lr)}
                        try:
                            path = mission.plan(retreat_goal,[free],
                                                samples=31,free=True,escape=True)
                        except PlanningFailure as exc:
                            record['rejected'] = str(exc)
                        else:
                            if screen_exit:
                                end = target.copy()
                                end[c.armq[free]] = path[-1]
                                record['endpoint_clearance_verified'] = has_retreat_clearance(mission,free,.004,end)
                                knots, ramp = ramped_path_clock(path,c.armq[free],.80,.26)
                                record['planned_s'] = float(knots[-1]+ramp)
                            else:
                                knots = ramp = None
                                record['planned_s'] = path_duration(path,free,1.)
                            if not screen_exit or record['endpoint_clearance_verified']:
                                available.append((record['planned_s'], path, record, knots, ramp))
                        result.setdefault(f'{retreat_name}_retreat_screen', []).append(record)
                    if not available:
                        raise PlanningFailure(f'no continuous {retreat_name} retreat from the live grasp')
                    duration, retreat, chosen, clock_knots, clock_ramp = min(available,key=lambda item:item[0])
                    result[f'{retreat_name}_selected_retreat'] = chosen
                    if screen_exit:
                        b.update(retreat_knots=clock_knots,retreat_ramp=clock_ramp)
                        lead = max(lead,duration+.12)
                        b['retreat_lead'] = lead
                else:
                    retreat = mission.plan(lambda t:{free:(lp+t*offset,lr)},[free],
                                           samples=31,free=True,escape=True)
                b.update(retreat=retreat, retreat_time=path_duration(retreat,free,1.))
            c.command[:] = target[c.actq]
        mission,target = b['mission'], b['target']
        lead = b.get('retreat_lead',lead)
        elapsed = b['steps']*e.dt
        tuck = cfg.get('F_second_free_finger_tuck') if interval == 55 else None
        if tuck and 'tuck_ids' not in b:
            ids = np.array([e.m.joint(name).qposadr[0] for name in tuck])
            if not np.all(np.isin(ids,c.handq[free])) or max(map(abs,tuck.values())) > .25:
                raise ValueError('F free-hand shape outside diagnostic range')
            lower,upper = c.qbounds(ids)
            b['tuck_ids'] = ids
            b['tuck_initial'] = target[ids].copy()
            b['tuck_target'] = np.clip(target[ids]+list(tuck.values()),lower,upper)
        if tuck and independent_release(bearer,free):
            u = smooth(float(np.clip((elapsed-.12)/.32,0.,1.)))
            target[b['tuck_ids']] = (1-u)*b['tuck_initial']+u*b['tuck_target']
        event_phases = cfg.get('retreat_trigger_phases', (42,52,55))
        event_enabled = cfg.get('state_triggered_retreat', False) and interval in event_phases
        if interval in (20,23):
            loaded_rate = cfg.get('R_early_loaded_arm_command_rate')
        elif interval in (27,31):
            loaded_rate = cfg.get('B_loaded_arm_command_rate')
        elif interval in (35,39):
            loaded_rate = cfg.get('D_loaded_transfer_bearer_rate')
        elif interval in (42,52,55):
            loaded_rate = cfg.get('middle_loaded_arm_command_rate')
        else:
            loaded_rate = cfg.get('tail_loaded_arm_command_rate') if interval in (59,63,67,71) else None
        # Command rate is clipped again by each joint's native limit in both
        # timing and execution. Native velocity, contact and stability remain
        # monitored from the integrated state.
        if loaded_rate is not None and not 1.2 < loaded_rate <= 2.0:
            raise ValueError('loaded carry command rate outside diagnostic range')
        early = False
        if event_enabled and 'carry' not in b and elapsed < lead and elapsed >= .32:
            gap = has_retreat_clearance(mission, free, .003) if b['steps'] % 10 == 0 else b.get('gap_ok', False)
            b['gap_ok'] = gap
            ready = gap and independent_release(bearer, free)
            b['ready_for_carry_steps'] = b.get('ready_for_carry_steps',0)+1 if ready else 0
            early = b['ready_for_carry_steps'] >= 60 and not b.get('early_plan_rejected',False)
        if (elapsed < b.get('next_carry_screen', lead) and not early and 'carry' not in b):
            retreated_target(b,target,free,elapsed)
        else:
            if 'carry' not in b:
                center,root = mission.cube_pose()
                lp,lr = mission.wrist(free)
                rp,rr = mission.wrist(bearer)
                def plan_overlap(yaw_deg, bow_m, start_delay, lift_m=0., extra_clearance_m=0., center_reduction=0., free_roll_deg=0., next_carry_fraction=0., lateral_bow_m=0., holder_wait=0., park_fraction=0., preview=True):
                    probe = e.scratch
                    probe.qpos[:] = reference_q[mapping[center_interval]['end']]
                    mujoco.mj_kinematics(e.m,probe)
                    end_center = probe.xpos[e.cube.root].copy()
                    end_root = probe.xmat[e.cube.root].reshape(3,3).copy()
                    if next_carry_fraction:
                        if interval != 52 or not 0. < next_carry_fraction <= .55:
                            raise ValueError('F handover preview blend outside diagnostic range')
                        probe.qpos[:] = reference_q[mapping[55]['end']]
                        mujoco.mj_kinematics(e.m,probe)
                        later_center = probe.xpos[e.cube.root]
                        later_root = probe.xmat[e.cube.root].reshape(3,3)
                        future_rotation = Rotation.from_matrix(later_root@end_root.T).as_rotvec()
                        end_center += next_carry_fraction*(later_center-end_center)
                        end_root = Rotation.from_rotvec(next_carry_fraction*future_rotation).as_matrix()@end_root
                    end_center += center_reduction*(center-end_center)
                    yaw = np.deg2rad(cfg.get('overlap_end_yaw_deg' if first else 'overlap_second_yaw_deg',0.))
                    if combined_carry:
                        yaw = np.deg2rad(yaw_deg)
                    axis = end_root @ NORMALS[FACES.index(face)]
                    end_root = Rotation.from_rotvec(yaw*axis).as_matrix() @ end_root
                    probe.qpos[:] = reference_q[receive['end']]
                    mujoco.mj_kinematics(e.m,probe)
                    ref_rot = probe.xmat[e.cube.root].reshape(3,3)
                    ref_pos = probe.xpos[e.cube.root]
                    next_rotation = end_root @ ref_rot.T @ probe.xmat[wrists[0 if free=='l' else 1]].reshape(3,3)
                    next_position = end_center + end_root @ ref_rot.T @ (probe.xpos[wrists[0 if free=='l' else 1]]-ref_pos)
                    outward = next_position-end_center
                    outward /= max(np.linalg.norm(outward),1e-9)
                    next_position += (cfg['overlap_pregrasp_clearance_m']+extra_clearance_m)*outward
                    rot = Rotation.from_matrix(end_root@root.T).as_rotvec()
                    arm_rot = Rotation.from_matrix(next_rotation@lr.T).as_rotvec()
                    clearance_axis = lp - center
                    clearance_axis /= max(np.linalg.norm(clearance_axis),1e-9)
                    lateral_axis = np.cross([0.,0.,1.],clearance_axis)
                    lateral_axis /= max(np.linalg.norm(lateral_axis),1e-9)
                    clearance_bow = 0. if first else cfg.get('overlap_second_outward_bow_m',0.)
                    if row['interval'] == 20:
                        clearance_bow = cfg.get('overlap_R_outward_bow_m',0.)
                    if combined_carry:
                        clearance_bow = bow_m
                    def object_goal(t):
                        u = float(np.clip((t-holder_wait)/(1.-holder_wait),0.,1.)) if holder_wait else t
                        return center+u*(end_center-center),Rotation.from_rotvec(rot*u).as_matrix()@root
                    delay = 0. if first else cfg.get('overlap_second_phase_delay',0.)
                    if combined_carry:
                        delay = start_delay
                    def goals(t):
                        p,R = object_goal(t)
                        f = smooth(float(np.clip((t-delay)/(1.-delay),0.,1.)))
                        free_rotation = Rotation.from_rotvec(arm_rot*f).as_matrix()@lr
                        if free_roll_deg:
                            roll = np.deg2rad(free_roll_deg)*np.sin(np.pi*t)**2
                            free_rotation = Rotation.from_rotvec(roll*clearance_axis).as_matrix()@free_rotation
                        free_bow = (clearance_bow*clearance_axis+lateral_bow_m*lateral_axis+
                                    np.array([0.,0.,lift_m]))
                        if park_fraction:
                            if not 0.12 <= park_fraction <= .55 or delay < park_fraction:
                                raise ValueError('park must finish before the free-arm approach')
                            park_progress = smooth(min(1., t/park_fraction))
                            free_position = lp+park_progress*free_bow+f*(next_position-lp-free_bow)
                        else:
                            free_position = lp+f*(next_position-lp)+np.sin(np.pi*t)*free_bow
                        return {bearer:(p+R@root.T@(rp-center),R@root.T@rr),
                                free:(free_position,free_rotation)}
                    path = mission.plan(goals,[bearer,free],object_goal=object_goal,samples=41)
                    joints = np.r_[c.armq[bearer],c.armq[free]]
                    free_columns = np.isin(joints, c.armq[free]) if empty_rate else None
                    boost = empty_rate
                    if loaded_rate:
                        boost = np.where(np.isin(joints,c.armq[free]), empty_rate or 0., loaded_rate)
                        free_columns = None
                    knots,ramp = ramped_path_clock(path,joints,cfg['overlap_rate_fraction'],.38,
                        free_edges=len(path)-1 if boost is not None else 0, free_rate=boost,
                        free_columns=free_columns)
                    receive_seconds, stroke_seconds = 0., 0.
                    if preview and cfg.get('screen_transfer_endpoints') and interval in (42,52,55):
                        # Preview only, in the planning model. Actual control replans from the integrated state.
                        base = e.d.qpos.copy()
                        base[joints] = path[-1]
                        root_qadr = e.m.joint('cube:cube:rot').qposadr[0]
                        base[root_qadr:root_qadr+4] = Rotation.from_matrix(end_root).as_quat(scalar_first=True)
                        for label, value in zip('xyz',end_center-e.m.body_pos[e.cube.root]):
                            base[e.m.joint('cube:cube:t'+label).qposadr[0]] = value
                        contact_position = next_position-(cfg['overlap_pregrasp_clearance_m']+extra_clearance_m)*outward
                        pregrasp = mission.plan(
                            lambda u:{free:(next_position+u*(contact_position-next_position),next_rotation)},
                            [free], base=base, samples=9, tolerance=(.001,.015))
                        if np.max(np.abs(pregrasp[0]-path[-1][len(c.armq[bearer]):])) > .025:
                            raise PlanningFailure('preview receive IK did not join the carry')
                        rec_knots, rec_ramp = ramped_path_clock(pregrasp,c.armq[free],.82,.16)
                        receive_seconds = float(rec_knots[-1]+rec_ramp)
                        if interval == 55:
                            base[c.armq[free]] = pregrasp[-1]
                            base[c.handq[free]] = reference_q[receive['end'],c.handq[free]]
                            c.couple(base)
                            def turn_goal(u):
                                rot = Rotation.from_rotvec(-np.pi/2*u*axis).as_matrix()
                                return {free:(end_center+rot@(contact_position-end_center),rot@next_rotation)}
                            stroke = mission.plan(turn_goal,[free],base=base,layer=('F',-np.pi/2),
                                                  samples=97,tolerance=(.0005,.005))
                            st_knots, st_ramp = ramped_path_clock(stroke,c.armq[free],.83,.37)
                            stroke_seconds = float(st_knots[-1]+st_ramp)
                    duration = float(knots[-1]+ramp)
                    return dict(carry=path, joints=joints, knots=knots, ramp=ramp, duration=duration,
                                predicted_receive_s=receive_seconds, predicted_stroke_s=stroke_seconds,
                                score=duration+receive_seconds+stroke_seconds)

                candidates = cfg[candidate_key] if combined_carry else [(0., 0., 0.)]
                screen_key = f'{result_name}_carry_path_screen' if combined_carry else None
                chosen_key = f'{result_name}_selected_carry' if combined_carry else None
                best = None
                for values in candidates:
                    candidate = dict(zip(('yaw_deg', 'bow_m', 'delay', 'lift_m', 'extra_clearance_m', 'center_reduction', 'free_roll_deg', 'next_carry_fraction', 'lateral_bow_m', 'holder_wait', 'park_fraction'), values))
                    if stop_requested():
                        result['safe_boundary_stop_requested'] = True
                        raise InterruptedError('requested safe boundary stop during path screening')
                    try:
                        plan = plan_overlap(*values)
                    except PlanningFailure as exc:
                        if not combined_carry:
                            raise
                        result.setdefault(screen_key, []).append(dict(
                            **candidate, rejected=str(exc)))
                        continue
                    if combined_carry:
                        result.setdefault(screen_key, []).append(dict(
                            **candidate, planned_s=plan['duration'], receive_preview_s=plan['predicted_receive_s'],
                            stroke_preview_s=plan['predicted_stroke_s'], score_s=plan['score']))
                    if best is None or plan['score'] < best['score']:
                        best = plan
                        if combined_carry:
                            result[chosen_key] = candidate
                if best is None and not early and cfg.get('screen_transfer_endpoints') and interval in (42,52,55):
                    fallback = []
                    for values in candidates:
                        if stop_requested():
                            raise InterruptedError('requested safe boundary stop during carry fallback screening')
                        try:
                            fallback.append(plan_overlap(*values, preview=False))
                        except PlanningFailure:
                            continue
                    if fallback:
                        best = min(fallback,key=lambda x:x['duration'])
                        result.setdefault('transfer_preview_fallback', []).append(interval)
                if best is None and interval == 55 and lead_override == 0. and cfg.get('F_joint_staging'):
                    best = joint_space_f_staging(mission,bearer,free,row,receive,empty_rate,loaded_rate)
                if best is None:
                    retry_until = max(lead,cfg.get('F_second_retry_fixed_until_s',lead)) if interval == 55 and lead_override is None else lead
                    if not early and elapsed + 1e-9 >= retry_until:
                        raise PlanningFailure(f'no {face} two-arm positioning path satisfied clearance')
                    if early:
                        b['early_plan_rejected'] = True
                    else:
                        b['next_carry_screen'] = min(elapsed+.06,retry_until)
                        result.setdefault('F_second_retreat_retries_s',[]).append(elapsed)
                    retreated_target(b,target,free,elapsed)
                    mission.pressure()
                    c.step(target)
                    b['steps'] += 1
                    return
                if event_enabled:
                    result.setdefault('retreat_activation', {})[str(interval)] = dict(
                        actual_s=elapsed, fixed_s=lead, early_geometry_verified=early,
                        early_plan_rejected=b.get('early_plan_rejected',False))
                b.update(best)
                result['overlap_carry_plan'] = dict(nodes=len(b['carry']), planned_s=float(b['duration']),
                                                   head_start_s=lead,
                                                   pregrasp_clearance_m=cfg['overlap_pregrasp_clearance_m'])
            b['carry_steps'] += 1
            elapsed = b['carry_steps']*e.dt*phase_rates.get(row['interval'], 1.)
            peak = cfg['L2_carry_pinch_N']
            mission.strength[bearer] = 3.+(peak-3.)*smooth(min(1.,elapsed/.50))
            if interval == 35 and 'D_bearer_end_pinch_N' in cfg:
                target_force = cfg['D_bearer_end_pinch_N']
                if not 3. <= target_force <= peak:
                    raise ValueError('D carry terminal support pressure outside diagnostic range')
                unload = smooth(float(np.clip((elapsed/b['duration']-.67)/.28,0.,1.)))
                mission.strength[bearer] += unload*(target_force-peak)
            progress = ramped_progress(elapsed,b['knots'][-1],b['ramp'])
            fraction = np.interp(progress,b['knots'],np.linspace(0.,1.,len(b['carry'])))
            b['reference_tick'] = float(row['start']+(row['end']-row['start'])*fraction)
            target[b['joints']] = [np.interp(progress,b['knots'],col) for col in b['carry'].T]
            gain = cfg.get('D_carry_neighbor_trim_gain',0.) if interval == 35 else 0.
            if gain and elapsed >= b['duration'] and independent_release(bearer,free):
                if 'neighbor_trim' not in b:
                    observed = b_thumb_observation(False)
                    error = observed['neighbor_axis_error_deg']
                    if abs(error) >= 2.85 and observed['neighbor_left_thumb_contact']:
                        center,root = mission.cube_pose()
                        axis = root @ NORMALS[FACES.index('B')]
                        theta = np.deg2rad(np.clip(-gain*error,-1.5,1.5))
                        site = e.m.site('l_thumb_grip').id
                        pad = e.d.site_xpos[site].copy()
                        goal = center + Rotation.from_rotvec(theta*axis).as_matrix()@(pad-center)
                        thumb = c.fingerq['l']['thumb']
                        fitted,residual = c.fit_points('l',goal[None,:],e.d.qpos,arm=False,
                                                      fingers=('thumb',),max_nfev=60)
                        delta = fitted[thumb]-e.d.qpos[thumb]
                        accepted = residual <= .0005 and np.max(np.abs(delta)) <= .08
                        result['D_carry_neighbor_trim'] = dict(accepted=bool(accepted),
                            angle_error_deg=error,requested_deg=float(np.rad2deg(theta)),fit_mm=float(residual*1000))
                        b['neighbor_trim'] = (elapsed,thumb,target[thumb].copy(),delta if accepted else np.zeros_like(delta))
                if 'neighbor_trim' in b:
                    begun,indices,initial,delta = b['neighbor_trim']
                    fraction = smooth(float(np.clip((elapsed-begun)/.4,0.,1.)))
                    target[indices] = initial+fraction*delta
            if elapsed > b['duration']+2.5:
                raise RuntimeError('overlap carry strict state did not settle')
        b['steps']+=1
        mission.pressure()
        free_side = 0 if free == 'l' else 1
        rate_sets = []
        if 'carry' in b and contacts()[free_side] <= .1:
            for side,limit in ((free,empty_rate),(bearer,loaded_rate)):
                if limit is None or (side == bearer and min(pinch_contacts()[1-free_side]) < .5):
                    continue
                if side not in b.setdefault('armed_rates',{}):
                    motors = np.flatnonzero(np.isin(c.actq,c.armq[side]))
                    native = [c.limits[e.m.joint(int(c.actj[j])).name]['velocity'] for j in motors]
                    b['armed_rates'][side] = (motors,np.minimum(limit,native))
                rate_sets.append(b['armed_rates'][side])
        previous = []
        try:
            for motors,rate in rate_sets:
                previous.append((motors,c.rate[motors].copy()))
                c.rate[motors] = np.maximum(c.rate[motors],rate)
            c.step(target)
        finally:
            for motors,old in previous:
                c.rate[motors] = old


    overlap_receive = {}
    receive_preposition = {}
    support_wrist_hold = {}
    solved_grip_hold = {}
    L_turn_grip = {}
    same_U_targets = {}
    if direct_U2 and e.chest.interval == 18:
        same_U_targets['target'] = e.d.qpos.copy()
        c.command[:] = e.d.qpos[c.actq]
    carry_correction_hold = {}

    def physical_overlap_receive(row):
        interval = row['interval']
        options = {31: 'B_left_carry_options', 39: 'D_left_carry_options',
                   63: 'U_left_carry_options', 71: 'R_tail_left_carry_options'}
        prefix = {31: 'B', 39: 'D', 63: 'U', 71: 'R_tail'}.get(interval)
        pregrasp = receive_preposition.setdefault(interval, {'stable_s': 0., 'ready': False})
        if interval in options and cfg.get(options[interval]) and not pregrasp['ready']:
            overlapping_carry(row)
            b = planned_carry
            if 'duration' not in b:
                overlap_receive['reference'] = row['start']
                return
            fraction = (b['reference_tick'] - row['start'])/(row['end'] - row['start'])
            overlap_receive['reference'] = row['start'] + fraction*(row['split_tick'] - row['start'])
            if b['carry_steps']*e.dt*phase_rates.get(row['interval'], 1.) >= b['duration']:
                state, angle = e.cube.decode(e.d, tolerance_deg=3)
                expected = facelets(logical_cubies(e.chest.history))[0]
                pads = pinch_contacts()
                good = state == expected and min(pads[1]) >= .5 and contacts()[0] <= .1
                pregrasp['stable_s'] = pregrasp['stable_s'] + e.dt if good else 0.
                result[f'{prefix}_left_pregrasp_carry_endpoint'] = dict(
                    angle_error_deg=float(angle), stable_s=pregrasp['stable_s'],
                    tip_loads_n=pads.tolist(), physical_s=float(e.d.time))
                if pregrasp['stable_s'] >= .1:
                    pregrasp['ready'] = True
                    planned_carry.clear()
            return
        incoming = row['incoming']
        bearer = 'r' if incoming == 'l' else 'l'
        L_clearance_checked = interval in (46,49) and cfg.get('L_collision_checked_pregrasp')
        open_key = {46: 'L_left_open_finger_reference_tick', 49: 'L_right_open_finger_reference_tick',
                    56: 'F_right_open_finger_reference_tick',
                    63: 'U_left_open_finger_reference_tick', 71: 'R_tail_open_finger_reference_tick'}
        open_tick = cfg.get(open_key.get(interval))
        approach_face = {46: 'L', 49: 'L', 56: 'F', 63: 'U', 71: 'R'}.get(interval)
        reject_early_load = L_clearance_checked or interval in (56, 63, 71) and open_tick is not None
        f_align = interval == 56 and cfg.get('F_right_receive_alignment', False)
        receiving_hand = 0 if incoming == 'l' else 1
        b = overlap_receive
        if 'mission' not in b:
            b['reference_start'] = b.get('reference', row['start'])
            target = e.d.qpos.copy()
            ctx = SimpleNamespace(m=e.m,d=e.d,control=c,cube=e.cube,target=target,
                                  forces=lambda forces: setattr(c,'tip_forces',forces))
            mission = SolveMission(ctx,None,force=cfg['L2_carry_pinch_N'])
            mission.closed[incoming] = False
            mission.weight = {bearer: .92, incoming: 0.}
            actual_center, actual_root = mission.cube_pose()
            p0, R0 = mission.wrist(incoming)
            ref = e.scratch
            ref.qpos[:] = reference_q[row['end']]
            mujoco.mj_kinematics(e.m,ref)
            rotation = actual_root @ ref.xmat[e.cube.root].reshape(3,3).T
            desired_p = actual_center + rotation@(ref.xpos[wrists[receiving_hand]]-ref.xpos[e.cube.root])
            receive_bias = np.zeros(3)
            bias_after_approach = f_align and cfg.get('F_right_receive_bias_after_approach', False)
            if f_align:
                receive_bias = np.asarray(cfg.get('F_right_receive_position_bias_m',[0.,0.,0.]),dtype=float)
                if receive_bias.shape != (3,) or not np.all(np.isfinite(receive_bias)) or np.linalg.norm(receive_bias) > .004:
                    raise ValueError('F receive wrist compensation exceeds 4 mm')
                if not bias_after_approach:
                    desired_p += actual_root@receive_bias
            desired_R = rotation@ref.xmat[wrists[0 if incoming=='l' else 1]].reshape(3,3)
            rv = Rotation.from_matrix(desired_R@R0.T).as_rotvec()
            use_open_shape = open_tick is not None
            fingers = c.handq[incoming]
            planned_base = target.copy()
            if use_open_shape:
                planned_base[fingers] = reference_q[open_tick, fingers]
                c.couple(planned_base)
            f_receive_options = cfg.get('F_right_receive_path_options') if interval == 56 else None
            varied_receive = interval == 31 or bool(f_receive_options)
            if varied_receive:
                radial = p0 - actual_center
                radial /= max(np.linalg.norm(radial),1e-9)
                choices = cfg['B_left_receive_path_options'] if interval == 31 else f_receive_options
            else:
                radial = np.zeros(3)
                choices = [] if L_clearance_checked else [(0., 0., 0.)]
            free_edges = 0
            for outward_m, vertical_m, rotation_timing in choices:
                if stop_requested():
                    result['safe_boundary_stop_requested'] = True
                    raise InterruptedError('requested safe boundary stop during receive screening')
                excursion = outward_m*radial + np.array([0.,0.,vertical_m])
                def goals(t):
                    p = p0 + t*(desired_p-p0) + np.sin(np.pi*t)*excursion
                    u = t + rotation_timing * np.sin(np.pi*t)
                    return {incoming:(p, Rotation.from_rotvec(rv*u).as_matrix() @ R0)}
                try:
                    path = mission.plan(goals, [incoming], base=planned_base,
                                        samples=97 if interval in (31, 63, 71) or f_receive_options else 25,
                                        tolerance=(.001,.015),
                                        layer=(approach_face, 0.) if use_open_shape else None)
                except PlanningFailure as exc:
                    if not varied_receive:
                        raise
                    key = 'B_left_receive_screen' if interval == 31 else 'F_right_receive_screen'
                    result.setdefault(key, []).append(dict(
                        outward_m=outward_m, vertical_m=vertical_m, rotation_timing=rotation_timing, rejected=str(exc)))
                    continue
                if varied_receive:
                    key = 'B_left_receive_screen' if interval == 31 else 'F_right_receive_screen'
                    result.setdefault(key, []).append(dict(
                        outward_m=outward_m, vertical_m=vertical_m, rotation_timing=rotation_timing, nodes=len(path)))
                break
            else:
                direction = desired_p - actual_center
                direction /= max(np.linalg.norm(direction), 1e-9)
                arm = c.armq[incoming]
                screen_key = 'L_right_joint_screen' if interval == 49 else 'L_left_joint_screen' if interval == 46 else 'B_left_joint_screen'
                for clearance in (.055, .04, .025):
                    if stop_requested():
                        result['safe_boundary_stop_requested'] = True
                        raise InterruptedError('requested safe boundary stop during joint-space screening')
                    far = desired_p + clearance*direction
                    try:
                        goal, pe, re = c.arm_ik(incoming, far, desired_R,
                                               reference_q[row['end'], arm], attempts=8)
                        if pe > .001 or re > .015:
                            raise PlanningFailure(f'pregrasp endpoint residual {pe*1000:.2f} mm / {re:.3f} rad')
                        approach, _ = mission.joint_path(incoming, goal, carried=False, base=planned_base)
                        base = planned_base.copy()
                        base[arm] = approach[-1]
                        finish = mission.plan(
                            lambda t: {incoming: (far + t*(desired_p-far), desired_R)},
                            [incoming], base=base, samples=33, tolerance=(.001,.015),
                            layer=(approach_face,0.) if use_open_shape else None)
                        if np.max(np.abs(finish[0] - approach[-1])) > .01:
                            raise PlanningFailure('pregrasp join does not preserve the joint-space branch')
                        path = np.vstack((approach, finish[1:]))
                        free_edges = len(approach)-1
                    except PlanningFailure as exc:
                        result.setdefault(screen_key, []).append(dict(
                            clearance_m=clearance, rejected=str(exc)))
                        continue
                    result.setdefault(screen_key, []).append(dict(
                        clearance_m=clearance, joint_nodes=len(approach), contact_nodes=len(finish)))
                    break
                else:
                    raise PlanningFailure('no collision-free native joint-space regrasp path')
            max_free_rate = cfg.get('L_free_arm_command_rate') if interval in (46,49) else None
            if interval == 56 and cfg.get('F_receive_free_rate'):
                max_free_rate = float(cfg['F_receive_free_rate'])
                if not 1.2 < max_free_rate <= 1.8:
                    raise ValueError('F receive free-arm rate outside diagnostic range')
                free_edges = int(.72*(len(path)-1))
            knots,ramp = ramped_path_clock(path,c.armq[incoming],.82,.16,
                                           free_edges=free_edges,free_rate=max_free_rate)
            if free_edges and max_free_rate:
                arm_positions = c.armq[incoming]
                motors = np.array([np.flatnonzero(c.actq == q)[0] for q in arm_positions])
                native = [c.limits[e.m.joint(int(c.actj[j])).name]['velocity'] for j in motors]
                b['free_rate'] = (knots[free_edges], motors, np.minimum(float(max_free_rate),native))
            fingers = c.handq[incoming]
            closed = reference_q[row['end'],fingers].copy()
            if f_align and cfg.get('F_live_pad_fit'):
                sites = [e.m.site(f'r_{name}_grip').id for name in ('thumb','index')]
                cube_rotation = ref.xmat[e.cube.root].reshape(3,3)
                b['F_fit_sites'] = sites
                b['F_fit_local_pads'] = (ref.site_xpos[sites]-ref.xpos[e.cube.root]) @ cube_rotation
            thumb_shift = cfg.get('B_left_thumb_inward_m', 0.) if interval == 31 else 0.
            if thumb_shift:
                if not .0005 <= thumb_shift <= .004:
                    raise ValueError('B support thumb shift outside 0.5–4 mm diagnostic range')
                nominal = planned_base.copy()
                nominal[c.armq[incoming]] = path[-1]
                nominal[fingers] = closed
                site, other = [e.m.site(f'l_{f}_grip').id for f in ('thumb','index')]
                model_pose = c.fk(nominal)
                pad = model_pose.site_xpos[site].copy()
                chord = pad - model_pose.site_xpos[other]
                chord /= np.linalg.norm(chord)
                away = -actual_root @ NORMALS[FACES.index('B')]
                tangent = away - np.dot(away, chord)*chord
                if np.linalg.norm(tangent) < .2:
                    raise PlanningFailure('B-axis thumb shift is almost normal to the pad')
                tangent /= np.linalg.norm(tangent)
                desired = pad + thumb_shift*tangent
                fitted, residual = c.fit_points('l', desired[None, :], nominal,
                                                 fingers=('thumb',), arm=False, max_nfev=120)
                thumb = c.fingerq['l']['thumb']
                delta = fitted[thumb] - nominal[thumb]
                achieved = c.fk(fitted).site_xpos[site] - pad
                result['B_support_thumb_plan'] = dict(
                    requested_mm=thumb_shift*1000, fit_error_mm=float(residual*1000),
                    fitted_tangent_mm=float(1000*np.dot(achieved,tangent)),
                    fitted_chord_mm=float(1000*np.dot(achieved,chord)),
                    joint_delta_rad=float(np.max(np.abs(delta))))
                if residual > .0007 or np.dot(achieved,tangent) < .65*thumb_shift or np.max(np.abs(delta)) > .24:
                    raise PlanningFailure('B support thumb shift could not be fitted within bounds')
                closed = fitted[fingers].copy()
            b.update(mission=mission,target=target,path=path,knots=knots,ramp=ramp,
                     approach_s=knots[-1]+ramp,finger_start=target[fingers].copy(),finger_end=closed,
                     finger_open=planned_base[fingers].copy(),
                     close_s=max(.34,1.875*float(np.max(np.abs(closed-target[fingers])))/1.5),steps=0,
                     initial_center=actual_center.copy())
            if (interval == 31 and cfg.get('B_left_receive_feedback')
                    or interval == 63 and cfg.get('U_left_receive_feedback') or f_align):
                wrist_id, local_position, local_rotation = targets[row['interval']]
                arm = c.armq[incoming]
                b['feedback'] = dict(wrist=wrist_id, local_position=local_position,
                                     bias=receive_bias, bias_after_approach=bias_after_approach,
                                     local_rotation=local_rotation, arm=arm, velocity=e.m.jnt_dofadr[c.armj[incoming]],
                                     offset=np.zeros(len(arm)), requested=np.zeros(len(arm)))
            if interval == 56 and cfg.get('F_receive_hold_support'):
                ids = np.flatnonzero(np.isin(c.actq,np.r_[c.armq[bearer],c.handq[bearer]]))
                b['support_hold'] = ids,e.d.ctrl[ids].copy()
            b['close_start_s'] = b['approach_s'] + (.30 if 'feedback' in b else 0.)
            if bias_after_approach:
                b['close_start_s'] += .18
            if reject_early_load:
                b['close_s'] = max(b['close_s'], .50)
            if 'feedback' in b:
                b['close_s'] = max(b['close_s'], .50)
            c.command[:] = target[c.actq]
            result['overlap_receive_plan'] = dict(approach_s=float(b['approach_s']),close_s=float(b['close_s']),
                                                  nodes=len(path),wrist_travel_m=float(np.linalg.norm(desired_p-p0)))
        clock = b['steps']*e.dt
        opening_lead = .35 if interval in (56,63,71) and open_tick is not None else 0.
        elapsed = max(0., clock-opening_lead)*phase_rates.get(interval, 1.)
        mission,target = b['mission'],b['target']
        progress = ramped_progress(elapsed,b['knots'][-1],b['ramp'])
        target[c.armq[incoming]] = [np.interp(progress,b['knots'],column) for column in b['path'].T]
        if f_align and 'close_gate_at' not in b and elapsed >= b['close_start_s']:
            pose, _ = quality(targets[56])
            result['F_right_preclose_pose'] = pose
            if pose['position_m'] <= .004 and pose['angle_deg'] <= 4.:
                if 'F_fit_local_pads' in b:
                    center,rotation = mission.cube_pose()
                    goal = center + b['F_fit_local_pads'] @ rotation.T
                    fitted,residual = c.fit_points(incoming,goal,e.d.qpos,arm=False,
                                                  fingers=('thumb','index'),max_nfev=100)
                    fingers = c.handq[incoming]
                    delta = fitted[fingers]-b['finger_end']
                    result['F_live_pad_fit'] = dict(error_mm=float(residual*1000),
                        max_change_rad=float(np.max(np.abs(delta))))
                    if residual > .0018 or np.max(np.abs(delta)) > .28:
                        raise PlanningFailure('F fit cannot reach both live pad targets within the native grasp range')
                    b['finger_end'] = fitted[fingers].copy()
                b['close_gate_at'] = elapsed
        close_at = b.get('close_gate_at', np.inf) if f_align else b['close_start_s']
        # [fgrasp-rl] dimension 1 stretches the closing ramp span itself, so the
        # action changes the closing progress increment before finger targets
        # are generated. A zero action returns close_s unchanged.
        close_span = b['close_s'] if residual_adapter is None else residual_adapter.close_span(b['close_s'])
        close = smooth(float(np.clip((elapsed-close_at)/close_span,0.,1.)))
        if residual_adapter is not None:
            residual_adapter.set_close_state(bool('close_gate_at' in b) and 0. < close < 1., close)
        if close_trace is not None:
            close_trace.append([int(step), float(e.phi), float(close),
                                float(bool('close_gate_at' in b) and 0. < close < 1.)])
        if reject_early_load and elapsed < b['approach_s']:
            pin = pinch_contacts()[0 if incoming == 'l' else 1]
            if ((elapsed < b['approach_s'] - .10 or open_tick is not None)
                    and np.max(pin) > 3):
                raise RuntimeError('unexpected contact before open-hand approach completed')
        opening = smooth(float(np.clip(clock/(.35 if opening_lead else .4),0.,1.)))
        open_fingers = b['finger_start'] + opening*(b['finger_open']-b['finger_start'])
        target[c.handq[incoming]] = open_fingers + close*(b['finger_end']-open_fingers)
        if close >= .82:
            mission.closed[incoming] = True
            mission.strength[incoming] = (1.75 if 'feedback' in b else 2.6)*smooth(float(np.clip((close-.82)/.18,0.,1.)))
        if 'feedback' in b and elapsed >= .90*b['approach_s']:
            feedback = b['feedback']
            if close <= .08 and np.max(pinch_contacts()[receiving_hand]) < .35 and b['steps'] % 10 == 0:
                probe = e.scratch
                probe.qpos[:] = e.d.qpos
                mujoco.mj_kinematics(e.m, probe)
                mujoco.mj_comPos(e.m, probe)
                center = probe.xpos[e.cube.root]
                root_rotation = probe.xmat[e.cube.root].reshape(3, 3)
                wrist = feedback['wrist']
                blend = 1.
                if feedback['bias_after_approach']:
                    blend = smooth(float(np.clip((elapsed-b['approach_s'])/.22,0.,1.)))
                local = feedback['local_position'] + blend*feedback['bias']
                position_error = center + root_rotation @ local - probe.xpos[wrist]
                desired = root_rotation @ feedback['local_rotation']
                rotation_error = Rotation.from_matrix(desired @ probe.xmat[wrist].reshape(3, 3).T).as_rotvec()
                jp, jr = np.zeros((3,e.m.nv)), np.zeros((3,e.m.nv))
                mujoco.mj_jacBody(e.m, probe, jp, jr, wrist)
                jac = np.vstack((jp[:,feedback['velocity']], .065*jr[:,feedback['velocity']]))
                error = np.r_[limited(position_error,.008), .065*limited(rotation_error,.045)]
                correction = jac.T @ np.linalg.solve(jac @ jac.T + .025**2*np.eye(6), error)
                feedback['requested'] = np.clip(feedback['offset'] + .24*correction, -.035, .035)
                result[{31: 'B_left_feedback', 56: 'F_right_feedback', 63: 'U_left_feedback'}[interval]] = dict(position_error_mm=1000*float(np.linalg.norm(position_error)),
                                                 correction_rad=float(np.max(np.abs(feedback['offset']))))
            if close <= .08 and np.max(pinch_contacts()[receiving_hand]) < .35:
                feedback['offset'] += np.clip(feedback['requested']-feedback['offset'], -.12*e.dt, .12*e.dt)
            target[feedback['arm']] += feedback['offset']
        trim_keys = {31: ('B_left_preserve_pad_trim','B_left_pad_trim'),
                     56: ('F_right_preserve_pad_trim','F_right_pad_trim'),
                     63: ('U_left_preserve_pad_trim','U_left_pad_trim')}
        trim_key = trim_keys.get(interval)
        if 'feedback' in b and trim_key and cfg.get(trim_key[0]) and np.isfinite(close_at):
            finished_at = close_at + close_span
            trim = b.setdefault('pad_trim', dict(attempts=0, offset=np.zeros(e.m.nq),
                                                start=np.zeros(e.m.nq), desired=np.zeros(e.m.nq),
                                                planned_at=finished_at))
            old = trim['offset']
            if trim['attempts'] < 2 and elapsed > finished_at + .24 + .44*trim['attempts']:
                wrist, local_position, _ = targets[row['interval']]
                mujoco.mj_forward(e.m, e.d)
                center = e.d.xpos[e.cube.root]
                root = e.d.xmat[e.cube.root].reshape(3,3)
                error = center + root@local_position - e.d.xpos[wrist]
                pins = pinch_contacts()
                if np.min(pins) >= .5 and np.linalg.norm(error) > .003:
                    arm, fingers = c.armq[incoming], c.handq[incoming]
                    initial = e.d.qpos.copy()
                    trial = initial.copy()
                    wrist_position = e.d.xpos[wrist].copy()
                    wrist_rotation = e.d.xmat[wrist].reshape(3,3).copy()
                    trial[arm], pe, re = c.arm_ik(incoming, wrist_position + .5*limited(error,.005),
                                                   wrist_rotation, initial[arm])
                    sites = [e.m.site(f'{incoming}_{finger}_grip').id for finger in ('thumb','index')]
                    fitted, fit_error = c.fit_points(incoming, e.d.site_xpos[sites].copy(), trial,
                                                      fingers=('thumb','index'), arm=False, max_nfev=60)
                    accepted = pe <= .0005 and re <= .005 and fit_error <= .0014
                    result.setdefault(trim_key[1], []).append(dict(
                        position_error_mm=float(1000*np.linalg.norm(error)), pad_fit_error_mm=float(1000*fit_error),
                        planning_accepted=bool(accepted)))
                    if accepted:
                        trim['start'] = old.copy()
                        trim['desired'][arm] = np.clip(old[arm]+trial[arm]-initial[arm], -.032,.032)
                        trim['desired'][fingers] = np.clip(old[fingers]+fitted[fingers]-initial[fingers], -.09,.09)
                        trim['planned_at'] = elapsed
                        result[trim_key[1]][-1]['commanded_arm_delta_rad'] = (trial[arm]-initial[arm]).tolist()
                trim['attempts'] += 1
            fraction = smooth(float(np.clip((elapsed-trim['planned_at'])/.28,0.,1.)))
            trim['offset'] = trim['start'] + fraction*(trim['desired']-trim['start'])
            target += trim['offset']
        if elapsed <= b['approach_s']:
            sub = np.clip(elapsed/b['approach_s'],0.,1.)
            b['reference'] = b['reference_start']+(row['split_tick']-b['reference_start'])*sub
        else:
            b['reference'] = row['split_tick']+(row['end']-row['split_tick'])*close
        b['steps'] += 1
        if elapsed > b['close_start_s']+b['close_s']+2.0:
            raise RuntimeError('overlap receive did not stabilize')
        mission.pressure()
        def receive_step():
            if 'support_hold' in b:
                actuators, ctrl = b['support_hold']
                # Release the frozen hold smoothly only after the receiver can carry load.
                receiving = 0 if incoming == 'l' else 1
                ready = min(pinch_contacts()[receiving]) >= .5
                handover = b.get('support_blend', 0.)
                if ready and not (interval == 56 and cfg.get('F_keep_bearer_through_receive')):
                    handover = min(1.,handover+e.dt/.16)
                    b['support_blend'] = handover
                step_with_support_hold(c,target,actuators,ctrl,1.-handover)
            else:
                c.step(target)
        if 'free_rate' in b and progress < b['free_rate'][0] and contacts()[0 if incoming == 'l' else 1] <= .1:
            _, motors, free_rate = b['free_rate']
            old_rate = c.rate[motors].copy()
            c.rate[motors] = np.maximum(old_rate, free_rate)
            try:
                receive_step()
            finally:
                c.rate[motors] = old_rate
        else:
            receive_step()

    def serial_holder_path(mission, side, row, base=None):
        center, root = mission.cube_pose()
        wrist_position, wrist_rotation = mission.wrist(side)
        probe = e.scratch
        probe.qpos[:] = reference_q[row['end']]
        mujoco.mj_kinematics(e.m,probe)
        target_center = probe.xpos[e.cube.root].copy()
        target_root = probe.xmat[e.cube.root].reshape(3,3).copy()
        rot = Rotation.from_matrix(target_root @ root.T).as_rotvec()
        def object_goal(t):
            return center+t*(target_center-center), Rotation.from_rotvec(rot*t).as_matrix()@root
        def goals(t):
            p,R = object_goal(t)
            return {side:(p+R@root.T@(wrist_position-center), R@root.T@wrist_rotation)}
        return mission.plan(goals,[side],object_goal=object_goal,samples=41,base=base)

    def plan_f_retreat(mission, side, free, row, lp, lr, radial, options):
        lateral = np.cross(np.array([0.,0.,1.]),radial)
        lateral /= max(np.linalg.norm(lateral),1e-9)
        outcomes = []
        best = None
        for option in options:
            outward, sideward, vertical = option[:3]
            roll, pitch = option[3:] if len(option) == 5 else (0.,0.)
            if stop_requested():
                raise InterruptedError('requested safe stop during F parking screen')
            offset = outward*radial+sideward*lateral+np.array([0.,0.,vertical])
            rotation = np.deg2rad(roll)*radial+np.deg2rad(pitch)*lateral
            record = dict(offset_m=offset.tolist(),roll_deg=roll,pitch_deg=pitch)
            def park_goal(t):
                return {free:(lp+t*offset,Rotation.from_rotvec(smooth(t)*rotation).as_matrix()@lr)}
            try:
                park = mission.plan(park_goal,[free],samples=31,free=True,escape=True)
                base = e.d.qpos.copy()
                base[c.armq[free]] = park[-1]
                carry = serial_holder_path(mission,side,row,base)
            except PlanningFailure as exc:
                record['rejected'] = str(exc)
            else:
                clk,ramp = ramped_path_clock(carry,c.armq[side],.86,.33)
                park_time = path_duration(park,free,1.)
                if cfg.get('F_serial_native_park_timing'):
                    park_knots, park_ramp = ramped_path_clock(park,c.armq[free],.81,.24)
                    park_time = float(park_knots[-1]+park_ramp)
                score = park_time+clk[-1]+ramp
                record['park_s'] = park_time
                record['score_s'] = float(score)
                if best is None or score < best[0]:
                    best = score, park
                    result['F_serial_selected_park'] = record.copy()
            outcomes.append(record)
        result['F_serial_park_screen'] = outcomes
        if best is None:
            raise PlanningFailure('no F park waypoint leaves clearance for held-cube motion')
        return best[1]

    def physical_carry(row):
        serial_f = row['interval'] == 55 and cfg.get('F_second_serial_carry',False)
        serial_rate = cfg.get('F_serial_holder_command_rate') if serial_f else None
        if serial_rate is not None and not 1.2 < serial_rate <= 2.:
            raise ValueError('F serial bearer rate outside diagnostic range')
        if serial_f and planned_carry.get('serial_overlap_active'):
            overlapping_carry(row,lead_override=0.)
            return
        if (row['interval'] == 52 and cfg.get('overlap_l2_carry')) or (
            row['interval'] == 55 and cfg.get('overlap_second_pair') and not serial_f
        ) or (row['interval'] == 20 and cfg.get('overlap_R_pair')) or (row['interval'] == 23 and cfg.get('overlap_R_second_pair')) or (row['interval'] == 27 and cfg.get('overlap_B_pair')) or (row['interval'] == 35 and cfg.get('D_overlap_candidates')) or (row['interval'] == 42 and cfg.get('L_overlap_candidates')) or (
            row['interval'] == 59 and cfg.get('U_overlap_candidates')
        ) or (row['interval'] == 67 and cfg.get('R_tail_overlap_candidates')):
            overlapping_carry(row)
            return
        b = planned_carry
        arm_parking = row['interval'] in (30, 62)
        native_park = (arm_parking and row['interval'] in cfg.get('native_timed_parking_phases', [])
                       or serial_f and cfg.get('F_serial_native_park_timing',False))
        side = 'r' if row['interval'] == 52 or arm_parking else 'l'
        free = 'l' if side == 'r' else 'r'
        if not b:
            target = e.d.qpos.copy()
            ctx = SimpleNamespace(m=e.m, d=e.d, control=c, cube=e.cube, target=target,
                                  forces=lambda forces: setattr(c, 'tip_forces', forces))
            mission = SolveMission(ctx, None, force=3.)
            mission.closed[free] = False
            mission.weight[side] = .92
            lp, lr = mission.wrist(free)
            center, _ = mission.cube_pose()
            radial = lp - center
            radial /= max(np.linalg.norm(radial), 1e-9)
            offset = .055*radial
            if serial_f:
                offset += [0.,0.,cfg['F_serial_vertical_clearance_m']]
            options = cfg.get('F_serial_park_offsets') if serial_f else None
            if options:
                retreat = plan_f_retreat(mission,side,free,row,lp,lr,radial,options)
            else:
                retreat = mission.plan(lambda t: {free: (lp + t*offset, lr)},
                                       [free], samples=31, free=True, escape=True)
            c.command[:] = target[c.actq]
            b.update(mission=mission, target=target, retreat=retreat,
                     retreat_time=path_duration(retreat,free,1.), steps=0, carry_steps=0)
            if native_park:
                knots, ramp = ramped_path_clock(retreat,c.armq[free],.81,.24 if serial_f else .22)
                b.update(retreat_knots=knots,retreat_ramp=ramp,retreat_time=float(knots[-1]+ramp))
                result.setdefault('parking_timing',{})[str(row['interval'])] = dict(
                    duration_s=b['retreat_time'],nodes=len(retreat))
        mission, target = b['mission'], b['target']
        elapsed = b['steps']*e.dt
        if arm_parking:
            retreated_target(b,target,free,elapsed)
            if native_park:
                x = ramped_progress(elapsed,b['retreat_knots'][-1],b['retreat_ramp'])
                progress = np.interp(x,b['retreat_knots'],np.linspace(0.,1.,len(b['retreat'])))
            else:
                progress = smooth(min(1., elapsed/b['retreat_time']))
            mission.strength[side] = 4.5
            b['reference_tick'] = float(row['start']+(row['end']-row['start'])*progress)
            b['duration'] = b['retreat_time']
            b['carry_steps'] = b['steps']
            if elapsed > b['duration']+2.5:
                raise RuntimeError('post-release arm park strict state did not settle')
        elif elapsed < b['retreat_time']+.08:
            retreated_target(b,target,free,elapsed)
        else:
            if 'carry' not in b:
                if (serial_f and cfg.get('F_serial_overlap_after_parking')
                        and not b.get('serial_overlap_screened') and independent_release(side,free)):
                    saved_plan = b.copy()
                    saved_command = c.command.copy()
                    b.clear()
                    try:
                        overlapping_carry(row,lead_override=0.)
                    except PlanningFailure as exc:
                        b.clear()
                        b.update(saved_plan,serial_overlap_screened=True)
                        c.command[:] = saved_command
                        result['F_parallel_from_park'] = dict(passed_screen=False,rejected=str(exc))
                    else:
                        b['serial_overlap_active'] = True
                        result['F_parallel_from_park'] = dict(passed_screen=True,park_seconds=elapsed)
                        return
                path = serial_holder_path(mission,side,row)
                if serial_f:
                    knots,ramp = ramped_path_clock(path,c.armq[side],.86,.33,
                                                   free_edges=len(path)-1 if serial_rate else 0,
                                                   free_rate=serial_rate)
                    b.update(carry=path,duration=knots[-1]+ramp,knots=knots,ramp=ramp)
                else:
                    b.update(carry=path, duration=path_duration(path,side,2.4),
                             knots=np.linspace(0.,1.,len(path)))
                result.setdefault('planned_carries',{})[str(row['interval'])] = dict(retreat_s=b['retreat_time'], carry_s=b['duration'], nodes=len(path))
            b['carry_steps'] += 1
            elapsed = b['carry_steps']*e.dt*phase_rates.get(row['interval'], 1.)
            mission.strength[side] = 3. + (cfg['L2_carry_pinch_N']-3.)*smooth(min(1.,elapsed/.50))
            if serial_f:
                path_time = ramped_progress(elapsed,b['knots'][-1],b['ramp'])
                progress = np.interp(path_time,b['knots'],np.linspace(0.,1.,len(b['carry'])))
            else:
                progress = smooth(min(1.,elapsed/b['duration']))
                path_time = progress
            b['reference_tick'] = float(row['start']+(row['end']-row['start'])*progress)
            target[c.armq[side]] = [np.interp(path_time,b['knots'],col) for col in b['carry'].T]
            if elapsed > b['duration']+2.5:
                raise RuntimeError('post-L2 carry strict state did not settle')
        b['steps'] += 1
        mission.pressure()
        if serial_rate and 'carry' in b and independent_release(side,free):
            motors = np.flatnonzero(np.isin(c.actq,c.armq[side]))
            native = [c.limits[e.m.joint(int(c.actj[j])).name]['velocity'] for j in motors]
            original = c.rate[motors].copy()
            c.rate[motors] = np.maximum(original,np.minimum(serial_rate,native))
            try:
                c.step(target)
            finally:
                c.rate[motors] = original
        else:
            c.step(target)

    F_support = {}
    release_plan = {}
    def physical_release(row):
        b = release_plan
        outgoing = row['released']
        supporter = 'l' if outgoing == 'r' else 'r'
        if not b:
            target = e.d.qpos.copy()
            ctx = SimpleNamespace(m=e.m,d=e.d,control=c,cube=e.cube,target=target,
                                  forces=lambda forces: setattr(c,'tip_forces',forces))
            mission = SolveMission(ctx,None,force=4.5)
            mission.weight = {supporter: .92, outgoing: 0.}
            pads = [e.m.site(f'{outgoing}_{name}_grip').id for name in ('thumb','index')]
            positions = e.d.site_xpos[pads].copy()
            span = positions[0]-positions[1]
            span /= max(np.linalg.norm(span),1e-6)
            indices = c.handq[outgoing]
            separations = (.014,.010,.007)
            opening_trials = row['interval'] == 58 and cfg.get('F_release_fit_small_separations')
            if opening_trials:
                separations += (.005,.003)
            thumb_fraction = cfg.get('F_release_thumb_fraction',.5) if opening_trials else .5
            if not .5 <= thumb_fraction <= 1.:
                raise ValueError('F release thumb fraction out of range')
            for separation in separations:
                fraction = np.array([thumb_fraction, thumb_fraction-1.])
                wanted = positions+fraction[:,None]*span*separation
                fitted,error = c.fit_points(outgoing,wanted,target,fingers=('thumb','index'),arm=False,max_nfev=100)
                if opening_trials:
                    fk = c.fk(fitted)
                    displacement = np.diff(fk.site_xpos[pads],axis=0)[0]
                    gap_gain = float((-displacement)@span-np.linalg.norm(positions[0]-positions[1]))
                    result.setdefault('F_release_fit_trials',[]).append(dict(
                        requested_m=separation,fit_error_m=error,gap_increase_m=gap_gain))
                if error <= .002 and (not opening_trials or gap_gain >= .0015):
                    break
            else:
                raise RuntimeError('physical release open posture not feasible')
            c.command[:] = target[c.actq]
            b.update(mission=mission,target=target,start=target[indices].copy(),end=fitted[indices],steps=0,
                     duration=max(.65,1.90*float(np.max(np.abs(fitted[indices]-target[indices])))/.65))
        elapsed=b['steps']*e.dt*phase_rates.get(row['interval'], 1.)
        m=b['mission']
        entry = cfg.get('release48_entry') if row['interval'] == 48 else None
        if entry:
            hold_s = float(entry['hold_s'])
            force_delta = float(entry['force_delta_n'])
            if not (.08 <= hold_s <= .2 and abs(force_delta) <= .50):
                raise ValueError('release48 entry pulse exceeds registered diagnostic range')
            if elapsed < hold_s:
                # A common pressure pulse creates a physical entry variation for every arm of the comparison.
                phase = elapsed / hold_s
                m.strength[supporter] = 4.5 + force_delta*np.sin(np.pi*phase)**2
                b['ref'] = row['start']
                b['steps'] += 1
                m.pressure()
                c.step(b['target'])
                return
            elapsed -= hold_s
            m.strength[supporter] = 4.5
        profile = PROFILES['reference']
        duration = b['duration']
        control = cfg.get('release48_control') if row['interval'] == 48 else None
        if control:
            bearing = 0 if supporter == 'l' else 1
            wrist = wrists[bearing]
            if 'release48_target' not in b:
                b['release48_target'] = (wrist, *relative(e.d, wrist))
                b['release48_expected'] = facelets(logical_cubies(e.chest.history))[0]
                b['ready_steps'] = 0
                b['weak_steps'] = 0
            pads = pinch_contacts()
            if 'release48_profile' not in b:
                pose, within_pose = quality(b['release48_target'])
                state = e.cube.decode(e.d, tolerance_deg=3)[0]
                ready = min(pads[bearing]) >= .5 and within_pose and state == b['release48_expected']
                b['ready_steps'] = b['ready_steps'] + 1 if ready else 0
                if b['ready_steps']*e.dt >= .020:
                    observation = features(pads, pose)
                    action, scores = select_profile(control, observation)
                    b['release48_profile'] = PROFILES[action]
                    b['action_time'] = elapsed
                    result['release48_decision'] = dict(
                        action=action, scores=scores, observation=observation.tolist(),
                        receiving_pads_n=pads[bearing].tolist(), ready_seconds=elapsed)
                else:
                    if elapsed >= .8:
                        raise RuntimeError('release48_ready_timeout')
                    b['ref'] = row['start']
                    b['steps'] += 1
                    m.pressure()
                    c.step(b['target'])
                    return
            profile = b['release48_profile']
            elapsed -= b['action_time']
            duration *= profile.opening_scale
            b['weak_steps'] = b['weak_steps'] + 1 if min(pads[bearing]) < .5 else 0
            if b['weak_steps']*e.dt >= .020:
                raise RuntimeError('release48_receiving_support_lost')
            if contacts()[1-bearing] <= .1 and min(pads[bearing]) >= .5:
                result['release48_decision'].setdefault('first_independent_support_seconds', b['steps']*e.dt)
            m.strength[supporter] = profile.receiving_pinch
        if row['interval'] == 34 and 'B_release_support_pressure_N' in cfg:
            support_n = cfg['B_release_support_pressure_N']
            if not 2. <= support_n <= 5.:
                raise ValueError('B release support pressure outside diagnostic range')
            m.strength[supporter] = support_n
        if row['interval'] == 34 and cfg.get('B_release_hold_support') and 'support_hold' not in b:
            ids = np.flatnonzero(np.isin(c.actq,np.r_[c.armq[supporter],c.handq[supporter]]))
            b['support_hold'] = ids,e.d.ctrl[ids].copy()
        opening_scale = cfg.get('release_opening_time_scales',{}).get(str(row['interval']),1.)
        if not .80 <= opening_scale <= 1.:
            raise ValueError('release opening scale outside diagnostic range')
        start_force = cfg.get('B_release_outgoing_start_N',4.5) if row['interval'] == 34 else 4.5
        if not 1.8 <= start_force <= 4.5:
            raise ValueError('release starting command outside diagnostic range')
        m.strength[outgoing]=start_force*(1.-smooth(min(1.,elapsed/profile.unload_duration)))
        progress=smooth(float(np.clip((elapsed-profile.opening_delay)/(duration*opening_scale),0.,1.)))
        b['target'][c.handq[outgoing]]=b['start']+progress*(b['end']-b['start'])
        b['ref']=row['start']+progress*(row['end']-row['start'])
        if row['interval'] == 48 and cfg.get('L2_overlap_right_preposition'):
            if 'early_retreat' not in b and not b.get('early_retreat_rejected') and progress >= .80:
                if independent_release(supporter,outgoing):
                    lp,lr = m.wrist(outgoing)
                    center,_ = m.cube_pose()
                    direction = lp-center
                    direction /= np.linalg.norm(direction)
                    try:
                        path = m.plan(lambda u:{outgoing:(lp+.012*u*direction,lr)},[outgoing],
                                      free=True,escape=True,samples=13)
                    except PlanningFailure as exc:
                        b['early_retreat_rejected'] = True
                        result['L2_second_preposition'] = dict(rejected=str(exc))
                    else:
                        b['early_retreat'] = (elapsed,path,lp)
                        result['L2_second_preposition'] = dict(start_release_seconds=elapsed,
                            planned_move_mm=12., started_before_release_gate=True)
            if 'early_retreat' in b and independent_release(supporter,outgoing):
                started, path, starting_wrist = b['early_retreat']
                u = smooth(float(np.clip((elapsed-started)/.28,0.,1.)))
                b['target'][c.armq[outgoing]] = [np.interp(u,np.linspace(0.,1.,len(path)),col)
                                               for col in path.T]
                result['L2_second_preposition']['progress_fraction'] = u
                current_wrist,_ = m.wrist(outgoing)
                result['L2_second_preposition']['measured_wrist_shift_mm'] = float(
                    1000*np.linalg.norm(current_wrist-starting_wrist))
        if row['interval'] == 58 and cfg.get('F_release_residual_index_retreat'):
            if progress >= .90 and 'F_release_retreat' not in b:
                bearing = 0 if supporter == 'l' else 1
                pads = pinch_contacts()
                unloaded = pads[1-bearing][0] <= .10 and pads[1-bearing][1] <= .55
                if min(pads[bearing]) >= .5 and unloaded:
                    m.closed[outgoing] = False
                    lp, lr = m.wrist(outgoing)
                    center, _ = m.cube_pose()
                    direction = lp-center
                    direction /= max(np.linalg.norm(direction),1e-9)
                    try:
                        path = m.plan(lambda t:{outgoing:(lp+.010*t*direction,lr)},
                                      [outgoing],samples=21,free=True,escape=True)
                    except PlanningFailure as exc:
                        b['F_release_retreat'] = None
                        result['F_release_residual_retreat'] = dict(rejected=str(exc))
                    else:
                        knots, ramp = ramped_path_clock(path,c.armq[outgoing],.80,.17)
                        b['F_release_retreat'] = (elapsed,path,knots,ramp)
                        result['F_release_residual_retreat'] = dict(start_s=elapsed,distance_m=.010)
            if b.get('F_release_retreat') is not None:
                begin, path, knots, ramp = b['F_release_retreat']
                t = ramped_progress(elapsed-begin,knots[-1],ramp)
                b['target'][c.armq[outgoing]] = [np.interp(t,knots,column) for column in path.T]
        if row['interval'] == 34 and cfg.get('B_release_realignment_gain'):
            gain = cfg['B_release_realignment_gain']
            if not 0. < gain <= 1.:
                raise ValueError('B release realignment gain outside diagnostic range')
            if 'B_thumb_realignment' not in b and elapsed >= .62 and independent_release(supporter,outgoing):
                observed = b_thumb_observation(False)
                error = observed['neighbor_axis_error_deg']
                if abs(error) >= 2.6 and observed['neighbor_left_thumb_contact']:
                    center, root = m.cube_pose()
                    axis = root @ NORMALS[FACES.index('B')]
                    theta = np.deg2rad(np.clip(-gain*error,-2.,2.))
                    pad_id = e.m.site('l_thumb_grip').id
                    pad = e.d.site_xpos[pad_id].copy()
                    desired = center + Rotation.from_rotvec(theta*axis).as_matrix()@(pad-center)
                    thumb = c.fingerq['l']['thumb']
                    fitted, residual = c.fit_points('l',desired[None,:],e.d.qpos,arm=False,
                                                   fingers=('thumb',),max_nfev=60)
                    delta = fitted[thumb] - e.d.qpos[thumb]
                    safe = residual <= .0005 and np.max(np.abs(delta)) <= .08
                    result['B_release_realignment'] = dict(
                        planned=bool(safe), observed_axis_error_deg=error,
                        requested_angle_deg=float(np.rad2deg(theta)), fit_error_mm=float(residual*1000.),
                        planned_tip_travel_mm=float(np.linalg.norm(desired-pad)*1000.))
                    b['B_thumb_realignment'] = (elapsed, thumb, b['target'][thumb].copy(),
                                                delta if safe else np.zeros_like(delta))
            if 'B_thumb_realignment' in b:
                begun, indices, initial, delta = b['B_thumb_realignment']
                fraction = smooth(float(np.clip((elapsed-begun)/.45,0.,1.)))
                b['target'][indices] = initial+fraction*delta
        b['steps']+=1
        if elapsed > duration+2.3:
            raise RuntimeError('physical release strict state did not settle')
        m.pressure()
        if 'support_hold' in b and min(pinch_contacts()[0 if supporter == 'l' else 1]) >= .5:
            actuators, ctrl = b['support_hold']
            step_with_support_hold(c,b['target'],actuators,ctrl,1.)
        else:
            c.step(b['target'])

    def recorded_step(rate, rate_derivative):
        row = mapping[e.chest.interval]
        fixed_supporter = None
        if row['interval'] >= 53:
            other = row.get('incoming', row.get('released'))
            if other:
                fixed_supporter = 1 if other == 'l' else 0
        if fixed_supporter is not None and e.chest.interval not in F_support:
            motors = np.r_[e.a.arms[fixed_supporter], hand_motors[fixed_supporter]]
            F_support[e.chest.interval] = dict(motors=motors, ctrl=e.d.ctrl[motors].copy())
            e.support_frames[fixed_supporter] = None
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
                    if fixed_supporter == hand:
                        continue
                    if row_now.get('incoming') == side:
                        mode = 'incoming'
                    elif row_now.get('incoming') and row_now['incoming'] != side:
                        mode = 'support'
                    elif row_now.get('support') == side:
                        mode = 'support'
                    elif row_now['interval'] in (48, 51) and row_now.get('released') == side:
                        mode = 'release'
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
                        pose_recovery = (row_now['interval'], side) in ((44, 'l'), (46, 'r'), (49, 'l'))
                        if pose_recovery:
                            # Move the supported cube toward its original world pose
                            # before the receiver contacts it. Keep the grasp frame.
                            progress = float(np.clip((e.phi - row_now['start']) / 1400, 0., 1.))
                            blend = progress**2 * (3. - 2. * progress)
                            target_center += blend * limited(rc - target_center, .016)
                            correction = Rotation.from_matrix(rr @ target_rotation.T).as_rotvec()
                            target_rotation = Rotation.from_rotvec(blend * limited(correction, np.deg2rad(8))).as_matrix() @ target_rotation
                        if row_now['interval'] >= 39 and row_now.get('incoming') and not pose_recovery:
                            target_center=target_center+.5*limited(ac-target_center,.006)
                            rot_error=Rotation.from_matrix(ar@target_rotation.T).as_rotvec()
                            target_rotation=Rotation.from_rotvec(.5*limited(rot_error,np.deg2rad(4))).as_matrix()@target_rotation
                    elif mode == 'release':
                        support_loads = pinch_contacts()[1-hand]
                        radial = reference_data.xpos[wrist] - rc
                        radial /= max(float(np.linalg.norm(radial)), 1e-6)
                        progress = float(np.clip((e.phi - row_now['start'] - 50.) / 250., 0., 1.))
                        scale = progress**2 * (3. - 2. * progress)
                        target_center = rc + (0.018 * scale * radial if min(support_loads) >= .5 else 0.)
                        target_rotation = rr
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
            right_pressure = 0. if (e.chest.interval in (44, 49) or e.chest.interval >= 56 and row.get('incoming') == 'r') else e.incoming_pressure[1]
            left_pressure = 0. if (e.chest.interval == 46 or e.chest.interval >= 56 and row.get('incoming') == 'l') else e.incoming_pressure[0]
            command += (e.pinch_assist[0]+left_pressure)*e.a.pinch[k]+(e.pinch_assist[1]+right_pressure)*e.a.right_pinch[k]
        interval = e.chest.interval
        compliant_receive = interval in (44, 46, 49) or interval >= 56 and row.get('incoming')
        if compliant_receive and e.phi >= mapping[interval]['split_tick'] - 200:
            incoming = 0 if row.get('incoming') == 'l' else 1
            motors = hand_motors[incoming]
            pinch_direction = e.a.right_pinch if incoming == 1 else e.a.pinch
            if last_pressure_interval[0] != interval:
                last_pressure_interval[0] = interval
                finger_opening.fill(0.)
            gain = e.m.actuator_gainprm[motors, 0]
            bias = e.m.actuator_biasprm[motors]
            neutral = -(bias[:, 0] + bias[:, 1] * e.d.actuator_length[motors]) / gain
            closure_bound = .025 if interval == 49 else .055
            command[motors] = neutral + np.clip(command[motors] - neutral, -closure_bound, closure_bound)
            if round(e.d.time/e.dt) % 10 == 0:
                peak_finger_force = pinch_contacts()[incoming]
                threshold = np.array([.8, 1.2]) if interval == 49 else 2.5
                pressure_gain = np.array([4., 2.]) if interval == 49 else 2.
                wanted_opening = np.clip(pressure_gain * (peak_finger_force - threshold), 0., 12.)
                finger_opening[:] += .5 * (wanted_opening - finger_opening)
            for opening, motors in zip(finger_opening, finger_motors[incoming]):
                command[motors] -= opening * pinch_direction[k, motors]
            if interval == 56 and e.phi >= mapping[56]['end'] - 130:
                loads = pinch_contacts()[1]
                wanted = float(np.clip((.80 - loads[1])*1.2, 0., 1.0)) if loads[0] >= .5 else 0.
                index_trim[0] += np.clip(wanted - index_trim[0], -.003, .003)
                thumb = e.m.site('r_thumb_grip').id
                index = e.m.site('r_index_grip').id
                normal = e.d.site_xpos[thumb] - e.d.site_xpos[index]
                normal /= max(np.linalg.norm(normal), 1e-6)
                jac = np.zeros((3,e.m.nv))
                mujoco.mj_jacSite(e.m,e.d,jac,None,index)
                tau = jac.T @ (normal*index_trim[0])
                motors = finger_motors[1][1]
                torque = tau[c.actv].copy()
                for _, dof, motor, slope, _ in c.mimics:
                    torque[motor] += slope*tau[dof]
                command[motors] += np.clip(torque[motors]/e.m.actuator_gainprm[motors,0],-.006,.006)
                result['F_receive_index_force_request_N'] = index_trim[0]
            result['receiving_finger_opening_request'] = finger_opening.tolist()
        if interval == 50 and rate == 0.:
            # The receiving hand has to be load-bearing before opening the
            # other hand. Reduce thumb overload while bringing up the index.
            loads = pinch_contacts()[1]
            if round(e.d.time/e.dt) % 10 == 0:
                wanted = np.array([np.clip(2. * (loads[0] - 2.5), 0., 10.),
                                   -np.clip(4. * (1.5 - loads[1]), 0., 6.)])
                support_balance[:] += .25 * (wanted - support_balance)
            for offset, motors in zip(support_balance, finger_motors[1]):
                command[motors] -= offset * e.a.right_pinch[k, motors]
        if interval in (48, 51) and e.phi >= mapping[interval]['start'] + 90:
            outgoing = 1 if interval == 48 else 0
            direction = e.a.right_pinch if outgoing else e.a.pinch
            loads = pinch_contacts()
            if round(e.d.time/e.dt) % 10 == 0:
                wanted = np.clip(4. * (loads[outgoing] - .1), 0., 8.) if min(loads[1-outgoing]) >= .5 else np.zeros(2)
                release_opening[:] += .3 * (wanted - release_opening)
            for opening, motors in zip(release_opening, finger_motors[outgoing]):
                command[motors] -= opening * direction[k, motors]
            result['release_pad_opening_request'] = release_opening.tolist()
        if fixed_supporter is not None:
            keep = F_support[e.chest.interval]
            command[keep['motors']] = keep['ctrl']
        if e.chest.interval >= 54 and row.get('released'):
            leaving = 0 if row['released'] == 'l' else 1
            outgoing = np.r_[e.a.arms[leaving], hand_motors[leaving]]
            limit = np.minimum(c.rate[outgoing], .60) * e.dt
            command[outgoing] = e.d.ctrl[outgoing] + np.clip(
                command[outgoing] - e.d.ctrl[outgoing], -limit, limit)
        if e.chest.interval >= 63 and row.get('incoming'):
            entering = 0 if row['incoming'] == 'l' else 1
            incoming_motors = np.r_[e.a.arms[entering], hand_motors[entering]]
            change = np.minimum(c.rate[incoming_motors],.75)*e.dt
            command[incoming_motors] = e.d.ctrl[incoming_motors] + np.clip(
                command[incoming_motors]-e.d.ctrl[incoming_motors], -change, change)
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
        if os.environ.get('FGRASP_DEBUG') and step == 0:
            # [fgrasp-rl] first-step diagnosis only.
            np.savez_compressed(os.environ['FGRASP_DEBUG'],
                                command=command, ff=ff, qref=qref, vref=vref,
                                error=error, velocity_error=velocity_error,
                                cartesian_delta=e.cartesian_delta.copy(),
                                cartesian_velocity=e.cartesian_velocity.copy(),
                                cartesian_target=e.cartesian_target.copy(),
                                qpos=e.d.qpos.copy(), qvel=e.d.qvel.copy(),
                                dctrl=e.d.ctrl.copy(), qfrc_bias=e.d.qfrc_bias.copy(),
                                pinch_assist=e.pinch_assist.copy(),
                                incoming_pressure=e.incoming_pressure.copy(),
                                finger_opening=finger_opening.copy(),
                                alpha=np.array([alpha]), rate=np.array([rate]),
                                ctrl_prev=e.d.ctrl.copy(), mass=((e.M@np.eye(e.m.nv))[0].copy()))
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
                  state_resets_after_time0=(1 if cfg.get('diagnostic_seed') else 0), diagnostic_seeded=bool(cfg.get('diagnostic_seed')), safety_limits_changed=(cfg['diagnostic_speed_envelope']['max_ratio'] != 1. or
                                         cfg['diagnostic_speed_envelope']['max_continuous_seconds'] != 0.),
                  native_speed_compliant=True)
    contact_trace = []
    close_trace = [] if args.close_trace_out is not None else None
    step = 0
    alpha = 1.
    governor_acceleration = 0.
    stable = hold = 0.
    pending = False
    relaxed_stable = 0.
    expected_prefix_cache = None
    last_pressure_interval = [None]
    strict_grasp_stable = 0.
    layer_stable = 0.
    support_stable = 0.
    support_balance = np.zeros(2)
    expected_L2 = None
    aligned_L2 = 0.
    carry_stable = 0.
    overlap_receive_stable = 0.
    release_stable = 0.
    carry_expected = None
    release_opening = np.zeros(2)
    carry_end_hold_steps = 0
    max_ratio = max_pen = 0.
    failure = None
    diagnostic = None
    if b_mode == 'replay':
        saved = read_checkpoint(b_cfg['checkpoint'])
        refresh(e.m, e.d, saved['integration'])
        c.command[:] = saved['command']
        c.tip_forces = {str(name): vec.copy() for name, vec in zip(saved['force_names'], saved['force_vectors'])}
        e.phi = float(saved['phi'])
        e.chest.interval = 33
        e.chest.history = str(saved['history'])
        e.chest.start = mapping[33]['start']
        e.chest.correction[:] = saved['chest_correction']
        for key in PLAN_ARRAYS:
            planned_turn[key] = saved[key]
        for key in PLAN_SCALARS:
            planned_turn[key] = saved[key].item()
        target = planned_turn['target']
        ctx = SimpleNamespace(m=e.m, d=e.d, control=c, cube=e.cube, target=target,
                              forces=lambda forces: setattr(c, 'tip_forces', forces))
        mission = SolveMission(ctx, None, force=2.)
        mission.weight = dict(zip(('l','r'), saved['weight']))
        mission.strength = dict(zip(('l','r'), saved['strength']))
        planned_turn['mission'] = mission
        expected_L2 = str(saved['expected'])
        aligned_L2 = float(saved['aligned'])
        alpha = float(saved['alpha'])
        governor_acceleration = float(saved['governor_acceleration'])
        e.cartesian_delta[:] = saved['cartesian_delta']
        e.cartesian_target[:] = saved['cartesian_target']
        e.cartesian_velocity[:] = saved['cartesian_velocity']
        completed[:] = [str(move) for move in saved['completed']]
        b_prefix_step = int(saved['step'])
        b_start = 0
        b_obs = make_b_observation()
        b_entry_obs = b_obs.observe(e.d)
        qrec[0], vrec[0] = e.d.qpos.copy(), e.d.qvel.copy()
    if args.restore_snapshot is not None:
        # [fgrasp-rl] restore the lossless local-window snapshot captured from a
        # continuous frozen run. No physical state is composed from partial traces.
        snap_arrays, snap_meta = load_snapshot(args.restore_snapshot)
        if int(snap_meta['step']) != cfg['source_step'] or int(snap_meta['chest_interval']) != cfg['source_interval']+1:
            raise RuntimeError('PPO must restore the verified 018 turn exit')

        snapshot_refresh(e.m, e.d, snap_arrays['integration'])
        e.d.ctrl[:] = snap_arrays['ctrl_current']
        c.command[:] = snap_arrays['command']
        c.tip_forces = unflatten_forces(snap_arrays, snap_meta['tip_force_names'])
        e.phi = float(snap_meta['phi'])
        e.chest.interval = int(snap_meta['chest_interval'])
        e.chest.start = int(snap_meta['chest_start'])
        e.chest.history = str(snap_meta['chest_history'])
        e.chest.reference_tick = float(snap_meta['chest_reference_tick'])
        e.chest.correction[:] = snap_arrays['chest_correction']
        e.cartesian_delta[:] = snap_arrays['cartesian_delta']
        e.cartesian_target[:] = snap_arrays['cartesian_target']
        e.cartesian_velocity[:] = snap_arrays['cartesian_velocity']
        e.pinch_assist[:] = snap_arrays['pinch_assist']
        e.incoming_pressure[:] = snap_arrays['incoming_pressure']
        e.support_anchor_bodies = [None if int(b) < 0 else int(b)
                                   for b in snap_meta['support_anchor_bodies']]
        for hand in (0, 1):
            if bool(snap_arrays[f'support_frame_present_{hand}']):
                e.support_frames[hand] = (
                    snap_arrays[f'support_frame_rotation_{hand}'].copy(),
                    snap_arrays[f'support_frame_translation_{hand}'].copy())
            else:
                e.support_frames[hand] = None
        for interval in snap_meta['fsupport_intervals']:
            F_support[int(interval)] = dict(
                motors=snap_arrays[f'fsupport_motors_{interval}'].astype(int),
                ctrl=snap_arrays[f'fsupport_ctrl_{interval}'].copy())
        finger_opening[:] = snap_arrays['finger_opening']
        index_trim[0] = float(snap_arrays['index_trim'][0])
        support_balance[:] = snap_arrays['support_balance']
        release_opening[:] = snap_arrays['release_opening']
        alpha = float(snap_meta['alpha'])
        governor_acceleration = float(snap_meta['governor_acceleration'])
        stable = float(snap_meta['stable'])
        hold = float(snap_meta['hold'])
        relaxed_stable = float(snap_meta['relaxed_stable'])
        strict_grasp_stable = float(snap_meta['strict_grasp_stable'])
        layer_stable = float(snap_meta['layer_stable'])
        support_stable = float(snap_meta['support_stable'])
        carry_stable = float(snap_meta['carry_stable'])
        overlap_receive_stable = float(snap_meta['overlap_receive_stable'])
        release_stable = float(snap_meta['release_stable'])
        pending = bool(snap_meta['pending'])
        max_ratio = float(snap_meta['max_ratio'])
        max_pen = float(snap_meta['max_pen'])
        last_pressure_interval[:] = snap_meta['last_pressure_interval']
        e.cartesian_joint_saturated = bool(snap_meta['cartesian_joint_saturated'])
        e.cartesian_pose_saturated = bool(snap_meta['cartesian_pose_saturated'])
        completed[:] = snap_meta['completed']
        result['controller_debug'] = snap_meta['controller_debug']
        result['snapshot_restore'] = dict(path=str(args.restore_snapshot),
                                          source_step=int(snap_meta['step']),
                                          source_physics_time=float(snap_meta['physics_time']))
        qrec[0], vrec[0] = e.d.qpos.copy(), e.d.qvel.copy()
    port = mujoco.MjData(e.m)
    with np.load(cfg['f_entry_reference'], allow_pickle=False) as frozen:
        port.qpos[:] = frozen['qpos']
        port.qvel[:] = frozen['qvel']
    mujoco.mj_kinematics(e.m, port)

    def measure_f_port():
        rot0 = port.xmat[e.cube.root].reshape(3,3)
        rot1 = e.d.xmat[e.cube.root].reshape(3,3)
        shift = float(np.linalg.norm(e.d.xpos[e.cube.root]-port.xpos[e.cube.root]))
        tilt = float(np.degrees(Rotation.from_matrix(rot0.T@rot1).magnitude()))
        wrists_error = []
        for wrist in wrists:
            p0, r0 = relative(port, wrist)
            p1, r1 = relative(e.d, wrist)
            wrists_error.append([float(np.linalg.norm(p1-p0)), float(np.degrees(Rotation.from_matrix(r0.T@r1).magnitude()))])
        return dict(cube_m=shift, cube_deg=tilt, wrist_errors=wrists_error,
                    min_pad_n=float(np.min(pinch_contacts())))

    try:
        while pending or e.phi < cfg.get('end_tick', 136760):
            if e.chest.interval == cfg['turn_interval'] and 'ppo_f_port' not in result:
                result['ppo_f_port'] = measure_f_port()
                if cfg.get('stop_at_f_entry'):
                    break
            if step % 20 == 0 and stop_requested():
                result['safe_boundary_stop_requested']=True
                raise InterruptedError('requested safe boundary stop; preserve costs and partial trace')
            step_limit = cfg['budget']['new_physics_steps']
            wall_limit = cfg['budget']['new_wall_seconds']
            if (step_limit is not None and step >= step_limit) or (
                wall_limit is not None and time.monotonic()-started >= wall_limit
            ):
                raise RuntimeError('registered cumulative attempt budget')
            if args.capture_at_step is not None and step == args.capture_at_step:
                # [fgrasp-rl] lossless capture at an exact boundary between steps.
                if planned_turn or planned_carry or release_plan or overlap_receive:
                    raise RuntimeError('capture requested while a control plan is active')
                force_arrays, force_names = flatten_forces(c.tip_forces)
                arrays = dict(
                    integration=integration_state(e.m, e.d),
                    qpos64=e.d.qpos.copy(), qvel64=e.d.qvel.copy(), ctrl_current=e.d.ctrl.copy(),
                    command=c.command.copy(),
                    chest_correction=e.chest.correction.copy(),
                    cartesian_delta=e.cartesian_delta.copy(),
                    cartesian_target=e.cartesian_target.copy(),
                    cartesian_velocity=e.cartesian_velocity.copy(),
                    pinch_assist=e.pinch_assist.copy(),
                    incoming_pressure=e.incoming_pressure.copy(),
                    finger_opening=finger_opening.copy(),
                    index_trim=np.asarray(index_trim, dtype=np.float64),
                    support_balance=support_balance.copy(),
                    release_opening=release_opening.copy(),
                )
                for hand in (0, 1):
                    frame = e.support_frames[hand]
                    arrays[f'support_frame_present_{hand}'] = np.array(frame is not None)
                    if frame is not None:
                        arrays[f'support_frame_rotation_{hand}'] = np.asarray(frame[0])
                        arrays[f'support_frame_translation_{hand}'] = np.asarray(frame[1])
                for interval, entry in F_support.items():
                    arrays[f'fsupport_motors_{interval}'] = np.asarray(entry['motors'], dtype=np.int64)
                    arrays[f'fsupport_ctrl_{interval}'] = np.asarray(entry['ctrl'])
                arrays.update(force_arrays)
                meta = dict(
                    step=int(step), physics_time=float(e.d.time), phi=float(e.phi),
                    chest_interval=int(e.chest.interval), chest_start=int(e.chest.start),
                    chest_history=str(e.chest.history),
                    chest_reference_tick=float(getattr(e.chest, 'reference_tick', e.phi)),
                    tip_force_names=force_names,
                    completed=list(completed),
                    controller_debug=result.get('controller_debug', []),
                    support_anchor_bodies=[-1 if b is None else int(b) for b in e.support_anchor_bodies],
                    alpha=float(alpha), governor_acceleration=float(governor_acceleration),
                    stable=float(stable), hold=float(hold), relaxed_stable=float(relaxed_stable),
                    strict_grasp_stable=float(strict_grasp_stable), layer_stable=float(layer_stable),
                    support_stable=float(support_stable), carry_stable=float(carry_stable),
                    overlap_receive_stable=float(overlap_receive_stable),
                    release_stable=float(release_stable), pending=bool(pending),
                    max_ratio=float(max_ratio), max_pen=float(max_pen),
                    last_pressure_interval=list(last_pressure_interval),
                    cartesian_joint_saturated=bool(e.cartesian_joint_saturated),
                    cartesian_pose_saturated=bool(e.cartesian_pose_saturated),
                    fsupport_intervals=[int(k) for k in F_support],
                    result_keys=sorted(str(k) for k in result),
                )
                save_snapshot(args.capture_out, arrays, meta)
                raise InterruptedError(f'snapshot captured at step {step}')
            row = mapping[e.chest.interval]
            if os.environ.get('FGRASP_DEBUG') and step < 3:
                print('DBG step', step, 'interval', e.chest.interval, 'phi', e.phi, 'time', e.d.time, flush=True)
            if residual_adapter is not None:
                residual_adapter.set_phase(e.chest.interval, e.phi)
            if (b_thumb_audit and not thumb_audit_done and row['interval'] == 33
                    and 'duration' in planned_turn
                    and (planned_turn['stroke_steps']+1)*e.dt >= planned_turn['duration']):
                result['B_support_thumb_unload_entry'] = b_thumb_observation(True)
                thumb_audit_done = True
            if (b_mode == 'capture' and b_start is None and row['interval'] == 33
                    and 'duration' in planned_turn
                    and (planned_turn['stroke_steps']+1)*e.dt >= planned_turn['duration']):
                values = integration(e.m, e.d)
                refresh(e.m, e.d, values)
                b_obs = make_b_observation()
                b_entry_obs = b_obs.observe(e.d)
                mission = planned_turn['mission']
                snapshot = {key: planned_turn[key] for key in (*PLAN_ARRAYS, *PLAN_SCALARS)}
                snapshot.update(integration=values, command=c.command, force_names=list(c.tip_forces),
                                force_vectors=list(c.tip_forces.values()), phi=e.phi, history=e.chest.history,
                                chest_correction=e.chest.correction, weight=[mission.weight[k] for k in ('l','r')],
                                strength=[mission.strength[k] for k in ('l','r')], expected=expected_L2,
                                aligned=aligned_L2, alpha=alpha, governor_acceleration=governor_acceleration,
                                cartesian_delta=e.cartesian_delta, cartesian_target=e.cartesian_target,
                                cartesian_velocity=e.cartesian_velocity, completed=completed, step=step)
                save_checkpoint(out/'B_terminal.npz', snapshot, cfg['budget']['free_floor_bytes'])
                b_start = step
            if b_start is not None and row['interval'] == 33 and (step-b_start) % 10 == 0:
                obs = b_obs.observe(e.d)
                if b_profile == 'feedback':
                    wanted = float(np.clip((1.7-min(obs[2:4]))*.45 + max(obs[6:8])*3., 0., .45))
                    b_balance += float(np.clip(wanted-b_balance, -.05, .05))
                b_records.append([step-b_start, *obs, b_balance])
            requires_gate = row['interval'] in cfg.get('mandatory_stage_gates', [5, 6])
            spec = next((s for s in row['segments'] if s['start'] <= e.phi < s['end']), None)
            requested = spec['multiplier'] if spec else 1.
            if cfg.get('retime_recorded', True):
                requested *= phase_rates.get(row['interval'], 1.)
            early_factor = cfg.get('early_loaded_retime_factors',{}).get(str(row['interval']))
            if early_factor is not None:
                if row['interval'] not in (3,4,8,10,11,14,15,18) or not 1. <= early_factor <= 1.45:
                    raise ValueError('early loaded retime outside diagnostic range')
                requested *= early_factor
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
            if (row['interval'] in (44, 46, 49) or row['interval'] >= 56 and row.get('incoming')) and e.phi >= row['split_tick'] - 200:
                requested = min(requested, .35 if row['interval'] == 49 else .55)
            if row['interval'] == 45:
                requested = min(requested, .6)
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
            use_planned_turn = row['interval'] in (50,57,65,72) or (row['interval']==25 and cfg.get('overlap_R_second_pair'))
            if direct_U2 and (row['interval'] == 18 or row['interval'] == 15 and not recorded_U_first):
                use_planned_turn = True
            use_planned_release = (direct_U2 and row['interval'] == 19) or row['interval'] in (58, 61) or (
                row['interval'] == 26 and cfg.get('R_end_planned_release',False)
            ) or (
                row['interval'] == 54 and cfg.get('overlap_l2_receive',False) or row['interval'] == 22 and cfg.get('overlap_R_pair')
            )
            use_planned_carry = row['interval'] in (52, 59, 62) or (row['interval'] == 55 and cfg.get('overlap_second_pair')) or (row['interval'] == 20 and cfg.get('overlap_R_pair')) or (row['interval'] == 23 and cfg.get('overlap_R_second_pair'))
            use_overlap_receive = ((row['interval'] == 53 and cfg.get('overlap_l2_receive')) or (row['interval'] == 56 and cfg.get('overlap_second_pair'))) or (row['interval'] == 21 and cfg.get('overlap_R_pair')) or (row['interval'] == 24 and cfg.get('overlap_R_second_pair'))
            if cfg.get('overlap_B_pair'):
                use_planned_carry |= row['interval'] == 27
                use_overlap_receive |= row['interval'] == 28
            if cfg.get('overlap_B_outgoing'):
                use_planned_release |= row['interval'] == 29
                use_planned_carry |= row['interval'] == 30
                use_overlap_receive |= row['interval'] == 31
                use_planned_turn |= row['interval'] == 33
            if cfg.get('D_left_carry_options'):
                use_planned_release |= row['interval'] == 38
                use_overlap_receive |= row['interval'] == 39
                use_planned_turn |= row['interval'] == 40
            if cfg.get('D_overlap_candidates'):
                use_planned_release |= row['interval'] == 34
                use_planned_carry |= row['interval'] == 35
                use_overlap_receive |= row['interval'] == 37
            if cfg.get('L_fast_quarters'):
                use_planned_release |= row['interval'] in (45, 48, 51)
                use_overlap_receive |= row['interval'] in (46, 49)
                use_planned_turn |= row['interval'] == 47
            if cfg.get('L_overlap_candidates'):
                use_planned_release |= row['interval'] == 41
                use_planned_carry |= row['interval'] == 42
                use_overlap_receive |= row['interval'] == 44
            if cfg.get('U_overlap_candidates'):
                use_overlap_receive |= row['interval'] == 60
            if cfg.get('U_left_carry_options'):
                use_overlap_receive |= row['interval'] == 63
            if cfg.get('R_tail_overlap_candidates'):
                use_planned_release |= row['interval'] == 66
                use_planned_carry |= row['interval'] == 67
                use_overlap_receive |= row['interval'] == 69
            if cfg.get('R_tail_left_carry_options'):
                use_planned_release |= row['interval'] == 70
                use_overlap_receive |= row['interval'] == 71
            use_carry_hold = ((row['interval'] == 36 and cfg.get('D_overlap_candidates'))
                              or (row['interval'] == 43 and cfg.get('L_overlap_candidates'))
                              or (row['interval'] == 68 and cfg.get('R_tail_overlap_candidates')))
            use_support_wrist_hold = (row['interval'] == 32 and cfg.get('B_hold_live_regrasp')
                                      or row['interval'] == 64 and cfg.get('U_keep_left_grip'))
            use_solved_grip_hold = row['interval'] == 73 and cfg.get('R_tail_hold_solved_grip')
            if os.environ.get('FGRASP_DEBUG') and step < 3:
                print('DISPATCH', step, e.chest.interval, 'turn', use_planned_turn, 'rel', use_planned_release,
                      'carry', use_planned_carry, 'recv', use_overlap_receive, 'pending', pending, flush=True)
            if use_solved_grip_hold:
                solved_grip_hold['mission'].pressure()
                c.step(solved_grip_hold['target'])
            elif use_support_wrist_hold:
                support_wrist_hold['mission'].pressure()
                c.step(support_wrist_hold['target'])
            elif use_carry_hold:
                carry_correction_hold['mission'].pressure()
                c.step(carry_correction_hold['target'])
            elif use_planned_turn:
                if expected_L2 is None:
                    move = {15:"U",18:"U",25:'R',33:"B'",40:"D'",47:"L",50:'L',57:'F',65:"U'",72:"R'"}[row['interval']]
                    expected_L2 = facelets(logical_cubies(e.chest.history + ' ' + move))[0]
                physical_layer_stroke(row)
            elif use_planned_release:
                physical_release(row)
            elif use_planned_carry:
                if carry_expected is None:
                    carry_expected = facelets(logical_cubies(e.chest.history))[0]
                physical_carry(row)
            elif use_overlap_receive:
                physical_overlap_receive(row)
            else:
                recorded_step(actual_alpha, actual_adot)
            step += 1
            if e.cartesian_joint_saturated:
                result['cartesian_joint_limit_seconds'] = result.get('cartesian_joint_limit_seconds',0.)+e.dt
            if e.cartesian_pose_saturated:
                result['cartesian_pose_limit_seconds'] = result.get('cartesian_pose_limit_seconds',0.)+e.dt
            result['cartesian_joint_delta_absmax'] = max(result.get('cartesian_joint_delta_absmax',0.),float(np.max(np.abs(e.cartesian_delta))))
            if use_planned_turn:
                reference = planned_turn.get('reference_tick', row['start'])
                e.phi = min(float(row['end']-1), reference)
            elif use_planned_release:
                e.phi = min(float(row['end']-1),release_plan.get('ref',row['start']))
            elif use_overlap_receive:
                e.phi = min(float(row['end']-1),overlap_receive['reference'])
            elif use_planned_carry:
                e.phi = min(float(row['end']-1), planned_carry.get('reference_tick',row['start']))
            elif not pending:
                e.phi = min(float(row['end']), old_phi+actual_alpha)
            if (step+b_prefix_step) % 20 == 0:
                mujoco.mj_forward(e.m, e.d)
            else:
                mujoco.mj_kinematics(e.m, e.d)
            if b_start is not None and 0 < step-b_start <= 40:
                values = integration(e.m, e.d)
                b_tape.append(hashlib.sha256(values.tobytes()+c.command.tobytes()).hexdigest())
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
                violations=(e.d.qpos[rq] < limits[:, 0]-.01) | (e.d.qpos[rq] > limits[:, 1]+.01)
                raise RuntimeError('joint_position:'+','.join(np.asarray(names)[violations]))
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
                if row['interval'] in (44, 46, 49):
                    receiver = 0 if row['interval'] == 46 else 1
                    tips = pinch_contacts()
                    strict_now = ok and np.all(tips[receiver] >= .5) and tips[1-receiver].sum() >= 1.
                    strict_grasp_stable = strict_grasp_stable + e.dt if strict_now else 0.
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
            if use_planned_turn and 'duration' in planned_turn and planned_turn['stroke_steps']*e.dt >= planned_turn['duration']:
                actual, angle = e.cube.decode(e.d, tolerance_deg=3)
                strict_contacts = (row['interval'] in (15, 18, 33, 40)
                                   or row['interval'] in (47, 50) and cfg.get('L_fast_quarters')
                                   or row['interval'] in (65, 72) and cfg.get('tail_native_stroke_timing'))
                if strict_contacts:
                    good = actual == expected_L2 and np.min(pinch_contacts()) >= .5
                else:
                    good = actual == expected_L2
                aligned_L2 = aligned_L2+e.dt if good else 0.
                result.setdefault('planned_turn_endpoints',{})[str(row['interval'])] = dict(angle_error_deg=float(angle), stable_s=aligned_L2,
                                                      tip_loads_n=pinch_contacts().tolist())
                at_end = aligned_L2 >= .1
            if use_planned_release and release_plan['ref'] >= row['end']:
                expected = facelets(logical_cubies(e.chest.history))[0]
                actual, angle = e.cube.decode(e.d,tolerance_deg=3)
                bearing = 0 if row['released'] == 'r' else 1
                good = actual == expected and min(pinch_contacts()[bearing]) >= .5 and contacts()[1-bearing] <= .1
                release_stable = release_stable+e.dt if good else 0.
                result.setdefault('planned_release_endpoints', {})[str(row['interval'])] = dict(angle_error_deg=float(angle), stable_s=release_stable,tip_loads_n=pinch_contacts().tolist())
                at_end = release_stable >= .10
            if use_overlap_receive and overlap_receive['reference'] >= row['end']:
                actual, angle = e.cube.decode(e.d,tolerance_deg=3)
                expected = facelets(logical_cubies(e.chest.history))[0]
                pads = pinch_contacts()
                pose, reached = quality(targets[row['interval']])
                good = actual == expected and reached and np.all(pads >= .5)
                overlap_receive_stable = overlap_receive_stable+e.dt if good else 0.
                result['overlap_receive_endpoint'] = dict(angle_error_deg=float(angle),stable_s=overlap_receive_stable,
                                                            tip_loads_n=pads.tolist(),pose=pose)
                at_end = overlap_receive_stable >= .10
            if use_planned_carry and 'duration' in planned_carry and planned_carry['carry_steps']*e.dt*phase_rates.get(row['interval'], 1.) >= planned_carry['duration']:
                actual, angle = e.cube.decode(e.d, tolerance_deg=3)
                pins = pinch_contacts()
                bearer = 1 if row['interval'] in (20,30,52,62) else 0
                good = actual == carry_expected and min(pins[bearer]) >= .5 and contacts()[1-bearer] <= .1
                carry_stable = carry_stable+e.dt if good else 0.
                result.setdefault('carry_endpoints',{})[str(row['interval'])] = dict(angle_error_deg=float(angle), stable_s=carry_stable, tip_loads_n=pins.tolist())
                at_end = carry_stable >= .1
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
                if row['interval'] in (44, 46, 49):
                    receive_geometry = strict_grasp_stable >= .1
                    if receive_geometry:
                        expected = facelets(logical_cubies(e.chest.history))[0]
                        receive_geometry = e.cube.decode(e.d, tolerance_deg=3)[0] == expected
                if row['interval'] in (45, 48, 51, 54):
                    supporter = 0 if row['interval'] in (48, 54) else 1
                    expected = facelets(logical_cubies(e.chest.history))[0]
                    receive_geometry = (
                        np.all(pinch_contacts()[supporter] >= .5)
                        and contacts()[1-supporter] <= .1
                        and e.cube.decode(e.d, tolerance_deg=3)[0] == expected
                    )
                    if row['interval'] in (48, 51):
                        layer_stable = layer_stable + e.dt if receive_geometry else 0.
                        receive_geometry = layer_stable >= .1
                if use_overlap_receive:
                    receive_geometry = True
                if row['segments'] and cfg.get('enable_retime', True) and ((requires_gate and not (stable >= .1 and force_ok)) or not receive_geometry):
                    pending = True
                else:
                    e.phi = float(row['end'])
                    if b_thumb_audit and row['interval'] in (31,32,33):
                        result.setdefault('B_support_thumb_boundaries', {})[str(row['interval'])] = (
                            b_thumb_observation(row['interval'] == 33))
                    e.chest.observe(row['end'], events, completed)
                    boundaries.append(dict(interval=row['interval'], reference_tick=row['end'], physics_step=step, physical_s=float(e.d.time),
                                           extra_settle_s=hold, stable_s=stable, diagnostic=diagnostic,
                                           contact_force_n=contacts().tolist(), accelerated_segments=row['segments']))
                    pending = False
                    if recorded_U_first and row['interval'] == 15:
                        pins = pinch_contacts()
                        expected_U = facelets(logical_cubies(e.chest.history))[0]
                        if np.min(pins) < .5 or e.cube.decode(e.d,tolerance_deg=3)[0] != expected_U:
                            raise RuntimeError('first recorded U endpoint does not qualify for retained grip')
                        same_U_targets['target'] = e.d.qpos.copy()
                        c.command[:] = e.d.qpos[c.actq]
                        e.chest.interval = 18
                        e.chest.start = mapping[18]['start']
                        e.phi = float(e.chest.start)
                        result['U2_same_grip_transition'] = dict(
                            omitted_motion_intervals=[16,17], first_quarter_physical_s=float(e.d.time),
                            tip_loads_N=pins.tolist(), intermediate_state_injections=0)
                    if use_planned_turn or use_planned_carry or use_planned_release or use_overlap_receive:
                        if use_planned_turn:
                            if row['interval'] == 72 and cfg.get('R_tail_hold_solved_grip'):
                                solved_grip_hold.update(mission=planned_turn['mission'],
                                                        target=planned_turn['target'].copy())
                            if direct_U2 and row['interval'] == 15:
                                same_U_targets['target'] = planned_turn['target'].copy()
                                e.chest.interval = 18
                                e.chest.start = mapping[18]['start']
                                e.phi = float(e.chest.start)
                                result['U2_same_grip_transition'] = dict(
                                    omitted_motion_intervals=[16,17], first_quarter_physical_s=float(e.d.time),
                                    tip_loads_N=pinch_contacts().tolist(), intermediate_state_injections=0)
                            if direct_L2 and row['interval'] == 47:
                                # Only the omitted motions are bypassed. Both physical layer checks still run.
                                L_turn_grip['target'] = planned_turn['target'].copy()
                                e.chest.interval = 50
                                e.chest.start = mapping[50]['start']
                                e.phi = float(e.chest.start)
                                result['L2_same_grip_transition'] = dict(
                                    omitted_intervals=[48,49], first_quarter_physical_s=float(e.d.time),
                                    tip_loads_N=pinch_contacts().tolist(), intermediate_state_injections=0)
                            planned_turn.clear()
                            expected_L2 = None
                            aligned_L2 = 0.
                        elif use_planned_carry:
                            if row['interval'] in (35, 42, 67):
                                carry_correction_hold.update(mission=planned_carry['mission'],
                                                    target=planned_carry['target'].copy())
                            planned_carry.clear()
                            carry_expected = None
                            carry_stable = 0.
                        elif use_overlap_receive:
                            if row['interval'] == 49 and cfg.get('L_second_preserve_grip'):
                                L_turn_grip['target'] = overlap_receive['target'].copy()
                            if (row['interval'] == 31 and cfg.get('B_hold_live_regrasp')
                                    or row['interval'] == 63 and cfg.get('U_keep_left_grip')
                                    or row['interval'] == 71 and cfg.get('R_tail_keep_left_grip')):
                                support_wrist_hold.update(mission=overlap_receive['mission'],
                                                    target=overlap_receive['target'].copy())
                            overlap_receive.clear()
                        else:
                            release_plan.clear()
                            release_stable = 0.
                        base = reference_q[row['end'], aq]
                        e.cartesian_delta[:] = np.clip(e.d.qpos[aq] - base, -.5, .5)
                        e.cartesian_target[:] = e.cartesian_delta
                        e.cartesian_velocity.fill(0.)
                        c.tip_forces = {}
                    stable = hold = 0.
                    relaxed_stable = 0.
                    strict_grasp_stable = 0.
                    layer_stable = 0.
                    support_stable = 0.
                    support_balance.fill(0.)
                    release_opening.fill(0.)
                    alpha = 1.
                    governor_acceleration = 0.
            if step % 10 == 0:
                audit_b = cfg.get('B_contact_audit', False) and 27 <= row['interval'] <= 33
                if (row.get('incoming') and row['interval'] >= 44) or use_planned_carry or audit_b:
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
        if b_thumb_audit and e.chest.interval == 33:
            result['B_support_thumb_failed_turn_state'] = b_thumb_observation(True)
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
        if b_start is not None:
            result['B_terminal_study'] = dict(
                mode=b_mode, profile=b_profile, entry_step=b_start+b_prefix_step,
                steps=step-b_start, entry_observation=b_entry_obs, replay_tape=b_tape,
                record_columns=['step','left_thumb_N','left_index_N','right_thumb_N','right_index_N',
                                'left_thumb_slip_m_s','left_index_slip_m_s','right_thumb_slip_m_s',
                                'right_index_slip_m_s','mean_signed_layer_error_deg',
                                'max_abs_projected_layer_error_deg','requested_feedback_balance_N'],
                records=b_records)
        qr,vr,cr = np.asarray(qrec),np.asarray(vrec),np.asarray(crec)
        qf,vf = qr.astype(np.float32),vr.astype(np.float32)
        result['trace_state_precision'] = 'intermediate qpos/qvel float32 only; simulation, controls and endpoint states float64'
        result['trace_max_abs_rounding'] = dict(qpos=float(np.max(np.abs(qr-qf))),qvel=float(np.max(np.abs(vr-vf))))
        if cfg.get('ppo_summary_only'):
            result['trace_state_precision'] = 'summary only, PPO rollout'
        elif cfg.get('diagnostic_metrics_only'):
            if not cfg.get('diagnostic_seed') or cfg.get('end_tick', 136760) > 105645:
                raise RuntimeError('metrics-only output is limited to seeded diagnostics through F')
            result['trace_state_precision'] = 'metrics only, preserve source seed identity'
        elif cfg.get('compact_delivery_trace'):
            try:
                include_controls = not cfg.get('compact_diagnostic_keyframes', False)
                chain_prefix = timezero_chain and cfg.get('end_tick',136760) in (42750,73025,105645)
                if not include_controls and not cfg.get('diagnostic_seed') and not chain_prefix:
                    raise RuntimeError('full candidates require all per-step controls')
                stride = cfg.get('diagnostic_pose_stride_steps', 40)
                milestone = next((b for b in boundaries if b['interval'] == cfg.get('diagnostic_snapshot_interval')), None)
                if milestone is None:
                    checkpoint_step = None
                else:
                    start_seconds = cfg.get('diagnostic_seed', {}).get('physical_start_seconds', 0.)
                    checkpoint_step = round((milestone['physical_s']-start_seconds)/e.dt)
                result['trace_sampling'] = write_compact_trace(
                    out/'trace.npz', qr, vr, cr, trace, contact_trace,
                    cfg['budget']['output_max_bytes'], cfg['budget']['free_floor_bytes'],
                    include_controls=include_controls, stride=stride, checkpoint_step=checkpoint_step,
                    boundary_steps=[b['physics_step'] for b in boundaries] if timezero_chain else None)
                control_storage = 'every ctrl' if include_controls else 'last ctrl only, diagnostic'
                result['trace_state_precision'] = (
                    f'qpos float32 at {1000/stride:g} Hz; float64 initial/final qpos and qvel; {control_storage} float64')
            except (RuntimeError, ValueError) as exc:
                result.update(status='trace_save_failed', failure=str(exc))
        else:
            np.savez_compressed(out/'trace.npz',qpos=qf,qvel=vf,ctrl=cr,diagnostic=np.asarray(trace),contact_diagnostic=np.asarray(contact_trace),initial_qpos64=qr[0],initial_qvel64=vr[0],final_qpos64=qr[-1],final_qvel64=vr[-1])
        if args.state_out is not None:
            # [fgrasp-rl] exact float64 step states for restore equivalence checks.
            np.savez_compressed(args.state_out,
                                qpos=np.asarray(qrec, dtype=np.float64),
                                qvel=np.asarray(vrec, dtype=np.float64),
                                ctrl=np.asarray(crec, dtype=np.float64),
                                boundary_step=np.asarray([b['physics_step'] for b in boundaries], dtype=np.int64),
                                boundary_interval=np.asarray([b['interval'] for b in boundaries], dtype=np.int64),
                                time0_qpos64=qr[0] if len(qr) else np.zeros(0),
                                time0_qvel64=vr[0] if len(vr) else np.zeros(0))
        result['output_bytes'] = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        if result['output_bytes'] > cfg['budget']['output_max_bytes']:
            result['status'] = 'output_budget_exceeded'
        if residual_adapter is not None:
            result['residual_interface'] = dict(action=residual_adapter.action.tolist(),
                                                enabled=residual_adapter.enabled,
                                                interval=residual_adapter.interval,
                                                start_tick=residual_adapter.start_tick,
                                                phase_end_tick=residual_adapter.phase_end_tick,
                                                steps_applied=int(residual_adapter.steps_applied),
                                                skipped_for_speed=int(getattr(residual_adapter, 'skipped_for_speed', 0)),
                                                summary=residual_adapter.summary())
        if injector is not None:
            result['disturbance_injection'] = injector.summary()
        result['cumulative_physics_steps'] = cfg['prior']['physics_steps']+step
        result['cumulative_wall_seconds'] = cfg['prior']['wall_seconds']+result['new_wall_seconds']
        if close_trace is not None:
            np.savez_compressed(args.close_trace_out, close=np.asarray(close_trace, dtype=np.float64))
        write(out/'result.json', result)
        if cfg.get('diagnostic_metrics_only'):
            write(out/'status.json', {key:result[key] for key in (
                'status', 'failure', 'reference_tick', 'new_physics_steps', 'new_wall_seconds')})
        else:
            write(out/'status.json', result)
        mujoco.set_mjcb_passive(None)
    print(json.dumps({k:result[k] for k in ['status','failure','physical_s','reference_tick','completed_moves','saved_seconds']}))


if __name__ == '__main__':
    main()
