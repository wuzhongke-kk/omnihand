"""Same-source right-pressure probe followed by the native U quarter turn."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/sda1/dexterous_rubik')
OUT = ROOT / 'runs/v15_speedup_v1/direct_01_05_reward_probe001'
cfg = json.loads((HERE / 'registration_turn.json').read_text())
for name, expected in cfg['identity'].items():
    with open(name, 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise RuntimeError(f'Frozen input changed: {name}')
sys.path.insert(0, cfg['backend'] + '/src')
from a3_rubik.control import Controller
from a3_rubik.cube import CubeState, facelets, logical_cubies
from a3_rubik.mission import SolveMission, PlanningFailure
from a3_rubik.passive import install_detents
from snapshot_io import load_snapshot, refresh


class TrialStop(RuntimeError):
    pass


def atomic(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(path)


def probe(action_n):
    model = mujoco.MjModel.from_binary_path(cfg['model'])
    data = mujoco.MjData(model)
    controller = Controller(model, data)
    cube = CubeState(model)
    install_detents(model, controller.cfg['passive_detent'], guide_stiffness=controller.cfg['passive_axis_guide'])
    with np.load(cfg['initial']) as initial:
        for side in ('l', 'r'):
            for label, point in zip(('thumb', 'index'), initial[f'{side}_contact_sites']):
                model.site_pos[model.site(f'{side}_{label}_grip').id] = point
    snapshot, meta = load_snapshot(Path(cfg['source']))
    refresh(model, data, snapshot['integration'])
    controller.command[:] = snapshot['command']
    target = data.qpos.copy()
    center = data.xpos[cube.root].copy()
    orientation = Rotation.from_matrix(data.xmat[cube.root].reshape(3, 3))
    history = meta['chest_history']
    original = facelets(logical_cubies(history))[0]
    following = facelets(logical_cubies(history + ' U'))[0]
    if cube.decode(data, tolerance_deg=3.)[0] != original:
        raise RuntimeError('Unexpected source stickers')

    names = [model.body(int(b)).name or '' for b in model.geom_bodyid]
    cube_geom = np.array([name.startswith('cube:') for name in names])
    robot_geom = np.array([bool(body) and not is_cube for body, is_cube in zip(model.geom_bodyid, cube_geom)])
    limits = list(controller.limits)
    joints = [model.joint(name) for name in limits]
    qpos = [joint.qposadr[0] for joint in joints]
    dofs = [joint.dofadr[0] for joint in joints]
    lo, hi, vmax = (np.array([controller.limits[name][field] for name in limits]) for field in ('lower', 'upper', 'velocity'))
    count = 0
    peak_speed = peak_pen = 0.
    started = time.monotonic()
    stage = 'prepare'
    events = []

    def pad_loads():
        result, force = np.zeros(4), np.zeros(6)
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            if cube_geom[a] == cube_geom[b]:
                continue
            robot = names[b if cube_geom[a] else a]
            for j, label in enumerate(('L_thumb_', 'L_index_', 'R_thumb_', 'R_index_')):
                if robot.startswith(label):
                    mujoco.mj_contactForce(model, data, i, force)
                    result[j] += max(0., force[0])
        return result

    def advance(n):
        nonlocal count, peak_speed, peak_pen
        for _ in range(n):
            if (OUT / 'stop_requested.json').exists() or time.monotonic() - started > cfg['trial_wall_seconds']:
                raise TrialStop('stop_requested_or_wall')
            if count >= cfg['trial_physical_steps']:
                raise TrialStop('physical_budget')
            controller.step(target)
            count += 1
            mujoco.mj_forward(model, data)
            ratio = float(np.max(np.abs(data.qvel[dofs]) / vmax))
            peak_speed = max(peak_speed, ratio)
            positions = data.qpos[qpos]
            if not np.all(np.isfinite(data.qpos)) or ratio > 1.05 or np.any(positions < lo - .01) or np.any(positions > hi + .01):
                raise TrialStop('native_joint_limit')
            peak_pen = max(peak_pen, max((-con.dist for con in data.contact if all(robot_geom[g] for g in con.geom)), default=0.))
            if peak_pen > .002:
                raise TrialStop('robot_penetration')

    def set_stage(label):
        nonlocal stage
        stage = label

    mission = SolveMission(SimpleNamespace(m=model, d=data, control=controller, cube=cube, target=target,
        forces=lambda forces: setattr(controller, 'tip_forces', forces), advance=advance,
        stage=set_stage, events=events, workspace_center=lambda _: None), None)
    mission.history = history
    prep = None
    reason = None
    try:
        # Use the same nominal hold in all arms. Vary only the operating-hand pressure.
        mission.strength['r'] += action_n
        for _ in range(16):
            mission.advance()
            measured, _ = cube.decode(data, tolerance_deg=3.)
            if measured is not None and measured != original:
                raise TrialStop('unintended_turn_during_transition')
        mission.strength['r'] -= action_n
        drift_mm = float(np.linalg.norm(data.xpos[cube.root] - center) * 1000)
        rotation_deg = float(np.degrees((orientation.inv() * Rotation.from_matrix(data.xmat[cube.root].reshape(3, 3))).magnitude()))
        loads = pad_loads()
        current, angle = cube.decode(data, tolerance_deg=3.)
        prep = dict(loads_n=loads.tolist(), cube_drift_mm=drift_mm, cube_drift_deg=rotation_deg, facelets_match=current == original)
        stage = 'direct_turn_arc'
        prep['arc_samples'] = len(mission.stroke_path('U', True))
        stage = 'execute_U'
        mission.quarter('U', True)
        stage = 'confirm_U'
        for _ in range(5):
            mission.advance()
            state, angle = cube.decode(data, tolerance_deg=3.)
            if state != following or angle > 3. or min(pad_loads()) < .5:
                raise TrialStop('turn_exit_stability')
    except (PlanningFailure, RuntimeError) as exc:
        reason = str(exc)
    passed = reason is None
    # Baseline scoring compares actual downstream completion with pose/load shaping.
    terms = dict(terminal=8. if passed else -12., time=-.0002 * (count/20))
    if prep is not None:
        terms['pose'] = -.05 * (prep['cube_drift_mm'] / (3. + prep['cube_drift_mm']) +
                                 prep['cube_drift_deg'] / (3. + prep['cube_drift_deg']))
        terms['support'] = .02 * min(min(prep['loads_n']) / .5, 1.)
    return dict(action_n=action_n, passed=passed, reason=reason, stage=stage, physical_steps=count,
                preparation=prep, native_speed_peak=peak_speed, penetration_mm=peak_pen*1000,
                terms=terms, reward=sum(terms.values()), events=events)


OUT.mkdir(exist_ok=False)
records = []
for action in (0., -.5, .5):
    if (OUT / 'stop_requested.json').exists():
        break
    row = probe(action)
    records.append(row)
    atomic(OUT / 'result.json', dict(trials=records, complete=len(records) == 3,
                                    physical_steps=sum(case['physical_steps'] for case in records), training_steps=0))
    print(json.dumps(row), flush=True)
