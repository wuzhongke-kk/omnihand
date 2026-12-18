"""Bounded physical disturbance generation at the frozen F-grasp entry.

Disturbances are applied as bounded robot commands while the physics runs; the
simulation state is never composed by editing pose/velocity/contact fields.
A disturbance run starts from a lossless entry snapshot, records the actual
response, settles, and writes a new lossless entry snapshot for later rule/RL
screening.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common import BASELINE_REGISTRATION, BASELINE_TRACE, RUNS, read_json, sha256, write_json
from snapshot_io import integration_state, load_snapshot, refresh, save_snapshot, unflatten_forces

sys.path.insert(0, '/data/sda1/dexterous_rubik/research/v15_speedup_v1/baseline_diagnostic_continue/src')
from a3_rubik.control import Controller  # noqa: E402
from a3_rubik.cube import CubeState  # noqa: E402

AXES = {'approach': 2, 'lateral_x': 0, 'lateral_y': 1}          # cube-local axes
ROT_AXES = {'grasp_x': 0, 'grasp_y': 1}
SETTLE_MS = 100
RATE_SCALE = 1.0
LOAD_CTRL_PER_FRACTION = 0.02  # rad per unit fractional load change at the entry


def build_specs() -> list[dict]:
    specs = []
    count = 0
    def component(kind, value, axis=None):
        item = dict(kind=kind)
        if axis is not None:
            item['axis'] = axis
        key = {'wrist_translation': 'amplitude_mm',
               'wrist_rotation': 'amplitude_deg',
               'left_load': 'amplitude_pct'}[kind]
        item[key] = value
        return item
    for name, axis in AXES.items():
        for amplitude in (-4.0, -2.0, 2.0, 4.0):
            count += 1
            specs.append(dict(entry_id=f'dist_{count:03d}', kind='wrist_translation',
                              axis=name, amplitude_mm=amplitude, duration_ms=120))
    for name, axis in ROT_AXES.items():
        for amplitude in (-2.0, -1.0, 1.0, 2.0):
            count += 1
            specs.append(dict(entry_id=f'dist_{count:03d}', kind='wrist_rotation',
                              axis=name, amplitude_deg=amplitude, duration_ms=120))
    for amplitude in (-20.0, -10.0, 10.0, 20.0):
        for duration in (50, 100):
            count += 1
            specs.append(dict(entry_id=f'dist_{count:03d}', kind='left_load',
                              amplitude_pct=amplitude, duration_ms=duration))
    combos = [('wrist_translation', 'approach', 4.0, 'left_load', 20.0),
              ('wrist_translation', 'lateral_x', 4.0, 'wrist_rotation', 2.0),
              ('wrist_translation', 'lateral_y', -2.0, 'wrist_rotation', -1.0),
              ('wrist_translation', 'lateral_x', -4.0, 'left_load', -20.0),
              ('wrist_rotation', 'grasp_x', 1.0, 'left_load', 10.0),
              ('wrist_rotation', 'grasp_y', -2.0, 'left_load', -10.0),
              ('wrist_translation', 'approach', -2.0, 'wrist_rotation', 1.0),
              ('wrist_translation', 'lateral_y', 4.0, 'left_load', -10.0)]
    for first, axis, amplitude, second, value in combos:
        count += 1
        second_axis = 'grasp_x' if second == 'wrist_rotation' else None
        specs.append(dict(entry_id=f'dist_{count:03d}', kind='combined', duration_ms=120,
                          components=[component(first, amplitude, axis=axis),
                                      component(second, value, axis=second_axis)]))
    return specs


def finger_loads(model, data) -> list[list[float]]:
    loads = np.zeros((2, 2))
    force = np.zeros(6)
    for index, contact in enumerate(data.contact):
        bodies = [model.body(int(model.geom_bodyid[g])).name or '' for g in contact.geom]
        if not any(name.startswith('cube:') for name in bodies):
            continue
        mujoco.mj_contactForce(model, data, index, force)
        for hand, prefix in enumerate(('L_', 'R_')):
            for finger, label in enumerate(('thumb', 'index')):
                if any(name.startswith(prefix + label + '_') for name in bodies):
                    loads[hand, finger] += max(0., force[0])
    return loads.tolist()


def cube_pose(model, data, root: int):
    return data.xpos[root].copy(), data.xmat[root].reshape(3, 3).copy()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def right_arm_motors(model) -> np.ndarray:
    names = [model.joint(int(model.actuator_trnid[motor, 0])).name for motor in range(model.nu)]
    return np.array([i for i, name in enumerate(names)
                     if name.startswith(('right_shoulder', 'right_elbow', 'right_wrist'))], dtype=int)


def left_finger_motors(model) -> dict:
    names = [model.joint(int(model.actuator_trnid[motor, 0])).name for motor in range(model.nu)]
    return {finger: np.array([i for i, name in enumerate(names) if name.startswith(f'L_{finger}_')], dtype=int)
            for finger in ('thumb', 'index')}


def apply(snapshot_path: Path, spec: dict, out_dir: Path, freeze_floor: int = 2147483648,
          preroll_trace: Path | None = None) -> dict:
    started = time.monotonic()
    print('stage model', flush=True)
    model = mujoco.MjModel.from_binary_path(read_json(BASELINE_REGISTRATION)['model'])
    print('stage model done', round(time.monotonic()-started,1), flush=True)
    data = mujoco.MjData(model)
    controller = Controller(model, data)
    print('stage controller', round(time.monotonic()-started,1), flush=True)
    arrays, meta = load_snapshot(snapshot_path)
    refresh(model, data, arrays['integration'])
    print('stage refresh', round(time.monotonic()-started,1), flush=True)
    data.ctrl[:] = arrays['ctrl_current']
    controller.command[:] = arrays['command']
    controller.tip_forces = unflatten_forces(arrays, meta['tip_force_names'])
    root = CubeState(model).root
    wrist = model.body('r_wrist').id
    names = [model.joint(int(model.actuator_trnid[motor, 0])).name for motor in range(model.nu)]
    arms = right_arm_motors(model)
    fingers = left_finger_motors(model)
    print('stage cubes', round(time.monotonic()-started,1), flush=True)
    start_steps = int(round(float(spec.get('start_ms', 0)) * 1e-3 / model.opt.timestep))
    preroll = dict(steps=0, ctrl_source=None, state_delta_max=0.0)
    if start_steps:
        # Replay the frozen 018 control sequence up to the requested phase, then
        # apply the disturbance there. The replay is open loop; its divergence
        # from the closed-loop rule at the same step is measured and recorded.
        source_step = int(meta['step'])
        trace_path = Path(preroll_trace) if preroll_trace is not None else BASELINE_TRACE
        with np.load(trace_path, allow_pickle=False) as trace:
            base_ctrl = np.asarray(trace['ctrl'], dtype=np.float64)
            base_step0 = int(trace['step0']) if 'step0' in trace.files else 0
        offset = source_step + 1 - base_step0
        if offset < 0:
            raise RuntimeError('preroll trace starts after the requested step')
        segment = base_ctrl[offset: offset + start_steps]
        if len(segment) != start_steps:
            raise RuntimeError('preroll exceeds the frozen trace')
        for command in segment:
            data.ctrl[:] = command
            mujoco.mj_step(model, data)
        preroll.update(steps=start_steps, ctrl_source=str(trace_path),
                       replay_start_step=source_step + 1, trace_step0=base_step0,
                       replay_end_step=source_step + start_steps)
        meta['step'] = source_step + start_steps
    cube_p, cube_R = cube_pose(model, data, root)
    wrist_p = data.xpos[wrist].copy()
    wrist_R = data.xmat[wrist].reshape(3, 3).copy()
    loads_before = finger_loads(model, data)
    ctrl_before = data.ctrl.copy()
    with np.load(read_json(BASELINE_REGISTRATION)['motion'], allow_pickle=False) as motion:
        pinch = motion['finger_pinch'].copy()
    pinch_index = int(np.clip(round(float(meta.get('phi', 101470)) / 10), 0, len(pinch) - 1))
    load_direction = pinch[pinch_index]

    kind = spec['kind']
    components = spec.get('components', [spec])
    target_p, target_R = wrist_p.copy(), wrist_R.copy()
    load_fraction = 0.0
    for component in components:
        ckind = component['kind']
        if ckind == 'wrist_translation':
            axis = cube_R @ np.eye(3)[AXES[component['axis']]]
            target_p += axis * (component['amplitude_mm'] * 1e-3)
        elif ckind == 'wrist_rotation':
            axis = cube_R @ np.eye(3)[ROT_AXES[component['axis']]]
            rotation = Rotation.from_rotvec(axis * np.deg2rad(component['amplitude_deg'])).as_matrix()
            target_p = cube_p + rotation @ (target_p - cube_p)
            target_R = rotation @ target_R
        elif ckind == 'left_load':
            load_fraction += component['amplitude_pct'] / 100.0

    print('stage pre-ik', round(time.monotonic()-started,1), flush=True)
    arm_q, _, angle_error = controller.arm_ik('r', target_p, target_R, data.qpos[controller.armq['r']])
    print('stage ik', round(time.monotonic()-started,1), flush=True)
    duration = int(round(spec['duration_ms'] * 1e-3 / model.opt.timestep))
    settle = int(round(SETTLE_MS * 1e-3 / model.opt.timestep))
    cmd = data.ctrl.copy()
    load_offset = np.zeros(model.nu)
    if load_fraction:
        for motors in fingers.values():
            direction = load_direction[motors]
            scale = float(np.max(np.abs(direction)))
            if scale <= 0.:
                raise RuntimeError('left-load direction is undefined')
            load_offset[motors] = load_fraction * LOAD_CTRL_PER_FRACTION * direction / scale
        cmd += load_offset
    target_arm = cmd.copy()
    target_arm[arms] = np.clip(arm_q, model.actuator_ctrlrange[arms, 0], model.actuator_ctrlrange[arms, 1])
    step_limit = np.minimum(controller.rate[arms], 3.0) * 4.0 * model.opt.timestep
    records = []
    max_ctrl_delta = 0.0
    for step in range(duration + settle):
        if step < duration:
            delta = np.clip(target_arm[arms] - cmd[arms], -step_limit, step_limit)
            cmd[arms] += delta
            max_ctrl_delta = max(max_ctrl_delta, float(np.max(np.abs(delta))))
        cmd = np.clip(cmd, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        data.ctrl[:] = cmd
        mujoco.mj_step(model, data)
        if step % 10 == 0:
            if step % 50 == 0:
                print('dist step', step, 't', round(float(data.time), 4), 'ncon', data.ncon,
                      'wall', round(time.monotonic() - started, 1), flush=True)
            cube_p2, cube_R2 = cube_pose(model, data, root)
            local = cube_R.T @ (data.xpos[wrist] - cube_p2)
            records.append(dict(step=step, time_s=float(data.time),
                                wrist_local=list(local), cube_position=list(cube_p2),
                                loads=finger_loads(model, data)))
    cube_after, cube_R_after = cube_pose(model, data, root)
    local_before = cube_R.T @ (wrist_p - cube_p)
    local_after = cube_R.T @ (data.xpos[wrist] - cube_after)
    wrist_velocity = cube_R_after.T @ data.cvel[wrist, 3:]
    cube_velocity = data.cvel[root, 3:].copy()
    cube_angular_velocity = data.cvel[root, :3].copy()
    response = dict(requested_mm=float(np.linalg.norm(target_p - wrist_p) * 1000),
                    wrist_local_delta_mm=[float(x * 1000) for x in (local_after - local_before)],
                    wrist_local_velocity_mps=[float(x) for x in wrist_velocity],
                    cube_displacement_mm=float(np.linalg.norm(cube_after - cube_p) * 1000),
                    cube_rotation_deg=float(np.degrees(Rotation.from_matrix(cube_R_after @ cube_R.T).magnitude())),
                    cube_linear_velocity_mps=[float(x) for x in cube_velocity],
                    cube_angular_velocity_radps=[float(x) for x in cube_angular_velocity],
                    loads_before=loads_before, loads_after=finger_loads(model, data),
                    load_order=[['L_thumb', 'L_index'], ['R_thumb', 'R_index']],
                    max_arm_command_delta=max_ctrl_delta, arm_ik_angle_error_deg=float(np.degrees(angle_error)),
                    load_fraction=float(load_fraction),
                    load_command_offset_max=float(np.max(np.abs(load_offset))),
                      start_ms=float(spec.get('start_ms', 0)), preroll=preroll,
                    controller_state=dict(command_source='parent snapshot c.command',
                                          command_sha256=array_sha256(controller.command),
                                          ctrl_sha256=array_sha256(data.ctrl),
                                          tip_force_names=list(controller.tip_forces)),
                    steps=duration + settle, wall_seconds=None)
    out_dir.mkdir(parents=True, exist_ok=False)
    new_arrays = dict(arrays)
    new_arrays.update(integration=integration_state(model, data), qpos64=data.qpos.copy(),
                      qvel64=data.qvel.copy(), ctrl_current=data.ctrl.copy(), command=cmd)
    new_meta = dict(meta)
    new_meta.update(step=int(meta['step']), physics_time=float(data.time), disturbance=spec)
    save_snapshot(out_dir / 'entry_snapshot.npz', new_arrays, new_meta)
    response['wall_seconds'] = time.monotonic() - started
    response['entry_snapshot'] = str(out_dir / 'entry_snapshot.npz')
    response['entry_snapshot_sha256'] = sha256(out_dir / 'entry_snapshot.npz')
    response['parent_snapshot_sha256'] = sha256(snapshot_path)
    response['spec'] = spec
    response['executed_spec'] = dict(components=[c for c in components],
                                     duration_ms=spec['duration_ms'], settle_ms=SETTLE_MS)
    write_json(out_dir / 'disturbance_record.json', response)
    write_json(out_dir / 'trace_summary.json', dict(records=records[:400]))
    return response


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--spec', default=None)
    ap.add_argument('--apply-json', default=None)
    ap.add_argument('--snapshot', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--preroll-trace', type=Path, default=None)
    args = ap.parse_args()
    specs = {spec['entry_id']: spec for spec in build_specs()}
    if args.list:
        print(json.dumps(list(specs.values()), ensure_ascii=False, indent=2))
        return
    if not (args.spec and args.snapshot and args.out):
        raise SystemExit('need --spec --snapshot --out')
    if args.apply_json:
        spec = json.loads(args.apply_json)
        if spec.get('entry_id') != args.spec:
            raise ValueError('apply-json entry id mismatch')
        specs[spec['entry_id']] = spec
        print(json.dumps(apply(args.snapshot, specs[args.spec], args.out,
                               preroll_trace=args.preroll_trace), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
