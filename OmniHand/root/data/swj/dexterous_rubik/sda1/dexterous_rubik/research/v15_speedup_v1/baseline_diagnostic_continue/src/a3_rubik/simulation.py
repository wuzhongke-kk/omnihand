"""Fresh forward dynamics, raw recording and independent replay validation."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import shutil
import sys
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .model import ROOT
from .control import Controller
from .cube import CubeState, SCRAMBLE, FACES, NORMALS, inverse, logical_cubies, facelets, legal_state
from .passive import install_detents
from .calibrate import contact_metrics


def clock_check(elapsed,steps,dt):
    """Allow floating-point addition roundoff, never a missing time step."""
    expected=steps*dt
    tolerance=max(1e-9,steps*float(np.spacing(max(1.,expected))))
    error=float(elapsed-expected)
    return abs(error)<=tolerance and round(elapsed/dt)==steps,error,tolerance


def plan():
    solution = inverse(SCRAMBLE)
    state, _ = facelets(logical_cubies(SCRAMBLE + " " + solution))
    assert state == "".join(f * 9 for f in FACES)
    return dict(scramble=SCRAMBLE, solution=solution, symbolic_solved=True, physical_solved=False)


def run(mode="hold", seconds=2., turn_seconds=4., force=2., out=None, initial=None, moves=10, motion=None):
    if seconds <= 0 or turn_seconds <= 0:
        raise ValueError("durations must be positive")
    if not 1 <= moves <= 10:
        raise ValueError("moves must be between 1 and 10")
    if initial is None:
        signature = ROOT / "build/initial_scene.sha256"
        scene_hash = hashlib.sha256((ROOT / "build/scene.xml").read_bytes()).hexdigest()
        if not signature.exists() or signature.read_text().strip() != scene_hash:
            raise RuntimeError("initial grasp does not match the scene; rebuild the verified model or run calibrate")
    out = Path(out or ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    mujoco.set_mjcb_passive(None)
    m = mujoco.MjModel.from_binary_path(str(ROOT / "reference_model.mjb"))
    d = mujoco.MjData(m)
    default_initial = initial is None
    profile = json.loads(Path(motion).read_text()) if motion else None
    chest_profile = mode == 'solve' and profile is not None and 'chest_program' in profile
    if chest_profile and profile.get('scene_sha256'):
        actual = hashlib.sha256((ROOT / 'build/scene.xml').read_bytes()).hexdigest()
        if actual != profile['scene_sha256']:
            raise ValueError('chest grasp and motion were calibrated for a different scene')
    initial_path = Path(initial or ROOT / (profile['initial_grasp'] if chest_profile else 'build/initial.npz'))
    initial = np.load(initial_path)
    for side in ('l', 'r'):
        key = f'{side}_contact_sites'
        if key in initial:
            for finger, point in zip(('thumb', 'index'), initial[key]):
                m.site_pos[m.site(f'{side}_{finger}_grip').id] = point
    d.qpos[:] = initial["qpos"]
    if profile is None or chest_profile:c=Controller(m,d)
    else:
        from .posture import PostureController
        c=PostureController(m,d,profile)
        if default_initial and 'station_offset_m' in profile:
            initial=c.station_grasp(initial)
            d.qpos[:]=initial['qpos']
            c.command[:]=d.qpos[c.actq]
    cube = CubeState(m)
    chest = None
    if chest_profile:
        from .chest import ChestMotion
        if seconds != .3 or force != 2.:
            raise ValueError('chest grip is calibrated for a 0.3 s initial hold and 2 N grip')
        chest = ChestMotion(ROOT / profile['chest_program'], m, d, cube, moves)
    install_detents(m, c.cfg["passive_detent"], guide_stiffness=c.cfg["passive_axis_guide"])
    mujoco.mj_forward(m, d)
    d.ctrl[:] = d.qpos[c.actq]
    target = d.qpos.copy()
    controls, states, velocities, forces, samples, warnings = [], [d.qpos.copy()], [d.qvel.copy()], [], [], []
    max_violation, max_penetration, max_speed, max_torque_ratio, max_coupling_error = 0., 0., 0., 0., 0.
    error = None
    completed = []
    events = []
    dt = m.opt.timestep
    initial_center = d.xpos[cube.root].copy()
    expected_center = initial_center.copy()
    max_center_tracking_error = 0.
    initial_facelets, _ = cube.decode(d)
    normal = {s: initial[f"targets_{s}"][0] - initial[f"targets_{s}"][1] for s in ("l", "r")}
    normal = {s: n / np.linalg.norm(n) for s, n in normal.items()}
    mujoco.mj_saveModel(m, str(out / "model.mjb"))
    shutil.copy2(ROOT / "build/manifest.json", out / "manifest.json")
    shutil.copytree(ROOT / "src/a3_rubik", out / "source/a3_rubik", ignore=shutil.ignore_patterns("__pycache__"))
    if chest_profile:
        relative = Path(profile['initial_grasp'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('calibrated grasp must be relative to the project')
        frozen = out / 'source' / relative
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(initial_path, frozen)
    else:
        shutil.copytree(ROOT/'assets/calibration',out/'source/calibration')
    if profile is not None:
        (out/'motion.json').write_text(json.dumps(profile,indent=2)+'\n')
        references = set(profile.get('contact_transfers', {}).values())
        if chest_profile:
            references.add(profile['chest_program'])
        for name in references:
            path = Path(name)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('motion reference must be relative to the project')
            frozen = out / 'source' / path
            frozen.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, frozen)
    phase = "hold"
    force_override = None
    robot_names = list(c.limits)
    robot_joints = np.array([m.joint(n).id for n in robot_names])
    robot_q = m.jnt_qposadr[robot_joints]
    robot_v = m.jnt_dofadr[robot_joints]
    robot_limits = np.array([[c.limits[n]["lower"], c.limits[n]["upper"]] for n in robot_names])
    speed_limits = np.array([c.limits[n]["velocity"] for n in robot_names])

    robot_geom = np.array([m.geom_bodyid[g] != 0 and not
                           (m.body(int(m.geom_bodyid[g])).name or '').startswith('cube:')
                           for g in range(m.ngeom)])
    shoulders = [m.joint(f'{side}_shoulder_pitch_joint').id for side in ('left', 'right')]
    shoulder_center = d.xanchor[shoulders].mean(axis=0)
    # Relative to the fixed shoulder-pitch axes, in the A3 forward/left/up frame.
    workspace = np.array([[.18, -.12, -.205], [.46, .12, -.045]]) if chest else None
    chest_min, chest_max = initial_center.copy(), initial_center.copy()

    def step():
        nonlocal max_violation, max_penetration, max_speed, max_torque_ratio, max_coupling_error, max_center_tracking_error
        if chest is None:
            c.tip_forces = {}
            for s in ("l", "r"):
                for f, sign in (("thumb", -1), ("index", 1)):
                    c.tip_forces[f"{s}_{f}_grip"] = sign * normal[s] * force + np.array([0, 0, .23])
            if force_override is not None:
                c.tip_forces = force_override
            c.step(target)
        else:
            chest.step(len(controls))
            expected_center = chest.center[chest.reference_tick]

        controls.append(d.ctrl.copy())
        states.append(d.qpos.copy())
        velocities.append(d.qvel.copy())
        forces.append(d.actuator_force.copy())
        if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
            raise RuntimeError("non-finite dynamics")
        if any(w.number for w in d.warning):
            raise RuntimeError("MuJoCo numerical/resource warning")
        q = d.qpos[robot_q]
        violation = float(np.max(np.maximum(robot_limits[:, 0] - q, q - robot_limits[:, 1])))
        max_violation = max(max_violation, violation)
        speed = float(np.max(np.abs(d.qvel[c.armv])))
        max_speed = max(max_speed, speed)
        max_torque_ratio = max(max_torque_ratio, float(np.max(np.abs(d.actuator_force) / m.actuator_forcerange[:, 1])))
        for qidx, _, a, slope, offset in c.mimics:
            max_coupling_error = max(max_coupling_error, abs(float(d.qpos[qidx] - slope * d.qpos[c.actq[a]] - offset)))
        sample_due = len(controls) % 20 == 0
        if sample_due or chest is None:
            mujoco.mj_forward(m, d)
            cm = contact_metrics(m, d)
            penetration = cm['robot_penetration_m']
        else:
            # MuJoCo just integrated these contacts. Update poses for read-only
            # workspace and milestone checks without a second dynamics solve.
            pairs = d.contact.geom
            penetration = -float(d.contact.dist[robot_geom[pairs].all(axis=1)].min(initial=0.))
            mujoco.mj_kinematics(m, d)
        max_penetration = max(max_penetration, penetration)
        if chest is not None:
            center = d.xpos[cube.root]
            np.minimum(chest_min, center, out=chest_min)
            np.maximum(chest_max, center, out=chest_max)
            offset = center - shoulder_center
            if np.any(offset < workspace[0]) or np.any(offset > workspace[1]):
                raise RuntimeError(f'cube left chest workspace at {d.time:.3f} s: {offset.tolist()}')
        if sample_due:
            state, angle_error = cube.decode(d)
            sample = dict(t=float(d.time), phase=phase, state=state, angle_error_deg=angle_error, center=d.xpos[cube.root].tolist(), **cm)
            samples.append(sample)
            if len(controls) % 1000 == 0:
                print(json.dumps(sample), flush=True)
        if violation > .01:
            j = int(np.argmax(np.maximum(robot_limits[:, 0] - q, q - robot_limits[:, 1])))
            raise RuntimeError(f"joint limit exceeded: {robot_names[j]}, {violation:.6g} rad")
        if np.any(np.abs(d.qvel[robot_v]) > speed_limits + .03):
            j = int(np.argmax(np.abs(d.qvel[robot_v]) / speed_limits))
            raise RuntimeError(f"native speed limit exceeded: {robot_names[j]}, {abs(d.qvel[robot_v[j]]):.5g} > {speed_limits[j]:.5g} rad/s")
        if max_penetration > .002:
            raise RuntimeError(f"robot collision: {max_penetration * 1000:.3f} mm")
        max_center_tracking_error=max(max_center_tracking_error,float(np.linalg.norm(d.xpos[cube.root]-expected_center)))
        if d.xpos[cube.root, 2] < expected_center[2] - .08:
            raise RuntimeError("cube dropped by more than 80 mm")
        if np.linalg.norm(d.xpos[cube.root] - expected_center) > .12:
            raise RuntimeError("cube displaced by more than 120 mm")

    try:
        if chest is not None:
            for tick in range(chest.steps):
                phase = chest.phases.get(tick, phase)
                step()
                chest.observe(tick + 1, events, completed)
        else:
            for _ in range(round(seconds / dt)):
                step()
        if mode == 'solve' and chest is None:
            from types import SimpleNamespace
            from .mission import SolveMission
            def stage(label):
                nonlocal phase
                phase=label;print(f'{d.time:.3f}s {label}',flush=True)
            def set_forces(value):
                nonlocal force_override
                force_override=value
            def advance(n):
                for _ in range(n):step()
            def workspace_center(value):
                nonlocal expected_center
                expected_center=np.asarray(value).copy()
            ctx=SimpleNamespace(m=m,d=d,control=c,cube=cube,target=target,stage=stage,forces=set_forces,advance=advance,completed=completed,events=events,workspace_center=workspace_center)
            if profile is None:SolveMission(ctx,initial,force=force).solve(moves=moves)
            else:
                from .fast import FastMission
                FastMission(ctx,initial,force=force).solve(moves=moves)
        elif mode == "finger-turn":
            phase = "clear unused operating fingers"
            start = target.copy()
            # Choose open/folded postures using scratch collision distances.
            # Only the operating fingers move; the support hand stays loaded.
            cube_geoms = [g for g in range(m.ngeom) if (m.body(int(m.geom_bodyid[g])).name or "").startswith("cube:") and m.geom_contype[g]]
            for finger in ("middle", "ring", "pinky"):
                idx = c.fingerq["r"][finger]
                lo, hi = c.qbounds(idx)
                geoms = [g for g in range(m.ngeom) if (m.body(int(m.geom_bodyid[g])).name or "").startswith("R_" + finger + "_") and m.geom_contype[g]]
                best = None
                for fraction in np.linspace(.02, .98, 13):
                    candidate = target.copy();candidate[idx] = lo + fraction * (hi - lo)
                    k = c.fk(candidate)
                    distances = [mujoco.mj_geomDistance(m, k, g, cg, .02, None) for g in geoms for cg in cube_geoms]
                    clearance = min(distances)
                    score = clearance - .001 * np.linalg.norm(candidate[idx] - start[idx])
                    if best is None or score > best[0]:best = score, candidate[idx].copy()
                target[idx] = best[1]
            goal = target.copy()
            for block in range(100):
                t = (block + 1) / 100;target[:] = start + (goal - start) * t * t * (3 - 2 * t)
                for _ in range(20):step()
            phase = "finger-driven D turn"
            center = d.xpos[cube.root].copy()
            axis = d.xmat[cube.root].reshape(3, 3) @ NORMALS[FACES.index("D")]
            site = m.site("r_index_grip").id
            startpoint = d.site_xpos[site].copy()
            wrist = m.body("r_wrist").id
            p0, R0 = d.xpos[wrist].copy(), d.xmat[wrist].reshape(3, 3).copy()
            from scipy.optimize import least_squares
            idx = np.r_[c.armq["r"], c.fingerq["r"]["index"]]
            lo, hi = c.qbounds(idx)
            for block in range(round(turn_seconds / .02)):
                t = (block + 1) / round(turn_seconds / .02)
                angle = -np.pi / 2 * t * t * (3 - 2 * t)
                R = Rotation.from_rotvec(axis * angle).as_matrix()
                preferred = Rotation.from_rotvec(axis * angle * .35).as_matrix() @ R0
                point = center + R @ (startpoint - center)
                base = target.copy()
                def residual(x):
                    q = base.copy();q[idx] = x;k = c.fk(q)
                    mujoco.mj_comPos(m, k);mujoco.mj_collision(m, k)
                    pen = np.zeros(m.ngeom)
                    for con in k.contact:
                        bodies = [m.body(int(m.geom_bodyid[g])).name or "" for g in con.geom]
                        if not any(n.startswith(("R_", "right_")) for n in bodies):continue
                        for g in con.geom:pen[g] = min(pen[g], min(float(con.dist) + .0003, 0.))
                    return np.r_[(k.site_xpos[site] - point) * 200, Rotation.from_matrix(preferred @ k.xmat[wrist].reshape(3, 3).T).as_rotvec() * .1, pen * 1000, (x - base[idx]) * .003]
                sol = least_squares(residual, np.clip(base[idx], lo + 1e-6, hi - 1e-6), bounds=(lo + 1e-6, hi - 1e-6), max_nfev=40, diff_step=1e-5, ftol=1e-5)
                if np.linalg.norm(sol.fun[:3]) / 200 > .004:
                    raise RuntimeError("finger/arm contact path exceeds 4 mm scratch IK error")
                target[idx] = sol.x
                radial = point - center;radial -= axis * np.dot(axis, radial);radial /= np.linalg.norm(radial)
                tangent = -np.cross(axis, radial)
                force_override = {"l_thumb_grip": -normal["l"] * force + [0, 0, .46], "l_index_grip": normal["l"] * force + [0, 0, .46], "r_index_grip": -radial * force + tangent * force * .5}
                for _ in range(20):step()
            force_override = None
            phase = "settle"
            for _ in range(500):step()
            expected, _ = facelets(logical_cubies(SCRAMBLE + " D"))
            if cube.decode(d)[0] == expected:completed.append("D")
            else:raise RuntimeError("finger-driven trajectory did not complete the requested physical D turn")
        elif mode == "turn":
            # The first published inverse move is D, whose physical outward
            # axis is -Z in this initial cube orientation. No cube motor exists.
            phase = "turn D"
            center = d.xpos[cube.root].copy()
            rootR = d.xmat[cube.root].reshape(3, 3).copy()
            axis = rootR @ NORMALS[FACES.index("D")]
            wrist = m.body("r_wrist").id
            p0, R0 = d.xpos[wrist].copy(), d.xmat[wrist].reshape(3, 3).copy()
            startq = target[c.armq["r"]].copy()
            for block in range(round(turn_seconds / .02)):
                t = (block + 1) / round(turn_seconds / .02)
                angle = -np.pi / 2 * t * t * (3 - 2 * t)
                R = Rotation.from_rotvec(axis * angle).as_matrix()
                q, pos_error, rot_error = c.arm_ik("r", center + R @ (p0 - center), R @ R0, startq)
                if pos_error > .003 or rot_error > .03:
                    raise RuntimeError(f"A3 turn path unreachable: {pos_error * 1000:.2f} mm, {rot_error:.3g} rad")
                target[c.armq["r"]] = q
                startq = q
                normal["r"] = R @ (initial["targets_r"][0] - initial["targets_r"][1])
                normal["r"] /= np.linalg.norm(normal["r"])
                for _ in range(20):
                    step()
            phase = "settle"
            for _ in range(500):
                step()
            expected, _ = facelets(logical_cubies(SCRAMBLE + " D"))
            if cube.decode(d)[0] == expected:
                completed.append("D")
            else:
                raise RuntimeError("physical cube did not complete the requested D layer turn")
    except (Exception,KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        final_state, final_angle_error = cube.decode(d)
        final_contacts = contact_metrics(m, d)
        expected_time = len(controls) * dt
        solved = final_state == "".join(f * 9 for f in FACES)
        full_requested=mode=='solve' and moves==10
        passed=error is None and (not full_requested or (solved and len(completed)==10))
        continuous,clock_error,clock_tolerance=clock_check(d.time,len(controls),dt)
        passed=passed and continuous
        report = dict(mode=mode, passed=passed, physical_solved=bool(solved), requested_full_solve=full_requested,
                      error=error, duration=float(d.time), steps=len(controls), timestep=float(dt),
                      initial_file=str(initial_path.resolve()),
                      continuous=continuous, clock_error_seconds=clock_error,clock_tolerance_seconds=clock_tolerance,cube_actuators=0,
                      state_resets=0, applied_external_forces=False,
                      completed_moves=completed, scramble=SCRAMBLE, solution=inverse(SCRAMBLE),
                      initial_facelets=initial_facelets, final_facelets=final_state, final_legal=legal_state(final_state), final_angle_error_deg=final_angle_error,
                      initial_center=initial_center.tolist(), final_center=d.xpos[cube.root].tolist(),
                      max_joint_violation_rad=max_violation, max_robot_penetration_m=max_penetration,
                      max_arm_speed_rad_s=max_speed, max_motor_torque_fraction=max_torque_ratio,
                      max_mimic_error_rad=max_coupling_error, final_contacts=final_contacts,
                      max_center_tracking_error_m=max_center_tracking_error,
                      detent=c.cfg["passive_detent"], axis_guide=c.cfg["passive_axis_guide"],
                      mujoco=mujoco.__version__, numpy=np.__version__)
        observed_speed=np.max(np.abs(np.asarray(velocities)[:,robot_v]),axis=0)
        if chest is not None:
            report['chest_workspace'] = dict(shoulder_origin_m=shoulder_center.tolist(),
                bounds_relative_m=workspace.tolist(), measured_min_m=chest_min.tolist(),
                measured_max_m=chest_max.tolist())
            if 'slice_drift_limit_deg' in profile:
                report['slice_drift_limit_deg'] = profile['slice_drift_limit_deg']
        report['max_native_speed_ratio']=float(np.max(observed_speed/speed_limits))
        if profile is not None:
            report['duration_limit_seconds']=float(profile.get('duration_limit',180.))
            report['within_duration_limit']=len(controls)*dt<=report['duration_limit_seconds']
            report['physical_quarter_turns']=sum(e['kind'].startswith('layer ') and e.get('passed',False) for e in events)
            report['passed']=report['passed'] and report['within_duration_limit']
        report['joint_peak_speed_rad_s']={n:float(v) for n,v in zip(robot_names,observed_speed)}
        if not error and mode == "hold":
            left = any(p.startswith("L_") for p in final_contacts["pads"])
            right = any(p.startswith("R_") for p in final_contacts["pads"])
            held = left and right and np.linalg.norm(d.xpos[cube.root] - initial_center) < .02 and final_state is not None and final_state == initial_facelets and legal_state(final_state)
            report["passed"] = bool(held)
            if not held:
                report["error"] = "hold acceptance failed: need bilateral contact, aligned cube and drift <20 mm"
        alignment_failures = [dict(t=e['t'], kind=e['kind'], angle_error_deg=e.get('angle_error_deg')) for e in events if 'expected' in e and not e.get('passed', False)]
        report['diagnostic_continuation'] = True
        report['original_alignment_threshold_deg'] = 3.0
        report['alignment_failures'] = alignment_failures
        report['original_criteria_passed'] = bool(report['passed'] and not alignment_failures)
        report['passed'] = report['original_criteria_passed']
        np.savez_compressed(out / "raw.npz", qpos=states, qvel=velocities, ctrl=controls, actuator_force=forces, timestep=dt)
        (out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
        (out / "events.json").write_text(json.dumps(events,indent=2)+'\n')
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        (out / "checksums.json").write_text(json.dumps({str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob("*") if p.is_file() and p.name != "checksums.json"}, indent=2) + "\n")
        mujoco.set_mjcb_passive(None)
    return out, report


def verify(out):
    """Reintegrate every saved motor command; no controller state is reused."""
    out = Path(out)
    report = json.loads((out / "report.json").read_text())
    for name, expected in json.loads((out / "checksums.json").read_text()).items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()):
            raise ValueError("unsafe checksum path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("checksum mismatch: " + name)
    with np.load(out / "raw.npz") as saved:
        raw = {name: saved[name] for name in saved.files}
    mujoco.set_mjcb_passive(None)
    m = mujoco.MjModel.from_binary_path(str(out / "model.mjb"))
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = raw["qpos"][0], raw["qvel"][0]
    install_detents(m, report["detent"], guide_stiffness=report["axis_guide"])
    maximum_position_error, maximum_velocity_error, maximum_motor_force_error = 0., 0., 0.
    cube=CubeState(m)
    decoded_frame=mujoco.MjData(m)
    cube_body=np.array([(m.body(b).name or '').startswith('cube:') for b in range(m.nbody)])
    replay_robot_penetration=replay_hand_cube_penetration=0.
    def contact_penetration():
        if not d.ncon:return 0.,0.
        bodies=m.geom_bodyid[d.contact.geom]
        flags=cube_body[bodies];world=np.all(bodies!=0,axis=1)
        robot=world&~np.any(flags,axis=1)
        hand_cube=world&(flags[:,0]!=flags[:,1])
        return max(0.,-float(np.min(d.contact.dist[robot],initial=0.))),max(0.,-float(np.min(d.contact.dist[hand_cube],initial=0.)))
    event_path=out/'events.json'
    events=json.loads(event_path.read_text()) if event_path.exists() else []
    milestones={}
    for event in events:
        if 'expected' in event:
            milestones.setdefault(round(event['t']/m.opt.timestep),[]).append(event)
    checked_events=[]
    try:
        for i, ctrl in enumerate(raw["ctrl"]):
            d.ctrl[:] = ctrl
            # Plain mj_step provides a separate integration loop. Decoding
            # milestones uses a scratch frame and cannot affect the replay.
            if i == 0:
                mujoco.mj_forward(m, d)
            mujoco.mj_step(m, d)
            robot_penetration,hand_cube_penetration=contact_penetration()
            replay_robot_penetration=max(replay_robot_penetration,robot_penetration)
            replay_hand_cube_penetration=max(replay_hand_cube_penetration,hand_cube_penetration)
            maximum_position_error = max(maximum_position_error, float(np.max(np.abs(d.qpos - raw["qpos"][i + 1]))))
            maximum_velocity_error = max(maximum_velocity_error, float(np.max(np.abs(d.qvel - raw["qvel"][i + 1]))))
            maximum_motor_force_error=max(maximum_motor_force_error,float(np.max(np.abs(d.actuator_force-raw['actuator_force'][i]))))
            if (i+1)%20000==0:
                print(json.dumps(dict(replay_steps=i+1,total_steps=len(raw['ctrl']),
                    maximum_position_error=maximum_position_error,maximum_velocity_error=maximum_velocity_error,
                    maximum_motor_force_error=maximum_motor_force_error)),file=sys.stderr,flush=True)
            for event in milestones.get(i+1,[]):
                decoded_frame.qpos[:]=d.qpos;mujoco.mj_kinematics(m,decoded_frame)
                decoded,angle_error=cube.decode(decoded_frame)
                check = dict(t=event['t'], kind=event['kind'],
                             passed=decoded == event['expected'] == event['actual'], angle_error_deg=angle_error)
                if 'hand' in event:
                    hand = event['hand']
                    other = {'left': 'right', 'right': 'left'}[hand]
                    pads = contact_metrics(m, d)['pads']
                    gripping = {side for side in ('left', 'right')
                                if all(any(pad.startswith(f'{side[0].upper()}_{finger}_') for pad in pads)
                                       for finger in ('thumb', 'index'))}
                    required = {'regrasp': {hand, other}, 'state preserved during release': {other},
                                'whole-cube carry': {hand}}[event['kind']]
                    check.update(hand=hand, gripping_hands=sorted(gripping), loaded_pads=pads,
                                 grip_matches=gripping == required)
                    check['passed'] = check['passed'] and check['grip_matches']
                checked_events.append(check)
        mujoco.mj_kinematics(m,d)
        mujoco.mj_comPos(m,d);mujoco.mj_collision(m,d)
        rp,hp=contact_penetration();replay_robot_penetration=max(replay_robot_penetration,rp);replay_hand_cube_penetration=max(replay_hand_cube_penetration,hp)
        state, _ = cube.decode(d)
        result = dict(passed=maximum_position_error < 1e-8 and maximum_velocity_error < 1e-7 and maximum_motor_force_error<1e-7,
                      steps=len(raw["ctrl"]), maximum_position_error=maximum_position_error,
                      maximum_velocity_error=maximum_velocity_error, final_state=state,
                      maximum_motor_force_error=maximum_motor_force_error,integration='plain mj_step; read-only milestone decoding',
                      final_state_matches=state == report["final_facelets"],
                      physical_task_passed=report["passed"], physical_solved=report["physical_solved"])
        result["cube_actuators"] = sum((m.joint(int(j)).name or "").startswith("cube:") for j in m.actuator_trnid[:, 0])
        result["motor_force_caps_respected"] = bool(np.all(np.abs(raw["actuator_force"]) <= m.actuator_forcerange[:, 1] + 1e-7))
        continuous,clock_error,clock_tolerance=clock_check(d.time,len(raw['ctrl']),m.opt.timestep)
        result['clock_continuous']=continuous
        result['clock_error_seconds']=clock_error
        result['clock_tolerance_seconds']=clock_tolerance
        result['recorded_clock_flag']=report['continuous']
        if 'duration_limit_seconds' in report:
            result['duration_limit_seconds']=report['duration_limit_seconds']
            result['duration_seconds']=len(raw['ctrl'])*m.opt.timestep
            result['within_duration_limit']=result['duration_seconds']<=result['duration_limit_seconds']
            result['passed']=result['passed'] and result['within_duration_limit']
        manifest=json.loads((out/'manifest.json').read_text())
        limits=manifest['limits'];names=list(limits)
        joints=np.array([m.joint(n).id for n in names])
        q=raw['qpos'][:,m.jnt_qposadr[joints]]
        speed=np.max(np.abs(raw['qvel'][:,m.jnt_dofadr[joints]]),axis=0)
        native_speed=np.array([limits[n]['velocity'] for n in names])
        violation=np.maximum(np.array([limits[n]['lower'] for n in names])-q,
                             q-np.array([limits[n]['upper'] for n in names]))
        result['native_joint_positions_respected']=bool(np.max(violation)<=.01)
        result['native_joint_speeds_respected']=bool(np.all(speed<=native_speed+.03))
        result['max_native_speed_ratio']=float(np.max(speed/native_speed))
        result['joint_peak_speed_rad_s']={n:float(v) for n,v in zip(names,speed)}
        if 'chest_workspace' in report:
            origin = d.xanchor[[m.joint(f'{s}_shoulder_pitch_joint').id for s in ('left','right')]].mean(axis=0)
            slides = [m.joint('cube:cube:t' + axis).qposadr[0] for axis in 'xyz']
            relative = raw['qpos'][:,slides] + m.body_pos[cube.root] - origin
            lower, upper = report['chest_workspace']['bounds_relative_m']
            result['chest_workspace_respected'] = bool(np.all(relative >= lower) and np.all(relative <= upper))
            result['measured_chest_bounds_relative_m'] = [relative.min(axis=0).tolist(), relative.max(axis=0).tolist()]
            result['passed'] = result['passed'] and result['chest_workspace_respected']
        result['milestones']=checked_events
        result['milestones_match']=len(checked_events)==sum(map(len,milestones.values())) and all(e['passed'] for e in checked_events)
        result['max_replay_robot_penetration_m']=replay_robot_penetration
        result['max_replay_hand_cube_penetration_m']=replay_hand_cube_penetration
        result['contact_penetrations_respected']=replay_robot_penetration<=.002 and replay_hand_cube_penetration<=.002
        result["passed"] = result["passed"] and result["final_state_matches"]
        result["passed"] = result["passed"] and result["motor_force_caps_respected"] and result["clock_continuous"] and not result["cube_actuators"]
        result['passed']=result['passed'] and result['native_joint_positions_respected'] and result['native_joint_speeds_respected'] and result['milestones_match'] and result['contact_penetrations_respected']
        verifier_files = ['simulation.py', 'cube.py', 'passive.py']
        if 'slice_drift_limit_deg' in report:
            from .slices import SliceMotion
            limits_deg = report['slice_drift_limit_deg']
            slices = SliceMotion(m, raw['qpos'], events).summary()
            expected_turns = [turn for move in report['completed_moves']
                              for turn in ([move[0], move[0]] if move.endswith('2') else [move])]
            slice_ok = bool(expected_turns and [row['face'] for row in slices['turns']] == expected_turns
                            and slices['peak_middle_relative_to_far_deg'] <= limits_deg['middle']
                            and slices['worst_individual_middle_edge_relative_to_far_deg'] <= limits_deg['edge'])
            result['slice_stability'] = dict(**slices, limits_deg=limits_deg, passed=slice_ok)
            result['passed'] = result['passed'] and slice_ok
            verifier_files.append('slices.py')
        result['full_solve_verified']=bool(result['passed'] and report['passed'] and report.get('requested_full_solve') and state==''.join(f*9 for f in FACES) and report['completed_moves']==inverse(SCRAMBLE).split())
        source_dir=out/'validation_source';source_dir.mkdir(exist_ok=True)
        result['verifier_sources']={}
        for name in verifier_files:
            source=Path(__file__).with_name(name);shutil.copy2(source,source_dir/name)
            result['verifier_sources'][name]=hashlib.sha256(source.read_bytes()).hexdigest()
        (out / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        acceptance=dict(report)
        acceptance.update(passed=bool(report['passed'] and result['passed']),
            continuous=continuous,original_clock_flag=report['continuous'],
            clock_error_seconds=clock_error,clock_tolerance_seconds=clock_tolerance,
            clock_check='step count plus IEEE-754 addition roundoff bound',
            full_solve_verified=result['full_solve_verified'],validation_file='validation.json',
            max_replay_robot_penetration_m=replay_robot_penetration,max_replay_hand_cube_penetration_m=replay_hand_cube_penetration,
            original_report_sha256=hashlib.sha256((out/'report.json').read_bytes()).hexdigest())
        (out/'acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n')
        return result
    finally:
        mujoco.set_mjcb_passive(None)
