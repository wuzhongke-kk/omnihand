"""Offline, collision-scored grasp search; no claim of dynamic success."""
from __future__ import annotations
import json
import hashlib
import mujoco
import numpy as np
from scipy.optimize import least_squares
from .model import ROOT, FINGERS
from .control import Controller
from .cube import CubeState, SCRAMBLE


def contact_metrics(m, d):
    root = m.body("cube:middle").id
    cube_ids = np.array([(m.body(i).name or "").startswith("cube:") for i in range(m.nbody)])
    pads, counts, forces = set(), 0, 0.
    robot_pen, cube_pen = 0., 0.
    wrench = np.zeros(6)
    for i, con in enumerate(d.contact):
        b1, b2 = m.geom_bodyid[con.geom]
        cross = cube_ids[b1] != cube_ids[b2]
        if cross:
            other = b2 if cube_ids[b1] else b1
            if other == 0:
                continue
            cube_pen = max(cube_pen, -float(con.dist))
            mujoco.mj_contactForce(m, d, i, wrench)
            if wrench[0] > .02:
                pads.add(m.body(int(other)).name)
                counts += 1
                forces += max(0., float(wrench[0]))
        elif not cube_ids[b1] and not cube_ids[b2] and b1 != 0 and b2 != 0:
            robot_pen = max(robot_pen, -float(con.dist))
    return dict(pads=sorted(pads), contacts=counts, normal_force=forces, robot_penetration_m=robot_pen, cube_penetration_m=cube_pen)


def seed_pose(m, c):
    q = m.qpos0.copy()
    for s in ("l", "r"):
        sign = 1 if s == "l" else -1
        q[c.armq[s]] = [-.65, sign * .3, sign * .1, 1.1, 0, .2, 0]
        for f in FINGERS:
            idx = c.fingerq[s][f]
            lo, hi = c.qbounds(idx)
            q[idx] = (lo + hi) / 2
        for f in ("middle", "ring", "pinky"):
            idx = c.fingerq[s][f]
            lo, hi = c.qbounds(idx)
            q[idx] = lo + .98 * (hi - lo)
    c.couple(q)
    return q


def calibrate(trials=24, center=None):
    m = mujoco.MjModel.from_xml_path(str(ROOT / "build/scene.xml"))
    d = mujoco.MjData(m)
    c = Controller(m, d)
    cube = CubeState(m)
    q = seed_pose(m, c)
    d.qpos[:] = q
    cube.initialize(d, SCRAMBLE)
    adr = m.joint("cube:cube:rot").qposadr[0]
    d.qpos[adr:adr + 4] = c.cfg["initial_cube_quaternion"]
    center = np.asarray(center if center is not None else c.cfg["cube_center"], float)
    for axis, value in zip("xyz", center - m.body_pos[cube.root]):
        d.qpos[m.joint("cube:cube:t" + axis).qposadr] = value
    q = d.qpos.copy()
    rng = np.random.default_rng(42)
    candidates = []
    # Left holds opposite centre cubies; right pinches opposite top-layer edges.
    # Swap opposing contact assignments to search both valid thumb approaches.
    for trial in range(trials):
        candidate = q.copy()
        assignments = [1 if (trial // 2) % 2 == 0 else -1, 1 if trial % 2 == 0 else -1]
        errors = []
        targets_by_side = {}
        for si, s in enumerate(("l", "r")):
            axis = np.array([1., 0, 0]) if s == "l" else np.array([0., 1., 0])
            midpoint = center + np.array([0, 0, 0 if s == "l" else .01905])
            targets = midpoint + np.array([1, -1])[:, None] * axis * assignments[si] * .0287
            targets_by_side[s] = targets
            if trial:
                idx = np.concatenate([c.armq[s], c.fingerq[s]["thumb"], c.fingerq[s]["index"]])
                lo, hi = c.qbounds(idx)
                candidate[idx] = np.clip(candidate[idx] + rng.normal(0, .65, len(idx)), lo + 1e-5, hi - 1e-5)
            normals = -np.array([1, -1])[:, None] * axis * assignments[si]
            candidate, err = c.fit_points(s, targets, candidate, max_nfev=120, normals=normals)
            errors.append(err)
        d.qpos[:] = candidate
        mujoco.mj_forward(m, d)
        metrics = contact_metrics(m, d)
        # Reject self intersections and non-pad intrusion instead of fitting
        # points while ignoring the surrounding actual hand geometry.
        score = max(errors) + 20 * metrics["robot_penetration_m"] + 8 * metrics["cube_penetration_m"]
        item = dict(trial=trial, score=score, tip_error_m=max(errors), **metrics)
        candidates.append((score, candidate.copy(), targets_by_side, item))
        print(json.dumps(item), flush=True)
    candidates.sort(key=lambda x: x[0])
    # Jointly refine both hands against their provided collision shapes.
    # The residual has a fixed slot per geom, so appearing/disappearing
    # contacts do not change the least-squares dimension.
    refined = []
    active = np.concatenate([c.armq["l"], c.handq["l"], c.armq["r"], c.handq["r"]])
    lo, hi = c.qbounds(active)
    cube_bodies = np.array([(m.body(i).name or "").startswith("cube:") for i in range(m.nbody)])
    sites = [m.site(s + "_" + f + "_grip").id for s in ("l", "r") for f in ("thumb", "index")]
    for rank, (_, prior, targets, item) in enumerate(candidates[:min(12, trials)]):
        goals = np.concatenate([targets["l"], targets["r"]])
        normals = []
        for s in ("l", "r"):
            delta = targets[s][1] - targets[s][0]
            delta /= np.linalg.norm(delta)
            normals.extend([delta, -delta])
        normals = np.asarray(normals)
        def residual(x):
            q = prior.copy(); q[active] = x
            k = c.fk(q)
            mujoco.mj_comPos(m, k)
            mujoco.mj_collision(m, k)
            pen = np.zeros(m.ngeom)
            for con in k.contact:
                b1, b2 = m.geom_bodyid[con.geom]
                if cube_bodies[b1] and cube_bodies[b2]:
                    continue
                if b1 == 0 or b2 == 0:
                    continue
                allowance = .0001 if cube_bodies[b1] != cube_bodies[b2] else 0.
                v = min(float(con.dist) + allowance, 0.)
                for g in con.geom:
                    pen[g] = min(pen[g], v)
            normal = k.xmat[m.site_bodyid[sites]].reshape(-1, 3, 3)[:, :, 0]
            return np.r_[(k.site_xpos[sites] - goals).ravel() * 100, (normal - normals).ravel(), pen * 1500, (x - prior[active]) * .001]
        sol = least_squares(residual, np.clip(prior[active], lo + 1e-6, hi - 1e-6), bounds=(lo + 1e-6, hi - 1e-6), max_nfev=180, diff_step=1e-5, ftol=1e-6)
        q = prior.copy();q[active] = sol.x;c.couple(q)
        d.qpos[:] = q;mujoco.mj_forward(m, d)
        metrics = contact_metrics(m, d)
        tip_error = float(np.max(np.linalg.norm(d.site_xpos[sites] - goals, axis=1)))
        score = tip_error + 20 * metrics["robot_penetration_m"] + 8 * metrics["cube_penetration_m"]
        item = dict(trial=item["trial"], refinement=rank, score=score, tip_error_m=tip_error, **metrics)
        print("refined", json.dumps(item), flush=True)
        refined.append((score, q, targets, item))
    candidates.extend(refined)
    candidates.sort(key=lambda x: x[0])
    _, q, targets, result = candidates[0]
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    path = ROOT / "build/initial.npz"
    np.savez_compressed(path, qpos=q, targets_l=targets["l"], targets_r=targets["r"], center=center)
    (ROOT / "build/initial_scene.sha256").write_text(hashlib.sha256((ROOT / "build/scene.xml").read_bytes()).hexdigest() + "\n")
    report = dict(best=result, candidates=[x[3] for x in candidates], dynamic_validation=False)
    (ROOT / "build/calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
