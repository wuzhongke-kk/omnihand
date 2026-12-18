"""Named A3/OmniHand joints, coupled scratch IK, and bounded robot motors."""
from __future__ import annotations
import json
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .model import ROOT, ARM_SUFFIXES, FINGERS


def rotation_error(matrix):
    """Bounded angular error from the skew part of a relative rotation."""
    return .5 * np.array([matrix[2, 1] - matrix[1, 2],
                          matrix[0, 2] - matrix[2, 0],
                          matrix[1, 0] - matrix[0, 1]])


class Controller:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.k = mujoco.MjData(model)
        manifest = json.loads((ROOT / "build/manifest.json").read_text())
        self.limits, self.cfg = manifest["limits"], manifest["configuration"]
        self.actj = model.actuator_trnid[:, 0].copy()
        self.actq = model.jnt_qposadr[self.actj]
        self.actv = model.jnt_dofadr[self.actj]
        self.name_to_act = {model.joint(int(j)).name: a for a, j in enumerate(self.actj)}
        self.armj, self.armq, self.handj, self.handq, self.fingerq = {}, {}, {}, {}, {}
        for s, side, prefix in (("l", "left", "L"), ("r", "right", "R")):
            self.armj[s] = np.array([model.joint(f"{side}_{suffix}_joint").id for suffix in ARM_SUFFIXES])
            self.armq[s] = model.jnt_qposadr[self.armj[s]]
            names = [n for n in self.name_to_act if n.startswith(prefix + "_")]
            self.handj[s] = np.array([model.joint(n).id for n in names])
            self.handq[s] = model.jnt_qposadr[self.handj[s]]
            self.fingerq[s] = {f: np.array([model.joint(n).qposadr[0] for n in names if n.startswith(prefix + "_" + f + "_")]) for f in FINGERS}
        self.armv = np.concatenate([model.jnt_dofadr[j] for j in self.armj.values()])
        self.mimics = []
        self.bounds = model.jnt_range[self.actj].copy()
        for n, lim in self.limits.items():
            if "mimic" not in lim:
                continue
            slope, offset, parent = 1., 0., n
            while "mimic" in self.limits[parent]:
                v = self.limits[parent]["mimic"]
                offset += slope * v["offset"]
                slope *= v["multiplier"]
                parent = v["joint"]
            a = self.name_to_act[parent]
            q = model.joint(n).qposadr[0]
            v = model.joint(n).dofadr[0]
            self.mimics.append((q, v, a, slope, offset))
            effective = sorted([(lim["lower"] - offset) / slope, (lim["upper"] - offset) / slope])
            self.bounds[a] = [max(self.bounds[a, 0], effective[0]), min(self.bounds[a, 1], effective[1])]
        self.rate = np.array([min(self.cfg["arm_command_speed"], self.limits[model.joint(int(j)).name]["velocity"]) if model.joint(int(j)).name.startswith(("left_", "right_")) else self.limits[model.joint(int(j)).name]["velocity"] for j in self.actj])
        for q, _, a, slope, _ in self.mimics:
            child = model.joint(int(np.flatnonzero(model.jnt_qposadr == q)[0])).name
            self.rate[a] = min(self.rate[a], .8 * self.limits[child]["velocity"] / abs(slope))
        for a, j in enumerate(self.actj):
            if model.joint(int(j)).name.startswith(("L_", "R_")):
                self.rate[a] = min(self.rate[a], 2.0)
        self.command = data.qpos[self.actq].copy()
        self.tip_forces = {}

    def couple(self, qpos):
        for q, _, a, slope, offset in self.mimics:
            qpos[q] = slope * qpos[self.actq[a]] + offset

    def qbounds(self, qidx):
        acts = np.array([int(np.flatnonzero(self.actq == q)[0]) for q in qidx])
        return self.bounds[acts].T

    def fk(self, qpos):
        self.k.qpos[:] = qpos
        self.couple(self.k.qpos)
        mujoco.mj_kinematics(self.m, self.k)
        return self.k

    def arm_ik(self, side, pos, rot, seed, attempts=1):
        idx = self.armq[side]
        lo, hi = self.qbounds(idx)
        self.k.qpos[:] = self.d.qpos
        bid = self.m.body(side + "_wrist").id
        def residual(q):
            self.k.qpos[idx] = q
            mujoco.mj_kinematics(self.m, self.k)
            R = self.k.xmat[bid].reshape(3, 3)
            return np.r_[50 * (self.k.xpos[bid] - pos), 2 * Rotation.from_matrix(rot @ R.T).as_rotvec(), .002 * (q - seed)]
        seeds=[seed]
        if attempts>1:
            sign=1 if side=='l' else -1
            seeds.extend([np.array([-.6,sign*.4,0.,1.1,0.,0.,0.]),
                          np.array([-.1,sign*.7,sign*1.2,-.5,0.,0.,0.]),
                          (lo+hi)/2])
            rng=np.random.default_rng(914 if side=='l' else 915)
            seeds.extend(rng.uniform(lo,hi) for _ in range(max(0,attempts-len(seeds))))
        best=None
        for candidate in seeds[:attempts]:
            sol = least_squares(residual, np.clip(candidate, lo + 1e-6, hi - 1e-6), bounds=(lo + 1e-6, hi - 1e-6), max_nfev=120, ftol=1e-8, xtol=1e-8, gtol=1e-8)
            result=(sol.x,float(np.linalg.norm(sol.fun[:3])/50),float(np.linalg.norm(sol.fun[3:6])/2))
            if best is None or result[1]*50+result[2]*2<best[1]*50+best[2]*2:best=result
            if best[1]<.0002 and best[2]<.002:break
        return best

    def fit_points(self, side, targets, seed, fingers=("thumb", "index"), arm=True, max_nfev=120, normals=None):
        idx = np.concatenate(([self.armq[side]] if arm else []) + [self.fingerq[side][f] for f in fingers])
        lo, hi = self.qbounds(idx)
        sites = [self.m.site(f"{side}_{f}_grip").id for f in fingers]
        base = seed.copy()
        def residual(q):
            candidate = base.copy()
            candidate[idx] = q
            k = self.fk(candidate)
            orientation = [] if normals is None else (k.xmat[self.m.site_bodyid[sites]].reshape(-1, 3, 3)[:, :, 0] - normals).ravel() * 2
            return np.r_[100 * (k.site_xpos[sites] - targets).ravel(), orientation, .003 * (q - base[idx])]
        sol = least_squares(residual, np.clip(seed[idx], lo + 1e-6, hi - 1e-6), bounds=(lo + 1e-6, hi - 1e-6), max_nfev=max_nfev, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        result = base.copy()
        result[idx] = sol.x
        self.couple(result)
        return result, float(np.max(np.linalg.norm(sol.fun[:len(sites) * 3].reshape(-1, 3), axis=1)) / 100)

    def step(self, target):
        desired = np.clip(target[self.actq], self.bounds[:, 0], self.bounds[:, 1])
        self.command += np.clip(desired - self.command, -self.rate * self.m.opt.timestep, self.rate * self.m.opt.timestep)
        motor_offset = np.zeros(self.m.nu)
        for name, force in self.tip_forces.items():
            jac = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jac, None, self.m.site(name).id)
            tau = jac.T @ force
            motor_offset += tau[self.actv]
            for _, v, a, slope, _ in self.mimics:
                motor_offset[a] += slope * tau[v]
        for a, v in enumerate(self.actv):
            if v in self.armv:
                motor_offset[a] += self.d.qfrc_bias[v]
        kp = self.m.actuator_gainprm[:, 0]
        self.d.ctrl[:] = self.command + motor_offset / kp
        self.d.ctrl[:] = np.clip(self.d.ctrl, self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        self.d.qfrc_applied[:] = 0
        self.d.xfrc_applied[:] = 0
        mujoco.mj_step(self.m, self.d)
