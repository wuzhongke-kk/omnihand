"""Inference-only binding of the frozen training Bridge to an existing MuJoCo run."""
from __future__ import annotations

import ast
import hashlib
import json
from functools import lru_cache

import gymnasium as gym
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .assets.sim2real.policies import legacy_reward, reference, reward
from .assets.sim2real.policies.relative_target import relative_delta, signed_goal
from .bridge import ASSETS
from .carry import fast_01
from .task_fsm import TaskPhase

ROOT = ASSETS / "sim2real"


class EdgeClock:
    """Expose local elapsed ticks to Bridge without touching the native clock."""

    def __init__(self, run):
        self.native = run
        self.start = run.steps

    @property
    def steps(self):
        return self.native.steps - self.start

    def __getattr__(self, key):
        return getattr(self.native, key)


@lru_cache(maxsize=1)
def _definitions():
    # The training file also launches a training job at module scope. Load only
    # the original method definitions, never its launcher or snapshot reset.
    path = ROOT / "policies/train.py"
    data = path.read_bytes()
    hashes = json.loads((ROOT / "asset_sha256.json").read_text("utf-8"))
    if hashlib.sha256(data).hexdigest() != hashes["policies/train.py"]:
        raise RuntimeError("training Bridge identity mismatch")
    tree = ast.parse(data, filename=str(path))
    tree.body = [node for node in tree.body
                 if (isinstance(node, ast.ClassDef) and node.name == "Bridge")
                 or (isinstance(node, ast.FunctionDef) and node.name in {"sample", "observe_dense"})]
    bridge = next(node for node in tree.body if node.name == "Bridge")
    bridge.body = [node for node in bridge.body if isinstance(node, ast.FunctionDef)
                   and node.name in {"step", "obs", "measures", "nominal_error", "phase_target",
                                     "plan", "execute_tail"}]
    return compile(tree, str(path), "exec")


def _fast(mission, parameters):
    return fast_01(mission)


def _left_delta(env, left):
    # signed_bridge_bimanual_long_r1/train.py: damped wrist Jacobian inverse.
    _, frame = env.mission.cube_pose()
    dofs = env.m.jnt_dofadr[env.c.armj["l"]]
    xyz = np.zeros((3, env.m.nv))
    rot = np.zeros_like(xyz)
    mujoco.mj_jacBody(env.m, env.d, xyz, rot, env.m.body("l_wrist").id)
    jac = np.vstack((xyz[:, dofs], .1 * rot[:, dofs]))
    target = np.r_[.004 * (frame @ left[:3]), .1 * np.deg2rad(3.) * (frame @ left[3:])]
    return np.clip(jac.T @ np.linalg.solve(jac @ jac.T + 1.e-4 * np.eye(6), target), -.05, .05)


def bind_bridge(native, run, case, stride, stopped, fsm):
    """Bind a new edge to the same model, data, controller, mission and target."""
    m = run.mission
    case = dict(case, face=m.right_face)
    flip = case["edge"].endswith("_01")
    cfg = {"fast01_parameters": json.loads((ASSETS / "fast01_parameters.json").read_text("utf-8"))}
    scope = dict(np=np, gym=gym, mujoco=mujoco, Rotation=Rotation, ns=native,
                 cfg=cfg, case=case, flip=flip, sign=case["next_sign"], stride=stride,
                 dense=reward, reward=legacy_reward, stopped=stopped, fixed_fast_01=_fast)
    from a3_rubik.cube import FACES, NORMALS
    scope.update(FACES=FACES, NORMALS=NORMALS)
    exec(_definitions(), scope)
    training = scope["Bridge"]

    class LiveBridge(training):
        def obs(self):
            obs = super().obs()
            if case["bimanual"]:
                return np.r_[obs, self.d.qpos[self.c.armq["l"]], self.left].astype(np.float32)
            return obs

        def phase_target(self, action):
            super().phase_target(action)
            if case["bimanual"] and self.run.steps > self.control_start:
                ids = self.c.armq["l"]
                low, high = self.c.qbounds(ids)
                self.run.target[ids] = np.clip(self.run.target[ids] + self.left_delta, low, high)

        def step(self, action):
            if case["bimanual"]:
                self.left = .55 * self.left + .45 * action[9:]
                self.left_delta = _left_delta(self, self.left)
            return super().step(action[:9])

        def execute_tail(self):
            # This is called by training Bridge.step only after the full entry
            # gate and planning. Capture contact before the tail changes it.
            dx, dr, wrist, retreat = self.measures()
            gate = fsm.window.cfg
            grid = self.run.cube.decode(self.d, tolerance_deg=3.)[0]
            self.entry = dict(pads=self.pads.copy(), right_contact=self.right_contact,
                              retreat_mm=retreat, wrist_error_rad=wrist)
            fsm.transition(TaskPhase.ENTRY_CHECK)
            healthy = (grid == self.expected and dx <= gate.max_cube_position_error_mm
                       and dr <= gate.max_cube_rotation_error_deg
                       and self.run.speed_ratio <= gate.max_speed_ratio)
            valid = self.pads.shape == (4,) and np.isfinite(self.pads).all()
            ready = fsm.contact_gate(contact_valid=valid, **self.entry).passed
            path = np.asarray(self.last_plan, dtype=float)
            planned = (path.ndim == 2 and path.shape[1] == 7 and len(path) >= 2
                       and np.isfinite(path).all())
            if not fsm.record_bridge(healthy=healthy, ready=ready,
                                     stable=self.stable >= gate.stable_ticks,
                                     planning_pass=planned, contact_valid=valid, **self.entry):
                raise RuntimeError("deployment entry check failed")
            fsm.transition(TaskPhase.RULE_TAIL)
            self.run.port("01_entrance" if flip else "05_entrance", case["face"], self.expected)
            result = super().execute_tail()
            self.mission.top = self.mission.right_face
            return result

    env = LiveBridge()
    env.run = EdgeClock(run)
    env.mission, env.m, env.d, env.c = m, run.m, run.d, run.c
    env.case, env.native_namespace = case, native
    env.arm = env.c.armq["r"]
    env.rule_reference = bool(case.get("rule_reference"))
    env.is_training = False
    env.meta = {"chest_history": m.history}
    env.expected = m.expected()
    if run.cube.decode(run.d, tolerance_deg=3.)[0] != env.expected:
        raise native["ExperimentStop"]("wrong live grid on entry")
    env.base_target = run.target.copy()
    env.center, env.rotation = m.cube_pose()
    env.nominal_xyz, env.nominal_rot = env.center, env.rotation
    env.right_start, wrist_rot = m.wrist("r")
    env.goal_arm = env.arm_start = env.base_target[env.arm].copy()
    env.right_grip = env.base_target[env.c.handq["r"]].copy()
    env.control_start = 0
    env.track = env.probe_goal = env.last_plan = env.safe_reason = env.dense_path = None
    env.entry = None
    env.applied_action = np.zeros(9, np.float32)
    env.left = np.zeros(6, np.float32)
    env.stable = env.longest_stable = env.plan_checks = env.action_count = 0
    env.geometry = env.action_cost = 0.
    env.last_plan_step = -200
    env.physical = env.tail_physical = 0
    env.gate_resets, env.timeline = {}, {}
    env.horizon = 1600
    if flip:
        outward = env.right_start - env.center
        env.outward = outward / max(np.linalg.norm(outward), 1.e-9)
        refs = json.loads((ROOT / "snapshot/signed_ports.original.json").read_text("utf-8"))["references"]
        env.carry_center, env.carry_rot = signed_goal(
            env.center, Rotation.from_matrix(env.rotation), relative_delta(refs["F"], refs["U"]),
            case["next_sign"])
        if env.rule_reference:
            prefix, env.reference_plan = reference.setup(env, cfg, stopped, _fast)
            prefix()
            env.control_start = env.run.steps
            env.base_target = run.target.copy()
            env.goal_arm = env.base_target[env.arm].copy()
            env.horizon = env.control_start + 1600
        else:
            env.goal_arm, err, angle = env.c.arm_ik(
                "r", env.right_start + .027 * env.outward, wrist_rot,
                env.d.qpos[env.arm], attempts=3)
            if err > .0025 or angle > .025:
                raise native["PlanningFailure"]("no reachable 27 mm retreat")
            p, q = [env.d.site_xpos[env.m.site("r_" + finger + "_grip").id].copy()
                    for finger in ("thumb", "index")]
            axis = (p - q) / max(np.linalg.norm(p - q), 1.e-9)
            opened, _ = env.c.fit_points("r", [p + .008 * axis, q - .008 * axis],
                                         env.d.qpos.copy(), arm=False)
            env.open_grip = opened[env.c.handq["r"]]
            env.horizon = 1800 + 1600
    env.pads, env.right_contact = run.contacts()
    return env
