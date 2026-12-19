"""Compare the deployed gate to the packaged training environment in a fresh process."""

import argparse
from contextlib import chdir
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .bridge import ASSETS, PPOBridge, load_cases
from .observation import ObservationInputs
from .real_machine_deploy_reference import EntryGate, GateConfig
from .sim_model import ensure_sim_model


def measurements(test):
    dx, dr, _, retreat = test.measures()
    lo, hi = test.c.qbounds(test.arm)
    pos, rot = test.nominal_error()
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(test.m, test.d, mujoco.mjtObj.mjOBJ_BODY, test.run.cube.root, velocity, 0)
    return ObservationInputs(
        q=test.d.qpos[test.arm], goal_arm=test.goal_arm,
        qvel=test.d.qvel[test.m.jnt_dofadr[test.c.armj["r"]]], joint_lower=lo, joint_upper=hi,
        cube_position_error_mm=dx, cube_rotation_error_deg=dr, retreat_mm=retreat,
        steps=test.run.steps, horizon=test.horizon, stable_ms=test.stable, speed_ratio=test.run.speed_ratio,
        pos_error_m=pos, rot_error_rad=rot, nominal_rotation=test.nominal_rot,
        cube_linear_velocity_mps=velocity[3:], cube_angular_velocity_rps=velocity[:3],
        contact_valid=True, right_contact=test.right_contact, pads=test.pads,
    )


def check(edge, temp):
    package = ASSETS / "sim2real"
    ensure_sim_model(package)
    bridge = PPOBridge(edge)
    fsm = bridge.fsm
    case = fsm.cases[edge].copy()
    for key in ("source", "target", "verification_checkpoint"):
        if key in case:
            case[key] = str(ASSETS / case[key])
    config = {
        "mode": "audit", "output": str(temp), "cases": {edge: case},
        "stride": fsm.skills["stride"], "baseline": "baseline/baseline.py",
        "identity": json.loads((package / "asset_sha256.json").read_text("utf-8")),
        "fast01_parameters": json.loads((ASSETS / "fast01_parameters.json").read_text("utf-8")),
        "fast01_module": "policies", "relative_module": "policies",
        "old_reward": "policies/legacy_reward.py", "signed_ports": "snapshot/signed_ports.original.json",
    }
    config_file = temp / "audit.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    source = package / "policies/train.py"
    definitions, marker, _ = source.read_text("utf-8").partition("\nif audit_only:")
    if not marker:
        raise RuntimeError("training entry point changed")
    namespace = {"__file__": str(source), "__name__": "training_reference"}
    sys.argv = [str(source), str(config_file), edge]
    sys.path.insert(0, str(source.parent))
    exec(compile(definitions, str(source), "exec"), namespace)
    env = namespace["test"]
    obs, _ = env.reset(options={"nominal": True})
    gate = EntryGate(env.mission, env.run, env.run.cube, env.center, env.rotation,
                     fsm.flip, GateConfig(), goal_arm=env.goal_arm, right_start=env.right_start,
                     plan=lambda: fsm.window.last_plan)
    native_observe = namespace["observe_dense"]
    checks = 0
    plans = 0

    def plan():
        nonlocal plans
        plans += 1
        try:
            return env.plan()
        except namespace["ns"]["PlanningFailure"]:
            return None

    def compare(test):
        nonlocal checks
        native_observe(test)
        grid = test.run.cube.decode(test.d)[0]
        sample = measurements(test)
        fsm.update_entry(sample, grid_matches=None if grid is None else grid == test.expected, plan=plan)
        ready, _ = gate.ready()
        if ready != fsm.bridge_pass or not gate.stable_ticks == fsm.window.stable_ticks == test.stable:
            raise RuntimeError(f"stability mismatch at {test.run.steps}")
        checks += 1

    namespace["observe_dense"] = compare
    done = False
    decisions = 0
    while not done:
        # Only the observation and 9D residual cross into this comparison.
        # The training mission retains its own trajectory and controller.
        proposal = bridge.propose(measurements(env), np.zeros(37))
        np.testing.assert_allclose(proposal.observation, obs, rtol=0, atol=1.e-6)
        obs, _, done, _, info = env.step(proposal.raw_action)
        decisions += 1
        np.testing.assert_allclose(proposal.filtered_action, env.applied_action, rtol=0, atol=1.e-7)
        if fsm.bridge_pass != info["bridge_pass"]:
            raise RuntimeError(f"entry mismatch at {info['time_ms']}")
    pads, right = env.run.contacts()
    grid, angle = env.run.cube.decode(env.d)
    passed = fsm.record_full_skill(
        cube_valid=grid == env.mission.expected(), layer_aligned=angle <= 3,
        planning_pass=fsm.window.last_plan is not None, tail_pass=info["full_skill_pass"],
        pads=pads, contact_valid=True, right_contact=right,
    )
    print(json.dumps(dict(edge=edge, mode=case["verification_kind"], decisions=decisions,
                          checks=checks, plans=plans, bridge_pass=fsm.bridge_pass,
                          full_skill_pass=passed, stable_ms=info["stable_ms"], reason=info["reason"],
                          motion_published=False)))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", required=True, choices=[
        k for k, v in load_cases().items() if v.get("nominal_audit") and not v.get("bimanual")
    ])
    args = parser.parse_args()
    with TemporaryDirectory(prefix="omnihand-audit-") as temp, chdir(ASSETS / "sim2real"):
        if not check(args.edge, Path(temp)):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
