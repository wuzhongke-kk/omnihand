"""Verify the measured continuous trace before rendering the delivery."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from compact_trace import read_controls


TOKENS = ("D", "F'", "U2", "R", "B'", "D'", "L2", "F", "U'", "R'")
QUARTERS = ("D", "F'", "U", "U", "R", "B'", "D'", "L", "L", "F", "U'", "R'")
SOLVED = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(registration):
    config = json.loads(registration.read_text())
    output = Path(config["output"])
    result = json.loads((output / "result.json").read_text())
    sys.path.insert(0, str(Path(config["backend"]) / "src"))
    from a3_rubik.cube import CubeState, facelets, logical_cubies
    from a3_rubik.mission import SCRAMBLE

    steps = result["new_physics_steps"]
    require(not config.get("diagnostic_seed") and result["state_resets_after_time0"] == 0,
            "expected a continuous time-zero trace")
    require(not result["failure"] and result["reference_tick"] == 136760 and result["physical_full_solve"],
            "run did not finish the original solution")
    require(0 < steps < 100000 and abs(result["physical_s"] - steps/1000) < 1e-6,
            "strictly below 100 seconds of actual physics is required")
    require(tuple(result["completed_moves"]) == TOKENS and result["final_state"] == SOLVED,
            "wrong solution sequence or final facelets")
    require(not result["safety_limits_changed"] and result["native_speed_compliant"] and
            not result.get("native_speed_excess_joint_seconds") and not result.get("workspace_soft_warning_seconds"),
            "native safety constraints failed")
    require(not result["original_event_failures"] and not result.get("relaxed_receive_gates") and
            not result.get("prefix_alignment_soft_warning_seconds"),
            "expected all original milestones without relaxed checks")
    require(result["qualified_prefix_exactly_reproduced"], "first measured prefix differs")

    model = mujoco.MjModel.from_binary_path(config["model"])
    data = mujoco.MjData(model)
    cube = CubeState(model)
    with np.load(output / "trace.npz", allow_pickle=False) as trace:
        control = read_controls(trace)
        require(control.shape == (steps, model.nu) and control.dtype == np.float64 and
                np.isfinite(control).all(), "missing or invalid per-step controls")
        require(np.all(control >= model.actuator_ctrlrange[:,0]) and
                np.all(control <= model.actuator_ctrlrange[:,1]), "control outside native actuator limits")
        with np.load(config["baseline_raw"], allow_pickle=False) as original:
            require(np.array_equal(trace["initial_qpos64"], original["qpos"][0]), "wrong initial configuration")
        frame_steps = trace["qpos_step"]
        expected_frames = np.unique(np.r_[np.arange(0,steps+1,40),steps])
        require(np.array_equal(frame_steps,expected_frames), "video frames do not span actual physics at 25 Hz")

        boundaries = result["boundaries"]
        indices = [b["physics_step"] for b in boundaries]
        require(np.array_equal(indices,trace["boundary_step"]), "boundary indices disagree")
        samples = dict(zip(indices,trace["boundary_qpos64"]))
        events = result["original_events"]
        layers = [x for x in events if x["kind"].startswith("layer ")]
        require(tuple(x["kind"].split()[1] for x in layers) == QUARTERS, "wrong physical quarter-turn order")
        history = SCRAMBLE
        for move, event in zip(QUARTERS,layers):
            history += " " + move
            data.qpos[:] = samples[round(event["t"]*1000)]
            mujoco.mj_kinematics(model,data)
            actual, angle = cube.decode(data,tolerance_deg=3)
            require(actual == facelets(logical_cubies(history))[0] and angle <= 3,
                    f"exact layer snapshot failed for {move}")
        data.qpos[:] = trace["final_qpos64"]
        mujoco.mj_kinematics(model,data)
        actual, angle = cube.decode(data,tolerance_deg=3)
        require(actual == SOLVED and angle <= 3 and
                indices[-1]-next(b["physics_step"] for b in boundaries if b["interval"] == 72) >= 150,
                "final facelets, angle or hold duration failed")
    return {"passed": True, "physical_s": steps/1000, "tokens": TOKENS, "quarter_turns": len(QUARTERS),
            "exact_layer_snapshots": len(layers), "final_angle_deg": angle, "simulation_steps": steps,
            "video_pose_samples": len(frame_steps)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration", type=Path)
    print(json.dumps(audit(parser.parse_args().registration), indent=2))
