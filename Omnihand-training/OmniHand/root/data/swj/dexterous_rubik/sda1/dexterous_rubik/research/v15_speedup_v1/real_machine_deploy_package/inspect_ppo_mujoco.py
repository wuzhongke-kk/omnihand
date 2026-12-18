#!/usr/bin/env python3
"""Load a PPO checkpoint together with its MuJoCo model and print runtime actuator mapping."""

import argparse
import json
import sys
from pathlib import Path

import mujoco
from stable_baselines3 import PPO


HOST_ROOT = Path("/home/dn/omnihand/OmniHand/root")


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        if str(path).startswith("/data/"):
            path = HOST_ROOT / str(path).removeprefix("/data/")
        return path
    return path.resolve()


def load_registration(baseline_path: Path) -> dict:
    registration = baseline_path.with_name("registration.json")
    if not registration.is_file():
        raise FileNotFoundError(f"Cannot find registration: {registration}")
    return json.loads(registration.read_text()), registration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="PPO policy checkpoint (.zip)")
    parser.add_argument("--baseline", help="baseline.py used with the checkpoint")
    parser.add_argument("--registration", help="Explicit registration JSON")
    parser.add_argument("--model", help="Explicit MuJoCo .mjb/.xml model path")
    parser.add_argument("--backend", help="A3 backend directory containing src/a3_rubik")
    parser.add_argument("--device", default="cpu", help="PPO load device")
    args = parser.parse_args()

    checkpoint = resolve_path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    registration = None
    baseline = resolve_path(args.baseline) if args.baseline else None
    if args.registration:
        registration_path = resolve_path(args.registration)
        registration = json.loads(registration_path.read_text())
    elif baseline is not None:
        registration, registration_path = load_registration(baseline)

    if args.model:
        model_path = resolve_path(args.model)
    elif registration is not None:
        model_path = resolve_path(registration["model"])
    else:
        raise ValueError("Provide --model or --registration/--baseline")

    if not model_path.is_file():
        raise FileNotFoundError(f"MuJoCo model not found: {model_path}")

    backend = None
    if args.backend:
        backend = resolve_path(args.backend)
    elif registration is not None:
        backend_value = registration.get("backend")
        if backend_value:
            backend = resolve_path(backend_value)
        else:
            backend = model_path.parent

    if backend is not None:
        backend_src = backend / "src"
        if backend_src.is_dir():
            sys.path.insert(0, str(backend_src))

    from a3_rubik.control import Controller

    policy = PPO.load(str(checkpoint), device=args.device)
    mj_model = mujoco.MjModel.from_binary_path(str(model_path))
    mj_data = mujoco.MjData(mj_model)
    controller = Controller(mj_model, mj_data)

    actj = controller.actj
    actq = controller.actq
    names = [mj_model.joint(int(joint_id)).name for joint_id in actj]

    print(f"checkpoint: {checkpoint}")
    print(f"model_path: {model_path}")
    print(f"model.nu: {mj_model.nu}")
    print(f"len(controller.actj): {len(actj)}")
    print(f"len(controller.actq): {len(actq)}")
    print(f"len(controller.names): {len(names)}")

    if len(actj) != len(actq):
        raise RuntimeError("Controller.actj and Controller.actq lengths differ")
    if len(names) != int(mj_model.nu):
        raise RuntimeError(
            f"Runtime actuator mismatch: len(names)={len(names)}, model.nu={mj_model.nu}"
        )

    print("controlled_joint_names:")
    for index, (joint_id, qpos_id, name) in enumerate(zip(actj, actq, names)):
        print(f"  {index:02d}: joint_id={int(joint_id)} qpos_id={int(qpos_id)} name={name}")

    policy_observation = tuple(policy.observation_space.shape)
    policy_action = tuple(policy.action_space.shape)
    print(f"ppo_observation_shape: {policy_observation}")
    print(f"ppo_action_shape: {policy_action}")

    if policy_action != (9,):
        raise RuntimeError(f"Expected PPO action shape (9,), got {policy_action}")


if __name__ == "__main__":
    main()
