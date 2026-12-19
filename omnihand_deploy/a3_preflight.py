"""Validate a signed A3 route and warm the local policies before opening ROS."""

from collections.abc import Sequence
import json
import re

import numpy as np

from .action_processor import ResidualActionProcessor
from .bridge import ASSETS, PPOBridge
from .task_fsm import TaskFSM


def _check_route(edges: Sequence[str], fsm: TaskFSM) -> None:
    if not edges or isinstance(edges, (str, bytes)):
        raise ValueError("expected a nonempty sequence of A3 edges")
    if fsm.skills.get("stride") != 40:
        raise ValueError("A3 deployment requires a 40 ms PPO stride")

    previous = None
    for key in edges:
        match = isinstance(key, str) and re.fullmatch(r"(01|05)-(01|05)-([pm])([pm])", key)
        if not match or key not in fsm.cases:
            raise ValueError(f"unknown A3 edge {key!r}")
        source, target, first, second = match.groups()
        signs = {"p": "+", "m": "-"}
        case = fsm.cases[key]
        if (case.get("edge"), case.get("previous_sign"), case.get("next_sign")) != (
                f"{source}_to_{target}", signs[first], signs[second]):
            raise ValueError(f"signed edge configuration mismatch for {key}")
        if previous is not None and previous != (source, first):
            raise ValueError(f"discontinuous signed A3 route at {key}")
        previous = (target, second)
        kind = case.get("verification_kind")
        if kind == "stopped_latest_needs_validation":
            raise ValueError(f"{key} is pending validation")
        if kind not in {"trained_full_pass", "bimanual_trained_full_pass", "zero_residual"}:
            raise ValueError(f"unknown verification status for {key}")
        bimanual = kind == "bimanual_trained_full_pass"
        dims = (73, 15) if bimanual else (60, 9)
        if case.get("bimanual") is not bimanual or (case.get("observation_dim"), case.get("action_dim")) != dims:
            raise ValueError(f"policy configuration mismatch for {key}")


def prepare_bridges(edges: Sequence[str], *, hand_to_sdk=None, device="cpu") -> dict[str, PPOBridge]:
    """Check every edge first, then load and test each distinct network once."""
    fsm = TaskFSM()
    _check_route(edges, fsm)
    examples = json.loads((ASSETS / "forward_examples.json").read_text(encoding="utf-8"))
    samples = {}
    for key in dict.fromkeys(edges):
        case = fsm.cases[key]
        fsm.checkpoint_path(key)
        ResidualActionProcessor(alpha=case["action_filter_alpha"], amplitude=case["action_amplitude"])
        example = examples.get(key, {})
        obs = np.asarray(example.get("observation"), dtype=np.float32)
        expected = np.asarray(example.get("expected_action"), dtype=np.float32)
        if (obs.shape != (case["observation_dim"],) or expected.shape != (case["action_dim"],)
                or not np.isfinite(obs).all() or not np.isfinite(expected).all()):
            raise ValueError(f"invalid forward example for {key}")
        samples[key] = obs, expected

    bridges = {}
    for key, (obs, expected) in samples.items():
        bridge = PPOBridge(key, device=device, hand_to_sdk=hand_to_sdk, enable_bimanual=True)
        # Direct inference also tests zero-residual weights without seeding control history.
        action = bridge.policy.predict(obs)
        if action.shape != expected.shape or not np.allclose(action, expected, atol=1e-5, rtol=1e-5):
            raise ValueError(f"policy warm-up mismatch for {key}")
        bridges[key] = bridge
    return bridges
