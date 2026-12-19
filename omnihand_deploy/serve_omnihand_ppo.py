"""Line-oriented offline/shadow entry point for the portable policy package."""

import argparse
import json
import sys

import numpy as np

from .bridge import ASSETS, PPOBridge, load_cases, load_edge_policy
from .task_fsm import TaskFSM
from .observation import ObservationInputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", required=True, choices=sorted(load_cases()))
    parser.add_argument("--mode", choices=("offline", "shadow"), default="shadow")
    parser.add_argument("--recorded", action="store_true", help="check the bundled forward example")
    parser.add_argument("--allow-pending", action="store_true", help="allow unvalidated offline candidates")
    args = parser.parse_args()
    if args.recorded:
        examples = json.loads((ASSETS / "forward_examples.json").read_text(encoding="utf-8"))
        example = examples[args.edge]
        action = load_edge_policy(TaskFSM(), args.edge).predict(example["observation"])
        np.testing.assert_allclose(action, example["expected_action"], atol=1e-5, rtol=1e-5)
        print(json.dumps({
            "edge": args.edge,
            "kind": example["kind"],
            "raw_action": action.tolist(),
            "matched": True,
            "motion_published": False,
        }, allow_nan=False))
        return

    if load_cases()[args.edge].get("bimanual"):
        parser.error("bimanual edges need live_chain for left-wrist kinematics, or use --recorded")
    if (load_cases()[args.edge]["verification_kind"] == "stopped_latest_needs_validation"
            and not args.allow_pending):
        parser.error("pending validation, use --allow-pending only for offline evaluation")
    bridge = PPOBridge(args.edge, allow_pending=args.allow_pending)
    for line in sys.stdin:
        if line.strip():
            sample = json.loads(line)
            if sample.get("reset", False):
                bridge.reset()
            result = bridge.propose(
                ObservationInputs(**sample["observation"]),
                sample["reference_target"],
                waist=sample.get("waist"),
                actuator_names=sample.get("actuator_names"),
            )
            print(json.dumps(result.as_dict(), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
