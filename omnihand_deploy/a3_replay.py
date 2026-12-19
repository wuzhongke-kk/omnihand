"""Offline A3 feedback replay. Reads JSON lines and never opens a ROS node or RPC client."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ._a3.core import Pose
from .a3_state import A3StateAdapter, A3TaskFrame
from .a3_step import A3SingleStepExecutor
from .bridge import PPOBridge, load_cases
from .cube_tracker import CubeState
from .tactile import TactileSample


class ReplayNode:
    def assert_spin_healthy(self):
        pass

    def _measured_snapshot(self):
        row = self.row
        return (Pose.from_state(row["qpose"]), np.asarray(row["arm_velocity"]),
                [t / 1.e9 for t in row["stamps_ns"]])


def example():
    # Synthetic input for exercising the wiring. No physical calibration is implied.
    for i in range(5):
        stamp = 1_000_000_000 + i * 10_000_000
        cube = dict(position_m=[0.] * 3, rotation=np.eye(3).tolist(),
                    linear_velocity_mps=[0.] * 3, angular_velocity_rps=[0.] * 3)
        qpose = [0.] * 14 + [1500.] * 20 + [.01, 0., 0.]
        yield dict(now_ns=stamp, qpose=qpose, arm_velocity=[.02] * 14, stamps_ns=[stamp] * 3,
                   task=dict(steps=10*i, horizon=1600, goal_arm=[0.] * 7,
                             reference_target=qpose[:34], retreat_mm=0.,
                             cube=dict(cube, timestamp_ns=stamp), nominal=cube,
                             left_wrist_jacobian=np.eye(6, 7).tolist()))


def replay(bridge, rows):
    node = ReplayNode()
    reader = A3StateAdapter(now_ns=lambda: node.row["now_ns"])
    session = A3SingleStepExecutor(node, bridge, state_adapter=reader)
    for row in rows:
        node.row = row
        task = dict(row["task"])
        for key in ("cube", "nominal", "start"):
            if task.get(key) is not None:
                task[key] = CubeState(**task[key])
        if task.get("tactile") is not None:
            task["tactile"] = TactileSample(**task["tactile"])
        result = session.step(A3TaskFrame(**task))
        yield dict(steps=task["steps"], decision=result.decision, proposal=result.proposal.as_dict(),
                   bounded_target=result.command.state().tolist(), limits=result.limits,
                   motion_published=result.motion_published)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", choices=sorted(load_cases()), required=True)
    parser.add_argument("--example", action="store_true", help="use five synthetic ticks instead of stdin")
    parser.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args()
    bridge = PPOBridge(args.edge, enable_bimanual=True, allow_pending=args.allow_pending)
    rows = example() if args.example else (json.loads(line) for line in sys.stdin if line.strip())
    for result in replay(bridge, rows):
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
