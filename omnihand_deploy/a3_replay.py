"""Offline A3 feedback replay. Reads JSON lines and never opens a ROS node or RPC client."""

from __future__ import annotations

import argparse
import json
import sys
import time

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


def loop_example(edges, *, device="cpu", timed=False):
    """Exercise the scheduler and policies on synthetic feedback, optionally at host speed."""
    from .a3_loop import A3ControlLoop, A3Site, ExitSample, RuleCommand
    from .a3_grid import quarter_grid
    from .action_adapter import StrengthReference

    stamps = []

    class ClockedNode(ReplayNode):
        def _measured_snapshot(self):
            if timed:
                stamp = time.perf_counter_ns()
                self.row.update(now_ns=stamp, stamps_ns=[stamp] * 3)
                stamps.append(stamp)
            return super()._measured_snapshot()

    node = ClockedNode()
    node.row = next(example())
    row = node.row
    pose = Pose.from_state(row["qpose"])
    cases = load_cases()
    grid = "".join(color * 9 for color in "URFDLB")

    def sleep(seconds):
        row["now_ns"] += round(seconds * 1e9)
        row["stamps_ns"] = [row["now_ns"]] * 3

    def frame(edge, ms, robot, *, tail=False):
        flip = cases[edge]["edge"].endswith("_01")
        released = flip and not tail
        cube = CubeState(**row["task"]["nominal"], cube_grid=grid, timestamp_ns=row["now_ns"])
        pads = np.array([1., 1., 0., 0.]) if released else np.ones(4)
        return A3TaskFrame(
            steps=ms, horizon=1600, reference_target=robot.qpose[:34], goal_arm=robot.right_arm,
            cube=cube, nominal=cube, expected_grid=grid, working_face="U", retreat_mm=25. if released else 0.,
            tactile=TactileSample(pads, not released, True, "synthetic"),
            tactile_timestamp_ns=row["now_ns"], left_wrist_jacobian=np.eye(6, 7),
        )

    def tail(edge, ms, robot, plan):
        nonlocal grid
        if ms == 0:
            return RuleCommand(frame(edge, ms, robot, tail=True), StrengthReference(2., 2.))
        if ms == 10 and cases[edge]["edge"].endswith("_05"):
            grid = quarter_grid(grid, "U", cases[edge]["next_sign"])
        return ExitSample(frame(edge, ms, robot, tail=True), 0., True)

    site = A3Site(frame=frame, plan=lambda: np.zeros((2, 7)), tail=tail)
    loop = A3ControlLoop(edges, site, device=device)
    # Both simulated sensor timestamps and deadlines must use the same epoch.
    reader = A3StateAdapter(now_ns=time.perf_counter_ns if timed else lambda: row["now_ns"])
    session = A3SingleStepExecutor(node, loop.first_bridge, current=pose, state_adapter=reader)
    report = loop.run(session, sleep=time.sleep if timed else sleep)
    if timed:
        intervals = np.diff(stamps) / 1e6
        return dict(report, source="synthetic", clock="perf_counter", motion_published=False,
                    interval_ms=dict(min=float(intervals.min()), mean=float(intervals.mean()),
                                     max=float(intervals.max())))
    return dict(report, source="synthetic", clock="virtual", motion_published=False)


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
