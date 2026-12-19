"""Run the packaged MuJoCo reference baseline with local assets."""

from __future__ import annotations

import argparse
from contextlib import chdir
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .carry import check_release, flip as supported_flip, prepare_turn
from .reference_package import inspect_reference_package
from .sim_model import ensure_sim_model
from .task_fsm import TaskFSM


def planned_baseline(namespace):
    """Keep the registered baseline, model and physical checks intact."""
    class PlannedBaseline(namespace["Baseline"]):
        def to_flip(self, dest):
            start = self.mission.cube_pose()
            wrist = self.mission.wrist("r")[0]
            super().to_flip(dest)
            check_release(self, start, wrist)

        def flip(self, dest, clockwise):
            supported_flip(self, dest, namespace["PlanningFailure"])

        def same(self, token):
            # For repeated forward turns, restore the 180 -> 90 degree sector
            # even when IK alone accepts another quarter on the current grasp.
            if not token.endswith("'"):
                prepare_turn(self, token)
            super().same(token)

        def to_turn(self, token):
            prepare_turn(self, token)
            super().to_turn(token)

    return PlannedBaseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Run the native baseline and write results to this new directory. "
        "Without this option, initialize the baseline and check the bundled snapshots.",
    )
    args = parser.parse_args()
    if not sys.flags.utf8_mode:
        # The frozen baseline reads registration.json using the default encoding.
        raise SystemExit(subprocess.call([
            sys.executable, "-X", "utf8", "-m", "omnihand_deploy.sim2sim", *sys.argv[1:]
        ]))
    output = args.output.resolve() if args.output is not None else None
    ensure_sim_model()
    report = inspect_reference_package()
    if not report.executable:
        raise RuntimeError(f"Bundled baseline assets are missing or outside the package: {report.files}")
    paths = report.paths
    definitions, marker, replay = paths.baseline.read_text(encoding="utf-8").partition(
        "\nrun=Baseline()"
    )
    if not marker:
        raise RuntimeError("Bundled baseline entry point has changed")

    with TemporaryDirectory(prefix="omnihand-sim2sim-") as temp, chdir(paths.root):
        namespace = {"__file__": str(paths.baseline), "__name__": "__main__"}
        exec(compile(definitions, str(paths.baseline), "exec"), namespace)
        namespace["cfg"]["output"] = str(output if output is not None else Path(temp) / "baseline")
        namespace["Baseline"] = planned_baseline(namespace)
        if output is not None:
            exec(compile(marker + replay, str(paths.baseline), "exec"), namespace)
            if namespace["result"]["state"] != "passed":
                raise SystemExit(1)
            return

        run = namespace["Baseline"]()
        fsm = TaskFSM()
        snapshots = []
        for edge, case in fsm.cases.items():
            fsm.checkpoint_path(edge)
            for name in ("source", "target"):
                if name in case:
                    path = (fsm.skills_path.parent / case[name]).resolve()
                    snapshot = path.relative_to(paths.root).as_posix()
                    if snapshot in snapshots:
                        continue
                    arrays, _ = namespace["load_snapshot"](path)
                    if arrays["command"].shape != (run.m.nu,):
                        raise ValueError(f"Snapshot actuator count does not match the model: {snapshot}")
                    if arrays["integration"].shape != namespace["integration_state"](run.m, run.d).shape:
                        raise ValueError(f"Snapshot integration shape does not match the model: {snapshot}")
                    snapshots.append(snapshot)
        print(json.dumps({"baseline_initialized": True, "nq": run.m.nq, "nv": run.m.nv,
                          "nu": run.m.nu, "checked_cases": list(fsm.cases), "checked_snapshots": snapshots}))


if __name__ == "__main__":
    main()
