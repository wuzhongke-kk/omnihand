"""Launch the local OmniHand control loop on an A3 ADU. Default mode is shadow."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from ._a3 import core
from .a3_connection import A3Settings, activate_a3_publishers, open_a3_session
from .a3_loop import A3ControlLoop, A3Site
from .a3_preflight import prepare_bridges
from .a3_step import check_motion_args
from .bridge import load_cases
from .safety import SafetyError, SafetyPolicy


def run_ros(edges, site: A3Site | None, settings: A3Settings, *, candidate=None,
            safety=SafetyPolicy(), device="cpu", stop_file: Path | None = None):
    """Standalone ADU. A missing site is allowed only for a shadow feedback probe."""
    real = safety.mode == "real"
    if safety.mode == "offline":
        raise SafetyError("offline execution cannot open ROS")
    if site is None and real:
        raise SafetyError("real A3 requires a site binding")
    if site is not None:
        site.validate(real)
    if real:
        check_motion_args(settings)
        if candidate is None or settings.max_actions < 0:
            raise SafetyError("real A3 requires an approved command template and valid action limit")
        core.validate_pose(candidate.pose)
        core.validate_arm_template(candidate.arm_template)
        core.validate_hand_template(candidate.hand_template)
        core.validate_waist_height(candidate.waist_height)
    if site is None:
        probe = prepare_bridges(edges, device=device)[edges[0]]
    else:
        loop = A3ControlLoop(edges, site, device=device)
    import rclpy

    if rclpy.ok():
        raise SafetyError("ROS already active, reuse its A3 executor with A3ControlLoop.run")
    rclpy.init(args=[])
    try:
        def stopped():
            return not rclpy.ok() or (stop_file is not None and stop_file.exists())

        if stopped():
            raise SafetyError("stop_requested")
        if site is None:
            with open_a3_session(settings, probe, safety=safety, stop_requested=stopped) as session:
                sample = session.reader.read(session.node)
                return dict(mode="feedback", published=0, qpose=sample.robot.qpose.tolist(),
                            arm_velocity=sample.robot.arm_velocity.tolist(), stamps_ns=sample.stamps_ns)
        if site.stop_requested is not None and site.stop_requested():
            raise SafetyError("stop_requested")
        with open_a3_session(settings, loop.first_bridge, candidate=candidate, safety=safety,
                             plan=site.plan, strength_to_hand=site.strength_to_hand,
                             stop_requested=stopped, defer_publishers=real) as session:
            return loop.run(session, activate=activate_a3_publishers if real else None)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", nargs="+", required=True, choices=sorted(load_cases()))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--site", help="module name inside omnihand_deploy exporting create_site()")
    source.add_argument("--example", action="store_true", help="synthetic shadow feedback, no ROS")
    parser.add_argument("--timed", action="store_true", help="use the host clock with --example")
    source.add_argument("--warmup-only", action="store_true", help="check route and weights without ROS")
    source.add_argument("--check-feedback", action="store_true", help="read one live A3 snapshot, no publishers or MDU")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("shadow", "real"), default="shadow")
    parser.add_argument("--allow-real-motion", action="store_true")
    parser.add_argument("--confirm-token", default="")
    parser.add_argument("--init-pose-file", type=Path, help="approved A3 template, never driven to automatically")
    parser.add_argument("--init-pose-id")
    parser.add_argument("--control-rate", type=float, help="A3 rate for scaling existing per-step limits")
    parser.add_argument("--max-actions", type=int, default=0)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args(argv)
    if args.max_actions < 0:
        parser.error("--max-actions must be nonnegative")
    if args.timed and not args.example:
        parser.error("--timed is only available with --example")
    if args.mode == "real":
        if not args.site or not args.allow_real_motion or not args.init_pose_file or not args.control_rate:
            parser.error("real mode requires --site, --allow-real-motion, --init-pose-file and --control-rate")
    elif args.allow_real_motion or args.confirm_token:
        parser.error("motion authorization is only accepted with --mode real")

    if args.warmup_only:
        models = prepare_bridges(args.edge, device=args.device)
        report = dict(mode="warmup", verified=list(models), published=0)
    elif args.example:
        from .a3_replay import loop_example
        report = loop_example(args.edge, device=args.device, timed=args.timed)
    elif args.check_feedback:
        report = run_ros(args.edge, None, A3Settings(), device=args.device, stop_file=args.stop_file)
    else:
        if not args.site.isidentifier() or args.site.startswith("_"):
            parser.error("--site must be a single local module name")
        settings = A3Settings(control_rate=args.control_rate, max_actions=args.max_actions,
                              confirm_token=args.confirm_token)
        safety = SafetyPolicy(mode=args.mode, allow_real_motion=args.allow_real_motion)
        if args.mode == "real":
            check_motion_args(settings)
        candidate = None
        if args.init_pose_file is not None:
            candidate = core.load_init_pose_config(args.init_pose_file).select(args.init_pose_id)
        module = importlib.import_module(f".{args.site}", package=__package__)
        site = module.create_site()
        if not isinstance(site, A3Site):
            parser.error("create_site() must return A3Site")
        report = run_ros(args.edge, site, settings, candidate=candidate, safety=safety,
                         device=args.device, stop_file=args.stop_file)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
