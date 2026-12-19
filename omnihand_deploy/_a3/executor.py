"""A3 executor functions, copied verbatim without PI inference or terminal startup."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .arm_compliance import ArmComplianceGuard
from .compliance_rpc import ComplianceClient
from .core import Pose
from .side_scope import A3SideScope

if TYPE_CHECKING:
    from .ros_node import A3DeploymentNode, LowerLock

CONFIRM_TOKEN = "A3_DEPLOY_REAL_MOTION"


def make_compliance_guard(args: argparse.Namespace, audit_path: Path | None = None) -> ArmComplianceGuard:
    return ArmComplianceGuard(
        ComplianceClient(args.arm_compliance_host, args.arm_compliance_port, args.arm_compliance_timeout),
        poll_interval_s=args.arm_compliance_poll_interval, audit_path=audit_path,
    )


def require_arm_compliance(args: argparse.Namespace) -> None:
    guard = getattr(args, "_arm_compliance_guard", None)
    if guard is None:
        raise RuntimeError("gravity compensation guard missing; target advancement blocked")
    guard.assert_enabled()


def publish_hold_once(
    node: A3DeploymentNode,
    pose: Pose,
    *,
    candidate: Any,
    lower_lock: LowerLock | None,
    side_scope: A3SideScope,
) -> Pose:
    node.assert_spin_healthy()
    return node.publish_pose(
        pose,
        arm_template=candidate.arm_template,
        hand_template=candidate.hand_template,
        waist_height=candidate.waist_height,
        lower_lock=lower_lock,
        side_scope=side_scope,
    )
