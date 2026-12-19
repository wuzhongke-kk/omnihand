"""Optional A3 ROS transport when OmniHand is the sole owner of the ADU."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np

from ._a3 import core
from ._a3.compliance_rpc import DEFAULT_HOST, DEFAULT_PORT
from ._a3.executor import make_compliance_guard
from ._a3.side_scope import A3SideScope
from .a3_step import A3SingleStepExecutor, check_motion_args
from .safety import SafetyError, SafetyPolicy


@dataclass
class A3Settings:
    """Local alternative to the original executor's argparse Namespace."""
    control_rate: float | None = None
    active_sides: tuple[str, ...] = ("left", "right")
    lock_lower: bool = True
    max_arm_step: float = core.DEFAULT_POLICY_ARM_STEP
    max_hand_step: float = core.DEFAULT_POLICY_HAND_STEP
    max_waist_step: float = core.HARD_MAX_WAIST_STEP
    max_state_age: float = .15
    max_image_age: float = .25
    wait_ready_timeout: float = 10.
    max_actions: int = 0
    arm_execution_mode: str = "gravity-compliance"
    arm_compliance_host: str = DEFAULT_HOST
    arm_compliance_port: int = DEFAULT_PORT
    arm_compliance_timeout: float = 1.
    arm_compliance_poll_interval: float = .5
    # The caller supplies cube tracking. No chest camera subscription by default.
    camera_source: str = "external-d455"
    chest_image_source: str = "auto"
    lock_file: Path = Path("/tmp/openpi_a3_deployment.lock")
    confirm_token: str = ""


def _check_exclusive_topics(node, include_lower):
    """Before we create publishers, even a same-name publisher is external.

    A3 subscribes to its own command topics for monitoring. Those subscriptions
    alone are insufficient evidence that the robot is listening.
    """
    from ._a3.ros_node import PRIMARY_COMMAND_TOPICS, LEG_COMMAND_TOPIC, NECK_COMMAND_TOPIC
    topics = (*PRIMARY_COMMAND_TOPICS, NECK_COMMAND_TOPIC, LEG_COMMAND_TOPIC) if include_lower else PRIMARY_COMMAND_TOPICS
    for topic in topics:
        if node.get_publishers_info_by_topic(topic):
            raise SafetyError(f"command publisher already active on {topic}")
        if not any((item.node_namespace, item.node_name) != (node.get_namespace(), node.get_name())
                   for item in node.get_subscriptions_info_by_topic(topic)):
            raise SafetyError(f"no external consumer on {topic}")


def activate_a3_publishers(session):
    """Finish standalone preflight after the site has confirmed the startup posture."""
    args, node = session.args, session.node
    if not session.real or session.stopped or session.published_count:
        raise SafetyError("invalid A3 publisher activation")
    session._check_running()
    measured = node.wait_for_feedback_after(time.monotonic(), args.wait_ready_timeout)
    for group, limit in (("arm", args.max_arm_step), ("hand", args.max_hand_step),
                         ("waist", args.max_waist_step)):
        delta = getattr(measured, group) - getattr(session.current, group)
        if not np.all(np.abs(delta) <= limit):
            raise SafetyError(f"A3 {group} moved during startup")
    if args.lock_lower:
        session.lower_lock = node.lower_lock()
    _check_exclusive_topics(node, args.lock_lower)
    session._check_running()
    node.create_command_publishers(include_lower=args.lock_lower)


@contextmanager
def open_a3_session(args, bridge, *, safety=None, candidate=None, strength_to_hand=None,
                    plan=None, stop_requested=lambda: False, defer_publishers=False):
    """Use A3 launch settings without starting the PI server or its action loop.

    The caller owns rclpy initialization and the 10 ms scheduler. Use an existing
    A3SingleStepExecutor binding instead when the A3 process already owns ROS.
    This context does not execute initialization, reset or any arm trajectory.
    """
    settings = copy(args)
    safety = safety or SafetyPolicy()
    real = safety.mode == "real" and safety.allow_real_motion
    if real:
        check_motion_args(settings)
        if not callable(strength_to_hand) or candidate is None or not callable(plan):
            raise SafetyError("missing hand calibration, A3 candidate or entry planner")
        if bridge.fsm.cases[bridge.fsm.edge]["verification_kind"] == "stopped_latest_needs_validation":
            raise SafetyError("pending checkpoint cannot control hardware")
        if stop_requested():
            raise SafetyError("stop_requested")

    from ._a3.ros_node import A3DeploymentNode
    with ExitStack() as stack:
        if real:
            import fcntl
            handle = stack.enter_context(settings.lock_file.open("a", encoding="utf-8"))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        node = A3DeploymentNode(max_state_age_s=settings.max_state_age,
                                max_image_age_s=settings.max_image_age,
                                camera_source=settings.camera_source,
                                chest_image_source=settings.chest_image_source)
        stack.callback(node.destroy_node)
        node.start_background_spin()
        stack.callback(node.stop_background_spin)
        node.wait_until_ready(require_commands=False, require_lower=real and settings.lock_lower,
                              require_image=False, timeout_s=settings.wait_ready_timeout)
        scope = A3SideScope(settings.active_sides)
        lower_lock = None
        if real:
            # Give ROS discovery the same settling interval as original A3.
            for _ in range(10):
                if stop_requested():
                    raise SafetyError("stop_requested")
                node.assert_spin_healthy()
                time.sleep(.05)
            _check_exclusive_topics(node, settings.lock_lower)
            if node.publisher_conflicts(include_lower=settings.lock_lower):
                raise SafetyError("another A3 publisher is active")
            node.verify_consumers(include_lower=settings.lock_lower)
            guard = make_compliance_guard(settings)
            stack.callback(guard.close)
            # Starting a bridge must not change the MDU's global mode.
            guard.prepare(read_only=True)
            guard.start()
            settings._arm_compliance_guard = guard
            current = node.wait_for_feedback_after(time.monotonic(), settings.wait_ready_timeout)
            lower_lock = node.lower_lock() if settings.lock_lower else None
        else:
            current = node.measured_pose()
        if scope.is_scoped:
            scope = scope.lock_inactive_pose(current)
        session = A3SingleStepExecutor(
            node, bridge, args=settings, candidate=candidate, current=current, lower_lock=lower_lock,
            side_scope=scope, safety=safety, strength_to_hand=strength_to_hand,
            plan=plan, stop_requested=stop_requested,
        )
        stack.callback(session.stop)
        if real and not defer_publishers:
            activate_a3_publishers(session)
        yield session
