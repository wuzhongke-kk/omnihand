"""Exercise the A3 adapter with a simulated receive clock and no network or ROS."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from omnihand_deploy import (A3SingleStepExecutor, A3StateAdapter, A3TaskFrame,
                             CubeState, SafetyError, SafetyPolicy, TactileSample)
from omnihand_deploy._a3 import core
from omnihand_deploy._a3.arm_compliance import ArmComplianceGuard
from omnihand_deploy._a3.compliance_rpc import ComplianceError, ComplianceState
from omnihand_deploy._a3.executor import CONFIRM_TOKEN
from omnihand_deploy._a3.side_scope import A3SideScope
from omnihand_deploy.bridge import PPOBridge
from omnihand_deploy.task_fsm import TaskPhase


GRID = "".join(color * 9 for color in "URFDLB")


class A3Tests(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.reader = A3StateAdapter(now_ns=lambda: self.now)
        self.pose = core.Pose.from_state([0.] * 14 + [1200.] * 20 + [.08, .02, .04])
        self.vel = np.arange(14) * .01
        self.stamps = [self.now] * 3
        self.node = Mock(spec=["assert_spin_healthy", "_measured_snapshot", "measured_sample",
                               "publisher_conflicts", "verify_consumers", "publish_pose"])
        self.node._measured_snapshot.side_effect = lambda: (
            self.pose, self.vel.copy(), tuple(t / 1.e9 for t in self.stamps))
        self.node.publisher_conflicts.return_value = {}
        self.node.publish_pose.side_effect = lambda pose, **kw: pose
        self.candidate = SimpleNamespace(
            arm_template=core.ArmTemplate(np.full(14, 10.), np.ones(14)),
            hand_template=core.HandTemplate("a3", core.HAND_NAMES, np.zeros(20), np.zeros(20)),
            waist_height=-.1)
        self.lower = object()
        self.client = Mock(base_url="mock", request_timeout_s=.1)
        self.client.status.return_value = ComplianceState(True, {})
        self.guard = ArmComplianceGuard(self.client)
        self.guard.prepare(read_only=True)
        self.addCleanup(self.guard.close)
        self.args = SimpleNamespace(
            active_sides=("left", "right"), confirm_token=CONFIRM_TOKEN,
            max_arm_step=.01, max_hand_step=40., max_waist_step=.002, control_rate=100.,
            lock_lower=True, arm_execution_mode="gravity-compliance", _arm_compliance_guard=self.guard,
        )
        self.bridge = self.model("01-05-pm")
        self.hand = Mock(return_value=np.full(20, 1450.))

    def model(self, edge):
        with patch("omnihand_deploy.bridge.load_edge_policy") as load:
            bridge = PPOBridge(edge, enable_bimanual=True, allow_pending=True)
        load.return_value.predict.return_value = np.ones(15 if bridge.bimanual else 9, np.float32)
        return bridge

    def frame(self, **overrides):
        cube = CubeState(np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3), GRID, timestamp_ns=self.now)
        return replace(A3TaskFrame(
            steps=(self.now - 1_000_000_000) // 1_000_000, horizon=1600, goal_arm=np.zeros(7),
            reference_target=np.r_[np.full(14, .2), self.pose.hand, [.3, .2, .2]],
            cube=cube, nominal=cube, retreat_mm=0., expected_grid=GRID,
            tactile=TactileSample(np.ones(4), True, True, "o10_cube_normal_force_sum"),
            tactile_timestamp_ns=self.now,
        ), **overrides)

    def tick(self):
        self.now += 10_000_000
        self.stamps = [self.now] * 3

    def session(self, real=False, **options):
        opts = dict(args=self.args, candidate=self.candidate, current=self.pose,
                    lower_lock=self.lower, state_adapter=self.reader,
                    plan=lambda: np.zeros((2, 7)))
        if real:
            opts.update(safety=SafetyPolicy(mode="real", allow_real_motion=True),
                        strength_to_hand=self.hand)
        opts.update(options)
        return A3SingleStepExecutor(self.node, self.bridge, **opts)

    def test_single_snapshot_and_observation_layout(self):
        self.pose.arm[7:] = .04
        nominal = replace(self.frame().cube, rotation=np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
        cube = replace(nominal, position_m=np.array([0., .003, 0.]), linear_velocity_mps=np.array([0., .03, 0.]))
        result = self.session().step(self.frame(cube=cube, nominal=nominal))
        obs = result.proposal.observation
        self.assertEqual(obs.shape, (60,))
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_allclose(obs[:7], .04)
        np.testing.assert_allclose(obs[7:14], -.04)
        np.testing.assert_allclose(obs[14:21], self.vel[7:] * .2)
        np.testing.assert_allclose(obs[21:28], np.minimum(.04-self.reader.lower[7:], self.reader.upper[7:]-.04))
        np.testing.assert_allclose(obs[28:32], .2)
        np.testing.assert_allclose(obs[36:39], [1, 0, 0])
        np.testing.assert_allclose(obs[42:45], [1, 0, 0])
        self.node._measured_snapshot.assert_called_once()
        self.node.measured_sample.assert_not_called()
        self.node.publish_pose.assert_not_called()
        self.assertFalse(result.motion_published)

    def test_73d_measured_left_and_filter_history(self):
        self.bridge = self.model("05-01-mm")
        self.pose.arm[:7] = .1
        session = self.session()
        first = session.step(self.frame(left_wrist_jacobian=np.eye(6, 7))).proposal
        self.assertEqual(first.observation.shape, (73,))
        np.testing.assert_allclose(first.observation[60:67], .1)
        np.testing.assert_allclose(first.observation[67:], 0.)
        self.tick()
        second = session.step(self.frame(left_wrist_jacobian=np.eye(6, 7))).proposal
        np.testing.assert_allclose(second.observation[67:], .45)
        self.assertEqual(second.filtered_action.shape, (15,))
        self.assertGreater(second.target[0], first.target[0])
        self.bridge.policy.predict.assert_called_once()

    def test_missing_velocity_and_jacobian_never_fallback(self):
        self.vel = np.zeros(7)
        with self.assertRaises(ValueError):
            self.session().step(self.frame())
        self.vel = np.zeros(14)
        self.bridge = self.model("05-01-pm")
        with self.assertRaisesRegex(SafetyError, "Jacobian"):
            self.session().step(self.frame())
        self.node.publish_pose.assert_not_called()

    def test_no_chunk_held_residual_rebased_each_tick(self):
        session = self.session()
        results = []
        for i in range(5):
            target = np.r_[np.full(14, .1*i), self.pose.hand]
            results.append(session.step(self.frame(reference_target=target)))
            self.tick()
        self.assertEqual([r.decision for r in results], [True, False, False, False, True])
        self.assertEqual(self.bridge.policy.predict.call_count, 2)
        for i, r in enumerate(results[:4]):
            self.assertAlmostEqual(r.proposal.target[7] - .1*i, .035*.25, places=6)
            np.testing.assert_array_equal(r.command.waist, self.pose.waist)
        np.testing.assert_allclose(results[4].proposal.observation[51:], .25)

    def test_publisher_uses_guard_scope_templates_and_previous_command(self):
        self.args.active_sides = ("right",)
        scope = A3SideScope(("right",)).lock_inactive_pose(self.pose)
        session = self.session(True, side_scope=scope)
        for i in (1, 2):
            result = session.step(self.frame())
            self.assertTrue(result.motion_published)
            np.testing.assert_allclose(result.command.arm[:7], 0.)
            np.testing.assert_allclose(result.command.arm[7:], .01*i)
            np.testing.assert_allclose(result.command.hand[:10], 1200.)
            np.testing.assert_allclose(result.command.hand[10:], 1200.+40.*i)
            np.testing.assert_array_equal(result.command.waist, self.pose.waist)
            self.tick()
        self.assertEqual(self.node.publish_pose.call_count, 2)
        kw = self.node.publish_pose.call_args.kwargs
        self.assertIs(kw["arm_template"], self.candidate.arm_template)
        self.assertIs(kw["hand_template"], self.candidate.hand_template)
        self.assertIs(kw["lower_lock"], self.lower)
        self.assertIs(kw["side_scope"], scope)
        self.assertEqual(kw["waist_height"], -.1)
        self.assertAlmostEqual(self.hand.call_args.args[0].right, 2.+.45*.25)
        self.client.set_enabled.assert_not_called()

    def test_compliance_loss_and_stale_feedback_during_inference(self):
        def disable(*_):
            self.guard.close()
            return np.ones(9)
        self.bridge.policy.predict.side_effect = disable
        with self.assertRaises(ComplianceError):
            self.session(True).step(self.frame())
        self.bridge.policy.predict.side_effect = None
        def delay(*_):
            self.now += 101_000_000
            return np.ones(9)
        self.bridge.policy.predict.side_effect = delay
        with self.assertRaisesRegex(SafetyError, "stale"):
            self.session().step(self.frame())
        self.node.publish_pose.assert_not_called()

    def test_group_timestamp_checks_and_stop_latch(self):
        session = self.session(True)
        self.stamps[1] -= 101_000_000
        with self.assertRaisesRegex(SafetyError, "stale"):
            session.step(self.frame())
        self.tick()
        with self.assertRaisesRegex(SafetyError, "stop_requested"):
            session.step(self.frame())
        self.stamps[2] += 1
        with self.assertRaisesRegex(SafetyError, "future"):
            self.session(True).step(self.frame())
        self.node.publish_pose.assert_not_called()

    def test_duplicate_feedback_and_sensor_fault(self):
        session = self.session(True)
        session.step(self.frame())
        with self.assertRaisesRegex(SafetyError, "repeated"):
            session.step(self.frame(steps=10))
        self.node.publish_pose.assert_called_once()
        self.node.publish_pose.reset_mock()
        for changes in (dict(tactile=None), dict(expected_grid="R"*54),
                        dict(tactile_timestamp_ns=1), dict(speed_ratio=1.1)):
            with self.assertRaises(SafetyError):
                self.session(True).step(self.frame(**changes))
        self.node.publish_pose.assert_not_called()

    def test_preflight_blocks_missing_bindings(self):
        with self.assertRaisesRegex(SafetyError, "strength"):
            self.session(True, strength_to_hand=None)
        self.args.dry_run = True
        with self.assertRaisesRegex(SafetyError, "authorization"):
            self.session(True)
        self.args.dry_run = False
        self.node.publisher_conflicts.return_value = {"hand": ["other"]}
        with self.assertRaisesRegex(SafetyError, "conflict"):
            self.session(True)
        self.node.publisher_conflicts.return_value = {}
        self.bridge = self.model("01-05-mm")
        with self.assertRaisesRegex(SafetyError, "unvalidated"):
            self.session(True)
        self.node.publish_pose.assert_not_called()

    def test_no_extra_publish_on_rule_handoff(self):
        session = self.session(True)
        for _ in range(11):
            result = session.step(self.frame())
            self.tick()
        self.assertTrue(result.bridge_pass)
        self.assertFalse(result.motion_published)
        self.assertEqual(self.node.publish_pose.call_count, 10)
        self.assertEqual(self.bridge.fsm.phase, TaskPhase.RULE_TAIL)
        self.assertEqual(self.bridge.fsm.window.stable_ticks, 100)
        self.assertFalse(self.bridge.fsm.full_skill_pass)
        self.assertTrue(session.stopped)

    def test_original_ros_callbacks_and_wire_fields(self):
        # Use the original ROS methods, replacing only platform message classes,
        # graph and transport. No ROS initialization or MDU connection.
        import importlib.util
        import sys
        import threading
        import time
        from pathlib import Path

        class Message:
            def __init__(self):
                self.header = SimpleNamespace()
        ns = SimpleNamespace
        stubs = {
            "joint_msgs.msg": ns(Command=Message, JointCommand=Message),
            "sensor_msgs.msg": ns(Image=Message, JointState=Message),
            "rclpy": ns(), "rclpy.node": ns(Node=object),
            "rclpy.executors": ns(SingleThreadedExecutor=object),
            "rclpy.qos": ns(DurabilityPolicy=object, HistoryPolicy=object,
                            QoSProfile=object, ReliabilityPolicy=object),
            "ros2_plugin_proto.msg": ns(RosMsgWrapper=Message),
            "PIL": ns(Image=object),
        }
        name = "omnihand_deploy._a3._ros_test"
        spec = importlib.util.spec_from_file_location(name, Path(core.__file__).with_name("ros_node.py"))
        ros = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {name: ros, **stubs}):
            spec.loader.exec_module(ros)
        node = object.__new__(ros.A3DeploymentNode)
        node._snapshot_lock = threading.Lock()
        node._source_state_window = Mock()
        node._warn_changed = Mock()
        node._sequence = 0
        node._spin_thread, node._spin_error = Mock(), None
        node.max_state_age_s = .5
        node.publisher_conflicts = lambda **kw: {}
        node.verify_consumers = Mock()
        node.get_clock = Mock()
        node.get_clock.return_value.now.return_value.to_msg.return_value = 1
        for group in ("arm", "hand", "waist", "leg", "neck"):
            setattr(node, "_" + group + "_publisher", Mock())
        node._on_arm_state(ns(name=core.ARM_NAMES[::-1], position=self.pose.arm[::-1],
                              velocity=self.vel[::-1]))
        node._on_hand_state(ns(name=core.HAND_NAMES[::-1], position=self.pose.hand[::-1]))
        node._on_waist_state(ns(name=core.WAIST_STATE_NAMES[::-1], position=self.pose.waist[::-1]))
        node._warn_changed.assert_not_called()
        self.node = node
        self.now = time.monotonic_ns()
        lock = ros.LockedJoints(("lock_joint",), np.zeros(1))
        self.lower = ros.LowerLock(lock, lock)
        result = self.session(True).step(self.frame(steps=0))
        np.testing.assert_array_equal(result.feedback.robot.arm_velocity, self.vel)
        for group in ("arm", "hand", "waist", "leg", "neck"):
            getattr(node, "_" + group + "_publisher").publish.assert_called_once()
        arm = node._arm_publisher.publish.call_args.args[0]
        self.assertEqual(tuple(j.name for j in arm.joints), core.ARM_NAMES)
        self.assertEqual([(j.stiffness, j.damping) for j in arm.joints], [(10., 1.)]*14)
        np.testing.assert_allclose([j.position for j in arm.joints], .01)
        hand = node._hand_publisher.publish.call_args.args[0]
        self.assertEqual(tuple(hand.name), core.HAND_NAMES)
        np.testing.assert_allclose(hand.position, 1240.)
        np.testing.assert_allclose(hand.effort, 0.)
        payload = node._waist_publisher.publish.call_args.args[0]
        waist, height = core.parse_waist_payload(core.wrapper_bytes(payload))
        np.testing.assert_allclose(waist, self.pose.waist)
        self.assertAlmostEqual(height, -.1)

    def test_open_ros_shadow_has_no_publishers_or_mdu_writes(self):
        import sys
        from omnihand_deploy import open_a3_session
        module = SimpleNamespace(A3DeploymentNode=Mock(return_value=self.node))
        self.args.max_state_age = .1
        self.args.max_image_age = .25
        self.args.camera_source = "external-d455"
        self.args.chest_image_source = "auto"
        self.args.wait_ready_timeout = 1.
        self.node = Mock(max_state_age_s=.1, measured_pose=Mock(return_value=self.pose))
        module.A3DeploymentNode.return_value = self.node
        with patch.dict(sys.modules, {"omnihand_deploy._a3.ros_node": module}):
            with open_a3_session(self.args, self.bridge) as session:
                self.assertFalse(session.real)
            self.assertTrue(session.stopped)
        self.node.create_command_publishers.assert_not_called()
        self.node.stop_background_spin.assert_called_once()
        self.node.destroy_node.assert_called_once()
        self.client.set_enabled.assert_not_called()

    def test_invalid_map_and_missing_freshness(self):
        self.hand.return_value = np.full(20, np.nan)
        with self.assertRaisesRegex(SafetyError, "hand conversion"):
            self.session(True).step(self.frame())
        self.hand.return_value = np.ones(20)
        with self.assertRaisesRegex(SafetyError, "timestamp"):
            self.session(True).step(self.frame(cube=replace(self.frame().cube, timestamp_ns=None)))
        self.node.publish_pose.assert_not_called()
