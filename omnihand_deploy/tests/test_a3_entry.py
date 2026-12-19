"""Standalone entry without a ROS installation, MDU, or physical command topics."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from omnihand_deploy import A3Settings, A3Site, SafetyError, SafetyPolicy
from omnihand_deploy.a3_connection import _check_exclusive_topics, activate_a3_publishers
from omnihand_deploy.run_a3_omnihand import main, run_ros
from omnihand_deploy.tests import test_a3_step as fixtures


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.a = a = fixtures.A3Tests()
        self.addCleanup(a.doCleanups)
        a.setUp()
        a.candidate.pose = a.pose
        self.site = A3Site(frame=Mock(), tail=Mock(), plan=Mock(), start=Mock(return_value=True),
                           finish=Mock(), stop_requested=Mock(return_value=False),
                           strength_to_hand=a.hand)
        self.ros = Mock()
        self.ros.ok.return_value = False
        self.ros.init.side_effect = lambda **kw: setattr(self.ros.ok, "return_value", True)
        self.node = Mock(max_state_age_s=.15, assert_spin_healthy=Mock())
        self.node.measured_pose.return_value = a.pose
        self.node.wait_for_feedback_after.return_value = a.pose
        self.node.publisher_conflicts.return_value = {}
        self.node.get_publishers_info_by_topic.return_value = []
        self.node.get_name.return_value = "openpi_a3_deployment"
        self.node.get_namespace.return_value = "/"
        self.own = SimpleNamespace(node_namespace="/", node_name="openpi_a3_deployment")
        self.node.get_subscriptions_info_by_topic.return_value = [
            self.own, SimpleNamespace(node_namespace="/", node_name="controller")]
        self.transport = SimpleNamespace(A3DeploymentNode=Mock(return_value=self.node),
                                         PRIMARY_COMMAND_TOPICS=("arm", "hand", "waist"),
                                         NECK_COMMAND_TOPIC="neck", LEG_COMMAND_TOPIC="leg")
        self.enterContext(patch.dict(sys.modules, {"rclpy": self.ros,
                                                    "omnihand_deploy._a3.ros_node": self.transport}))
        self.prepare = self.enterContext(patch("omnihand_deploy.a3_loop.prepare_bridges",
                                               return_value={"01-05-pm": a.bridge}))
        self.clock_info = self.enterContext(patch("omnihand_deploy.a3_loop.time.get_clock_info"))
        self.clock_info.return_value.resolution = 1e-9

    def test_coarse_clock_rejected_before_site_start(self):
        self.clock_info.return_value.resolution = .015625
        with self.assertRaisesRegex(SafetyError, "resolution"):
            run_ros(["01-05-pm"], self.site, A3Settings())
        self.site.start.assert_not_called()
        self.node.publish_pose.assert_not_called()
        self.ros.shutdown.assert_called_once()

    def test_shadow_fault_releases_node_then_ros(self):
        self.site.start.return_value = False
        with self.assertRaisesRegex(SafetyError, "startup"):
            run_ros(["01-05-pm"], self.site, A3Settings())
        self.ros.init.assert_called_once_with(args=[])
        self.site.finish.assert_called_once()
        self.node.create_command_publishers.assert_not_called()
        self.node.stop_background_spin.assert_called_once()
        self.node.destroy_node.assert_called_once()
        self.ros.shutdown.assert_called_once()

    def test_refuse_other_ros_owner(self):
        self.ros.ok.return_value = True
        with self.assertRaisesRegex(SafetyError, "already active"):
            run_ros(["01-05-pm"], self.site, A3Settings())
        self.ros.init.assert_not_called()
        self.ros.shutdown.assert_not_called()
        self.transport.A3DeploymentNode.assert_not_called()

    def test_feedback_probe_has_no_motion_or_mdu(self):
        self.node._measured_snapshot.side_effect = lambda: (self.a.pose, self.a.vel,
                                                            (time.monotonic(),) * 3)
        with patch("omnihand_deploy.a3_connection.make_compliance_guard") as guard:
            report = run_ros(["01-05-pm"], None, A3Settings())
        self.assertEqual(len(report["qpose"]), 37)
        self.assertEqual(len(report["arm_velocity"]), 14)
        self.assertEqual(len(report["stamps_ns"]), 3)
        guard.assert_not_called()
        self.node.create_command_publishers.assert_not_called()
        self.node.publish_pose.assert_not_called()
        self.ros.shutdown.assert_called_once()

    def test_stop_file_blocks_ros_node_creation(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(SafetyError, "stop_requested"):
            stop = Path(tmp) / "stop"
            stop.touch()
            run_ros(["01-05-pm"], self.site, A3Settings(), stop_file=stop)
        self.transport.A3DeploymentNode.assert_not_called()
        self.ros.shutdown.assert_called_once()

    def test_motion_requires_all_flags_and_template(self):
        for flags in (["--example", "--mode", "real"], ["--warmup-only", "--allow-real-motion"],
                      ["--site", "site", "--mode", "real"], ["--site", "../site"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--edge", "01-05-pm", *flags])
        with self.assertRaisesRegex(SafetyError, "template"):
            run_ros(["01-05-pm"], self.site, A3Settings(confirm_token=self.a.args.confirm_token,
                                                       control_rate=50.),
                    safety=SafetyPolicy(mode="real", allow_real_motion=True))
        self.prepare.assert_not_called()
        self.ros.init.assert_not_called()

    def test_rejected_warmup_does_not_open_ros(self):
        self.prepare.side_effect = ValueError("bad warmup")
        with self.assertRaisesRegex(ValueError, "bad warmup"):
            run_ros(["01-05-pm"], self.site, A3Settings())
        self.ros.init.assert_not_called()

    def test_own_monitors_are_not_external_consumers(self):
        self.node.get_subscriptions_info_by_topic.return_value = [self.own]
        with self.assertRaisesRegex(SafetyError, "external consumer"):
            _check_exclusive_topics(self.node, False)

    def test_same_name_publisher_blocks_startup(self):
        self.node.get_publishers_info_by_topic.return_value = [self.own]
        with self.assertRaisesRegex(SafetyError, "publisher"):
            _check_exclusive_topics(self.node, True)

    def test_site_start_drift_blocks_publication(self):
        session = self.a.session(real=True)
        session.node = self.node
        session.args.wait_ready_timeout = 1.
        measured = type(self.a.pose).from_state(self.a.pose.state())
        measured.arm[0] += .05
        self.node.wait_for_feedback_after.return_value = measured
        with self.assertRaisesRegex(SafetyError, "moved during startup"):
            activate_a3_publishers(session)
        self.node.create_command_publishers.assert_not_called()

    def test_activate_after_fresh_snapshot(self):
        session = self.a.session(real=True)
        session.node = self.node
        session.args.wait_ready_timeout = 1.
        activate_a3_publishers(session)
        self.node.create_command_publishers.assert_called_once_with(include_lower=True)
        self.node.publish_pose.assert_not_called()

    def test_real_session_cleanup_with_mock_transport_after_interrupt(self):
        fake_lock = Mock(LOCK_EX=1, LOCK_NB=2)
        guard = Mock(assert_enabled=Mock())
        self.site.start.side_effect = KeyboardInterrupt
        with (TemporaryDirectory() as tmp, patch.dict(sys.modules, {"fcntl": fake_lock}),
              patch("omnihand_deploy.a3_connection.time.sleep"),
              patch("omnihand_deploy.a3_connection.make_compliance_guard", return_value=guard),
              self.assertRaises(KeyboardInterrupt)):
            settings = A3Settings(control_rate=50., lock_file=Path(tmp) / "test.lock",
                                  confirm_token=self.a.args.confirm_token)
            run_ros(["01-05-pm"], self.site, settings, candidate=self.a.candidate,
                    safety=SafetyPolicy(mode="real", allow_real_motion=True))
        fake_lock.flock.assert_called_once()
        guard.prepare.assert_called_once_with(read_only=True)
        guard.start.assert_called_once()
        guard.close.assert_called_once()
        self.site.finish.assert_called_once()
        self.node.create_command_publishers.assert_not_called()
        self.node.publish_pose.assert_not_called()
        self.node.stop_background_spin.assert_called_once()
        self.node.destroy_node.assert_called_once()
        self.ros.shutdown.assert_called_once()
