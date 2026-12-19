"""Exercise the live scheduler with a synthetic clock and mocked A3 transport."""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from omnihand_deploy import A3Layout, SafetyError, StrengthReference
from omnihand_deploy.a3_loop import A3ControlLoop, A3Site, ExitSample, RuleCommand
from omnihand_deploy.task_fsm import TaskPhase
from omnihand_deploy.tests import test_a3_step as fixtures


TURN, FLIP = "01-05-pm", "05-01-mm"
TURNED = "".join(top * 3 + face * 6 for face, top in zip("URFDLB", "UFLDBR", strict=True))
GRIP = StrengthReference(2., 2.)


class LoopTests(unittest.TestCase):
    def setUp(self):
        # Use the single-step fixtures without inheriting or collecting their tests.
        a = self.a = fixtures.A3Tests()
        self.addCleanup(a.doCleanups)
        a.setUp()
        a.vel.fill(0.)
        self.start_ns = a.now
        self.bridges = {TURN: a.bridge, FLIP: a.model(FLIP)}
        self.site = A3Site(frame=self.frame, plan=Mock(return_value=np.zeros((2, 7))),
                           tail=self.tail, strength_to_hand=a.hand, start=Mock(return_value=True),
                           finish=Mock(), stop_requested=Mock(return_value=False))

    def sleep(self, seconds):
        self.a.now += round(seconds * 1e9)
        self.a.stamps = [self.a.now] * 3

    def sample(self, elapsed, grid):
        frame = self.a.frame(steps=elapsed, expected_grid=grid, working_face="U")
        return replace(frame, cube=replace(frame.cube, cube_grid=grid))

    def frame(self, edge, elapsed, robot):
        if edge == TURN:
            return self.sample(elapsed, fixtures.GRID)
        frame = self.sample(elapsed, TURNED)
        released = replace(frame.tactile, pads=np.array([1., 1., 0., 0.]), right_contact=False)
        return replace(frame, tactile=released, retreat_mm=25., left_wrist_jacobian=np.eye(6, 7))

    def tail(self, edge, elapsed, robot, plan):
        self.assertFalse(plan.flags.writeable)
        np.testing.assert_array_equal(plan, self.site.plan.return_value)
        if elapsed == 0:
            return RuleCommand(self.frame(edge, elapsed, robot), GRIP)
        # The turn changes the grid. The flip ends with the same grid and a dual grasp.
        return ExitSample(self.sample(elapsed, TURNED), alignment_deg=0., target_reached=True)

    def execute(self, edges=(TURN,), *, real=True, **overrides):
        with patch("omnihand_deploy.a3_loop.prepare_bridges", return_value=self.bridges):
            self.loop = A3ControlLoop(edges, replace(self.site, **overrides))
        self.session = self.a.session(real=real)
        return self.loop.run(self.session, sleep=self.sleep)

    def assert_fault(self, reason, published, **overrides):
        with self.assertRaisesRegex(SafetyError, reason) as caught:
            self.execute(**overrides)
        self.assertTrue(self.session.stopped)
        self.assertEqual(self.session.bridge.fsm.phase, TaskPhase.FAULT)
        self.assertEqual(self.a.node.publish_pose.call_count, published)
        self.site.finish.assert_called_once()
        pose, error = self.site.finish.call_args.args
        self.assertIs(error, caught.exception)
        np.testing.assert_array_equal(pose.state(), self.session.current.state())

    def test_two_skills_one_command_stream(self):
        decisions = []
        def predict(obs):
            decisions.append(((self.a.now - self.start_ns) // 1_000_000, obs.size))
            return np.ones(9 if obs.size == 60 else 15, dtype=np.float32)
        for bridge in self.bridges.values():
            bridge.policy.predict.side_effect = predict
        report = self.execute((TURN, FLIP))
        self.assertEqual(decisions, [(0, 60), (40, 60), (80, 60), (230, 73), (270, 73), (310, 73)])
        self.assertEqual(report["phase"], "COMPLETE")
        self.assertEqual([s["edge"] for s in report["stages"]], [TURN, FLIP])
        for row in report["stages"]:
            self.assertTrue(row["bridge_pass"] and row["full_skill_pass"])
            self.assertEqual((row["ppo_decisions"], row["ticks"]), (3, 23))
        self.assertEqual(self.site.plan.call_count, 2)
        self.assertEqual(self.bridges[TURN].fsm.phase, TaskPhase.NEXT_SKILL)
        self.assertEqual(self.a.node._measured_snapshot.call_count, report["ticks"])
        self.assertEqual(self.a.now - self.start_ns, 450_000_000)
        # Per edge: 10 bridge commands, one tail command, 10 verification holds.
        commands = [c.args[0] for c in self.a.node.publish_pose.call_args_list]
        self.assertEqual(len(commands), report["published"])
        self.assertEqual(len(commands), 42)
        self.assertEqual(self.a.hand.call_count, 22)
        for i, pose in enumerate(commands):
            previous = commands[i-1] if i else self.a.pose
            np.testing.assert_array_equal(pose.waist, self.a.pose.waist)
            self.assertLessEqual(np.max(np.abs(pose.arm - previous.arm)), .0100001)
            self.assertLessEqual(np.max(np.abs(pose.hand - previous.hand)), 40.)
        self.assertTrue(self.session.stopped)
        self.site.start.assert_called_once()
        self.site.finish.assert_called_once()
        self.assertIsNone(self.site.finish.call_args.args[1])
        self.a.client.set_enabled.assert_not_called()

    def test_shadow_prefix_and_no_publication(self):
        def prefix(edge, elapsed, robot):
            if elapsed == 0:
                return RuleCommand(self.frame(edge, elapsed, robot), GRIP)
            return None
        result = self.execute(real=False, prefix=prefix)
        self.assertEqual((result["mode"], result["ticks"], result["published"]), ("shadow", 25, 0))
        self.a.node.publish_pose.assert_not_called()

    def test_missing_site_callbacks_block_real(self):
        for field in ("start", "finish", "frame", "plan", "tail", "stop_requested", "strength_to_hand"):
            with self.subTest(field=field), self.assertRaisesRegex(SafetyError, field):
                self.execute(**{field: None})
        self.a.node.publish_pose.assert_not_called()

    def test_startup_refusal(self):
        self.site.start.return_value = False
        self.assert_fault("startup", 0)
        self.a.bridge.policy.predict.assert_not_called()

    def test_model_mapping_applies_once_only_to_explicit_model_names(self):
        convert = Mock(return_value=self.a.pose.hand)
        bridge = self.a.bridge
        bridge.hand_to_sdk = convert
        state = self.a.pose.state()[:34]
        with self.assertRaisesRegex(ValueError, "actuator_names"):
            bridge.map_reference(state, waist=self.a.pose.waist)
        bridge.map_reference(state, waist=self.a.pose.waist, actuator_names=A3Layout.NAMES[:34])
        convert.assert_not_called()
        bridge.map_reference(np.zeros(34), waist=self.a.pose.waist, actuator_names=A3Layout.MODEL_NAMES)
        convert.assert_called_once()

    def test_inference_deadline_blocks_late_publication(self):
        def delayed(obs):
            self.a.now += 10_000_000
            return np.ones(9, np.float32)
        self.a.bridge.policy.predict.side_effect = delayed
        self.assert_fault("deadline", 0)

    def test_overslept_tick_never_catches_up_with_a_burst(self):
        sleep = self.sleep
        self.sleep = lambda seconds: sleep(seconds + .010)
        self.assert_fault("deadline", 1)

    def test_rule_deadline_blocks_late_publication(self):
        def delayed(*args):
            command = self.tail(*args)
            self.a.now += 10_000_000
            return command
        self.assert_fault("deadline", 10, tail=delayed)

    def test_stop_during_rule_callback_blocks_command(self):
        def stop(*args):
            self.site.stop_requested.return_value = True
            return self.tail(*args)
        self.assert_fault("stop_requested", 10, tail=stop)

    def test_planning_failure_never_starts_tail(self):
        self.site.plan.return_value = None
        tail = Mock()
        self.assert_fault("timed out", 12, tail=tail,
                          frame=lambda *args: replace(self.frame(*args), horizon=120))
        self.site.plan.assert_called_once()
        tail.assert_not_called()

    def test_turn_exit_cannot_reuse_entry_grid(self):
        def unchanged(edge, elapsed, robot, plan):
            if elapsed:
                return ExitSample(self.sample(elapsed, fixtures.GRID), 0., True)
            return self.tail(edge, elapsed, robot, plan)
        self.assert_fault("exit grid", 11, tail=unchanged)

    def test_wrong_signed_turn_rejected_even_if_site_accepts_it(self):
        wrong = "".join(top * 3 + face * 6 for face, top in zip("URFDLB", "UBRDFL", strict=True))
        def wrong_way(edge, elapsed, robot, plan):
            if elapsed:
                return ExitSample(self.sample(elapsed, wrong), 0., True)
            return self.tail(edge, elapsed, robot, plan)
        self.assert_fault("exit grid", 11, tail=wrong_way)

    def moving(self, angle):
        def sample(edge, elapsed, robot, plan):
            item = self.tail(edge, elapsed, robot, plan)
            if elapsed:
                return item
            cube = replace(item.frame.cube, cube_grid=None)
            return replace(item, frame=replace(item.frame, cube=cube), turn_angle_deg=angle)
        return sample

    def test_unaligned_grid_only_during_measured_turn(self):
        result = self.execute(tail=self.moving(-45.))
        self.assertEqual(result["phase"], "COMPLETE")

    def test_undecodable_grid_without_angle_stops_before_tail_command(self):
        self.assert_fault("missing grid", 10, tail=self.moving(None))

    def test_wrong_direction_during_turn_stops_before_command(self):
        self.assert_fault("turn direction", 10, tail=self.moving(45.))

    def test_next_skill_must_keep_verified_grid(self):
        def rewind(edge, elapsed, robot):
            frame = self.frame(edge, elapsed, robot)
            if edge == FLIP:
                # A self-consistent yet stale goal and measurement must still fail.
                return replace(frame, expected_grid=fixtures.GRID,
                               cube=replace(frame.cube, cube_grid=fixtures.GRID))
            return frame
        self.assert_fault("grid", 21, edges=(TURN, FLIP), frame=rewind)
        self.bridges[FLIP].policy.predict.assert_not_called()

    def test_next_skill_must_keep_sensor_clock(self):
        def rewind(edge, elapsed, robot):
            frame = self.frame(edge, elapsed, robot)
            if edge == FLIP:
                return replace(frame, tactile_timestamp_ns=self.a.now - 20_000_000)
            return frame
        self.assert_fault("regressing", 21, edges=(TURN, FLIP), frame=rewind)
        self.bridges[FLIP].policy.predict.assert_not_called()

    def test_verify_must_not_resume_motion(self):
        def resumed(edge, elapsed, robot, plan):
            if elapsed == 20:
                return RuleCommand(self.sample(elapsed, TURNED), GRIP)
            return self.tail(edge, elapsed, robot, plan)
        self.assert_fault("resume motion", 12, tail=resumed)

    def test_exit_requires_continuous_alignment(self):
        def interrupted(edge, elapsed, robot, plan):
            item = self.tail(edge, elapsed, robot, plan)
            return replace(item, alignment_deg=3.1) if elapsed == 60 else item
        report = self.execute(tail=interrupted)
        self.assertEqual(report["ticks"], 29)

    def test_lost_pinch_restarts_exit_stability_window(self):
        def released(edge, elapsed, robot, plan):
            item = self.tail(edge, elapsed, robot, plan)
            if elapsed == 60:
                tactile = replace(item.frame.tactile, right_contact=False)
                return replace(item, frame=replace(item.frame, tactile=tactile))
            return item
        report = self.execute(tail=released)
        # The next dual grasp arrives at 70 ms and has to hold until 170 ms.
        self.assertEqual(report["ticks"], 29)
        self.assertEqual(self.a.hand.call_count, 11)
        publishes = self.a.node.publish_pose.call_args_list
        for hold in publishes[11:]:
            np.testing.assert_array_equal(hold.args[0].state(), publishes[10].args[0].state())

    def test_exit_timeout_blocks_switch(self):
        def incomplete(edge, elapsed, robot, plan):
            item = self.tail(edge, elapsed, robot, plan)
            return replace(item, target_reached=False) if elapsed else item
        self.assert_fault("exit stability timeout", 112, edges=(TURN, FLIP), tail=incomplete)
        self.bridges[FLIP].policy.predict.assert_not_called()
