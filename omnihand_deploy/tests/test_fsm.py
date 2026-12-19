"""Regression tests for the packaged skill configuration and control feedback."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from omnihand_deploy.bridge import ASSETS
from omnihand_deploy.observation import ObservationInputs
from omnihand_deploy.real_machine_deploy_reference import (
    DeployConfig, EntryGate, GateConfig, ResidualRuntime, deployment_loop,
)
from omnihand_deploy.task_fsm import TaskFSM, TaskPhase


def valid_plan():
    return np.zeros((2, 7))


def sample(step=10, **changes):
    return replace(ObservationInputs(
        q=np.zeros(7), goal_arm=np.zeros(7), qvel=np.zeros(7),
        joint_lower=-np.ones(7), joint_upper=np.ones(7), steps=step,
        pads=np.array([.5, .5, 0., 0.]), contact_valid=True,
        right_contact=False, retreat_mm=20.,
    ), **changes)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.fsm = TaskFSM()
        self.fsm.select_edge("05-01-mp")

    def feed(self, step=10, grid=True, plan=valid_plan, **changes):
        return self.fsm.update_entry(sample(step, **changes), grid_matches=grid, plan=plan)

    def test_checkpoint_locations(self):
        self.assertEqual(len(self.fsm.cases), 11)
        for root in (ASSETS, ASSETS / "policies"):
            fsm = TaskFSM(ASSETS / "solver_edges.json", root)
            for edge, case in fsm.cases.items():
                self.assertEqual(fsm.checkpoint_path(edge), ASSETS / case["verification_checkpoint"])
                self.assertEqual(fsm.flip, case["edge"].endswith("_01"))
                for role in ("source", "target"):
                    if role in case:
                        self.assertTrue((ASSETS / case[role]).is_file())
        native = TaskFSM(ASSETS / "sim2real/policies/solver_edges.json")
        for edge in native.cases:
            self.assertTrue(native.checkpoint_path(edge).is_file())
        with self.assertRaises(KeyError):
            self.fsm.select_edge("unregistered")

    def test_legacy_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = root / "05-01-mp" / "policy.zip"
            path.parent.mkdir()
            path.touch()
            config = root / "old.json"
            config.write_text(json.dumps({"bridges": {"05-01-mp": {"checkpoint": path.name}}}))
            fsm = TaskFSM(config, root)
            self.assertEqual(fsm.checkpoint_path("05-01-mp"), path)
            self.assertTrue(fsm.flip)

    def test_both_flip_branches(self):
        for edge in ("05-01-mp", "01-01-pp"):
            self.fsm.select_edge(edge)
            for tick in range(10, 100, 10):
                self.assertFalse(self.feed(tick))
            self.assertTrue(self.feed(100))
            self.assertEqual(self.fsm.window.stable_ticks, 100)
            self.assertIsNotNone(self.fsm.window.last_plan)
            self.assertFalse(self.fsm.full_skill_pass)

    def test_release_requires_both_distance_and_no_contact(self):
        for kwargs in (dict(retreat_mm=19.999), dict(right_contact=True), dict(retreat_mm=np.nan)):
            self.fsm.reset()
            self.assertFalse(self.feed(**kwargs))
            self.assertEqual(self.fsm.window.stable_ticks, 0)

    def test_turn_requires_two_right_pads_and_arm_norm(self):
        self.fsm.select_edge("01-05-pm")
        contact = dict(right_contact=True, retreat_mm=0., pads=np.full(4, .5))
        self.feed(10, **dict(contact, pads=[.5, .5, .49, 1.]))
        self.assertEqual(self.fsm.window.stable_ticks, 0)
        self.feed(20, **contact, q=np.full(7, .05))
        self.assertEqual(self.fsm.window.stable_ticks, 0)
        for tick in range(30, 130, 10):
            result = self.feed(tick, **contact, q=np.array([.12] + [0.] * 6))
        self.assertTrue(result)

    def test_invalid_sample_resets_stability(self):
        for kwargs in (dict(contact_valid=False), dict(pads=[.49, 1., 0., 0.]),
                       dict(pads=[.5, np.nan, 0., 0.]), dict(pads=[.5, .5]),
                       dict(cube_position_error_mm=3.01), dict(cube_rotation_error_deg=3.01),
                       dict(speed_ratio=.051), dict(grid=None)):
            self.fsm.reset()
            self.feed(10, speed_ratio=.05, cube_position_error_mm=3., cube_rotation_error_deg=3.)
            self.assertEqual(self.fsm.window.stable_ticks, 10)
            self.assertFalse(self.feed(20, **kwargs))
            self.assertEqual(self.fsm.window.stable_ticks, 0)

    def test_interrupted_clock(self):
        self.feed(10)
        self.feed(20)
        self.assertFalse(self.feed(20))
        self.assertEqual(self.fsm.window.stable_ticks, 0)
        for tick in range(40, 401, 40):
            self.assertFalse(self.feed(tick))
        self.assertEqual(self.fsm.window.stable_ticks, 10)

    def test_grid_change_faults(self):
        self.assertFalse(self.feed(grid=False))
        self.assertEqual(self.fsm.phase, TaskPhase.FAULT)
        with self.assertRaises(RuntimeError):
            self.feed(20)

    def test_planning_cooldown(self):
        calls = []
        def plan():
            calls.append(self.fsm.window.last_step)
            return None if len(calls) == 1 else valid_plan()
        for tick in range(10, 300, 10):
            self.assertFalse(self.feed(tick, plan=plan))
        self.assertTrue(self.feed(300, plan=plan))
        self.assertEqual(calls, [100, 300])

    def test_missing_or_invalid_plan(self):
        for plan in (None, lambda: [], lambda: np.full((2, 7), np.nan)):
            self.fsm.reset()
            for tick in range(10, 110, 10):
                self.assertFalse(self.feed(tick, plan=plan))
            self.assertIsNone(self.fsm.window.last_plan)
            with self.assertRaises(RuntimeError):
                self.fsm.transition(TaskPhase.RULE_TAIL)

    def test_verified_tail_requires_dual_grasp(self):
        for tick in range(10, 110, 10):
            self.feed(tick)
        self.fsm.transition(TaskPhase.RULE_TAIL)
        final = dict(cube_valid=True, layer_aligned=True, planning_pass=True,
                     contact_valid=True, right_contact=True, pads=np.ones(4), tail_pass=True)
        for key in ("cube_valid", "planning_pass", "contact_valid", "layer_aligned", "tail_pass"):
            self.assertFalse(self.fsm.record_full_skill(**{**final, key: False}))
        self.assertFalse(self.fsm.record_full_skill(**dict(final, pads=[1, 1, 0, 0])))
        self.assertTrue(self.fsm.record_full_skill(**final))
        self.fsm.select_edge("01-05-pm")
        self.assertFalse(self.fsm.full_skill_pass or self.fsm.bridge_pass)
        self.assertIsNone(self.fsm.window.last_plan)

    def test_control_loop_holds_one_filtered_action_per_decision(self):
        run = SimpleNamespace(
            d=SimpleNamespace(qpos=np.zeros(7)), steps=0, contact_valid=True, speed_ratio=0.,
            contacts=lambda: (np.ones(4), True),
        )
        mission = SimpleNamespace(
            expected=lambda: "known", cube_pose=lambda: (np.zeros(3), np.eye(3)),
            c=SimpleNamespace(armq={"r": np.arange(7)}),
        )
        cube = SimpleNamespace(decode=lambda d: ("known", 0.))
        gate = EntryGate(mission, run, cube, np.zeros(3), np.eye(3), False, GateConfig())
        mapper = SimpleNamespace(
            qpos_to_active=np.copy, lower_active=-np.ones(7), upper_active=np.ones(7),
            names=list("abcdefg"), apply_active_target=lambda full, active: active,
        )
        baseline = SimpleNamespace(
            run=run, set_full_target=Mock(),
            advance_simulation=lambda ticks: setattr(run, "steps", run.steps + ticks),
        )
        policy = Mock()
        policy.predict.return_value = (np.ones(9), None)
        runtime = ResidualRuntime(policy, mapper, baseline, None, DeployConfig(), lambda d: np.zeros(60))
        phase = SimpleNamespace(
            flip=False, goal_arm=np.zeros(7), case=self.fsm.cases["01-05-pm"],
            update=Mock(return_value=np.zeros(7)),
        )
        tail = SimpleNamespace(flip=False, plan=valid_plan, execute=Mock(return_value="U'"))
        result = deployment_loop(runtime, phase, gate, tail, lambda: run.steps >= 120)
        self.assertTrue(result["full_skill_pass"])
        self.assertEqual(policy.predict.call_count, 3)
        self.assertEqual(run.steps, 100)
        self.assertEqual(phase.update.call_count, 10)
        np.testing.assert_allclose([call.args[0][0] for call in phase.update.call_args_list],
                                   [.25] * 4 + [.4375] * 4 + [.578125] * 2)
        tail.execute.assert_called_once_with(gate.last_plan)


if __name__ == "__main__":
    unittest.main()
