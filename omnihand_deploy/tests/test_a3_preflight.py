"""A3 preflight with real packaged examples and substituted policy predictions."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from omnihand_deploy.a3_preflight import prepare_bridges
from omnihand_deploy.bridge import ASSETS
from omnihand_deploy.task_fsm import TaskFSM, TaskPhase


class PreflightTests(unittest.TestCase):
    @patch("omnihand_deploy.bridge.load_edge_policy")
    def test_warm_once_without_control_history(self, load):
        examples = json.loads((ASSETS / "forward_examples.json").read_text("utf-8"))
        route = ["01-05-pm", "05-01-mp", "01-05-pm", "05-01-mm"]
        models = {key: Mock() for key in route}
        for key, model in models.items():
            model.predict.return_value = np.array(examples[key]["expected_action"], dtype=np.float32)
        load.side_effect = lambda fsm, key, device: models[key]
        convert = Mock()
        bridges = prepare_bridges(route, hand_to_sdk=convert)
        self.assertEqual(list(bridges), list(models))
        self.assertEqual(load.call_count, 3)
        self.assertTrue(bridges["05-01-mp"].zero_residual)
        self.assertTrue(bridges["05-01-mm"].bimanual)
        for key, bridge in bridges.items():
            models[key].predict.assert_called_once()
            obs = models[key].predict.call_args.args[0]
            self.assertEqual(obs.dtype, np.float32)
            np.testing.assert_array_equal(obs, np.asarray(examples[key]["observation"], dtype=np.float32))
            self.assertIs(bridge.hand_to_sdk, convert)
            self.assertEqual(bridge.fsm.phase, TaskPhase.INITIALIZE)
            np.testing.assert_array_equal(bridge.processor.previous, 0)
            self.assertIsNone(bridge._raw)
            self.assertIsNone(bridge._held_waist)
        convert.assert_not_called()

    @patch("omnihand_deploy.a3_preflight.PPOBridge")
    def test_invalid_route_rejected_before_first_model(self, create):
        for route, reason in [
            ([], "nonempty"),
            (["01-01-pp", "bad"], "unknown"),
            (["01-01-pp", "01-05-pp"], "pending"),
            (["01-01-pp", "05-01-pp"], "discontinuous"),
            (["01-05-pm", "05-01-pp"], "discontinuous"),
        ]:
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, reason):
                prepare_bridges(route)
        create.assert_not_called()

    @patch("omnihand_deploy.a3_preflight.PPOBridge")
    def test_invalid_manifest_rejected_before_first_model(self, create):
        for field, value, reason in [
            ("stride", 20, "stride"), ("previous_sign", "-", "signed edge"),
            ("verification_kind", "unknown", "verification"), ("action_dim", 15, "configuration"),
            ("action_filter_alpha", 0, "alpha"),
        ]:
            fsm = TaskFSM()
            row = fsm.skills if field == "stride" else fsm.cases["01-05-pm"]
            row[field] = value
            with self.subTest(field=field), patch("omnihand_deploy.a3_preflight.TaskFSM", return_value=fsm):
                with self.assertRaisesRegex(ValueError, reason):
                    prepare_bridges(["01-01-pp", "01-05-pm"])
        create.assert_not_called()

    @patch("omnihand_deploy.bridge.load_edge_policy")
    def test_failed_zero_residual_warmup_aborts(self, load):
        for bad in (np.full(9, 2.), np.full(9, np.nan), np.zeros((1, 9))):
            load.return_value.predict.return_value = bad
            with self.assertRaisesRegex(ValueError, "warm-up mismatch for 05-01-mp"):
                prepare_bridges(["05-01-mp"])
