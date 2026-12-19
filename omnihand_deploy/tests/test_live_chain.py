"""Regression coverage for signed routing, portable weights and state continuity."""

import hashlib
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from omnihand_deploy.bridge import ASSETS, PPOBridge, load_edge_policy
from omnihand_deploy.live_chain import Chain, schedule, signed_edge
from omnihand_deploy.policy import PPOPolicy, PolicySpec
from omnihand_deploy.task_fsm import TaskFSM


class RoutingTests(TestCase):
    def test_registry_and_weights(self):
        registry = json.loads((ASSETS / "skills.json").read_text("utf-8"))["bridges"]
        examples = json.loads((ASSETS / "forward_examples.json").read_text("utf-8"))
        fsm = TaskFSM()
        self.assertEqual(set(registry), set(fsm.cases))
        self.assertEqual(set(examples), set(registry))
        self.assertEqual(sum(c["bimanual"] for c in registry.values()), 2)
        for key, row in registry.items():
            with self.subTest(key=key):
                entry = fsm.select_edge(key)
                path = fsm.checkpoint_path(key)
                self.assertEqual(path.name, row["checkpoint"])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])
                self.assertEqual(entry["sha256"], row["sha256"])
                spec = PolicySpec(73, 15) if row["bimanual"] else PolicySpec()
                PPOPolicy.inspect_checkpoint(path, spec=spec)
                self.assertEqual(entry["observation_dim"], spec.observation_dim)
                self.assertEqual(entry["action_dim"], spec.action_dim)
                for name, n in [("observation", spec.observation_dim), ("expected_action", spec.action_dim)]:
                    a = np.asarray(examples[key][name])
                    self.assertEqual(a.shape, (n,))
                    self.assertTrue(np.isfinite(a).all())
                self.assertLessEqual(np.max(np.abs(a)), 1.)

    def test_schedule(self):
        fsm = TaskFSM()
        self.assertEqual(schedule(["01+", "01+", "05-"], fsm), ["01-01-pp", "01-05-pm"])
        self.assertEqual(schedule(["05-", "01+", "05-"], fsm), ["05-01-mp", "01-05-pm"])
        with self.assertRaises(KeyError):
            schedule(["05-", "05+"], fsm)
        with self.assertRaises(ValueError):
            signed_edge("01", "05-")
        with self.assertRaises(ValueError):
            schedule(["01+"], fsm)
        for tokens in (["01-", "05-"], ["01-", "05+"], ["01+", "05+"]):
            with self.assertRaisesRegex(ValueError, "pending"):
                schedule(tokens, fsm)
            self.assertEqual(schedule(tokens, fsm, allow_pending=True), [signed_edge(*tokens)])

    def test_no_silent_dimension_or_checksum_fallback(self):
        with self.assertRaisesRegex(ValueError, "pending"):
            PPOBridge("01-05-mm")
        with self.assertRaisesRegex(ValueError, "73D"):
            PPOBridge("05-01-mm")
        fsm = TaskFSM()
        fsm.cases["01-05-pm"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_edge_policy(fsm, "01-05-pm")

    def test_state_and_stop_guards_precede_action(self):
        chain = object.__new__(Chain)
        chain.run = SimpleNamespace(steps=456)
        chain.initial = "original"
        fn = Mock()
        for digest, error in (("replaced", "changed between stages"), ("original", "stop_requested")):
            chain.rows = []
            chain.digest = lambda: digest
            chain.stopped = lambda: True
            with self.assertRaisesRegex(RuntimeError, error):
                chain.stage("test", "ppo", fn)
        fn.assert_not_called()
