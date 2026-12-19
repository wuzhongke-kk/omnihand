"""Repository model reconstruction needs neither MuJoCo nor a network."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from omnihand_deploy.sim_model import ensure_sim_model


class SimModelTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model/model.mjb"
        self.model.parent.mkdir()
        self.parts = [self.model.with_suffix(f".mjb.part{i:03d}") for i in range(3)]
        for part, content in zip(self.parts, (b"ab", b"cd", b"ef"), strict=True):
            part.write_bytes(content)
        manifest = {"model/model.mjb": hashlib.sha256(b"abcdef").hexdigest()}
        (self.root / "asset_sha256.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_assembly_and_reuse(self):
        self.assertEqual(ensure_sim_model(self.root).read_bytes(), b"abcdef")
        self.parts[0].unlink()
        self.assertEqual(ensure_sim_model(self.root), self.model)

    def test_missing_and_damaged_parts_leave_no_partial_model(self):
        self.parts[1].unlink()
        with self.assertRaises(FileNotFoundError):
            ensure_sim_model(self.root)
        self.parts[1].write_bytes(b"xy")
        with self.assertRaises(ValueError):
            ensure_sim_model(self.root)
        self.assertFalse(self.model.exists())
        self.assertFalse(list(self.model.parent.glob("*.tmp")))

    def test_never_replace_existing_invalid_model(self):
        self.model.write_bytes(b"local")
        with self.assertRaises(ValueError):
            ensure_sim_model(self.root)
        self.assertEqual(self.model.read_bytes(), b"local")
