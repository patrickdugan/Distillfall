"""The random-key runner validates the inputs before staging or executing BPD."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gym import random_keys as rk
from gym.hidden_distill import write


class RandomKeys(unittest.TestCase):
    def test_master_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = root / "study"
            for base, items in ((b, (*rk.SOURCE, *rk.BASE)), (root, rk.INPUT)):
                for item in items:
                    path = base / item
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(item)
            lock = root / "lock.json"
            write(lock, rk.inventory(b, root))
            sha = rk.digest(lock)
            rk.verify(b, root, lock, sha)
            with patch.object(rk.subprocess, "run") as call:
                (root / "bank/train.json").write_text("substitute")
                with self.assertRaises(ValueError):
                    rk.run(b, root, lock, sha, 1)
                call.assert_not_called()
                self.assertFalse((root / "stage").exists())

    def test_frozen_probes(self):
        self.assertEqual(rk.digest(rk.TEACHER / "manifest.json"), rk.MANIFEST)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage"
            stats = rk.stage(rk.TEACHER, rk.MANIFEST, path)
            self.assertEqual(stats["train"]["n"], 128)
            self.assertEqual(stats["calibration"]["n"], 64)
            self.assertEqual(
                rk.digest(path / "train.json"),
                "d1b97616535a669cad6a3e92fb1a2b9085262aebb6c25d25dfa76f93b52b6241",
            )
