"""Offline trust-boundary tests for study 04."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gym import clustered_keys as ck
from gym.hidden_distill import write


class FrozenKeys(unittest.TestCase):
    def test_dry_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            bp = parent / "study"
            models = parent / "models"
            models.mkdir()
            exam = parent / "exam.json"
            exam.write_text("[]")
            for filename in ck.SOURCE:
                path = bp / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(filename)
            for filename in ck.FILES:
                (models / filename).write_text(filename)
            manifest = bp / "../random_key_rlt03/receipts/run.sha256"
            manifest.write_text(
                "".join(
                    ck.digest(models / f) + "  models/" + f + "\n" for f in ck.FILES
                )
            )
            lock = parent / "lock.json"
            write(lock, ck.inventory(bp, models, exam))
            ck.verify(bp, models, exam, lock, ck.digest(lock))
            (models / ck.FILES[0]).write_text("changed")
            with patch.object(ck.subprocess, "run") as call:
                with self.assertRaises(ValueError):
                    ck.run(bp, models, exam, lock, ck.digest(lock), parent / "out")
                call.assert_not_called()
                self.assertFalse((parent / "out").exists())
            # An edited external inventory cannot override the study 03 pins.
            changed = parent / "edited.json"
            write(changed, ck.inventory(bp, models, exam))
            with self.assertRaises(ValueError):
                ck.verify(bp, models, exam, changed, ck.digest(changed))

    def test_coverage(self):
        self.assertEqual(len(set(ck.FILES)), 24)
        self.assertTrue(all(name.endswith("-320.npz") for name in ck.FILES))
