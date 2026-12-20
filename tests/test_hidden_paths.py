"""Bounded offline tests for the all-row probe join. Fixtures only."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gym import hidden_distill as hd
from gym import hidden_paths as hp
from gym.all_row_probe import SIZES, probes, prompts
from gym.flan_path import TOKENIZER, WEIGHTS, digest, key


def fake(c):
    scores = [[0.0] * 8 for _ in range(9)]
    scores[c["source"] + 1][c["alt"][c["source"]]] = 4.0
    return {
        "probe": key(c),
        "prompt": key(prompts(c)),
        "layer": 6,
        "dose": 1.5,
        "measured": [1.5] * 8,
        "radius": 0.0,
        "head_error": 0.0,
        "logits": [scores, scores],
    }


class AllRows(unittest.TestCase):
    def test_prompt_census(self):
        values = set()
        for role, n in SIZES.items():
            items = list(probes(role))
            self.assertEqual(len(items), n)
            for c in items:
                self.assertNotIn(tuple(c["row"]), values)
                values.add(tuple(c["row"]))
                words = prompts(c)
                self.assertEqual(len(set(words)), 9)
                for j, word in enumerate(words[1:]):
                    diff = [
                        i
                        for i, (a, b) in enumerate(zip(words[0], word, strict=True))
                        if a != b
                    ]
                    self.assertEqual(len(diff), 1)
                    self.assertEqual(int(word[diff[0]]), c["alt"][j] + 1)

    def test_coverage_and_scoring(self):
        stats, targets = hd.diagnostic("train", map(fake, probes("train")))
        self.assertEqual(stats["patch_hits"], 128)
        self.assertTrue(all(a == b == c for a, b, c in targets))
        stats, pilot = hd.diagnostic("calibration", map(fake, probes("calibration")))
        self.assertEqual(stats["input_hits"], 64)
        self.assertEqual(len(pilot["pilot"]), 64)
        with self.assertRaises(ValueError):
            hd.diagnostic("train", map(fake, probes("calibration")))

    def test_tampered_interventions(self):
        c = next(probes("train"))
        for changes in (
            {"probe": "wrong"},
            {"prompt": "wrong"},
            {"layer": 7},
            {"dose": 1.8},
            {"head_error": 0.001},
            {"radius": 0.15},
            {"measured": [1.5] * 7},
            {"logits": [[], []]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                hd.check(c, {**fake(c), **changes})
        record = fake(c)
        record["logits"][0][3][4] = float("nan")
        with self.assertRaises(ValueError):
            hd.check(c, record)

    def test_separate_train_shard_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role in SIZES:
                (root / (role + ".jsonl")).write_text(
                    "".join(json.dumps(fake(c)) + "\n" for c in probes(role))
                )
            m = root / "manifest.json"
            hd.write(
                m,
                {
                    "teacher": "FLAN-T5-base",
                    "weights": WEIGHTS,
                    "tokenizer": TOKENIZER,
                    "parameters": 247577856,
                    "layer": 6,
                    "instrument": digest(
                        Path(hd.__file__).with_name("all_row_probe.py")
                    ),
                    "base": digest(Path(hd.__file__).with_name("flan_path.py")),
                    "captures": {
                        name: digest(root / (name + ".jsonl")) for name in SIZES
                    },
                },
            )
            out = root / "out"
            hd.stage(root, digest(m), out)
            self.assertEqual(len(json.loads((out / "train.json").read_text())), 128)
            self.assertFalse((out / "calibration.json").exists())
            (root / "train.jsonl").write_text((root / "calibration.jsonl").read_text())
            with self.assertRaises(ValueError):
                hd.stage(root, digest(m), root / "bad")

    def test_wrong_lock_blocks_before_training(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(hp.subprocess, "run") as call,
        ):
            root = Path(tmp)
            lock = root / "lock.json"
            hd.write(lock, {})
            with self.assertRaises(ValueError):
                hp.run(root, root, lock, "bad", root / "out")
            self.assertFalse((root / "out").exists())
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
