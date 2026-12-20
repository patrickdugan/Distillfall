"""The contract and the intervention math run without a model download."""

from __future__ import annotations

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

from gym import flan_path as flan
from gym import path_distillation as pd


def example(train=True):
    rng = random.Random(209)
    while True:
        graph = [rng.sample(range(8), 8) for _ in range(3)]
        q = graph[0].index(0)

        def swap(i, j, graph=graph):
            row = graph[1].copy()
            row[i], row[j] = row[j], row[i]
            return [graph[0], row, graph[2]]

        case = {
            "id": "train:1:0" if train else "dev:2:0",
            "graph": graph,
            "causal": swap(0, 1),
            "nuisance": swap(1, 2),
            "start": q,
            "boundary": 2,
            "donor": graph[1][1],
        }
        if all((int(flan.key(case[k]), 16) % 10 < 8) == train for k in pd.FIELDS):
            return case


def mock(case):
    x, maps, _ = flan.lookup(case)
    scores = {k: [0.0] * 8 for k in flan.TAGS}
    scores["causal"][case["donor"]] = 3.0
    scores["patch"][case["donor"]] = 1.0
    return {
        "case_sha256": flan.key(case),
        "prompt_sha256": flan.key([flan.question(m, x) for m in maps]),
        "scores": scores,
        "top_token": {k: 209 for k in scores},
        "layer": 6,
        "dose": 1.0,
        "measured": [[1.0, 1.0]] * 3,
        "full_head_error": 0.0,
        "max_radius_error": 0.0,
    }


class PathTest(unittest.TestCase):
    def test_localization_retains_direction(self):
        case = example()
        r = mock(case)
        base, donor, p = pd.verify_measurement(case, r)
        self.assertNotEqual(base, donor)
        self.assertEqual(pd.localize(case, pd.response(p, "patch", "off"))[0], 1)
        self.assertEqual(pd.localize(case, pd.response(p, "off", "patch"))[1], 1)
        self.assertEqual(pd.localize(case, [0] * 8)[:2], [0.5, 0.5])

    def test_fail_closed(self):
        c = example()
        for change in (
            {"layer": 1},
            {"max_radius_error": 0.5},
            {"full_head_error": 2},
            {"prompt_sha256": "bad"},
            {"dose": 3},
        ):
            with self.assertRaises(ValueError):
                pd.verify_measurement(c, mock(c) | change)
        with self.assertRaises(ValueError):
            pd.validate_graph(c, False)
        with self.assertRaises(ValueError):
            pd.validate_graph(c | {"boundary": 1}, True)
        bad = mock(c)
        bad["scores"]["base"][0] = float("nan")
        with self.assertRaises(ValueError):
            pd.verify_measurement(c, bad)

    def test_only_train_emits_and_pin_is_enforced(self):
        for train in (True, False):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                c = example(train)
                bank = root / "bank.json"
                bank.write_text(json.dumps([c]))
                path = root / "measurements.jsonl"
                path.write_text(json.dumps(mock(c)) + "\n")
                meta = root / "manifest.json"
                meta.write_text(
                    json.dumps(
                        {
                            "teacher": "FLAN-T5-base",
                            "n_parameters": 247577856,
                            "cases": 1,
                            "tokenizer": flan.TOKENIZER,
                            "weights": flan.WEIGHTS,
                            "bank": flan.digest(bank),
                            "instrument": flan.digest(flan.__file__),
                            "capture": flan.digest(path),
                        }
                    )
                )
                args = (
                    bank,
                    flan.digest(bank),
                    root,
                    flan.digest(meta),
                    "train" if train else "same",
                )
                pd.stage(*args, root / "ok")
                self.assertEqual((root / "ok/train.jsonl").exists(), train)
                path.write_text(path.read_text() + " ")
                with self.assertRaises(ValueError):
                    pd.stage(*args, root / "bad")
                self.assertFalse((root / "bad").exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
    def test_dose_and_radius(self):
        import torch

        gen = torch.Generator().manual_seed(7)
        x, y = [torch.randn(5, 3, 2, 32, generator=gen) for _ in range(2)]
        z, dose = flan.rotate(x, y)
        torch.testing.assert_close(x.norm(dim=-1), z.norm(dim=-1))
        torch.testing.assert_close(
            (z - x).norm(dim=-1), dose.float()[:, None, None].expand(5, 3, 2)
        )
        with self.assertRaises(ValueError):
            flan.rotate(x, x)
