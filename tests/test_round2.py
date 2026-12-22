"""Unit tests for Round 2 high-signal extraction task generators."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_agent.round2 import (  # noqa: E402
    _AGONIST_TRAIN_FILES,
    _DB_GOLD_KEYS,
    _DB_TRAIN_FILES,
    _MRMB_GOLD_KEYS,
    _MRMB_TRAIN_FILES,
    load_agonist_train_catalysts,
    load_distillbench_train_rows,
    load_lmcb_core,
    load_mrmb_train_rows,
    make_agonist_train_task,
    make_cf_family_task,
    make_constellation_train_task,
    make_distillbench_train_task,
    make_mrmb_train_task,
    make_research_verifier_task,
    make_smoldata_exec_task,
    make_wiki_compact_task,
)


class TestRound2(unittest.TestCase):
    def test_all_eight_lanes_clean_and_unique(self) -> None:
        a = make_cf_family_task(101)
        b = make_wiki_compact_task(102)
        c = make_smoldata_exec_task(103)
        d = make_research_verifier_task(104)
        self.assertEqual(a["lane"], "cf_families")
        self.assertIn("decisive_passage_removed", a["prompt"])
        self.assertEqual(b["lane"], "wiki_compact_cited")
        self.assertIn("FINAL:", b["system"])
        self.assertEqual(c["lane"], "smoldata_exec")
        self.assertIn("data/", "\n".join(c["files"].keys()))
        self.assertEqual(d["lane"], "pattern_rl_verifiers")
        self.assertIn("Deterministic Verifier", d["system"])

        # Strict sealed-split guard on Lane 5 (MRMB Verifiers v2 train-only)
        for fn in _MRMB_TRAIN_FILES:
            self.assertIn("train", fn)
            self.assertNotIn("eval", fn)
            self.assertNotIn("dev", fn)
            self.assertNotIn("confirm", fn)
        rows = load_mrmb_train_rows()
        if rows:
            e = make_mrmb_train_task(105, rows)
            self.assertEqual(e["lane"], "mrmb_train")
            for gk in _MRMB_GOLD_KEYS:
                self.assertNotIn(f'"{gk}"', e["prompt"])

        # Strict sealed-split guard on Lane 6 (DistillBench Verifiers v2 train-only)
        for fn in _DB_TRAIN_FILES:
            self.assertEqual(fn, "train.jsonl")
        db_rows = load_distillbench_train_rows()
        self.assertEqual(len(db_rows), 128)
        f = make_distillbench_train_task(106, db_rows)
        self.assertEqual(f["lane"], "distill_bench_train")
        for gk in _DB_GOLD_KEYS:
            self.assertNotIn(f'"{gk}"', f["prompt"])

        # Strict sealed-split guard on Lane 7 (ConstellationBench procedural/train only)
        lmcb = load_lmcb_core()
        if lmcb is not None:
            g = make_constellation_train_task(107, lmcb)
            self.assertEqual(g["lane"], "constellation_train")
            self.assertIn(g["lmcb_root"].split, ("procedural", "train"))

        # Strict sealed-split guard on Lane 8 (AgonistBench train catalysts only)
        for fn in _AGONIST_TRAIN_FILES:
            self.assertIn("train", fn)
            self.assertNotIn("dev", fn)
            self.assertNotIn("confirm", fn)
        ag = load_agonist_train_catalysts()
        if ag:
            h = make_agonist_train_task(108, ag)
            self.assertEqual(h["lane"], "agonist_train")

        # Verify no synthetic lane silently triggers non-ZDR safety regex false positives
        from prime_agent.client import scrub_and_screen_messages
        for t in (a, b, d):
            scrub_and_screen_messages(
                [{"role": "system", "content": t["system"]}, {"role": "user", "content": t["prompt"]}],
                strict_block=True,
            )


if __name__ == "__main__":
    unittest.main()
