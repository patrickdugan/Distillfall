"""Unit tests for Round 2 high-signal extraction task generators."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_agent.round2 import (  # noqa: E402
    _MRMB_GOLD_KEYS,
    _MRMB_TRAIN_FILES,
    load_mrmb_train_rows,
    make_cf_family_task,
    make_mrmb_train_task,
    make_research_verifier_task,
    make_smoldata_exec_task,
    make_wiki_compact_task,
)


class TestRound2(unittest.TestCase):
    def test_all_five_lanes_clean_and_unique(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
