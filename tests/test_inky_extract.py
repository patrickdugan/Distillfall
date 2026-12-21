"""Unit tests for parallel free-tier Tinker InkyMini extractor."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_agent.inky_extract import _inky_job_stream, verify_zero_cost  # noqa: E402
from prime_agent.round2 import load_distillbench_train_rows, load_mrmb_train_rows  # noqa: E402
from goose_eval.goose03_cache_queue import QuotaExhaustedError  # noqa: E402


class TestInkyExtract(unittest.TestCase):
    def test_five_lanes_prefix_and_billing_guard(self) -> None:
        mrmb = load_mrmb_train_rows()
        db = load_distillbench_train_rows()
        gen = _inky_job_stream(set(), 1000, mrmb, db)
        items = [next(gen) for _ in range(5)]
        lanes = [x["lane"] for x in items]
        self.assertEqual(lanes, ["cf_families", "wiki_compact_cited", "pattern_rl_verifiers", "mrmb_train", "distill_bench_train"])
        for it in items:
            self.assertTrue(it["root_id"].startswith("inky_"))
        verify_zero_cost({"estimated_cost_usd": 0.0})
        with self.assertRaises(QuotaExhaustedError):
            verify_zero_cost({"billing_window_estimated_cost_usd": 0.01})


if __name__ == "__main__":
    unittest.main()
