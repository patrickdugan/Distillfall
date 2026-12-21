"""CPU unit tests for BPD-RLT-03 (decision-token-only scope-reversal retry)."""
from __future__ import annotations

import math
import unittest

from transformers import AutoTokenizer

from posttrain.bpd_rlt_tasks import load_bpd_rlt_splits
from posttrain.run_bpd_rlt_pilot import ALEPH_TOK_DIR
from posttrain.run_scope_rlt03 import (
    build_dectok_paired_stream,
    evaluate_g_plain_dectok,
    evaluate_g_rlt_dectok,
)


class TestScopeRlt03(unittest.TestCase):
    def test_single_decision_token_mask_exact(self) -> None:
        if not ALEPH_TOK_DIR.is_dir():
            self.skipTest("Aleph tokenizer missing")
        sp = load_bpd_rlt_splits()
        tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK_DIR), trust_remote_code=False)
        pairs, meta = build_dectok_paired_stream(sp["train_fit_ev_pairs"], tok)
        self.assertEqual(meta["n_pairs"], 64)
        self.assertEqual(meta["diff_positions"], [36])
        self.assertTrue(meta["exact_50_50"])
        self.assertAlmostEqual(meta["ln2_chance_ce"], math.log(2.0), places=5)
        for ea, eb in pairs:
            self.assertEqual(sum(ea["loss_mask"]), 1)
            self.assertEqual(sum(eb["loss_mask"]), 1)
            self.assertEqual(ea["dec_gold_tok"], eb["dec_other_tok"])
            self.assertEqual(eb["dec_gold_tok"], ea["dec_other_tok"])
            self.assertNotEqual(ea["slot_label"], eb["slot_label"])

    def test_both_exact_gates(self) -> None:
        def _rows(flags, pfx="p"):
            return [{"root_id": f"{pfx}_{i}", "project_id": f"proj_{i // 2}", "verified_exact": bool(v)} for i, v in enumerate(flags)]

        b96 = _rows([True, False] * 48)
        p96 = _rows([True] * 80 + [False] * 16)
        b80 = _rows([True] * 80, "o")
        b64 = _rows([True] * 32 + [False] * 32, "f")
        br3 = _rows([True] * 90 + [False] * 6, "r")
        # Pass when both_exact >= 18, scope gain >= 15 pp, retention intact
        self.assertTrue(evaluate_g_plain_dectok(b96, p96, 32, b80, b80, b64, b64, br3, br3)["passed"])
        # Fail when both_exact is too low (e.g. uncoupled chance 4/48)
        self.assertFalse(evaluate_g_plain_dectok(b96, p96, 4, b80, b80, b64, b64, br3, br3)["passed"])
        # Fail when retention regresses > 5 pp
        f_bad = _rows([True] * 26 + [False] * 38, "f")
        self.assertFalse(evaluate_g_plain_dectok(b96, p96, 32, b80, b80, b64, f_bad, br3, br3)["passed"])
        # RLT must beat both plain (incl. both_exact) AND shuffled
        v96 = _rows([True] * 88 + [False] * 8)
        self.assertFalse(evaluate_g_rlt_dectok(p96, v96, v96, 32, 40, 0.0, 0.0, 0.0)["passed"])
        self.assertFalse(evaluate_g_rlt_dectok(p96, v96, p96, 32, 32, 0.0, 0.0, 0.0)["passed"])
        self.assertTrue(evaluate_g_rlt_dectok(p96, v96, p96, 32, 40, 0.0, 0.0, 0.0)["passed"])


if __name__ == "__main__":
    unittest.main()
