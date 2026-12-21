"""CPU unit tests for BPD-RLT-02 (scope-reversal-only paired correction vs matched RLT)."""
from __future__ import annotations

import unittest

from transformers import AutoTokenizer

from posttrain.bpd_rlt_tasks import load_bpd_rlt_splits
from posttrain.run_bpd_rlt_pilot import ALEPH_TOK_DIR
from posttrain.run_scope_rlt02 import (
    build_paired_scope_stream,
    evaluate_g_plain,
    evaluate_g_rlt_scope,
)


class TestScopeRlt02(unittest.TestCase):
    def test_paired_scope_stream_balanced_and_disjoint(self) -> None:
        sp = load_bpd_rlt_splits()
        fl_p = {p["a"]["project_id"] for p in sp["former_latter_diag"]}
        tr_p = set(sp["fit_projects"]) | set(sp["val_projects"])
        dv_p = set(sp["dev_projects"])
        self.assertEqual(len(fl_p), 32)
        self.assertFalse(fl_p & tr_p)
        self.assertFalse(fl_p & dv_p)
        self.assertTrue(sp["held_out_test_sealed"])

        if ALEPH_TOK_DIR.is_dir():
            tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK_DIR), trust_remote_code=False)
            pairs_enc, meta = build_paired_scope_stream(sp["train_fit_ev_pairs"], tok)
            self.assertEqual(meta["n_pairs"], 64)
            self.assertTrue(meta["exact_50_50"])
            for ea, eb in pairs_enc:
                self.assertNotEqual(ea["slot_label"], eb["slot_label"])

    def test_g_plain_and_g_rlt_scope_gates(self) -> None:
        def _rows(ok_flags, prefix="p"):
            return [
                {"root_id": f"{prefix}_{i}", "project_id": f"proj_{i // 2}", "verified_exact": bool(v)}
                for i, v in enumerate(ok_flags)
            ]

        # Bridge 50% (48/96), plain jumps to 80/96, other_80 unchanged -> PASS
        b96 = _rows([True, False] * 48)
        p96_good = _rows([True] * 80 + [False] * 16)
        b80 = _rows([True] * 80, "o")
        p80_ok = _rows([True] * 78 + [False] * 2, "o")
        self.assertTrue(evaluate_g_plain(b96, p96_good, b80, p80_ok, {"a": 40, "b": 56})["passed"])

        # Collapsed ev_a predictions -> FAIL
        self.assertFalse(evaluate_g_plain(b96, p96_good, b80, p80_ok, {"a": 0, "b": 96})["passed"])

        # Severe other_80 regression -> FAIL
        p80_bad = _rows([True] * 70 + [False] * 10, "o")
        self.assertFalse(evaluate_g_plain(b96, p96_good, b80, p80_bad, {"a": 40, "b": 56})["passed"])

        # RLT ties shuffled -> FAIL
        v96 = _rows([True] * 88 + [False] * 8)
        s96_tie = _rows([True] * 88 + [False] * 8)
        self.assertFalse(evaluate_g_rlt_scope(p96_good, v96, s96_tie, 0.0, 0.0, 0.0)["passed"])

        # RLT beats plain AND shuffled without regressions -> PASS
        s96_base = _rows([True] * 80 + [False] * 16)
        self.assertTrue(evaluate_g_rlt_scope(p96_good, v96, s96_base, 0.0, 0.0, 0.0)["passed"])


if __name__ == "__main__":
    unittest.main()
