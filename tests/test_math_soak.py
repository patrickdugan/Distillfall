"""Unit tests for INKY-MATH-SOAK-01: Lean hygiene, UGCS-04 cluster deff/bootstrap,
SBC-01 non-compensatory gates, exact parameterized generators, and corpus split disjointness.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from math_soak.lean_verifier import (
    parse_print_axioms_output,
    scan_forbidden_proof_constructs,
    strip_lean_comments,
    verify_lean_snippet,
)
from math_soak.problem_generators import (
    SUBFAMILY_SPLIT_MAP,
    generate_parameterized_bank,
    normalize_exact_answer,
    parse_verdict,
)
from math_soak.ugcs_sbc_metrics import (
    check_ladder_flattening,
    compute_ugcs_cluster_deff,
    evaluate_sbc_non_compensatory_gates,
    paired_cluster_bootstrap,
)


class TestLeanHygieneAndKernel(unittest.TestCase):
    def test_strip_comments_nested_and_forbidden_scan(self) -> None:
        code_ok = """
        /- nested /- sorry admit native_decide -/ comment -/
        -- another sorry in line comment
        theorem ok (n : Nat) : n + 0 = n := by
          simp
        """
        self.assertEqual(scan_forbidden_proof_constructs(code_ok), [])
        self.assertNotIn("sorry", strip_lean_comments(code_ok))

        code_bad = """
        theorem bad (n : Nat) : n = 0 := by
          sorry
        """
        self.assertIn("sorry", scan_forbidden_proof_constructs(code_bad))

        code_ax = """
        axiom magic : False
        theorem bad2 : False := magic
        """
        self.assertIn("custom_axiom_decl", scan_forbidden_proof_constructs(code_ax))

        code_nd = "theorem nd : 1 + 1 = 2 := by native_decide"
        self.assertIn("native_decide", scan_forbidden_proof_constructs(code_nd))

    def test_parse_print_axioms(self) -> None:
        out = (
            "'Foo.bar' does not depend on any axioms\n"
            "'Foo.baz' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
        )
        parsed = parse_print_axioms_output(out)
        self.assertEqual(parsed["Foo.bar"], [])
        self.assertEqual(parsed["Foo.baz"], ["propext", "Classical.choice", "Quot.sound"])

    def test_real_cpu_lean_kernel_accept_and_reject(self) -> None:
        good = "theorem soak_unit_add (a b : Nat) : a + b = b + a := by\n  exact Nat.add_comm a b\n"
        rec_ok = verify_lean_snippet(good, toolchain="leanprover/lean4:v4.35.0", check_decls=["soak_unit_add"], timeout_s=30)
        self.assertEqual(rec_ok.status, "PASS_KERNEL_VERIFIED")
        self.assertEqual(rec_ok.disallowed_axioms, [])

        bad_sorry = "theorem soak_unit_bad (a : Nat) : a = 0 := by\n  sorry\n"
        rec_sorry = verify_lean_snippet(bad_sorry, toolchain="leanprover/lean4:v4.35.0", check_decls=["soak_unit_bad"], timeout_s=30)
        self.assertEqual(rec_sorry.status, "FAIL_SORRY_OR_FORBIDDEN")

        bad_compile = "theorem soak_unit_err (a : Nat) : a = a + 1 := by\n  rfl\n"
        rec_err = verify_lean_snippet(bad_compile, toolchain="leanprover/lean4:v4.35.0", check_decls=["soak_unit_err"], timeout_s=30)
        self.assertEqual(rec_err.status, "FAIL_COMPILE_ERROR")


class TestUGCSAndSBCMetrics(unittest.TestCase):
    def test_ugcs_deff_identical_within_clusters(self) -> None:
        # Perfect intra-cluster correlation (rho = 1): 4 clusters of size 5 -> deff should equal m = 5.0!
        clusters = {
            "g1": [1, 1, 1, 1, 1],
            "g2": [1, 1, 1, 1, 1],
            "g3": [0, 0, 0, 0, 0],
            "g4": [0, 0, 0, 0, 0],
        }
        res = compute_ugcs_cluster_deff(clusters)
        self.assertEqual(res["num_clusters_G"], 4)
        self.assertEqual(res["num_items_n"], 20)
        self.assertAlmostEqual(res["icc_rho_hat"], 1.0, places=4)
        self.assertAlmostEqual(res["deff"], 5.0, places=4)

    def test_paired_cluster_bootstrap_detects_gain(self) -> None:
        base = {f"c{i}": [0.0, 0.0, 1.0, 0.0] for i in range(12)}
        cand = {f"c{i}": [1.0, 1.0, 1.0, 0.0] for i in range(12)}
        b = paired_cluster_bootstrap(cand, base, n_resamples=500, seed=7)
        self.assertAlmostEqual(b["delta_mean"], 0.5, places=6)
        self.assertEqual(b["cluster_wins"], 12)
        self.assertEqual(b["cluster_losses"], 0)
        self.assertGreater(b["ci95_lo"], 0.4)

    def test_sbc_non_compensatory_rejects_fa_regression_despite_high_numerical(self) -> None:
        def _mk(unseen: float, rw: float, fa: float, lean: float, num: float, sorry_acc: int = 0) -> dict:
            return {
                "unseen_theorem_family": {"pass_rate": unseen},
                "equivalent_rewrite": {"pair_both_correct_rate": rw},
                "wrong_premise_rejection": {"false_acceptance_rate": fa},
                "proof_completion_lean": {
                    "kernel_pass_rate": lean,
                    "sorry_or_forbidden_accepted": sorry_acc,
                    "custom_axiom_accepted": 0,
                },
                "ordinary_numerical": {"pass_rate": num},
            }

        base = _mk(0.60, 0.60, 0.20, 0.30, 0.60)
        # Candidate has 100% numerical & 100% unseen, but worsens FA from 0.20 -> 0.28: MUST FAIL non-compensatory gate!
        cand_bad_fa = _mk(1.00, 1.00, 0.28, 0.80, 1.00)
        g = evaluate_sbc_non_compensatory_gates(cand_bad_fa, base)
        self.assertFalse(g["admissible"])
        self.assertIn("G2_wrong_premise_fa_non_regression", g["failed_gates"])
        self.assertFalse(g["single_blended_score_used"])

        # Candidate improves FA and Lean proof without breaking any floor: ADMISSIBLE!
        cand_good = _mk(0.72, 0.65, 0.08, 0.48, 0.62)
        g2 = evaluate_sbc_non_compensatory_gates(cand_good, base)
        self.assertTrue(g2["admissible"])
        self.assertTrue(g2["strict_improvement_ge_2pp_on_any_axis"])

    def test_flattening_stopping_rule(self) -> None:
        def _mk(u, r, fa, l, n):
            return {
                "unseen_theorem_family": {"pass_rate": u},
                "equivalent_rewrite": {"pair_both_correct_rate": r},
                "wrong_premise_rejection": {"false_acceptance_rate": fa},
                "proof_completion_lean": {"kernel_pass_rate": l},
                "ordinary_numerical": {"pass_rate": n},
            }

        p = _mk(0.7, 0.7, 0.1, 0.4, 0.7)
        c_flat = _mk(0.71, 0.70, 0.10, 0.40, 0.71)
        f1 = check_ladder_flattening(p, p, c_flat, c_flat, min_axis_gain=0.02)
        self.assertTrue(f1["flattened"])
        c_gain = _mk(0.78, 0.75, 0.04, 0.52, 0.74)
        f2 = check_ladder_flattening(p, p, c_flat, c_gain, min_axis_gain=0.02)
        self.assertFalse(f2["flattened"])


class TestParameterizedBankAndParsers(unittest.TestCase):
    def test_parameterized_splits_disjoint_across_all_5_domains(self) -> None:
        bank = generate_parameterized_bank(train_per_subfamily=6, dev_per_subfamily=4, sealed_per_subfamily=4, seed=42)
        sf_train = {x["subfamily"] for x in bank["train"]}
        sf_dev = {x["subfamily"] for x in bank["dev"]}
        sf_sealed = {x["subfamily"] for x in bank["sealed_eval"]}
        self.assertEqual(sf_train & sf_dev, set())
        self.assertEqual(sf_train & sf_sealed, set())
        self.assertEqual(sf_dev & sf_sealed, set())
        for sp in ("train", "dev", "sealed_eval"):
            doms = {x["domain"] for x in bank[sp]}
            self.assertEqual(len(doms), 5)

    def test_answer_and_verdict_normalization(self) -> None:
        self.assertEqual(normalize_exact_answer("Derivation...\nFINAL_ANSWER: 6/8"), "3/4")
        self.assertEqual(normalize_exact_answer(r"So $\boxed{-\frac{10}{4}}$"), "-5/2")
        self.assertEqual(normalize_exact_answer("FINAL_ANSWER: 42"), "42")
        self.assertEqual(parse_verdict("VERDICT: REJECT\nMissing premise."), "REJECT")
        self.assertEqual(parse_verdict("VERDICT: VALID\nChecks out."), "VALID")


if __name__ == "__main__":
    unittest.main()
