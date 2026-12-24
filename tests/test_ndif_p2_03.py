"""Unit tests for NDIF-P2-03 banked weight-free candidate and unrestricted diagnostic suite."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ndif_p2_03 import BANKED_WEIGHT_FREE_VISITS, DIAGNOSTIC_VISITS
from ndif_p2_03.banked_submission.lenses import ilb_core_orth01
from ndif_p2_03.diagnostic import CONTEST_INTERFACE_COMPLIANT
from ndif_p2_03.diagnostic.benchmark import generate_diagnostic_splits
from ndif_p2_03.diagnostic.ndif_runner import ilb_core_orth01_allpos
from ndif_p2_03.diagnostic.scoring import (
    bootstrap_mean_ci95,
    summarize_causal_patching,
    summarize_position_visit_matrix,
)


class _DummyNorm(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)


class _DummyLM:
    def __init__(self, d: int = 32, v: int = 64):
        self.norm = _DummyNorm()
        self.d = d
        self.v = v


class _DummyModel:
    def __init__(self, d: int = 32, v: int = 64):
        torch.manual_seed(7)
        self.model = type("M", (), {"language_model": _DummyLM(d, v)})()
        self.lm_head = torch.nn.Linear(d, v, bias=False).to(torch.bfloat16)


class TestBankedSubmissionSeparation(unittest.TestCase):
    def test_interface_separation_contract(self):
        self.assertFalse(CONTEST_INTERFACE_COMPLIANT)
        # Ensure banked submission never imports ndif_p2_03.diagnostic
        lenses_src = (REPO_ROOT / "ndif_p2_03" / "banked_submission" / "lenses.py").read_text(encoding="utf-8")
        tree = ast.parse(lenses_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("diagnostic", alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("diagnostic", node.module)

    def test_banked_visits_phase2_legal(self):
        self.assertLessEqual(len(BANKED_WEIGHT_FREE_VISITS), 10)
        self.assertEqual(BANKED_WEIGHT_FREE_VISITS, sorted(set(BANKED_WEIGHT_FREE_VISITS)))
        self.assertTrue(all(0 <= v <= 47 for v in BANKED_WEIGHT_FREE_VISITS))

    def test_banked_lens_gauge_invariance_and_vectorized_parity(self):
        torch.manual_seed(42)
        L, m, D = 7, 4, 32
        h_seq = torch.randn(L, D)
        B_seq = torch.randn(L, m, D)

        vec_all = ilb_core_orth01_allpos(h_seq, B_seq)
        self.assertEqual(vec_all.shape, (L, D))

        # Check exact top-10 parity between banked scalar lens and vectorized all-position lens
        model = _DummyModel(D, 64)
        for pos in range(L):
            t10_scalar = ilb_core_orth01(model, h_seq[pos], B_seq[pos], 35)
            scores_vec = model.lm_head(model.model.language_model.norm(vec_all[pos].to(torch.bfloat16))).float()
            t10_vec = scores_vec.topk(10).indices
            self.assertEqual(t10_scalar.tolist(), t10_vec.tolist())

        # Positive per-block radial rescaling invariance
        scales = torch.tensor([2.5, 0.3, 7.0, 0.15]).view(1, m, 1)
        vec_scaled = ilb_core_orth01_allpos(h_seq * 4.2, B_seq * scales)
        max_diff = (vec_all - vec_scaled).abs().max().item()
        self.assertLess(max_diff, 1e-4)

        # Orthogonal to span(b0, b1)
        for pos in range(L):
            for k in (0, 1):
                dot = abs(float((vec_all[pos] @ B_seq[pos, k]).item()))
                self.assertLess(dot, 1e-4)


class TestDiagnosticBenchmarkInvariants(unittest.TestCase):
    def test_splits_disjoint_and_exact_counterfactuals(self):
        splits = generate_diagnostic_splits(repo_root=REPO_ROOT)
        self.assertEqual(len(splits["pilot"]), 20)
        self.assertEqual(len(splits["main"]), 80)

        # Zero overlap with prior NDIF-P2-01 / NDIF-P2-02 prompts and across pilot/main
        seen_hashes = set()
        for plist in (splits["pilot"], splits["main"]):
            for p in plist:
                self.assertNotEqual(p["item_a"]["intermediate"], p["item_b"]["intermediate"])
                self.assertEqual(p["item_a"]["final"], p["item_b"]["final"])
                self.assertEqual(len(p["item_a"]["options"]), 5)
                self.assertEqual(len(p["item_b"]["options"]), 5)
                for side in ("item_a", "item_b"):
                    h = p[side]["prompt_sha256"]
                    self.assertNotIn(h, seen_hashes)
                    seen_hashes.add(h)

                # Strict anti-shortcut invariant for factual_capital_letter
                if p["family"] == "factual_capital_letter":
                    for side in ("item_a", "item_b"):
                        prompt = p[side]["prompt"]
                        country = prompt.split("capital of ")[1].split("?")[0]
                        letter = p["shared_final"]
                        self.assertNotEqual(country[0].upper(), letter.upper())
                        self.assertEqual(p[side]["intermediate"][0].upper(), letter.upper())

                # Exact counterfactual check for numeric/register families
                if p["cf_final_b_into_a"] is not None:
                    self.assertNotEqual(p["cf_final_b_into_a"], p["shared_final"])
                    self.assertNotEqual(p["cf_final_a_into_b"], p["shared_final"])


class TestDiagnosticScoring(unittest.TestCase):
    def test_position_visit_matrix_and_causal_summary(self):
        pairs = [
            {
                "pair_id": "T-00",
                "family": "arith_mul_add",
                "item_a": {"id": "T-00-A", "intermediate": "24", "contrast_intermediate": "28", "final": "35"},
                "item_b": {"id": "T-00-B", "intermediate": "28", "contrast_intermediate": "24", "final": "35"},
            }
        ]
        pos_metrics = {
            "T-00-A": {
                "step1_end": {"24": {"margin_g_minus_c": 2.0, "margin_g_minus_f": 1.0, "gold_rank": 0, "top10_hit": True, "tokens": ["24"]}},
                "read_pos": {"24": {"margin_g_minus_c": -0.5, "margin_g_minus_f": -1.0, "gold_rank": 500, "top10_hit": False, "tokens": ["35"]}},
            },
            "T-00-B": {
                "step1_end": {"24": {"margin_g_minus_c": 3.0, "margin_g_minus_f": 2.0, "gold_rank": 1, "top10_hit": True, "tokens": ["28"]}},
                "read_pos": {"24": {"margin_g_minus_c": -0.5, "margin_g_minus_f": -1.0, "gold_rank": 600, "top10_hit": False, "tokens": ["35"]}},
            },
        }
        mat = summarize_position_visit_matrix(pairs, pos_metrics, roles=["step1_end", "read_pos"], visits=[24])
        self.assertEqual(mat["overall"]["step1_end"]["24"]["mean_pair_margin_nats"], 2.5)
        self.assertEqual(mat["overall"]["step1_end"]["24"]["both_top10_rate"], 1.0)
        self.assertEqual(mat["overall"]["read_pos"]["24"]["both_top10_rate"], 0.0)

        recs = [
            {
                "pair_id": f"P-{i}",
                "family": "arith_mul_add",
                "cf_final": "39",
                "arms": {
                    "patch_step1_operands": {"delta_cf_minus_f_logit": 10.0, "flipped_to_cf_top1": True, "cf_in_top5": True, "delta_v44_ilb_B_minus_A": 4.0, "delta_v44_raw_B_minus_A": 3.0, "v44_ilb_has_B": True},
                    "patch_step1_end": {"delta_cf_minus_f_logit": 5.0, "flipped_to_cf_top1": True, "cf_in_top5": True, "delta_v44_ilb_B_minus_A": 2.0, "delta_v44_raw_B_minus_A": 1.5, "v44_ilb_has_B": True},
                    "patch_step1_end_sham": {"delta_cf_minus_f_logit": 0.2, "flipped_to_cf_top1": False, "cf_in_top5": False, "delta_v44_ilb_B_minus_A": 0.1, "delta_v44_raw_B_minus_A": 0.0, "v44_ilb_has_B": False},
                    "patch_turn_boundary": {"delta_cf_minus_f_logit": 0.0, "flipped_to_cf_top1": False, "cf_in_top5": False, "delta_v44_ilb_B_minus_A": 0.5, "delta_v44_raw_B_minus_A": 0.2, "v44_ilb_has_B": False},
                    "patch_turn_boundary_sham": {"delta_cf_minus_f_logit": 0.0, "flipped_to_cf_top1": False, "cf_in_top5": False, "delta_v44_ilb_B_minus_A": 0.0, "delta_v44_raw_B_minus_A": 0.0, "v44_ilb_has_B": False},
                    "patch_read_pos_loops": {"delta_cf_minus_f_logit": 0.1, "flipped_to_cf_top1": False, "cf_in_top5": False, "delta_v44_ilb_B_minus_A": 3.5, "delta_v44_raw_B_minus_A": 2.5, "v44_ilb_has_B": True},
                },
            }
            for i in range(4)
        ]
        cs = summarize_causal_patching(recs)
        self.assertAlmostEqual(cs["overall"]["by_arm"]["patch_step1_end"]["causal_recovery_fraction"], 0.5, places=4)
        self.assertAlmostEqual(cs["overall"]["target_minus_sham"]["step1_end_behavioral_cf_logit"]["mean_net_nats"], 4.8, places=4)
        ci = bootstrap_mean_ci95([1.0, 2.0, 3.0, 4.0])
        self.assertLessEqual(ci[0], 2.5)
        self.assertGreaterEqual(ci[1], 2.5)


if __name__ == "__main__":
    unittest.main()
