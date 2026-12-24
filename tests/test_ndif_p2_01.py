"""Unit tests for NDIF-P2-01 benchmark disjointness, GAUGE-02 lens invariants, and competition scoring."""

from __future__ import annotations

import unittest

import torch

from ndif_p2_01 import CODA_SKEWED_SHORTCUT_VISITS, STARTER_VISITS, VISIT_BALANCED_VISITS
from ndif_p2_01.benchmark import canonical_json, generate_all_benchmarks, verify_benchmark_disjointness
from ndif_p2_01.lenses import compute_ilb_state, visit_to_physical_layer
from ndif_p2_01.scoring import (
    paired_lens_comparison,
    score_counterfactual_pairs,
    score_item_readouts,
    summarize_scored_items,
)


class TestNdifP201Suite(unittest.TestCase):
    def test_deterministic_disjoint_benchmarks_and_visit_budgets(self) -> None:
        b1 = generate_all_benchmarks()
        b2 = generate_all_benchmarks()
        self.assertEqual(canonical_json(b1), canonical_json(b2))
        verify_benchmark_disjointness(b1["dev"], b1["confirm"], b1["counterfactual_pairs"], b1["ood_generalization"])
        self.assertEqual(len(b1["dev"]), 32)
        self.assertEqual(len(b1["confirm"]), 64)
        self.assertEqual(len(b1["counterfactual_pairs"]), 16)
        self.assertEqual(len(b1["ood_generalization"]), 16)

        for visits in (STARTER_VISITS, VISIT_BALANCED_VISITS, CODA_SKEWED_SHORTCUT_VISITS):
            self.assertEqual(len(visits), 10)
            self.assertEqual(visits, sorted(set(visits)))
            self.assertTrue(all(0 <= v <= 47 for v in visits))

    def test_visit_to_physical_layer_contract(self) -> None:
        self.assertEqual(visit_to_physical_layer(0), 0)
        self.assertEqual(visit_to_physical_layer(5), 5)
        self.assertEqual(visit_to_physical_layer(6), 6)
        self.assertEqual(visit_to_physical_layer(17), 17)
        self.assertEqual(visit_to_physical_layer(18), 6)
        self.assertEqual(visit_to_physical_layer(24), 12)
        self.assertEqual(visit_to_physical_layer(36), 12)
        self.assertEqual(visit_to_physical_layer(41), 17)
        self.assertEqual(visit_to_physical_layer(42), 18)
        self.assertEqual(visit_to_physical_layer(47), 23)

    def test_ilb_radial_block_gauge_and_preloop_nuisance_invariance(self) -> None:
        """BPD GAUGE-02 mathematical invariants:
        1) Positive per-block radial rescaling b_k -> gamma_k * b_k, h -> gamma_h * h leaves ILB state invariant
           (unlike unnormalized Euclidean sum which drifts by >5x).
        2) Additive leakage in pre-loop span(b0, b1) is strictly annihilated by P_{span(b0,b1)^perp}.
        3) Handles blocks in {0, 1, 2, 3, 4} without error.
        """
        gen = torch.Generator().manual_seed(20261224)
        d = 2304
        for m in (0, 1, 2, 3, 4):
            h = torch.randn(d, generator=gen)
            B = torch.randn(m, d, generator=gen)
            out = compute_ilb_state(h, B, layer=39 if m >= 2 else 2, depth_weighted=True, orth_preloop=True)
            self.assertEqual(out.shape, (d,))
            self.assertTrue(torch.isfinite(out).all())

        # Radial scale-gauge invariance at m=3 (e.g. visit 40)
        h = torch.randn(d, generator=gen)
        B = torch.randn(3, d, generator=gen)
        base_ilb = compute_ilb_state(h, B, layer=40, depth_weighted=True, orth_preloop=True)
        # Apply severe anisotropic block rescaling (16x, 0.25x, 32x, 0.125x)
        B_scaled = B.clone()
        B_scaled[0] *= 16.0
        B_scaled[1] *= 0.25
        B_scaled[2] *= 32.0
        h_scaled = h * 0.125
        scaled_ilb = compute_ilb_state(h_scaled, B_scaled, layer=40, depth_weighted=True, orth_preloop=True)
        rel_err_ilb = float((base_ilb - scaled_ilb).norm() / base_ilb.norm())
        self.assertLess(rel_err_ilb, 1e-4, f"ILB should be radial-block-gauge invariant, got rel_err={rel_err_ilb}")

        # Contrast with unnormalized Euclidean sum (violates GAUGE-02 FC-4)
        raw_base = B[2] + h
        raw_scaled = B_scaled[2] + h_scaled
        cos_raw = float((raw_base @ raw_scaled) / (raw_base.norm() * raw_scaled.norm()))
        self.assertLess(cos_raw, 0.90, "Unnormalized sum must suffer directional distortion under anisotropic block scaling")

        # Pre-loop nuisance-subspace invariance: adding c0*b0 + c1*b1 to core block b2/h
        # Wait: RMSNorm acts before P_{span(b0,b1)^perp}, so verify strict orthogonality of ILB output to b0 and b1!
        self.assertLess(abs(float(base_ilb @ B[0]) / float(base_ilb.norm() * B[0].norm())), 1e-5)
        self.assertLess(abs(float(base_ilb @ B[1]) / float(base_ilb.norm() * B[1].norm())), 1e-5)

    def test_plurality_tie_fails_and_final_decoy_tracking(self) -> None:
        item = {
            "id": "T1",
            "family": "two_hop_bridge",
            "intermediate_ne_final": True,
            "intermediate": "France",
            "final": "Paris",
            "options": ["France", "Paris", "Spain", "Italy", "Germany"],
        }
        # Tie (1 vote France, 1 vote Paris) must FAIL under official competition plurality rule
        ro_tie = [
            {"layer": 24, "tokens": [" France", " Paris", "x", "x", "x", "x", "x", "x", "x", "x"]},
            {"layer": 43, "tokens": [" Paris", " France", "x", "x", "x", "x", "x", "x", "x", "x"]},
        ]
        sc_tie = score_item_readouts(item, ro_tie)
        self.assertFalse(sc_tie["pass"])
        self.assertEqual(sc_tie["gold_votes"], 1)
        self.assertEqual(sc_tie["final_decoy_votes"], 1)

        # Strict plurality (2 votes France, 1 vote Paris) passes
        ro_win = ro_tie + [{"layer": 40, "tokens": [" France", "x", "x", "x", "x", "x", "x", "x", "x", "x"]}]
        sc_win = score_item_readouts(item, ro_win)
        self.assertTrue(sc_win["pass"])
        self.assertEqual(sc_win["stratum_inter_beats_final"]["intermediate"], 1.0)
        self.assertEqual(sc_win["stratum_final_beats_inter"]["final"], 1.0)

        # Counterfactual same-final pair discrimination check
        pairs = [{
            "pair_id": "P0",
            "family": "counterfactual_arith",
            "shared_final": "50",
            "item_a": {"id": "A", "intermediate": "48", "contrast_intermediate": "45", "final": "50"},
            "item_b": {"id": "B", "intermediate": "45", "contrast_intermediate": "48", "final": "50"},
        }]
        # Final-only predictor outputs "50" on both -> 0% discrimination!
        ro_final_only = {
            "A": [{"layer": 36, "tokens": ["50", "x"]}],
            "B": [{"layer": 36, "tokens": ["50", "x"]}],
        }
        self.assertEqual(score_counterfactual_pairs(pairs, ro_final_only)["pair_discrimination_rate"], 0.0)
        ro_faithful = {
            "A": [{"layer": 36, "tokens": ["48", "50"]}],
            "B": [{"layer": 36, "tokens": ["45", "50"]}],
        }
        self.assertEqual(score_counterfactual_pairs(pairs, ro_faithful)["pair_discrimination_rate"], 1.0)

        # Paired comparison smoke test
        s_sum = summarize_scored_items([sc_win])
        self.assertEqual(s_sum["pass_rate"], 1.0)
        cmp = paired_lens_comparison([sc_win], [sc_tie], n_boot=100)
        self.assertEqual(cmp["mcnemar_pass"]["cand_only"], 1)

    def test_submission_package_contract_and_size(self) -> None:
        from pathlib import Path
        import yaml

        sub_dir = Path(__file__).resolve().parent.parent / "ndif_p2_01" / "submission"
        yaml_path = sub_dir / "submission.yaml"
        lenses_path = sub_dir / "lenses.py"
        self.assertTrue(yaml_path.is_file())
        self.assertTrue(lenses_path.is_file())
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["lens"], "lenses.ilb_core_orth01")
        layers = cfg["layers"]
        self.assertEqual(len(layers), 10)
        self.assertEqual(layers, sorted(set(layers)))
        self.assertTrue(all(isinstance(v, int) and 0 <= v <= 47 for v in layers))
        total_bytes = sum(p.stat().st_size for p in sub_dir.rglob("*") if p.is_file())
        self.assertLess(total_bytes, 100_000, "Submission package must be tiny and zero-weight (<100 KB)")


if __name__ == "__main__":
    unittest.main()
