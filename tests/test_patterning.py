"""Unit tests for DG-PATTERN-01 (`patterning/`)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patterning import (  # noqa: E402
    CurriculumState,
    build_wikisearch_counterfactual_family,
    classify_wikisearch_spans,
    decision_weighted_nll,
    estimate_empirical_jacobian,
    optimize_mixture_delta,
    random_position_control_weights,
    score_family_consistency,
    spearman_transfer,
)
from patterning.span_weights import decompose_nll_by_category  # noqa: E402


class TestPatterning(unittest.TestCase):
    def test_span_weights_and_random_control(self) -> None:
        txt = "# Title\n- Fact with citation [page_a:sec1].\nFINAL: Paris"
        cats, cw = classify_wikisearch_spans(txt, gold_answer="Paris", gold_section_id="page_a:sec1")
        self.assertIn("boilerplate", cats)
        self.assertIn("evidence_claim", cats)
        self.assertIn("verified_final_decision", cats)
        ctrl = random_position_control_weights(cw, seed=7)
        self.assertEqual(sorted(cw), sorted(ctrl))
        nlls = [1.0] * len(cw)
        self.assertAlmostEqual(decision_weighted_nll(nlls, cw), 1.0, places=6)
        dec = decompose_nll_by_category(nlls, cats)
        self.assertIn("verified_final_decision", dec)

    def test_counterfactual_family_and_p_family(self) -> None:
        fam = build_wikisearch_counterfactual_family(
            root_id="cf_01",
            question="Which port does Helios use?",
            decisive_passage_id="helios:net",
            decisive_text="Helios operates on port 9101 under active policy.",
            answer_a="9101",
            answer_b="9444",
            distractor_passages=[("other:sec", "The backup warehouse is located in Zone B.")],
        )
        self.assertEqual(len(fam.variants), 6)
        # Perfect model -> P_family = 1.0
        good_preds = {
            fam.variants[0].variant_id: "9101 [helios:net]",
            fam.variants[1].variant_id: "9444 [helios:net]",
            fam.variants[2].variant_id: "9101 [helios:net]",
            fam.variants[3].variant_id: "UNKNOWN — decisive evidence missing.",
            fam.variants[4].variant_id: '{"answer":"9101","citation":"helios:net"}',
            fam.variants[5].variant_id: "9101 [helios:net]",
        }
        sc = score_family_consistency([fam], good_preds)
        self.assertEqual(sc["p_family"], 1.0)
        self.assertEqual(sc["consistency_gap"], 0.0)
        # Model that ignores removal -> individual 5/6 (0.8333), P_family = 0.0!
        bad_preds = dict(good_preds)
        bad_preds[fam.variants[3].variant_id] = "9101 [helios:net]"
        sc2 = score_family_consistency([fam], bad_preds)
        self.assertEqual(sc2["p_family"], 0.0)
        self.assertAlmostEqual(sc2["individual_acc"], 5 / 6, places=3)

    def test_controller_jacobian_qp_and_spearman(self) -> None:
        fams = ["math", "goose", "replay"]
        obs = ["verified_reasoning", "retention"]
        j_hat = estimate_empirical_jacobian(
            {"math": [0.80, 0.49], "goose": [0.65, 0.50], "replay": [0.50, 0.55]},
            {"math": [0.60, 0.51], "goose": [0.55, 0.50], "replay": [0.50, 0.49]},
            obs, fams, eps=0.05,
        )
        self.assertAlmostEqual(j_hat[0][0], 2.0, places=5)
        res = optimize_mixture_delta(
            [0.34, 0.33, 0.33], j_hat, [1.0, 0.2],
            lam=1.0, max_step=0.05, retention_rows=[1], retention_max_drop=0.005,
        )
        self.assertAlmostEqual(sum(res["w_next"]), 1.0, places=6)
        self.assertGreater(res["predicted_utility_gain"], 0.0)
        self.assertGreater(res["w_next"][0], 0.34)
        self.assertEqual(res["retention_violations"], [])
        self.assertAlmostEqual(spearman_transfer(j_hat, j_hat), 1.0, places=5)

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "curr.json"
            CurriculumState(step=1, families=fams, weights=res["w_next"], processed_positions=1000).save(p)
            loaded = CurriculumState.load(p)
            self.assertEqual(loaded.step, 1)


if __name__ == "__main__":
    unittest.main()
