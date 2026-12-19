from __future__ import annotations

import unittest

from eval_decision import (
    compare_frozen_vs_lora,
    evaluate_at_coverage,
    score_predictions,
    target_alignment_sha256,
)


def _gold() -> list[dict]:
    return [
        {"root_id": "r1", "family_id": "fam_a", "action": "route", "evidence_ids": ["e1"]},
        {"root_id": "r2", "family_id": "fam_a", "action": "route", "evidence_ids": ["e2", "e3"]},
        {"root_id": "r3", "family_id": "fam_b", "action": "abstain", "evidence_ids": []},
        {"root_id": "r4", "family_id": "fam_b", "action": "abstain", "evidence_ids": []},
    ]


class EvalDecisionTests(unittest.TestCase):
    def test_scores_nats_evidence_wrong_routes_and_matched_coverage_abstention(self) -> None:
        gold = _gold()
        toks = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        mask = [1] * 10

        frozen = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 6.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.9},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2"], "nll_nats": 10.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.7},
            {"root_id": "r3", "action": "route", "evidence_ids": ["e9"], "nll_nats": 12.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.6},
            {"root_id": "r4", "action": "abstain", "evidence_ids": [], "nll_nats": 8.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.2},
        ]
        lora = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 3.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.95},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "nll_nats": 4.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.90},
            {"root_id": "r3", "action": "abstain", "evidence_ids": [], "nll_nats": 3.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.15},
            {"root_id": "r4", "action": "abstain", "evidence_ids": [], "nll_nats": 2.0, "target_tokens": 10, "target_token_ids": toks, "target_mask": mask, "route_confidence": 0.10},
        ]

        f_res = score_predictions(gold, frozen)
        self.assertTrue(f_res["nats_complete"])
        self.assertAlmostEqual(f_res["held_out_next_decision_nats"], 0.9)
        self.assertAlmostEqual(f_res["correct_evidence_selection_rate"], 0.5)
        self.assertAlmostEqual(f_res["wrong_route_rate"], 0.5)
        self.assertAlmostEqual(f_res["route_coverage"], 0.75)

        cmp = compare_frozen_vs_lora(gold, frozen, lora)
        self.assertTrue(cmp["paired_nats"]["eligible"])
        self.assertEqual(cmp["matched_coverage"]["matched_route_count"], 2)
        self.assertEqual(cmp["matched_coverage"]["frozen_actual_routed_count"], 2)
        self.assertEqual(cmp["matched_coverage"]["lora_actual_routed_count"], 2)
        self.assertAlmostEqual(cmp["matched_coverage"]["deltas"]["next_decision_nats"], -0.6)
        self.assertAlmostEqual(cmp["matched_coverage"]["frozen"]["actual_coverage"], 0.5)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["actual_coverage"], 0.5)
        self.assertAlmostEqual(cmp["matched_coverage"]["frozen"]["correct_evidence_selection_rate"], 0.5)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["correct_evidence_selection_rate"], 1.0)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["wrong_route_rate"], 0.0)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["abstention_f1"], 1.0)
        self.assertIn("fam_a", cmp["by_family"])
        self.assertIn("fam_b", cmp["by_family"])

    def test_high_confidence_abstention_and_malformed_cannot_consume_route_slot(self) -> None:
        gold = _gold()
        preds = [
            # Valid routes with lower numeric confidence than an abstain and malformed prediction
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "route_confidence": 0.40},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "route_confidence": 0.30},
            # High-confidence abstention must NOT consume a routing slot
            {"root_id": "r3", "action": "abstain", "evidence_ids": [], "route_confidence": 0.99},
            # Malformed prediction with huge confidence must NOT consume a routing slot
            {"root_id": "r4", "action": "route", "evidence_ids": [], "route_confidence": 1.00},
        ]
        scored = score_predictions(gold, preds)
        matched = evaluate_at_coverage(scored, target_route_count=2)
        self.assertEqual(matched["available_valid_routes"], 2)
        self.assertEqual(matched["actual_routed_count"], 2)
        self.assertAlmostEqual(matched["actual_coverage"], 0.5)
        self.assertAlmostEqual(matched["correct_evidence_selection_rate"], 1.0)
        self.assertAlmostEqual(matched["wrong_route_rate"], 0.0)
        # r4 was malformed (not credited as a clean abstention TP)
        self.assertAlmostEqual(matched["format_error_rate"], 0.25)

    def test_missing_score_blocks_paired_nats_and_never_silently_drops(self) -> None:
        gold = _gold()
        toks = [1, 2, 3, 4]
        sha = target_alignment_sha256(toks)
        frozen = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha},
            {"root_id": "r3", "action": "abstain", "evidence_ids": [], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha},
            # Missing nll_nats on r4!
            {"root_id": "r4", "action": "abstain", "evidence_ids": []},
        ]
        lora = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 1.0, "target_tokens": 4, "target_tokens_sha256": sha},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "nll_nats": 1.0, "target_tokens": 4, "target_tokens_sha256": sha},
            {"root_id": "r3", "action": "abstain", "evidence_ids": [], "nll_nats": 1.0, "target_tokens": 4, "target_tokens_sha256": sha},
            {"root_id": "r4", "action": "abstain", "evidence_ids": [], "nll_nats": 1.0, "target_tokens": 4, "target_tokens_sha256": sha},
        ]
        f_res = score_predictions(gold, frozen)
        self.assertFalse(f_res["nats_complete"])
        self.assertEqual(f_res["missing_nats_roots"], ["r4"])
        self.assertIsNone(f_res["held_out_next_decision_nats"])

        cmp = compare_frozen_vs_lora(gold, frozen, lora)
        self.assertFalse(cmp["paired_nats"]["eligible"])
        self.assertEqual(cmp["paired_nats"]["reason"], "missing_nats_score")
        self.assertIsNone(cmp["paired_nats"]["delta_nats"])
        self.assertIsNone(cmp["matched_coverage"]["deltas"]["next_decision_nats"])

    def test_mismatched_target_token_ids_or_mask_blocks_paired_nats_delta(self) -> None:
        gold = _gold()[:2]
        frozen = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 2.0, "target_tokens": 2, "target_token_ids": [1, 2], "target_mask": [1, 1]},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "nll_nats": 2.0, "target_tokens": 2, "target_token_ids": [3, 4], "target_mask": [1, 1]},
        ]
        lora = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 1.0, "target_tokens": 2, "target_token_ids": [1, 2], "target_mask": [1, 1]},
            # Different token IDs on r2!
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "nll_nats": 1.0, "target_tokens": 2, "target_token_ids": [3, 99], "target_mask": [1, 1]},
        ]
        cmp = compare_frozen_vs_lora(gold, frozen, lora)
        self.assertFalse(cmp["paired_nats"]["eligible"])
        self.assertEqual(cmp["paired_nats"]["reason"], "target_token_ids_or_mask_mismatch")
        self.assertEqual(cmp["paired_nats"]["mismatched_roots"], ["r2"])
        self.assertIsNone(cmp["paired_nats"]["delta_nats"])

    def test_duplicate_and_unexpected_roots_rejected(self) -> None:
        gold = _gold()[:2]
        dup_gold = gold + [gold[0]]
        with self.assertRaisesRegex(ValueError, "duplicate root_id in gold_rows"):
            score_predictions(dup_gold, [])

        dup_preds = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"]},
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"]},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate root_id in pred_rows"):
            score_predictions(gold, dup_preds)

        unexpected_preds = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"]},
            {"root_id": "r_extra", "action": "route", "evidence_ids": ["e1"]},
        ]
        with self.assertRaisesRegex(ValueError, "unexpected root_id in pred_rows"):
            score_predictions(gold, unexpected_preds)


if __name__ == "__main__":
    unittest.main()
