from __future__ import annotations

import unittest

from eval_decision import compare_frozen_vs_lora, score_predictions


class EvalDecisionTests(unittest.TestCase):
    def test_scores_nats_evidence_wrong_routes_and_matched_coverage_abstention(self) -> None:
        gold = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"]},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"]},
            {"root_id": "r3", "action": "abstain", "evidence_ids": []},
            {"root_id": "r4", "action": "abstain", "evidence_ids": []},
        ]
        # Frozen base routes aggressively (3/4), gets 1 right, 2 wrong routes (wrong ev + false route on abstain)
        frozen = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 6.0, "target_tokens": 10, "route_confidence": 0.9},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2"], "nll_nats": 10.0, "target_tokens": 10, "route_confidence": 0.7},
            {"root_id": "r3", "action": "route", "evidence_ids": ["e9"], "nll_nats": 12.0, "target_tokens": 10, "route_confidence": 0.6},
            {"root_id": "r4", "action": "abstain", "evidence_ids": [], "nll_nats": 8.0, "target_tokens": 10, "route_confidence": 0.2},
        ]
        # LoRA routes conservatively (2/4), gets 2/2 evidence right, 0 wrong routes, 2/2 abstentions right
        lora = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 3.0, "target_tokens": 10, "route_confidence": 0.95},
            {"root_id": "r2", "action": "route", "evidence_ids": ["e2", "e3"], "nll_nats": 4.0, "target_tokens": 10, "route_confidence": 0.90},
            {"root_id": "r3", "action": "abstain", "evidence_ids": [], "nll_nats": 3.0, "target_tokens": 10, "route_confidence": 0.15},
            {"root_id": "r4", "action": "abstain", "evidence_ids": [], "nll_nats": 2.0, "target_tokens": 10, "route_confidence": 0.10},
        ]

        f_res = score_predictions(gold, frozen)
        self.assertAlmostEqual(f_res["held_out_next_decision_nats"], 0.9)
        self.assertAlmostEqual(f_res["correct_evidence_selection_rate"], 0.5)
        self.assertAlmostEqual(f_res["wrong_route_rate"], 0.5)
        self.assertAlmostEqual(f_res["route_coverage"], 0.75)

        cmp = compare_frozen_vs_lora(gold, frozen, lora)
        self.assertEqual(cmp["matched_coverage"]["matched_route_count"], 2)
        self.assertAlmostEqual(cmp["matched_coverage"]["deltas"]["next_decision_nats"], -0.6)
        self.assertAlmostEqual(cmp["matched_coverage"]["frozen"]["actual_coverage"], 0.5)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["actual_coverage"], 0.5)
        # Even at matched coverage (top-2 routed), frozen misses r2 evidence while LoRA gets both right
        self.assertAlmostEqual(cmp["matched_coverage"]["frozen"]["correct_evidence_selection_rate"], 0.5)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["correct_evidence_selection_rate"], 1.0)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["wrong_route_rate"], 0.0)
        self.assertAlmostEqual(cmp["matched_coverage"]["lora"]["abstention_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
