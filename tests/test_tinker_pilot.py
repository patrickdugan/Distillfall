from __future__ import annotations

import unittest

from eval_decision import compare_frozen_vs_lora, target_alignment_sha256
from tinker_pilot import (
    FREE_MODEL,
    check_audit_gate,
    deterministic_minibatches,
    extract_decision_json,
)


class TinkerPilotUnitTests(unittest.TestCase):
    def test_free_model_constant_pinned(self) -> None:
        self.assertEqual(FREE_MODEL, "thinkingmachines/Inkling-2-Mini:peft:65536:free")

    def test_extract_decision_json_handles_thinking_and_invalid_outputs(self) -> None:
        raw_ok = (
            '<|message_model|><|content_thinking|>checking rev 21<|end_message|>'
            '<|message_model|><|content_text|>{"action":"route","evidence_ids":["r2","r1"],"reason":"ok"}'
            '<|end_message|><|content_model_end_sampling|>'
        )
        p = extract_decision_json(raw_ok)
        self.assertTrue(p["valid"])
        self.assertEqual(p["action"], "route")
        self.assertEqual(p["evidence_ids"], ["r1", "r2"])
        self.assertGreater(p["thinking_chars"], 0)

        raw_bad = '<|message_model|><|content_text|>{"action":"abstain","evidence_ids":["r1"]}<|end_message|>'
        p_bad = extract_decision_json(raw_bad)
        self.assertFalse(p_bad["valid"])
        self.assertEqual(p_bad["parse_status"], "action_evidence_mismatch")

        raw_empty = '<|message_model|><|content_thinking|>still thinking...'
        p_empty = extract_decision_json(raw_empty)
        self.assertFalse(p_empty["valid"])

    def test_deterministic_minibatches_reproducible(self) -> None:
        rows = [{"root_id": f"r{i}"} for i in range(24)]
        b1 = deterministic_minibatches(rows, minibatch_size=12, seed=20261219)
        b2 = deterministic_minibatches(rows, minibatch_size=12, seed=20261219)
        self.assertEqual(b1, b2)
        self.assertEqual([len(b) for b in b1], [12, 12])

    def test_audit_gate_requires_nats_gain_and_no_matched_coverage_regression(self) -> None:
        gold = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"]},
            {"root_id": "r2", "action": "abstain", "evidence_ids": []},
        ]
        sha = target_alignment_sha256([1, 2, 3, 4])
        frozen = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 4.0, "target_tokens": 4, "target_tokens_sha256": sha, "route_confidence": -0.2},
            {"root_id": "r2", "action": "abstain", "evidence_ids": [], "nll_nats": 4.0, "target_tokens": 4, "target_tokens_sha256": sha, "route_confidence": -0.5},
        ]
        good_lora = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e1"], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha, "route_confidence": -0.1},
            {"root_id": "r2", "action": "abstain", "evidence_ids": [], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha, "route_confidence": -0.6},
        ]
        passed, details = check_audit_gate(compare_frozen_vs_lora(gold, frozen, good_lora))
        self.assertTrue(passed)
        self.assertTrue(details["nats_improved"])

        # Nats improved, but exact evidence regressed at matched coverage -> gate MUST FAIL
        bad_ev_lora = [
            {"root_id": "r1", "action": "route", "evidence_ids": ["e_wrong"], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha, "route_confidence": -0.1},
            {"root_id": "r2", "action": "abstain", "evidence_ids": [], "nll_nats": 2.0, "target_tokens": 4, "target_tokens_sha256": sha, "route_confidence": -0.6},
        ]
        passed2, details2 = check_audit_gate(compare_frozen_vs_lora(gold, frozen, bad_ev_lora))
        self.assertFalse(passed2)
        self.assertFalse(details2["exact_evidence_not_worse_at_matched_coverage"])


if __name__ == "__main__":
    unittest.main()
