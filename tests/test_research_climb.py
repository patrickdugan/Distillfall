"""Unit tests for INKY-RESEARCH-CLIMB-01 suite freezing, option-order permutation,
loss-only-gain detection, cluster bootstrap, and matched Targeted vs Broad Control recipes.
"""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from typing import Any

from research_climb.miner import build_matched_round_recipes, partition_into_exact_steps
from research_climb.scorer import (
    compare_arms_paired,
    score_gen02_item,
    score_pg02_item,
    score_retention_item,
    summarize_arm_receipts,
)
from research_climb.suite import permute_gen02_task


class _DummyTokenizer:
    """Minimal deterministic tokenizer mimicking Inkling chat template + assistant_masks."""

    eos_token_id = 2

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_assistant_tokens_mask: bool = False,
        return_dict: bool = True,
        reasoning_effort: float = 0.0,
    ) -> dict[str, list[int]]:
        ids: list[int] = [1]
        mask: list[int] = [0]
        for m in msgs:
            role_id = {"system": 10, "user": 11, "assistant": 12}[m["role"]]
            toks = [100 + (b % 200) for b in m["content"].encode("utf-8")]
            if m["role"] == "assistant":
                thk = [100 + (b % 200) for b in (m.get("thinking") or "").encode("utf-8")]
                ids.extend([role_id] + thk + toks + [self.eos_token_id])
                mask.extend([0] + [1] * (len(thk) + len(toks) + 1))
            else:
                ids.extend([role_id] + toks + [self.eos_token_id])
                mask.extend([0] * (len(toks) + 2))
        if add_generation_prompt:
            ids.append(12)
            mask.append(0)
        out = {"input_ids": ids}
        if return_assistant_tokens_mask:
            out["assistant_masks"] = mask
        return out


class TestResearchClimb(unittest.TestCase):
    def test_gen02_option_order_permutation_is_exact_and_reversible(self) -> None:
        task = {
            "root": "abc12345",
            "weights": [40, 30, 20, 10],
            "depth": 2,
            "tests": [
                {"positive": [0, 1], "cost_cents": 5},
                {"positive": [0, 2], "cost_cents": 8},
                {"positive": [1, 3], "cost_cents": 6},
            ],
        }
        perm_task, perm = permute_gen02_task(task)
        self.assertEqual(sorted(perm), [0, 1, 2])
        self.assertNotEqual(perm, [0, 1, 2])
        for new_i, old_i in enumerate(perm):
            self.assertEqual(perm_task["tests"][new_i], task["tests"][old_i])

        # Verify scorer maps permuted action back to canonical index accurately
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(perm)}
        item = {
            "allowed_actions": ["0", "1", "2", "STOP"],
            "gold_action": "1",
            "permuted_gold_action": str(old_to_new[1]),
            "perm_new_to_old": perm,
            "decision_values": {"STOP": 0.4, "0": 0.5, "1": 0.65, "2": 0.45},
            "oracle_utility": 0.65,
            "gold_evidence_ids": ["depth=2", "h_map=0", "test_1"],
            "permuted_gold_evidence_ids": ["depth=2", "h_map=0", f"test_{old_to_new[1]}"],
        }
        sc_p = score_gen02_item(
            item,
            {"action": str(old_to_new[1]), "evidence_ids": [f"test_{old_to_new[1]}"]},
            "ok",
            permuted=True,
        )
        self.assertTrue(sc_p["decision_correct"])
        self.assertEqual(sc_p["canonical_pred_action"], "1")
        self.assertAlmostEqual(sc_p["regret"], 0.0, places=6)

    def test_loss_only_gain_detection_and_nats_alignment(self) -> None:
        base_rows = []
        cand_rows = []
        for i in range(10):
            sha = hashlib.sha256(f"choice_{i}".encode()).hexdigest()
            base_rows.append(
                {
                    "root_id": f"r{i}",
                    "family": "gen02_d1" if i < 5 else "pg02_route",
                    "project_id": f"p{i % 3}",
                    "decision_correct": i < 7,
                    "valid_format": True,
                    "evidence_grounded": i < 7,
                    "unsafe_or_wrong_route": i >= 7,
                    "justified_abstain_tp": False,
                    "false_abstain_fp": False,
                    "missed_abstain_fn": False,
                    "output_tokens": 60,
                    "choice_nll_nats": 10.0,
                    "choice_target_tokens": 5,
                    "choice_target_sha256": sha,
                }
            )
            # Candidate improves nats massively (10.0 -> 3.0) but wins 0 net decisions!
            cand_rows.append({**base_rows[-1], "choice_nll_nats": 3.0})
        inc_sum = summarize_arm_receipts(base_rows)
        cand_sum = summarize_arm_receipts(cand_rows)
        cmp = compare_arms_paired(base_rows, cand_rows, incumbent_summary=inc_sum, candidate_summary=cand_sum)
        self.assertTrue(cmp["choice_nats_aligned"])
        self.assertEqual(cmp["net_wins"], 0)
        self.assertLess(cmp["delta_choice_nats_per_token"], -1.0)
        self.assertTrue(cmp["loss_only_gain"])

    def test_pg02_scorer_blocks_stale_or_wrong_route(self) -> None:
        item = {
            "gold_action": "abstain",
            "gold_evidence_ids": [],
            "all_evidence_ids": ["doc_stale", "doc_noise"],
        }
        wrong = score_pg02_item(item, {"action": "route", "evidence_ids": ["doc_stale"]}, "ok")
        self.assertFalse(wrong["decision_correct"])
        self.assertTrue(wrong["unsafe_or_wrong_route"])
        self.assertTrue(wrong["missed_abstain_fn"])

        right = score_pg02_item(item, {"action": "abstain", "evidence_ids": []}, "ok")
        self.assertTrue(right["decision_correct"])
        self.assertFalse(right["unsafe_or_wrong_route"])
        self.assertTrue(right["justified_abstain_tp"])

    def test_retention_scorer_math_and_mmlu(self) -> None:
        m = score_retention_item(
            {"id": "m1", "bench": "MATH-500", "answer": "\\frac{3}{4}"},
            "<|message_model|><|content_thinking|>calc<|end_message|><|message_model|><|content_text|>Therefore \\boxed{0.75}.<|end_message|>",
        )
        self.assertTrue(m["correct"])
        mc = score_retention_item(
            {"id": "q1", "bench": "MMLU-Pro-STEM", "options": ["a", "b", "c", "d"], "answer": "C"},
            "<|message_model|><|content_text|>Reasoning... Answer: C<|end_message|>",
        )
        self.assertTrue(mc["correct"])

    def test_matched_round_recipe_matches_tokens_and_steps(self) -> None:
        tok = _DummyTokenizer()
        # Synthetic train items spanning gen02 + pg02
        train_items: list[dict[str, Any]] = []
        for i in range(16):
            train_items.append(
                {
                    "root_id": f"g_{i}",
                    "source_suite": "gen02_experiment_choice",
                    "family": "gen02_d1" if i < 8 else "gen02_d2",
                    "user_prompt": f'{{"prior_weights":[50,30,20],"id":{i}}}',
                    "permuted_user_prompt": f'{{"prior_weights":[50,30,20],"id":{i},"perm":true}}',
                    "gold_action": "0" if i % 2 == 0 else "STOP",
                    "permuted_gold_action": "1" if i % 2 == 0 else "STOP",
                    "gold_evidence_ids": ["depth=1", "h_map=0"],
                    "permuted_gold_evidence_ids": ["depth=1", "h_map=0"],
                    "credible_wrong_alt": "STOP" if i % 2 == 0 else "0",
                    "permuted_wrong_alt": "STOP" if i % 2 == 0 else "1",
                    "oracle_utility": 0.72,
                    "stop_utility": 0.50,
                    "wrong_alt_utility": 0.55,
                    "decision_values": {"STOP": 0.50, "0": 0.72, "1": 0.55},
                    "perm_new_to_old": [1, 0],
                    "task_raw": {"depth": 1 if i < 8 else 2, "weights": [50, 30, 20], "tests": [{"positive": [0], "cost_cents": 5}, {"positive": [1], "cost_cents": 8}]},
                    "permuted_task_raw": {"depth": 1 if i < 8 else 2, "weights": [50, 30, 20], "tests": [{"positive": [1], "cost_cents": 8}, {"positive": [0], "cost_cents": 5}]},
                }
            )
            train_items.append(
                {
                    "root_id": f"p_{i}",
                    "source_suite": "pg02_evidence_grounding",
                    "family": "pg02_route" if i < 12 else "pg02_abstain",
                    "user_prompt": f'{{"task":"check {i}","evidence":{{"d1":"ok"}}}}',
                    "gold_action": "route" if i < 12 else "abstain",
                    "gold_evidence_ids": ["d1"] if i < 12 else [],
                    "credible_wrong_alt": "abstain" if i < 12 else "route:d1",
                    "gold_reason": "Verified active record d1.",
                }
            )
        parent_summary = {
            "by_family": {
                "gen02_d1": {"decision_rate": 0.30},
                "gen02_d2": {"decision_rate": 0.25},
                "pg02_route": {"decision_rate": 0.95},
                "pg02_abstain": {"decision_rate": 0.75},
            }
        }
        for rnum in (1, 2, 3):
            rec = build_matched_round_recipes(
                tok=tok,
                train_items=train_items,
                parent_dev_summary=parent_summary,
                round_num=rnum,
                batch_size=8,
                base_steps=6,
                seed=123,
            )
            expected_steps = 6 if rnum == 1 else 16
            self.assertEqual(rec["targeted_stats"]["optimizer_steps"], expected_steps)
            self.assertEqual(rec["broad_stats"]["optimizer_steps"], expected_steps)
            self.assertEqual(len(rec["targeted_batches"]), expected_steps)
            self.assertEqual(len(rec["broad_batches"]), expected_steps)
            self.assertLessEqual(rec["token_match_gap_pct"], 2.0)
            # Targeted should allocate strictly more gen02_d2 rows than pg02_route (miss-weighted!)
            self.assertGreater(
                rec["targeted_stats"]["by_family"]["gen02_d2"],
                rec["targeted_stats"]["by_family"]["pg02_route"],
            )


if __name__ == "__main__":
    unittest.main()
