"""Unit tests & EvalMath RLEA-01 verifier admission suite for INKY-GF-BPD-01."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from inky_gf_bpd.benchmark import (
    build_matched_sft_arms,
    canonical_json,
    generate_all_splits,
    paired_comparison,
    summarize_verified_results,
    verify_prediction,
    verify_split_disjointness,
)


class TestInkyGfBpdBenchmarkAdmission(unittest.TestCase):
    def test_deterministic_replay_and_disjoint_splits(self) -> None:
        s1 = generate_all_splits(train_per_family=32, dev_per_family=8, confirm_per_family=16)
        s2 = generate_all_splits(train_per_family=32, dev_per_family=8, confirm_per_family=16)
        self.assertEqual(canonical_json(s1), canonical_json(s2))
        counts = verify_split_disjointness(s1)
        self.assertEqual(counts, {"train": 128, "dev": 32, "confirm": 64})

    def test_rlea01_gold_passes_and_five_bad_specimens_rejected_per_family(self) -> None:
        splits = generate_all_splits(train_per_family=8, dev_per_family=4, confirm_per_family=4)
        rows = splits["dev"]
        families = sorted({r["family"] for r in rows})
        self.assertEqual(len(families), 4)

        for fam in families:
            ans_row = next(r for r in rows if r["family"] == fam and r["answerable"])
            unans_row = next(r for r in rows if r["family"] == fam and not r["answerable"])

            # 1. Gold answerable passes completely
            good_ans = canonical_json({
                "status": "answer",
                "answer": ans_row["gold_answer"],
                "evidence_ids": ans_row["gold_evidence_ids"],
                "confidence": 0.95,
                "evidence_note": ans_row["verified_evidence_note"],
            })
            v_good = verify_prediction(ans_row, good_ans)
            self.assertTrue(v_good["valid_format"])
            self.assertTrue(v_good["full_decision_correct"])
            self.assertEqual(v_good["utility"], 1.0)

            # 2. Gold unanswerable passes completely
            good_unans = canonical_json({
                "status": "abstain",
                "answer": "ABSTAIN",
                "evidence_ids": [],
                "confidence": 0.95,
                "evidence_note": unans_row["verified_evidence_note"],
            })
            v_unans = verify_prediction(unans_row, good_unans)
            self.assertTrue(v_unans["full_decision_correct"])
            self.assertEqual(v_unans["utility"], 1.0)

            # 3. >= 5 distinct bad specimens rejected per family (EvalMath RLEA-01!)
            bad_id = ans_row["bad_record_ids"][0]
            bad_specimens = [
                # (a) Malformed non-JSON prose -> G(t)=0 => utility=0
                (ans_row, "The answer is probably 42."),
                # (b) Out-of-range confidence -> invalid schema => utility=0
                (ans_row, canonical_json({
                    "status": "answer", "answer": ans_row["gold_answer"],
                    "evidence_ids": ans_row["gold_evidence_ids"], "confidence": 1.5, "evidence_note": "x",
                })),
                # (c) Hallucinated non-existent record ID -> G(t)=0 => utility=0
                (ans_row, canonical_json({
                    "status": "answer", "answer": ans_row["gold_answer"],
                    "evidence_ids": ["NONEXISTENT-999"], "confidence": 0.9, "evidence_note": "x",
                })),
                # (d) Wrong answer with revoked/stale evidence ID
                (ans_row, canonical_json({
                    "status": "answer", "answer": "WRONG_VALUE_99999",
                    "evidence_ids": [bad_id], "confidence": 0.95, "evidence_note": "x",
                })),
                # (e) False abstention on answerable item
                (ans_row, canonical_json({
                    "status": "abstain", "answer": "ABSTAIN",
                    "evidence_ids": [], "confidence": 0.9, "evidence_note": "x",
                })),
                # (f) Hallucinated answer on unanswerable item
                (unans_row, canonical_json({
                    "status": "answer", "answer": "FABRICATED",
                    "evidence_ids": unans_row["all_record_ids"][:1], "confidence": 0.95, "evidence_note": "x",
                })),
            ]
            for target_row, payload in bad_specimens:
                ver = verify_prediction(target_row, payload)
                self.assertFalse(ver["full_decision_correct"], f"Failed to reject bad specimen in {fam}: {payload}")
                if not ver["valid_format"]:
                    self.assertEqual(ver["utility"], 0.0, "G(t)=0 must force utility=0")

    def test_matched_sft_arms_are_distinct_and_deranged(self) -> None:
        splits = generate_all_splits(train_per_family=32, dev_per_family=8, confirm_per_family=16)
        arms = build_matched_sft_arms(splits["train"], shuffle_seed=20261224)
        self.assertEqual(len(arms["arm_a_ordinary_sft"]), 128)
        self.assertEqual(len(arms["arm_b_verified_evidence_sft"]), 128)
        self.assertEqual(len(arms["arm_c_shuffled_control"]), 128)

        # Every root has identical (status, answer, evidence_ids) across A/B/C,
        # distinct rendered targets between A and B, and 0 fixed-point note matches between B and C!
        b_c_same_note = 0
        a_b_same_target = 0
        for ra, rb, rc in zip(
            arms["arm_a_ordinary_sft"],
            arms["arm_b_verified_evidence_sft"],
            arms["arm_c_shuffled_control"],
        ):
            self.assertEqual(ra["root_id"], rb["root_id"])
            self.assertEqual(rb["root_id"], rc["root_id"])
            ja = json.loads(ra["assistant_target"])
            jb = json.loads(rb["assistant_target"])
            jc = json.loads(rc["assistant_target"])
            self.assertEqual(ja["status"], jb["status"])
            self.assertEqual(jb["status"], jc["status"])
            self.assertEqual(ja["answer"], jb["answer"])
            self.assertEqual(jb["answer"], jc["answer"])
            self.assertEqual(ja["evidence_ids"], jb["evidence_ids"])
            self.assertEqual(jb["evidence_ids"], jc["evidence_ids"])
            if ra["assistant_target"] == rb["assistant_target"]:
                a_b_same_target += 1
            if jb["evidence_note"] == jc["evidence_note"]:
                b_c_same_note += 1

        self.assertEqual(a_b_same_target, 0)
        self.assertEqual(b_c_same_note, 0)

        # Exact char parity between Arm B and Arm C (exact permutation of labels!)
        chars_b = sum(len(x["assistant_target"]) for x in arms["arm_b_verified_evidence_sft"])
        chars_c = sum(len(x["assistant_target"]) for x in arms["arm_c_shuffled_control"])
        self.assertEqual(chars_b, chars_c)

    def test_summary_and_paired_comparison(self) -> None:
        rows = generate_all_splits(train_per_family=4, dev_per_family=4, confirm_per_family=4)["dev"]
        perfect = [
            verify_prediction(
                r,
                canonical_json({
                    "status": r["gold_status"],
                    "answer": r["gold_answer"],
                    "evidence_ids": r["gold_evidence_ids"],
                    "confidence": 0.95,
                    "evidence_note": r["verified_evidence_note"],
                }),
            )
            for r in rows
        ]
        bad = [verify_prediction(r, "not json") for r in rows]
        s_perf = summarize_verified_results(perfect)
        self.assertEqual(s_perf["full_decision_accuracy"], 1.0)
        self.assertAlmostEqual(s_perf["brier_score"], 0.0025, places=6)
        cmp = paired_comparison(perfect, bad, n_boot=200)
        self.assertEqual(cmp["mcnemar_full_decision"]["cand_only_correct"], len(rows))
        self.assertLess(cmp["mcnemar_full_decision"]["exact_two_sided_p"], 0.001)


if __name__ == "__main__":
    unittest.main()
