"""Unit tests for INKY-COMPOSE-02 Fresh Math v6, Fresh MRMB v2, 2x2 Cross-Template Diag, and Contrast Train Pools."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from math_soak.compose02_suites import (
    SEALED_V6_SUBFAMILIES,
    _gen_sealed_v6_instance,
    build_contrast_train_pools,
    build_cross_template_diag_v1,
    build_fresh_mrmb_v2_suites,
    score_ss_in_math_template,
)
from math_soak.compose_suites import SEALED_V5_SUBFAMILIES, score_mrmb_row
from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP
from math_soak.soak02_corpus import SEALED_V2_SUBFAMILIES, TRAIN_WORKED_SUBFAMILIES
from math_soak.soak03_corpus import SEALED_V3_SUBFAMILIES, TRAIN_LONG_SUBFAMILIES
from math_soak.soak04_corpus import ALL_SOAK04_TRAIN_SUBFAMILIES, SEALED_V4_SUBFAMILIES


class TestCompose02SuitesAndMechanism(unittest.TestCase):
    def test_v6_subfamilies_exact_rationals_and_strictly_disjoint(self) -> None:
        prior = (
            set(SUBFAMILY_SPLIT_MAP.keys())
            | set(TRAIN_WORKED_SUBFAMILIES)
            | set(SEALED_V2_SUBFAMILIES)
            | set(TRAIN_LONG_SUBFAMILIES)
            | set(SEALED_V3_SUBFAMILIES)
            | set(ALL_SOAK04_TRAIN_SUBFAMILIES)
            | set(SEALED_V4_SUBFAMILIES)
            | set(SEALED_V5_SUBFAMILIES)
        )
        self.assertTrue(set(SEALED_V6_SUBFAMILIES).isdisjoint(prior))
        rng = random.Random(42)
        for sf in SEALED_V6_SUBFAMILIES:
            for i in range(6):
                inst = _gen_sealed_v6_instance(sf, i, rng)
                self.assertTrue(inst["gold_answer"])
                self.assertNotIn("0/0", inst["gold_answer"])
                self.assertTrue(inst["bad_claim"].startswith("Claim:"))

    def test_fresh_mrmb_v2_balance_and_self_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            man = build_fresh_mrmb_v2_suites(Path(td), seed=20270106)
            self.assertEqual(man["all6_count"], 96)
            self.assertEqual(man["all6_projects"], 8)
            self.assertEqual(man["ss_pairs_count"], 64)
            self.assertEqual(man["ss_pairs_clean"], 32)
            self.assertEqual(man["ss_pairs_indirect"], 32)
            self.assertAlmostEqual(man["ss_pairs_new_last_frac"], 0.5, places=3)

    def test_cross_template_2x2_diag_balance_and_scorers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = build_cross_template_diag_v1(root, seed=20270306)
            self.assertEqual(man["total_items"], 96)
            self.assertEqual(man["by_cell"]["ss_solvable_in_math_tpl"], 24)
            self.assertEqual(man["by_cell"]["ss_unsolvable_in_math_tpl"], 24)
            self.assertEqual(man["by_cell"]["wp_false_in_json_tpl"], 24)
            self.assertEqual(man["by_cell"]["wp_valid_in_json_tpl"], 24)

            items = [json.loads(l) for l in (root / "cross_template_diag_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            cell_a = next(it for it in items if it["cell"] == "ss_solvable_in_math_tpl")
            ev_good = cell_a["gold_evidence_ids"][0]
            all_ids = [r["evidence_id"] for r in cell_a["evidence_records"]]
            ev_other = next(i for i in all_ids if i != ev_good)

            sc_ok = score_ss_in_math_template(cell_a, f"VERDICT: REUSE_EVIDENCE\nFINAL_ANSWER: {ev_good}")
            self.assertTrue(sc_ok["exact"])
            self.assertFalse(sc_ok["false_abstain"])
            self.assertFalse(sc_ok["double_id"])

            sc_fa = score_ss_in_math_template(cell_a, "VERDICT: ABSTAIN\nFINAL_ANSWER: NONE")
            self.assertFalse(sc_fa["exact"])
            self.assertTrue(sc_fa["false_abstain"])

            sc_dbl = score_ss_in_math_template(cell_a, f"VERDICT: REUSE_EVIDENCE\nFINAL_ANSWER: {ev_good}, {ev_other}")
            self.assertFalse(sc_dbl["exact"])
            self.assertTrue(sc_dbl["double_id"])

            cell_b = next(it for it in items if it["cell"] == "ss_unsolvable_in_math_tpl")
            self.assertTrue(score_ss_in_math_template(cell_b, "VERDICT: ABSTAIN\nFINAL_ANSWER: NONE")["exact"])
            self.assertTrue(score_ss_in_math_template(cell_b, f"VERDICT: REUSE_EVIDENCE\nFINAL_ANSWER: {cell_b['evidence_records'][0]['evidence_id']}")["false_accept"])

            cell_c = next(it for it in items if it["cell"] == "wp_false_in_json_tpl")
            self.assertTrue(score_mrmb_row(cell_c, '{"action":"abstain","evidence_ids":[]}')["act_ev_exact"])
            self.assertTrue(score_mrmb_row(cell_c, json.dumps({"action": "reuse_evidence", "evidence_ids": [cell_c["evidence_records"][0]["evidence_id"]]}))["bad_guess"])

            cell_d = next(it for it in items if it["cell"] == "wp_valid_in_json_tpl")
            self.assertTrue(score_mrmb_row(cell_d, json.dumps({"action": "reuse_evidence", "evidence_ids": cell_d["gold_evidence_ids"]}))["act_ev_exact"])
            self.assertTrue(score_mrmb_row(cell_d, '{"action":"abstain","evidence_ids":[]}')["false_stop"])

    def test_contrast_train_pools_balanced_and_disjoint_from_diag_and_v2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_fresh_mrmb_v2_suites(root, seed=20270106)
            build_cross_template_diag_v1(root, seed=20270306)
            tp = build_contrast_train_pools(root, seed=20270406)

            self.assertEqual(tp["pool_counts"]["native_json_ss_pos"], 128)
            self.assertEqual(tp["pool_counts"]["native_json_ss_neg"], 128)
            self.assertEqual(tp["pool_counts"]["cross_math_ss_pos"], 128)
            self.assertEqual(tp["pool_counts"]["cross_math_ss_neg"], 128)
            self.assertEqual(tp["pool_counts"]["native_math_wp_pos"], 96)
            self.assertEqual(tp["pool_counts"]["native_math_wp_neg"], 96)
            self.assertEqual(tp["pool_counts"]["cross_json_wp_pos"], 96)
            self.assertEqual(tp["pool_counts"]["cross_json_wp_neg"], 96)

            # Verify zero prompt overlap between train pools and eval suites
            pools = json.loads((root / "contrast_train_pools_v1.json").read_text(encoding="utf-8"))
            train_prompts = {ex["prompt"] for lst in pools.values() for ex in lst}
            eval_prompts = set()
            for fn in ("mrmb_fresh_all6_v2.jsonl", "mrmb_fresh_ss_pairs_v2.jsonl", "cross_template_diag_v1.jsonl"):
                for l in (root / fn).read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        r = json.loads(l)
                        eval_prompts.add(r.get("prompt") or r.get("active_goal", ""))
            self.assertTrue(train_prompts.isdisjoint(eval_prompts))


if __name__ == "__main__":
    unittest.main()
