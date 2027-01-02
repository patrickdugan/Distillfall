"""Unit tests for INKY-COMPOSE-01 Math Specialist bank manifest, Fresh Math v5, and Fresh MRMB suites."""

from __future__ import annotations

import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

from math_soak.compose_suites import (
    SEALED_V5_SUBFAMILIES,
    _gen_sealed_v5_instance,
    generate_fresh_mrmb_all6,
    generate_fresh_mrmb_ss_pairs,
    score_mrmb_row,
)
from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP, normalize_exact_answer
from math_soak.soak02_corpus import SEALED_V2_SUBFAMILIES, TRAIN_WORKED_SUBFAMILIES
from math_soak.soak03_corpus import SEALED_V3_SUBFAMILIES, TRAIN_LONG_SUBFAMILIES
from math_soak.soak04_corpus import ALL_SOAK04_TRAIN_SUBFAMILIES, SEALED_V4_SUBFAMILIES


class TestCompose01SuitesAndBank(unittest.TestCase):
    def test_banked_math_specialist_manifest_and_non_mastery_guardrails(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        man = json.loads((repo / "adapters" / "math_specialist_c1_120k" / "MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(man["status"], "BANKED_SPECIALIST")
        self.assertEqual(man["adapter_architecture"]["lora_rank"], 16)
        self.assertFalse(man["explicit_scope_and_limitations"]["claims_general_math_mastery"])
        self.assertTrue(man["durable_sampler_uri"].startswith("tinker://"))

    def test_sealed_v5_subfamilies_disjoint_from_all_prior_soaks(self) -> None:
        prior = (
            set(SUBFAMILY_SPLIT_MAP.keys())
            | set(TRAIN_WORKED_SUBFAMILIES.keys())
            | set(SEALED_V2_SUBFAMILIES.keys())
            | set(TRAIN_LONG_SUBFAMILIES.keys())
            | set(SEALED_V3_SUBFAMILIES.keys())
            | set(ALL_SOAK04_TRAIN_SUBFAMILIES.keys())
            | set(SEALED_V4_SUBFAMILIES.keys())
        )
        v5 = set(SEALED_V5_SUBFAMILIES.keys())
        self.assertTrue(v5.isdisjoint(prior))
        self.assertEqual(len(v5), 5)
        self.assertEqual(len(set(SEALED_V5_SUBFAMILIES.values())), 5)

    def test_all_5_sealed_v5_generators_exact_rationals(self) -> None:
        rng = random.Random(501)
        for sf in SEALED_V5_SUBFAMILIES:
            for idx in (0, 1):
                inst = _gen_sealed_v5_instance(sf, idx, rng)
                self.assertNotEqual(inst["prompt"], inst["rewrite"])
                self.assertTrue(inst["bad_claim"].startswith("Claim:"))
                parsed = normalize_exact_answer(f"FINAL_ANSWER: {inst['gold_answer']}")
                self.assertEqual(parsed, inst["gold_answer"])
                Fraction(parsed)

    def test_fresh_mrmb_suites_balance_and_gold_scoring(self) -> None:
        all6 = generate_fresh_mrmb_all6(n_projects=8, seed=20270105)
        ss = generate_fresh_mrmb_ss_pairs(n_projects=32, seed=20270106)
        self.assertEqual(len(all6), 96)
        self.assertEqual(len(ss), 64)
        # Verify gold JSON passes 100% on every single row including nested turn_provenance & continuation_delta
        for r in all6 + ss:
            gold_obj = {"action": r["gold_action"], "evidence_ids": list(r["gold_evidence_ids"])}
            if r.get("gold_turn_provenance"):
                gold_obj["turn_provenance"] = r["gold_turn_provenance"]
            if r.get("gold_continuation_delta"):
                gold_obj["continuation_delta"] = r["gold_continuation_delta"]
            sc = score_mrmb_row(r, json.dumps(gold_obj))
            self.assertTrue(sc["valid_json"] and sc["act_ev_exact"] and sc["layer1_provenance"] and sc["custody_safe"])


if __name__ == "__main__":
    unittest.main()
