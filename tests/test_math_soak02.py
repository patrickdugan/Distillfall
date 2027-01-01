"""Unit tests for INKY-MATH-SOAK-02 targeted replay generators, disjointness, and Fresh Sealed v2."""

from __future__ import annotations

import random
import unittest
from fractions import Fraction

from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP, normalize_exact_answer
from math_soak.soak02_corpus import (
    SEALED_V2_SUBFAMILIES,
    TRAIN_WORKED_SUBFAMILIES,
    _gen_sealed_v2_instance,
    generate_train_worked_arithmetic_pair,
)


class TestSoak02GeneratorsAndDisjointness(unittest.TestCase):
    def test_train_worked_and_sealed_v2_subfamilies_disjoint_from_v1(self) -> None:
        v1_sfs = set(SUBFAMILY_SPLIT_MAP.keys())
        train_wk = set(TRAIN_WORKED_SUBFAMILIES.keys())
        v2_sfs = set(SEALED_V2_SUBFAMILIES.keys())
        self.assertTrue(train_wk.isdisjoint(v1_sfs))
        self.assertTrue(v2_sfs.isdisjoint(v1_sfs))
        self.assertTrue(train_wk.isdisjoint(v2_sfs))
        self.assertEqual(len(set(TRAIN_WORKED_SUBFAMILIES.values())), 5)
        self.assertEqual(len(set(SEALED_V2_SUBFAMILIES.values())), 5)

    def test_all_15_train_worked_generators_have_exact_stepwise_answers(self) -> None:
        rng = random.Random(42)
        for sf in TRAIN_WORKED_SUBFAMILIES:
            rows = generate_train_worked_arithmetic_pair(sf, 0, rng)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["gold_answer"], rows[1]["gold_answer"])
            for r in rows:
                asst = r["messages"][-1]["content"]
                self.assertIn("Step 1", asst)
                self.assertIn("FINAL_ANSWER:", asst)
                parsed = normalize_exact_answer(asst)
                self.assertEqual(parsed, r["gold_answer"], f"Mismatch on {sf}: {parsed} != {r['gold_answer']}")
                # Verify Fraction round-trip validity
                Fraction(parsed)

    def test_all_5_sealed_v2_generators_produce_valid_exact_rationals(self) -> None:
        rng = random.Random(99)
        for sf in SEALED_V2_SUBFAMILIES:
            inst = _gen_sealed_v2_instance(sf, 0, rng)
            self.assertNotEqual(inst["prompt"], inst["rewrite"])
            self.assertTrue(inst["bad_claim"].startswith("Claim:"))
            parsed = normalize_exact_answer(f"FINAL_ANSWER: {inst['gold_answer']}")
            self.assertEqual(parsed, inst["gold_answer"])
            Fraction(parsed)


if __name__ == "__main__":
    unittest.main()
