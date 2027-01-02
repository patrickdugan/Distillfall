"""Unit tests for INKY-MATH-SOAK-03 generators, disjointness, and length-matched control."""

from __future__ import annotations

import random
import re
import unittest
from fractions import Fraction

from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP, normalize_exact_answer
from math_soak.soak02_corpus import SEALED_V2_SUBFAMILIES, TRAIN_WORKED_SUBFAMILIES
from math_soak.soak03_corpus import (
    SEALED_V3_SUBFAMILIES,
    TRAIN_LONG_SUBFAMILIES,
    _NON_COMPUTATIONAL_SENTENCES,
    _gen_sealed_v3_instance,
    generate_train_long_problem,
)


class TestSoak03GeneratorsAndControls(unittest.TestCase):
    def test_subfamilies_strictly_disjoint_across_all_soaks(self) -> None:
        v1 = set(SUBFAMILY_SPLIT_MAP.keys())
        s2_tr = set(TRAIN_WORKED_SUBFAMILIES.keys())
        v2 = set(SEALED_V2_SUBFAMILIES.keys())
        s3_tr = set(TRAIN_LONG_SUBFAMILIES.keys())
        v3 = set(SEALED_V3_SUBFAMILIES.keys())
        for other in (v1, s2_tr, v2):
            self.assertTrue(s3_tr.isdisjoint(other))
            self.assertTrue(v3.isdisjoint(other))
        self.assertTrue(s3_tr.isdisjoint(v3))
        self.assertEqual(len(set(TRAIN_LONG_SUBFAMILIES.values())), 5)
        self.assertEqual(len(set(SEALED_V3_SUBFAMILIES.values())), 5)

    def test_all_15_train_long_generators_produce_valid_exact_rationals(self) -> None:
        rng = random.Random(101)
        for sf in TRAIN_LONG_SUBFAMILIES:
            for idx in (0, 1):
                p = generate_train_long_problem(sf, idx, rng)
                self.assertIn("FINAL_ANSWER:", p["prompt"])
                parsed = normalize_exact_answer(f"FINAL_ANSWER: {p['gold_answer']}")
                self.assertEqual(parsed, p["gold_answer"])
                Fraction(parsed)

    def test_all_5_sealed_v3_generators_produce_valid_exact_rationals(self) -> None:
        rng = random.Random(202)
        for sf in SEALED_V3_SUBFAMILIES:
            inst = _gen_sealed_v3_instance(sf, 0, rng)
            self.assertNotEqual(inst["prompt"], inst["rewrite"])
            self.assertTrue(inst["bad_claim"].startswith("Claim:"))
            parsed = normalize_exact_answer(f"FINAL_ANSWER: {inst['gold_answer']}")
            self.assertEqual(parsed, inst["gold_answer"])
            Fraction(parsed)

    def test_length_matched_control_pool_contains_zero_arithmetic_equations(self) -> None:
        for s in _NON_COMPUTATIONAL_SENTENCES:
            self.assertNotIn("=", s)
            self.assertIsNone(re.search(r"\d+\s*/\s*\d+", s))


if __name__ == "__main__":
    unittest.main()
