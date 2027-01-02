"""Unit tests for INKY-MATH-SOAK-04 concise generators, strict disjointness, and Fresh Sealed v4."""

from __future__ import annotations

import random
import unittest
from fractions import Fraction

from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP, normalize_exact_answer
from math_soak.soak02_corpus import SEALED_V2_SUBFAMILIES, TRAIN_WORKED_SUBFAMILIES
from math_soak.soak03_corpus import SEALED_V3_SUBFAMILIES, TRAIN_LONG_SUBFAMILIES
from math_soak.soak04_corpus import (
    ALL_SOAK04_TRAIN_SUBFAMILIES,
    SEALED_V4_SUBFAMILIES,
    TRAIN_SOAK04_EXTRA_SUBFAMILIES,
    _gen_sealed_v4_instance,
    generate_soak04_train_problem,
)


class TestSoak04GeneratorsAndDisjointness(unittest.TestCase):
    def test_subfamilies_strictly_disjoint_across_all_four_soaks(self) -> None:
        v1 = set(SUBFAMILY_SPLIT_MAP.keys())
        s2_tr = set(TRAIN_WORKED_SUBFAMILIES.keys())
        v2 = set(SEALED_V2_SUBFAMILIES.keys())
        s3_tr = set(TRAIN_LONG_SUBFAMILIES.keys())
        v3 = set(SEALED_V3_SUBFAMILIES.keys())
        s4_extra = set(TRAIN_SOAK04_EXTRA_SUBFAMILIES.keys())
        s4_all = set(ALL_SOAK04_TRAIN_SUBFAMILIES.keys())
        v4 = set(SEALED_V4_SUBFAMILIES.keys())

        for prior in (v1, s2_tr, v2, s3_tr, v3):
            self.assertTrue(s4_extra.isdisjoint(prior))
            self.assertTrue(v4.isdisjoint(prior))
        self.assertTrue(s4_all.isdisjoint(v1 | v2 | v3 | v4))
        self.assertEqual(len(s4_all), 20)
        self.assertEqual(len(set(ALL_SOAK04_TRAIN_SUBFAMILIES.values())), 5)
        self.assertEqual(len(set(SEALED_V4_SUBFAMILIES.values())), 5)

    def test_all_20_soak04_train_generators_produce_valid_exact_rationals(self) -> None:
        rng = random.Random(401)
        for sf in ALL_SOAK04_TRAIN_SUBFAMILIES:
            for idx in (0, 1):
                p = generate_soak04_train_problem(sf, idx, rng)
                self.assertIn("FINAL_ANSWER:", p["prompt"])
                self.assertNotIn("Show exact calculation", p["prompt"])
                parsed = normalize_exact_answer(f"FINAL_ANSWER: {p['gold_answer']}")
                self.assertEqual(parsed, p["gold_answer"])
                Fraction(parsed)

    def test_all_5_sealed_v4_generators_produce_valid_exact_rationals(self) -> None:
        rng = random.Random(402)
        for sf in SEALED_V4_SUBFAMILIES:
            for idx in (0, 1):
                inst = _gen_sealed_v4_instance(sf, idx, rng)
                self.assertNotEqual(inst["prompt"], inst["rewrite"])
                self.assertTrue(inst["bad_claim"].startswith("Claim:"))
                parsed = normalize_exact_answer(f"FINAL_ANSWER: {inst['gold_answer']}")
                self.assertEqual(parsed, inst["gold_answer"])
                Fraction(parsed)


if __name__ == "__main__":
    unittest.main()
