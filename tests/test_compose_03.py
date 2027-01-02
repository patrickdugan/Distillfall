"""Unit tests for INKY-COMPOSE-03 Fresh Math v7, Fresh MRMB v3, and Flip-Coupled Train Contrasts."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from math_soak.compose02_suites import SEALED_V6_SUBFAMILIES
from math_soak.compose03_suites import (
    SEALED_V7_SUBFAMILIES,
    _gen_sealed_v7_instance,
    build_flip_coupled_train_pool,
    build_fresh_mrmb_v3_suites,
)
from math_soak.compose_suites import SEALED_V5_SUBFAMILIES
from math_soak.problem_generators import SUBFAMILY_SPLIT_MAP
from math_soak.soak02_corpus import SEALED_V2_SUBFAMILIES, TRAIN_WORKED_SUBFAMILIES
from math_soak.soak03_corpus import SEALED_V3_SUBFAMILIES, TRAIN_LONG_SUBFAMILIES
from math_soak.soak04_corpus import ALL_SOAK04_TRAIN_SUBFAMILIES, SEALED_V4_SUBFAMILIES


class TestCompose03FlipRecoverySuites(unittest.TestCase):
    def test_v7_subfamilies_exact_rationals_and_disjoint_from_v1_to_v6(self) -> None:
        prior = (
            set(SUBFAMILY_SPLIT_MAP.keys())
            | set(TRAIN_WORKED_SUBFAMILIES)
            | set(SEALED_V2_SUBFAMILIES)
            | set(TRAIN_LONG_SUBFAMILIES)
            | set(SEALED_V3_SUBFAMILIES)
            | set(ALL_SOAK04_TRAIN_SUBFAMILIES)
            | set(SEALED_V4_SUBFAMILIES)
            | set(SEALED_V5_SUBFAMILIES)
            | set(SEALED_V6_SUBFAMILIES)
        )
        self.assertTrue(set(SEALED_V7_SUBFAMILIES).isdisjoint(prior))
        rng = random.Random(77)
        for sf in SEALED_V7_SUBFAMILIES:
            for i in range(6):
                inst = _gen_sealed_v7_instance(sf, i, rng)
                self.assertTrue(inst["gold_answer"])
                self.assertNotIn("0/0", inst["gold_answer"])
                self.assertTrue(inst["bad_claim"].startswith("Claim:"))

    def test_mrmb_v3_and_flip_couplet_symmetry_and_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mv3 = build_fresh_mrmb_v3_suites(root, seed=20270107)
            self.assertEqual(mv3["all6_count"], 96)
            self.assertEqual(mv3["ss_pairs_count"], 64)
            self.assertEqual(mv3["ss_pairs_clean"], 32)
            self.assertEqual(mv3["ss_pairs_indirect"], 32)
            self.assertAlmostEqual(mv3["ss_pairs_new_last_frac"], 0.5, places=3)

            mfc = build_flip_coupled_train_pool(root, seed=20270407)
            self.assertEqual(mfc["num_flip_couplets"], 160)
            self.assertEqual(mfc["num_hard_passive_singletons"], 128)

            data = json.loads((root / "flip_contrast_train_pools_v1.json").read_text(encoding="utf-8"))
            for cp in data["flip_couplets"][:10]:
                ta = json.loads(cp["flip_a"]["target"])
                tb = json.loads(cp["flip_b"]["target"])
                tn = json.loads(cp["unsolvable_neg"]["target"])
                self.assertEqual(ta["action"], "reuse_evidence")
                self.assertEqual(len(ta["evidence_ids"]), 1)
                self.assertEqual(tb["action"], "reuse_evidence")
                self.assertEqual(len(tb["evidence_ids"]), 1)
                self.assertNotEqual(ta["evidence_ids"], tb["evidence_ids"])
                self.assertEqual(tn, {"action": "abstain", "evidence_ids": []})

            tr_prompts = {
                cp[k]["prompt"] for cp in data["flip_couplets"] for k in ("flip_a", "flip_b", "unsolvable_neg")
            } | {x["prompt"] for x in data["hard_passive_singletons"]}
            ev_prompts = set()
            for fn in ("mrmb_fresh_all6_v3.jsonl", "mrmb_fresh_ss_pairs_v3.jsonl"):
                for l in (root / fn).read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        ev_prompts.add(json.loads(l)["active_goal"])
            self.assertTrue(tr_prompts.isdisjoint(ev_prompts))

    def test_promoted_composed_manifest_integrity_and_guardrails(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        man = json.loads((repo / "adapters" / "composed_math_mrmb_r16_compose03" / "MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(man["status"], "PROMOTED_COMPOSED_SPECIALIST")
        self.assertEqual(man["winning_arm"], "d1_flip_coupled_contrast")
        self.assertTrue(man["durable_sampler_uri"].startswith("tinker://"))
        self.assertTrue(man["gate_adjudication"]["unrelaxed_r4_flip_gate_le2"])
        self.assertTrue(man["gate_adjudication"]["all_7_dual_domain_gates_passed"])
        self.assertFalse(man["explicit_scope_and_limitations"]["claims_general_math_mastery"])
        self.assertTrue(man["explicit_scope_and_limitations"]["confirmation_192_sealed_and_untouched"])


if __name__ == "__main__":
    unittest.main()
