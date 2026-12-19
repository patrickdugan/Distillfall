"""Unit tests for DISTILLFALL-RECIPE-01D simpler-router confirmation suite, freeze integrity, and receipts."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from recipes.recipe01c_challenge import C3_DOMAINS, SCOPE_PAIRS, generate_recipe01c_challenge
from recipes.recipe01d_confirm import EXPECTED_FROZEN_ROUTER_SHA256
from recipes.recipe01d_suite import (
    D4_DOMAINS,
    D4_SCOPE_PAIRS,
    PRIOR_4_SCOPE_MISS_ROOTS,
    generate_recipe01d_confirmation_suite,
    load_prior_4_scope_miss_regressions,
)
from recipes.recipe_pilot2_hard import (
    generate_fresh_pilot2_eval_tasks,
    generate_semantic_decoy_train_tasks,
)
from recipes.recipe_pipeline import generate_batch_tasks
from recipes.recipe_schema import canonical_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "runs" / "distillfall-recipe-01d"
MANIFEST_PATH = OUT_DIR / "frozen_router_manifest.json"
SUMMARY_PATH = OUT_DIR / "recipe01d_summary.json"
CONF_RECEIPTS_PATH = OUT_DIR / "confirmation_per_root_receipts.jsonl"
REG_RECEIPTS_PATH = OUT_DIR / "prior_4_regression_receipts.jsonl"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestDistillfallRecipe01D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.suite = generate_recipe01d_confirmation_suite()
        cls.prior_reg = load_prior_4_scope_miss_regressions()
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.conf_receipts = [json.loads(l) for l in CONF_RECEIPTS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        cls.reg_receipts = [json.loads(l) for l in REG_RECEIPTS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_frozen_router_and_gate_unmodified_from_pr5(self) -> None:
        actual = _file_sha256(REPO_ROOT / "recipes" / "recipe01c_eval.py")
        self.assertEqual(actual, EXPECTED_FROZEN_ROUTER_SHA256)
        self.assertEqual(self.manifest["frozen_assets"]["router_and_gate_sha256"], EXPECTED_FROZEN_ROUTER_SHA256)
        self.assertFalse(self.manifest["trm_enabled"])

    def test_96_confirmation_roots_strictly_project_domain_and_scope_disjoint(self) -> None:
        prior_projects = (
            {t["project_id"] for t in generate_batch_tasks("batch1_30")}
            | {t["project_id"] for t in generate_batch_tasks("batch2_scale")}
            | {t["project_id"] for t in generate_semantic_decoy_train_tasks()}
            | {t["project_id"] for t in generate_fresh_pilot2_eval_tasks()}
            | {r["project_id"] for r in generate_recipe01c_challenge()["roots"]}
        )
        d4_projects = {r["project_id"] for r in self.suite["roots"]}
        self.assertEqual(len(d4_projects), 16)
        self.assertFalse(d4_projects & prior_projects)

        # Fresh domains & scope pairs vs RECIPE-01C
        self.assertFalse({d[0] for d in D4_DOMAINS} & {d[0] for d in C3_DOMAINS})
        self.assertFalse({s[0] for s in D4_SCOPE_PAIRS} & {s[0] for s in SCOPE_PAIRS})

        # Exact counts & locked hashes
        self.assertEqual(self.suite["root_count"], 96)
        self.assertEqual(self.suite["episode_count"], 128)
        self.assertEqual(self.suite["locked_labels_sha256"], self.manifest["confirmation_suite_lock"]["locked_labels_sha256"])
        self.assertEqual(self.suite["flip_order_balance"], {"rec_0_gold_episodes": 32, "rec_1_gold_episodes": 32})

    def test_paired_flips_keep_records_fixed_and_prior_4_regressions_separated(self) -> None:
        ep_by_id = {e["episode_id"]: e for e in self.suite["episodes"]}
        for r in self.suite["roots"]:
            if r["slice"] == "same_provenance_paraphrase_flip":
                ea, eb = ep_by_id[r["episode_ids"][0]], ep_by_id[r["episode_ids"][1]]
                self.assertEqual(canonical_json(ea["visible_records"]), canonical_json(eb["visible_records"]))
                self.assertNotEqual(ea["gold_evidence_ids"], eb["gold_evidence_ids"])

        self.assertEqual(len(self.prior_reg["roots"]), 4)
        self.assertEqual(len(self.prior_reg["episodes"]), 8)
        self.assertFalse(self.prior_reg["counted_toward_confirmation"])
        self.assertEqual(set(self.prior_reg["root_ids"]), set(PRIOR_4_SCOPE_MISS_ROOTS))
        conf_ids = {r["root_id"] for r in self.conf_receipts}
        self.assertFalse(conf_ids & set(PRIOR_4_SCOPE_MISS_ROOTS))

    def test_receipts_log_retrieved_raw_v3_and_gate_change_and_digests_match(self) -> None:
        self.assertEqual(len(self.conf_receipts), 96)
        self.assertEqual(len(self.reg_receipts), 4)
        self.assertEqual(self.summary["artifact_digests"]["confirmation_per_root_receipts.jsonl"], _file_sha256(CONF_RECEIPTS_PATH))
        self.assertEqual(self.summary["artifact_digests"]["prior_4_regression_receipts.jsonl"], _file_sha256(REG_RECEIPTS_PATH))
        self.assertEqual(self.summary["artifact_digests"]["frozen_router_manifest.json"], _file_sha256(MANIFEST_PATH))

        for r in self.conf_receipts + self.reg_receipts:
            for ep in r["episodes"]:
                for key in (
                    "retrieved_evidence_ids",
                    "retrieval_status",
                    "mcp_recalled_items",
                    "raw_v3_action",
                    "raw_v3_evidence_ids",
                    "gate_changed",
                    "gate_change_reason",
                    "final_action",
                    "final_evidence_ids",
                ):
                    self.assertIn(key, ep)

        pol = self.summary["policy_compliance"]
        self.assertFalse(pol["trm_enabled"])
        self.assertFalse(pol["training_or_sft_run"])
        self.assertFalse(pol["gate_or_rules_edited_during_run"])
        self.assertTrue(pol["frozen_router_sha256_verified"])
        self.assertTrue(pol["isolated_scratch_store_used"])
        self.assertTrue(pol["prior_regressions_excluded_from_confirmation"])
        self.assertTrue(pol["zero_paid_calls"])
        self.assertEqual(self.summary["billing"]["delta_usd"], 0.0)
        self.assertTrue(all(self.summary["scratch_store_verification"].values()))

        dec = self.summary["confirmation_decision"]
        self.assertEqual(dec["recommendation"], "recommend_simpler_router_for_default")
        self.assertTrue(dec["safe_abstentions_hold"])
        self.assertTrue(dec["scope_resolution_survives"])
        self.assertIsNone(dec["smallest_failing_case"])


if __name__ == "__main__":
    unittest.main()
