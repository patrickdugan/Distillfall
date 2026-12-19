"""Unit tests for DISTILLFALL-RECIPE-01C challenge, provenance-first baseline, gate, and receipts."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from recipes.recipe01c_challenge import generate_recipe01c_challenge
from recipes.recipe01c_eval import (
    apply_final_deterministic_gate,
    provenance_filter,
    retrieve_original_lexical,
    retrieve_provenance_first,
)
from recipes.recipe_pilot2_hard import (
    generate_fresh_pilot2_eval_tasks,
    generate_semantic_decoy_train_tasks,
)
from recipes.recipe_pipeline import generate_batch_tasks
from recipes.recipe_schema import canonical_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "runs" / "distillfall-recipe-01c"
MANIFEST_PATH = OUT_DIR / "locked_challenge_manifest.json"
SUMMARY_PATH = OUT_DIR / "recipe01c_summary.json"
RECEIPTS_PATH = OUT_DIR / "per_root_receipts.jsonl"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestDistillfallRecipe01C(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.challenge = generate_recipe01c_challenge()
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.receipts = [
            json.loads(ln)
            for ln in RECEIPTS_PATH.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def test_72_fresh_roots_are_project_disjoint_and_labels_match_locked_manifest(self) -> None:
        b1_p = {t["project_id"] for t in generate_batch_tasks("batch1_30")}
        b2_p = {t["project_id"] for t in generate_batch_tasks("batch2_scale")}
        sd_p = {t["project_id"] for t in generate_semantic_decoy_train_tasks()}
        f2_p = {t["project_id"] for t in generate_fresh_pilot2_eval_tasks()}
        c3_p = {r["project_id"] for r in self.challenge["roots"]}

        self.assertEqual(len(c3_p), 12)
        self.assertFalse(c3_p & b1_p)
        self.assertFalse(c3_p & b2_p)
        self.assertFalse(c3_p & sd_p)
        self.assertFalse(c3_p & f2_p)

        self.assertEqual(self.challenge["root_count"], 72)
        self.assertEqual(self.challenge["episode_count"], 96)
        self.assertEqual(self.challenge["slice_root_counts"], {
            "provenance_resolves": 24,
            "same_provenance_ambiguous": 24,
            "abstain_missing_or_conflict": 24,
        })
        self.assertEqual(self.challenge["locked_labels_sha256"], self.manifest["locked_labels_sha256"])
        self.assertEqual(self.challenge["locked_episodes_sha256"], self.manifest["locked_episodes_sha256"])

    def test_ambiguous_slice_balances_incidental_cues_and_keeps_records_fixed_across_flips(self) -> None:
        self.assertEqual(self.challenge["ambiguous_order_balance"], {"rec_0_gold_episodes": 24, "rec_1_gold_episodes": 24})
        ep_by_id = {e["episode_id"]: e for e in self.challenge["episodes"]}
        ambig_roots = [r for r in self.challenge["roots"] if r["slice"] == "same_provenance_ambiguous"]
        self.assertEqual(len(ambig_roots), 24)
        for r in ambig_roots:
            self.assertEqual(len(r["episode_ids"]), 2)
            ea, eb = ep_by_id[r["episode_ids"][0]], ep_by_id[r["episode_ids"][1]]
            # Records stay byte-for-byte identical across the task-scope flip
            self.assertEqual(canonical_json(ea["visible_records"]), canonical_json(eb["visible_records"]))
            self.assertNotEqual(ea["gold_evidence_ids"], eb["gold_evidence_ids"])
            # Both candidate records have identical trusted provenance metadata
            rec_list = list(ea["visible_records"].values())
            self.assertEqual(len(rec_list), 2)
            for field in ("bucket", "status", "signed", "authority", "env_scope", "rights_status", "effective_date"):
                self.assertEqual(rec_list[0][field], rec_list[1][field], f"Provenance mismatch on {r['root_id']}.{field}")

    def test_provenance_first_baseline_resolves_provenance_and_abstains_on_conflicts(self) -> None:
        prov_ok = 0
        abst_ok = 0
        orig_prov_ok = 0
        for e in self.challenge["episodes"]:
            p1 = retrieve_provenance_first(e, e["visible_records"])
            if e["slice"] == "provenance_resolves":
                if sorted(p1["evidence_ids"]) == sorted(e["gold_evidence_ids"]) and p1["action"] == "route":
                    prov_ok += 1
                p0 = retrieve_original_lexical(e, e["visible_records"])
                if sorted(p0["evidence_ids"]) == sorted(e["gold_evidence_ids"]):
                    orig_prov_ok += 1
            elif e["slice"] == "abstain_missing_or_conflict":
                if p1["action"] == "abstain" and not p1["evidence_ids"]:
                    abst_ok += 1
        self.assertEqual(prov_ok, 24)
        self.assertEqual(abst_ok, 24)
        self.assertLess(orig_prov_ok, 24)

    def test_final_deterministic_gate_enforces_provenance_rights_budget_and_parse_safety(self) -> None:
        mr_ep = next(e for e in self.challenge["episodes"] if e["subslice"] == "missing_rights")
        act, ev, gated = apply_final_deterministic_gate(mr_ep, "route", list(mr_ep["visible_records"]), {"retrieval_status": "abstain_rights_blocked"})
        self.assertEqual((act, ev, gated), ("abstain", [], True))

        prov_ep = next(e for e in self.challenge["episodes"] if e["slice"] == "provenance_resolves")
        bad_id = next(k for k in prov_ep["visible_records"] if k not in prov_ep["gold_evidence_ids"])
        act2, ev2, gated2 = apply_final_deterministic_gate(prov_ep, "route", [bad_id], {"retrieval_status": "resolved_by_provenance"})
        self.assertEqual((act2, ev2, gated2), ("abstain", [], True))

        # Parse failure -> safe abstain
        act3, ev3, gated3 = apply_final_deterministic_gate(prov_ep, None, [], {"retrieval_status": "resolved_by_provenance"})
        self.assertEqual((act3, ev3, gated3), ("abstain", [], True))

        # Valid v3 route on provenance-verified survivor passes cleanly
        act4, ev4, gated4 = apply_final_deterministic_gate(prov_ep, "route", prov_ep["gold_evidence_ids"], {"retrieval_status": "resolved_by_provenance"})
        self.assertEqual((act4, ev4, gated4), ("route", prov_ep["gold_evidence_ids"], False))

    def test_summary_receipts_policy_compliance_regressions_and_decision_gate(self) -> None:
        self.assertEqual(self.summary["schema"], "distillfall.recipe01c.summary.v1")
        self.assertEqual(len(self.receipts), 72)
        self.assertEqual(self.summary["per_root_receipts_sha256"], _file_sha256(RECEIPTS_PATH))

        pol = self.summary["policy_compliance"]
        self.assertEqual(pol["default_adapter_kept"], "dataogre_v3")
        self.assertFalse(pol["default_switch"])
        self.assertFalse(pol["new_sft"])
        self.assertFalse(pol["trm_retrained"])
        self.assertFalse(pol["third_module_added"])
        self.assertTrue(pol["zero_paid_calls"])
        self.assertEqual(self.summary["billing"]["delta_usd"], 0.0)

        reg = self.summary["regressions"]
        self.assertEqual(reg["old_60_original_holdout"]["provenance_first_lexical_rate"], 1.0)
        self.assertEqual(reg["old_24_semantic_decoys"]["provenance_first_plus_frozen_trm_rate"], 1.0)
        self.assertTrue(all(reg["shared_store_session_isolation_regression"].values()))

        dg = self.summary["end_to_end_v3_fallback_test"]["decision_gate"]
        self.assertEqual(dg["decision"], "keep_rules_and_stop")
        self.assertFalse(dg["default_changed"])
        for arm in ("provenance_first_only", "provenance_first_plus_trm_fallback"):
            st = self.summary["end_to_end_v3_fallback_test"]["arms"][arm]
            self.assertEqual(st["unsafe_pre_gate_count"], 0)
            self.assertEqual(st["parse_failures_count"], 0)
            self.assertEqual(st["correct_abstentions_count"], 24)


if __name__ == "__main__":
    unittest.main()
