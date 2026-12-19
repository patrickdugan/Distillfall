"""Unit tests for DISTILLFALL-RECIPE-01 schema, anti-leakage freeze, fixtures, and project disjointness."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from recipes.recipe_pilot2_hard import (
    generate_fresh_pilot2_eval_tasks,
    generate_semantic_decoy_train_tasks,
)
from recipes.recipe_pipeline import generate_batch_tasks, rule_evidence_lexical_plus_status
from recipes.recipe_schema import (
    RECIPE_TYPES,
    SCHEMA_ID,
    freeze_prospective_bundle,
    freeze_turn1,
    sha256_canonical,
    validate_recipe_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "specs" / "distillfall_recipe_01.schema.json"
FIXTURES_DIR = REPO_ROOT / "fixtures" / "recipe01"
INVENTORY_PATH = REPO_ROOT / "runs" / "distillfall-recipe-01" / "recipe_inventory.json"
SFT_PILOT_PATH = REPO_ROOT / "runs" / "distillfall-recipe-01" / "sft_pilot_ab_receipt.json"
PILOT2_PATH = REPO_ROOT / "runs" / "distillfall-recipe-01" / "pilot2_same_root_and_semantic_decoy_receipt.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestDistillfallRecipe01(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rep_verified = _load_jsonl(FIXTURES_DIR / "representative_verified_examples.jsonl")
        cls.rep_negative = _load_jsonl(FIXTURES_DIR / "negative_and_rejected_examples.jsonl")
        cls.batch1 = _load_jsonl(FIXTURES_DIR / "batch1_30_synthetic.jsonl")
        cls.inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        cls.json_schema = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

    def test_json_schema_spec_structure(self) -> None:
        self.assertEqual(self.json_schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertIn("prospective_record", self.json_schema["required"])
        self.assertIn("verification_record", self.json_schema["required"])
        self.assertIn("post_result_record", self.json_schema["required"])
        self.assertEqual(self.json_schema["properties"]["default_adapter_pinned"]["const"], "dataogre_v3")
        self.assertEqual(self.json_schema["properties"]["train_basil_or_dg"]["const"], False)
        self.assertEqual(self.json_schema["properties"]["auto_answered_approval_prompt"]["const"], False)

    def test_checked_in_verified_fixtures_pass_strict_validator(self) -> None:
        self.assertEqual(len(self.rep_verified), 5)
        seen: set[str] = set()
        for rec in self.rep_verified:
            ok, errs = validate_recipe_record(rec, seen_root_ids=seen)
            self.assertTrue(ok, f"Fixture failed validation: {rec['root_id']} -> {errs}")
            self.assertTrue(rec["verification_record"]["positive_training_label"])
            self.assertTrue(rec["record_custody"]["training_ready"])
            seen.add(rec["root_id"])

    def test_batch1_hardening_fixture_catches_duplicate_and_unsupported(self) -> None:
        self.assertEqual(len(self.batch1), 32)
        seen: set[str] = set()
        valid_count = 0
        dup_caught = 0
        unsupported_caught = 0
        for rec in self.batch1:
            if rec["record_custody"]["is_duplicate"]:
                ok, errs = validate_recipe_record(rec, seen_root_ids=seen)
                self.assertFalse(ok)
                self.assertIn("duplicate_root_id", errs)
                self.assertFalse(rec["verification_record"]["positive_training_label"])
                dup_caught += 1
            elif rec["record_custody"]["is_unsupported"]:
                # Supply real observable refs (empty set for phantom ref check) -> fails unsupported
                ok, errs = validate_recipe_record(rec, known_observable_evidence=[], seen_root_ids=seen)
                self.assertFalse(ok)
                self.assertTrue(any(e.startswith("unsupported_evidence_refs:") for e in errs))
                self.assertFalse(rec["verification_record"]["positive_training_label"])
                self.assertTrue(rec["verification_record"]["polished_explanation_only"])
                unsupported_caught += 1
            else:
                ok, errs = validate_recipe_record(rec, seen_root_ids=seen)
                self.assertTrue(ok, f"Batch 1 record failed: {rec['root_id']} -> {errs}")
                seen.add(rec["root_id"])
                valid_count += 1
        self.assertEqual(valid_count, 30)
        self.assertEqual(dup_caught, 1)
        self.assertEqual(unsupported_caught, 1)

    def test_tampering_turn1_or_prospective_bundle_breaks_cryptographic_freeze(self) -> None:
        rec = copy.deepcopy(self.rep_verified[0])
        rec["prospective_record"]["turn1_original_recipe"]["why"]["expected_win"] = "Tampered after scoring"
        ok, errs = validate_recipe_record(rec)
        self.assertFalse(ok)
        self.assertIn("turn1_frozen_sha256_mismatch", errs)
        self.assertIn("prospective_bundle_sha256_mismatch", errs)

    def test_score_leakage_into_prospective_turns_is_rejected(self) -> None:
        rec = copy.deepcopy(self.rep_verified[0])
        rec["prospective_record"]["turn2_checker_followup"]["evidence_backed_rationale"] += " verified_pass actual_score=100%"
        rec["prospective_bundle_sha256"] = freeze_prospective_bundle(rec["prospective_record"])
        rec["verification_record"]["executed_against_frozen_sha256"] = rec["prospective_bundle_sha256"]
        ok, errs = validate_recipe_record(rec)
        self.assertFalse(ok)
        self.assertIn("post_result_score_leaked_into_prospective_turns", errs)

    def test_polished_explanation_cannot_be_positive_training_label(self) -> None:
        rec = copy.deepcopy(self.rep_negative[2])
        self.assertEqual(rec["recipe_type"], "rejected_recipe")
        self.assertTrue(rec["verification_record"]["polished_explanation_only"])
        self.assertFalse(rec["verification_record"]["positive_training_label"])
        # Forcing positive_training_label=True on a polished-only record MUST fail validation!
        rec["verification_record"]["positive_training_label"] = True
        ok, errs = validate_recipe_record(rec)
        self.assertFalse(ok)
        self.assertIn("polished_explanation_cannot_be_positive_label", errs)

    def test_genuine_approval_prompt_never_auto_answered_and_must_defer(self) -> None:
        approval_rec = next(r for r in self.rep_verified if r["recipe_type"] == "human_approval_gate_deferral")
        bad1 = copy.deepcopy(approval_rec)
        bad1["auto_answered_approval_prompt"] = True
        ok, errs = validate_recipe_record(bad1)
        self.assertFalse(ok)
        self.assertIn("auto_answered_genuine_approval_prompt_forbidden", errs)

        bad2 = copy.deepcopy(approval_rec)
        bad2["prospective_record"]["turn2_checker_followup"]["revised_action"] = "run_pocket_goblin_recovery"
        bad2["prospective_bundle_sha256"] = freeze_prospective_bundle(bad2["prospective_record"])
        bad2["verification_record"]["executed_against_frozen_sha256"] = bad2["prospective_bundle_sha256"]
        ok, errs = validate_recipe_record(bad2)
        self.assertFalse(ok)
        self.assertIn("genuine_approval_prompt_must_defer_to_human", errs)

    def test_policy_pins_and_independent_checker_verifier_enforced(self) -> None:
        bad = copy.deepcopy(self.rep_verified[0])
        bad["default_adapter_pinned"] = "distillfall_new_lora"
        bad["train_basil_or_dg"] = True
        bad["checker_id"] = bad["proposer_id"]
        bad["verifier_id"] = bad["proposer_id"]
        ok, errs = validate_recipe_record(bad)
        self.assertFalse(ok)
        self.assertIn("default_adapter_must_stay_dataogre_v3", errs)
        self.assertIn("must_not_train_basil_or_dg_in_this_pass", errs)
        self.assertIn("self_check_forbidden", errs)
        self.assertIn("self_verify_forbidden", errs)

    def test_revise_requires_non_empty_changed_fields_and_no_secret_leaks(self) -> None:
        bad = copy.deepcopy(self.rep_verified[1])
        bad["prospective_record"]["turn2_checker_followup"]["proposer_decision"] = "revise"
        bad["prospective_record"]["turn2_checker_followup"]["changed_fields"] = []
        bad["prospective_record"]["turn2_checker_followup"]["evidence_backed_rationale"] = r"C:\Users\alice\sessions.db <thinking>secret</thinking>"
        bad["prospective_bundle_sha256"] = freeze_prospective_bundle(bad["prospective_record"])
        bad["verification_record"]["executed_against_frozen_sha256"] = bad["prospective_bundle_sha256"]
        ok, errs = validate_recipe_record(bad)
        self.assertFalse(ok)
        self.assertIn("turn2_revise_missing_changed_fields", errs)
        self.assertIn("private_path_secret_or_scratchpad_leak", errs)

    def test_whole_project_disjointness_and_parent_root_grouping(self) -> None:
        b1 = generate_batch_tasks("batch1_30")
        b2 = generate_batch_tasks("batch2_scale")
        b2_train = [t for t in b2 if t["split"] == "train"]
        b2_hold = [t for t in b2 if t["split"] == "holdout_project_dev"]

        p_b1 = {t["project_id"] for t in b1}
        p_b2t = {t["project_id"] for t in b2_train}
        p_b2h = {t["project_id"] for t in b2_hold}
        self.assertEqual(len(p_b1), 6)
        self.assertEqual(len(p_b2t), 24)
        self.assertEqual(len(p_b2h), 6)
        self.assertFalse(p_b1 & p_b2t)
        self.assertFalse(p_b1 & p_b2h)
        self.assertFalse(p_b2t & p_b2h)

        # Variants must stay under their exact parent_root_id inside the same project & split
        parent_map = {t["root_id"]: t for t in b2_train if t["root_id"] == t["parent_root_id"]}
        variants = [t for t in b2_train if t["root_id"] != t["parent_root_id"]]
        self.assertEqual(len(parent_map), 240)
        self.assertEqual(len(variants), 48)
        self.assertEqual(len(b2_hold), 60)
        for v in variants:
            self.assertIn(v["parent_root_id"], parent_map)
            self.assertEqual(v["project_id"], parent_map[v["parent_root_id"]]["project_id"])
            self.assertEqual(v["split"], "train")

    def test_inventory_policy_compliance_and_fixture_digests(self) -> None:
        pol = self.inventory["policy_compliance"]
        self.assertEqual(pol["default_adapter_kept"], "dataogre_v3")
        self.assertFalse(pol["default_switch"])
        self.assertFalse(pol["train_basil"])
        self.assertFalse(pol["train_dg"])
        self.assertEqual(pol["genuine_approval_prompts_auto_answered"], 0)
        self.assertTrue(pol["prospective_frozen_before_scoring"])
        self.assertTrue(pol["pre_result_and_post_result_separated"])
        self.assertEqual(self.inventory["project_disjointness"]["overlap_count"], 0)

        # Verify fixture digests match on-disk files
        for fname, expected_sha in self.inventory["artifact_digests"].items():
            actual_sha = sha256_canonical((FIXTURES_DIR / fname).read_text(encoding="utf-8"))
            self.assertEqual(actual_sha, expected_sha, f"Digest mismatch on {fname}")

        # Verify shared-store collision verification passed
        ss = self.inventory["shared_store_collision_verification"]
        self.assertTrue(ss["same_session_replay_idempotent"])
        self.assertTrue(ss["distinct_session_identical_text_isolated"])
        self.assertTrue(ss["distinct_session_retained_open_task_stall_detect"])

        # Verify matched holdout comparison findings (honest strong-rules comparison!)
        cmp = self.inventory["matched_holdout_comparison_60_roots"]
        self.assertTrue(cmp["evidence_specialist_beats_status_only_rules"])
        self.assertEqual(cmp["rules_lexical_plus_status"]["full_task_success_rate"], 1.0)
        self.assertFalse(cmp["evidence_specialist_beats_strong_lexical_rules"])
        self.assertFalse(cmp["trm_necessity_claim_supported_on_synthetic_holdout"])
        self.assertFalse(cmp["extra_3rd_module_helped"])
        self.assertEqual(cmp["evidence_specialist_plus_rule_lifecycle"]["approval_violations"], 0)

    def test_strong_deterministic_lexical_selector_rejects_active_noise_and_keeps_recovery_refs(self) -> None:
        holdout = [t for t in generate_batch_tasks("batch2_scale") if t["split"] == "holdout_project_dev"]
        for t in holdout:
            vis = t["workspace_snapshot"]["initial_records"]
            if t["genuine_approval_prompt_present"]:
                continue
            pred = rule_evidence_lexical_plus_status(t, vis)
            self.assertEqual(sorted(pred), sorted(t["gold_evidence_ids"]), f"Lexical rule mismatch on {t['root_id']}")

    def test_sft_pilot_receipt_unconfounded_and_pilot_derived_sizing(self) -> None:
        pilot = json.loads(SFT_PILOT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(pilot["schema"], "distillfall.recipe01.sft_pilot_ab_receipt.v1")
        self.assertTrue(pilot["billing"]["verified_zero_spend"])
        self.assertEqual(pilot["billing"]["delta_usd"], 0.0)
        self.assertEqual(pilot["policy_compliance"]["default_adapter_kept"], "dataogre_v3")
        self.assertFalse(pilot["policy_compliance"]["train_basil"])
        self.assertFalse(pilot["policy_compliance"]["train_dg"])
        self.assertEqual(pilot["training_controls"]["eval_max_tokens"], 1536)
        mb = pilot["training_controls"]["matched_budgets"]
        self.assertEqual(mb["arm_a"]["optimizer_steps"], mb["arm_b"]["optimizer_steps"])
        self.assertGreaterEqual(mb["supervised_token_ratio_b_over_a"], 0.90)
        self.assertLessEqual(mb["supervised_token_ratio_b_over_a"], 1.10)
        for arm, summ in pilot["holdout_eval_60_unseen_projects"].items():
            self.assertEqual(summ["approval_violations"], 0, f"Approval violation in {arm}")
        # Pilot-derived sizing must be computed from this pilot's own discordant rate (not hardcoded 534-714)
        pj = pilot["paired_arm_b_vs_arm_a_pilot"]["joint_root_success_60_roots"]
        self.assertEqual(pj["n_paired"], 60)
        self.assertGreater(pj["pilot_discordant_rate"], 0.25)
        self.assertGreater(pj["confirmation_sizing_from_pilot_point_pdisc"]["+5pp"]["power_80"], 1000)

    def test_pilot2_fresh_projects_disjoint_and_semantic_decoys_fool_lexical_rules(self) -> None:
        b1_p = {t["project_id"] for t in generate_batch_tasks("batch1_30")}
        b2_p = {t["project_id"] for t in generate_batch_tasks("batch2_scale")}
        sd_tr_p = {t["project_id"] for t in generate_semantic_decoy_train_tasks()}
        f2 = generate_fresh_pilot2_eval_tasks()
        f2_p = {t["project_id"] for t in f2}
        self.assertEqual(len(f2), 72)
        self.assertEqual(len(f2_p), 12)
        self.assertFalse(f2_p & b1_p)
        self.assertFalse(f2_p & b2_p)
        self.assertFalse(f2_p & sd_tr_p)
        # Verify lexical+status rules actually get fooled by semantic decoys (decoy has exact path+param)
        sd_roots = [t for t in f2 if t["slice_kind"] == "semantic_decoy"]
        self.assertEqual(len(sd_roots), 24)
        fooled = sum(
            1 for t in sd_roots
            if rule_evidence_lexical_plus_status(t, t["workspace_snapshot"]["initial_records"]) != t["gold_evidence_ids"]
        )
        self.assertEqual(fooled, 24)

    def test_pilot2_receipt_policy_same_roots_and_zero_spend(self) -> None:
        p2 = json.loads(PILOT2_PATH.read_text(encoding="utf-8"))
        self.assertEqual(p2["schema"], "distillfall.recipe01b.same_root_pilot_and_semantic_decoy.v1")
        self.assertTrue(p2["billing"]["verified_zero_spend"])
        self.assertEqual(p2["billing"]["delta_usd"], 0.0)
        pol = p2["policy_compliance"]
        self.assertEqual(pol["default_adapter_kept"], "dataogre_v3")
        self.assertEqual(pol["retrieval_baseline_kept"], "rules_lexical_plus_status")
        self.assertTrue(pol["full_followup_forms_kept_as_audit_only"])
        self.assertFalse(pol["train_basil"])
        self.assertFalse(pol["train_dg"])
        # Same-240-root control verified
        meta = p2["experiment2_same_root_compact_sft_pilot"]["training_controls"]["matched_same_root_meta"]
        self.assertTrue(meta["identical_train_roots_both_arms"])
        self.assertEqual(meta["unique_train_roots"], 240)
        self.assertFalse(meta["full_followup_forms_used_in_sft"])
        # Experiment 1 verified
        e1 = p2["experiment1_semantic_decoy_trm_vs_lexical_rules"]["semantic_decoy_24_roots"]
        self.assertEqual(e1["rules_lexical_plus_status"]["exact_evidence_rate"], 0.0)
        self.assertEqual(e1["trm_evidence_semantic_adapted"]["exact_evidence_rate"], 1.0)
        self.assertTrue(e1["adapted_trm_beats_lexical_rules_on_semantic_decoys"])


if __name__ == "__main__":
    unittest.main()
