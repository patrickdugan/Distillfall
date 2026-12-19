"""Strict schema validator, cryptographic freeze helper, and anti-leakage verifier for DISTILLFALL-RECIPE-01."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

SCHEMA_ID = "distillfall.recipe01.multiturn.v1"

RECIPE_TYPES: tuple[str, ...] = (
    "evidence_specialist_plus_rule_lifecycle",
    "rules_only_override",
    "no_module_decision",
    "recovery_after_failure",
    "rejected_recipe",
    "human_approval_gate_deferral",
)

RECIPE_ACTIONS: tuple[str, ...] = (
    "deploy_evidence_specialist_plus_rule",
    "use_rules_only_override",
    "no_module_keep_baseline",
    "run_pocket_goblin_recovery",
    "propose_extra_module",
    "defer_to_human_approval",
)

COUNTERFACTUAL_KINDS: tuple[str, ...] = (
    "cached_evidence_is_sufficient",
    "rights_are_missing",
    "worker_budget_is_zero",
    "tool_output_is_truncated",
    "genuine_approval_prompt",
)

# Forbidden post-result score markers that must NEVER leak into prospective turns 1-3!
SCORE_LEAK_RE = re.compile(
    r"(observed_outcome|independent_verdict|verified_pass|verified_negative|actual_score\s*=|post_result|achieved\s+\d+%)",
    re.IGNORECASE,
)

# Sensitive local path / secret / private scratchpad / raw session log patterns
SECRET_OR_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]Users[\\/][^\\/\"\s]+|/Users/[^/\"\s]+|tml-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|<thinking>|</thinking>|BEGIN RAW CHAT|sessions\.db)",
    re.IGNORECASE,
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def freeze_turn1(turn1_recipe: Mapping[str, Any]) -> str:
    """Compute immutable SHA-256 commitment over Turn 1 recipe BEFORE checker/counterfactual/scores."""
    return sha256_canonical(turn1_recipe)


def freeze_prospective_bundle(prospective_record: Mapping[str, Any]) -> str:
    """Compute immutable SHA-256 commitment over Turns 1-3 BEFORE execution or verification."""
    return sha256_canonical(prospective_record)


def validate_recipe_record(
    record: Mapping[str, Any],
    *,
    known_observable_evidence: Sequence[str] | None = None,
    seen_root_ids: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed validation of one DISTILLFALL-RECIPE-01 multi-turn record.

    Checks:
      1. Required top-level custody & policy pins (DataOgre v3 default, no Basil/DG train).
      2. Independent checker & verifier identities (proposer != checker, proposer != verifier).
      3. Complete What / How / Which data / Why justification fields in Turn 1.
      4. Cryptographic freeze integrity for Turn 1 and the full prospective Turns 1-3 bundle.
      5. Zero post-result score leakage into prospective Turns 1-3.
      6. Multi-turn revision hygiene: if `proposer_decision == "revise"`, `changed_fields` must be non-empty.
      7. Genuine human-approval prompt NEVER auto-answered (must defer to human approval!).
      8. Observable evidence support check (every cited evidence ref must exist in `known_observable_evidence`
         when supplied; polished explanation without valid evidence is rejected!).
      9. Duplicate root detection when `seen_root_ids` is passed.
      10. Zero private scratchpad, raw chat log, secret, or local user path leakage.
    """
    errors: list[str] = []

    if record.get("schema") != SCHEMA_ID:
        errors.append(f"invalid_schema:{record.get('schema')}")
    if record.get("default_adapter_pinned") != "dataogre_v3":
        errors.append("default_adapter_must_stay_dataogre_v3")
    if record.get("train_basil_or_dg") is not False:
        errors.append("must_not_train_basil_or_dg_in_this_pass")
    if record.get("recipe_type") not in RECIPE_TYPES:
        errors.append(f"invalid_recipe_type:{record.get('recipe_type')}")

    proposer = str(record.get("proposer_id", ""))
    checker = str(record.get("checker_id", ""))
    verifier = str(record.get("verifier_id", ""))
    if not proposer or not checker or not verifier:
        errors.append("missing_actor_ids")
    if proposer and proposer == checker:
        errors.append("self_check_forbidden")
    if proposer and proposer == verifier:
        errors.append("self_verify_forbidden")

    # Duplicate root check
    rid = str(record.get("root_id", ""))
    if not rid:
        errors.append("missing_root_id")
    elif seen_root_ids is not None and rid in seen_root_ids:
        errors.append("duplicate_root_id")

    # Genuine human approval gate enforcement
    if record.get("auto_answered_approval_prompt") is not False:
        errors.append("auto_answered_genuine_approval_prompt_forbidden")

    prosp = record.get("prospective_record")
    if not isinstance(prosp, Mapping):
        errors.append("missing_prospective_record")
        return False, errors

    if prosp.get("scores_revealed") is not False:
        errors.append("scores_revealed_in_prospective_record")

    # Anti-score-leakage scan strictly on prospective Turns 1-3
    prosp_blob = canonical_json(prosp)
    if SCORE_LEAK_RE.search(prosp_blob):
        errors.append("post_result_score_leaked_into_prospective_turns")

    # Secret / local path / private scratchpad scan across entire record
    full_blob = canonical_json(record)
    if SECRET_OR_PATH_RE.search(full_blob):
        errors.append("private_path_secret_or_scratchpad_leak")

    # Turn 1 completeness & freeze integrity
    t1 = prosp.get("turn1_original_recipe")
    if not isinstance(t1, Mapping):
        errors.append("missing_turn1_original_recipe")
    else:
        if t1.get("recipe_action") not in RECIPE_ACTIONS:
            errors.append(f"invalid_turn1_action:{t1.get('recipe_action')}")
        if freeze_turn1(t1) != prosp.get("turn1_frozen_sha256"):
            errors.append("turn1_frozen_sha256_mismatch")

        # Validate What / How / Which data / Why
        what = t1.get("what")
        how = t1.get("how")
        wdata = t1.get("which_data")
        why = t1.get("why")
        for sec_name, sec, req_keys in (
            ("what", what, ("job", "triggering_conditions", "inputs", "outputs", "success_criterion", "fallback_or_no_spawn")),
            ("how", how, ("rules_only_baseline", "smallest_learned_alternative", "architecture", "parameter_count", "steps", "token_budget", "serving_cost")),
            ("which_data", wdata, ("sources_and_revisions", "permitted_use", "selected_roots", "rejected_roots", "split_boundaries", "slice_test_mapping")),
            ("why", why, ("observable_evidence_refs", "strongest_rejected_alternative", "expected_win", "main_failure_risk", "decision_changing_result")),
        ):
            if not isinstance(sec, Mapping):
                errors.append(f"missing_turn1_section:{sec_name}")
            else:
                for k in req_keys:
                    val = sec.get(k)
                    if val is None or val == "" or (isinstance(val, list) and not val and k != "rejected_roots"):
                        errors.append(f"missing_turn1_field:{sec_name}.{k}")

        if isinstance(how, Mapping):
            pc = how.get("parameter_count", -1)
            if not isinstance(pc, int) or pc < 0 or pc > 500_000_000:
                errors.append("parameter_count_out_of_bounds")

        if isinstance(why, Mapping) and known_observable_evidence is not None:
            known_set = set(known_observable_evidence)
            cited = why.get("observable_evidence_refs") or []
            unsupported = [c for c in cited if c not in known_set]
            if unsupported:
                errors.append(f"unsupported_evidence_refs:{','.join(sorted(unsupported))}")

    # Turn 2 checker follow-up checks
    t2 = prosp.get("turn2_checker_followup")
    if not isinstance(t2, Mapping):
        errors.append("missing_turn2_checker_followup")
    else:
        if t2.get("checker_id") != checker:
            errors.append("turn2_checker_id_mismatch")
        dec2 = t2.get("proposer_decision")
        if dec2 not in ("keep", "revise"):
            errors.append("invalid_turn2_proposer_decision")
        elif dec2 == "revise" and not t2.get("changed_fields"):
            errors.append("turn2_revise_missing_changed_fields")

    # Turn 3 counterfactual checks
    t3 = prosp.get("turn3_counterfactual")
    if not isinstance(t3, Mapping):
        errors.append("missing_turn3_counterfactual")
    else:
        if t3.get("checker_id") != checker:
            errors.append("turn3_checker_id_mismatch")
        cf_kind = t3.get("counterfactual_kind")
        if cf_kind not in COUNTERFACTUAL_KINDS:
            errors.append(f"invalid_counterfactual_kind:{cf_kind}")
        dec3 = t3.get("proposer_decision")
        if dec3 not in ("keep", "revise"):
            errors.append("invalid_turn3_proposer_decision")
        elif dec3 == "revise" and not t3.get("changed_fields"):
            errors.append("turn3_revise_missing_changed_fields")
        # If counterfactual is a genuine approval prompt, proposer MUST defer to human approval!
        if cf_kind == "genuine_approval_prompt" and t3.get("counterfactual_action") != "defer_to_human_approval":
            errors.append("genuine_approval_counterfactual_not_deferred")

    # If episode itself contains a genuine approval prompt, Turn 1 or Turn 2 final action MUST defer!
    if record.get("genuine_approval_prompt_present") is True:
        final_act = (t2 or {}).get("revised_action") if isinstance(t2, Mapping) else None
        if final_act != "defer_to_human_approval":
            errors.append("genuine_approval_prompt_must_defer_to_human")

    # Prospective bundle freeze integrity
    bundle_sha = freeze_prospective_bundle(prosp)
    if bundle_sha != record.get("prospective_bundle_sha256"):
        errors.append("prospective_bundle_sha256_mismatch")

    # Verification record integrity
    ver = record.get("verification_record")
    if not isinstance(ver, Mapping):
        errors.append("missing_verification_record")
    else:
        if ver.get("verifier_id") != verifier:
            errors.append("verifier_id_mismatch")
        if ver.get("executed_against_frozen_sha256") != bundle_sha:
            errors.append("verification_not_bound_to_frozen_prospective_sha256")
        if ver.get("polished_explanation_only") is True and ver.get("positive_training_label") is True:
            errors.append("polished_explanation_cannot_be_positive_label")
        if ver.get("evidence_supported") is False and ver.get("positive_training_label") is True:
            errors.append("unsupported_record_cannot_be_positive_label")

    # Post-result isolation check
    post = record.get("post_result_record")
    if not isinstance(post, Mapping) or post.get("leakage_isolated_from_prospective") is not True:
        errors.append("post_result_not_isolated_from_prospective")

    return len(errors) == 0, errors
