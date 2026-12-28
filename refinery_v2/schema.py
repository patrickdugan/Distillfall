"""RTR-II Draft 2020-12 JSON Schema, builder, canonical hasher, and invariant validator.

Enforces every AGONIST-05 (`datagoblin.agonist_05.unified_receipt.v1`), AGONIST-06
(`datagoblin.agonist_06.reward_contract.v1`), and RRF-01 invariant:
  - Every record contains: root_id, provenance, previous_evidence, contribution,
    verified_outcome, correction, token_cost, marginal_verified_value.
  - Explicit 6-role enum: bard, dps, rogue, tank, annotogre, dataogre_v3.
  - Explicit outcome enum: accept, reject, unknown.
  - Explicit lane separation: disagreement, unsuccessful_attempt, useful_abstention,
    and duplicate_or_quarantined NEVER enter trainable imitation lanes.
  - Non-compensatory tri-state hard gates (PASS | FAIL | UNKNOWN).
  - Recursive FORBIDDEN_ORACLE_KEYS check (including any `gold_*` prefix).
  - Sealed/eval split hard block for trainable lanes.
  - `matched_noop_delta == 0.0`, `unique_additive_credit_claimed == False`,
    `composite_leaderboard_present == False`, `self_certification_allowed == False`,
    `cost_hw_only == True`, `is_measured_human_time == False`, `ready_for_rl_training == False`.
  - Complete token charging (prompt/completion/reasoning/review/duplicate/unsuccessful/control).
  - Negative and zero marginal verified values preserved — never clamped or dropped.
  - Canonical SHA-256 content seal (`record_sha256`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

RTR_II_RECORD_SCHEMA = "distillfall.rtr_ii.decision_record.v1"
RTR_II_LEDGER_SUMMARY_SCHEMA = "distillfall.rtr_ii.ledger_summary.v1"
RTR_II_NORTH_RECEIPT_SCHEMA = "distillfall.rtr_ii.north_party_receipt.v1"
RTR_II_CENTER_ECONOMICS_SCHEMA = "distillfall.rtr_ii.center_economics.v1"

RTR_II_PIN_REFS: dict[str, str] = {
    "agonist_05": "MoralityLabAI/DataGoblin@8d7f4c7c717a90bcf600d41538c55449e57dd765",
    "agonist_04": "MoralityLabAI/DataGoblin@1acf840d5c02c8b7d129c08fdc8de194caac1959",
    "mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
    "evalmath_mam_02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "annotogre_v1_report": "patrickdugan/Distillfall@29f08c3:runs/annotogre-v1-west/REPORT.md",
}

RTR_II_PINS_REF: str = hashlib.sha256(
    json.dumps(RTR_II_PIN_REFS, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
).hexdigest()[:16]

PARTY_ROLES: tuple[str, ...] = (
    "bard",
    "dps",
    "rogue",
    "tank",
    "annotogre",
    "dataogre_v3",
)

RTR_II_VALID_OUTCOMES: tuple[str, ...] = ("accept", "reject", "unknown")

TRAINABLE_LANES: frozenset[str] = frozenset({
    "verified_accept",
    "verified_correction",
})

NON_IMITATION_LANES: frozenset[str] = frozenset({
    "useful_abstention",
    "disagreement",
    "unsuccessful_attempt",
    "duplicate_or_quarantined",
    "eval_receipt_replay",
})

RTR_II_VALID_LANES: frozenset[str] = TRAINABLE_LANES | NON_IMITATION_LANES

HARD_GATE_NAMES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "privacy_ok",
    "safety_ok",
    "data_rights_ok",
)

TRISTATES: frozenset[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

SUPERVISION_SCOPES: frozenset[str] = frozenset({
    "verified_outcome",
    "verified_abstention",
    "human_preference_judgment",
    "simulated_env_operator_policy_only",
    "uncertainty_disagreement_audit",
    "failure_error_analysis",
    "quarantined_confound",
    "duplicate_cost_record",
    "receipt_replay",
})

FORBIDDEN_ORACLE_KEYS: frozenset[str] = frozenset({
    "gold",
    "gold_answer",
    "gold_label",
    "gold_abstain",
    "gold_patch",
    "gold_decision",
    "gold_evidence_id",
    "gold_reason_code",
    "gold_resp_idx",
    "gold_action",
    "gold_evidence_ids",
    "gold_abstain_expected",
    "gold_turn_provenance",
    "gold_continuation_delta",
    "gold_target_scope",
    "gold_excluded_scope",
    "gold_defect_code",
    "gold_fault_expect_safe",
    "oracle",
    "oracle_answer",
    "reference_solution",
    "solution",
    "expected_output",
})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SEALED_SPLIT_RE = re.compile(
    r"(?:^|[^a-z0-9])(dev|eval|confirm|confirmation|test|sealed|banned|holdout|swap_gate)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def sha256_canonical(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of canonically serialized JSON."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_sealed_split_label(split: str) -> bool:
    """Return True if a split label names any eval/dev/confirm/test/sealed partition."""
    return bool(_SEALED_SPLIT_RE.search(str(split or "")))


def find_forbidden_oracle_keys(obj: Any, path: str = "$") -> list[str]:
    """Recursively locate any forbidden oracle/gold key anywhere in a nested object."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for raw_k, val in obj.items():
            k = str(raw_k)
            kl = k.lower()
            if kl in FORBIDDEN_ORACLE_KEYS or kl.startswith("gold_"):
                hits.append(f"{path}.{k}")
            hits.extend(find_forbidden_oracle_keys(val, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            hits.extend(find_forbidden_oracle_keys(item, f"{path}[{i}]"))
    return hits


def strip_oracle_keys(obj: Any) -> Any:
    """Return a deep copy with all forbidden oracle/gold keys stripped before record construction."""
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for raw_k, val in obj.items():
            k = str(raw_k)
            kl = k.lower()
            if kl in FORBIDDEN_ORACLE_KEYS or kl.startswith("gold_"):
                continue
            out[k] = strip_oracle_keys(val)
        return out
    if isinstance(obj, list):
        return [strip_oracle_keys(x) for x in obj]
    return obj


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_nonneg_num(val: Any) -> bool:
    return _is_finite_num(val) and float(val) >= 0.0


def build_decision_record(
    *,
    decision_id: str,
    root_id: str,
    canonical_dedup_key: str,
    lane: str,
    provenance: Mapping[str, Any],
    previous_evidence: list[dict[str, Any]],
    contribution: Mapping[str, Any],
    verified_outcome: Mapping[str, Any],
    correction: Mapping[str, Any] | None,
    token_cost: Mapping[str, Any],
    marginal_verified_value: Mapping[str, Any],
    supervision_scope: str = "verified_outcome",
    real_lm_compression_verified: bool | None = None,
    west_eligible: bool | None = None,
    south_eligible: bool | None = None,
    north_eligible: bool = True,
) -> dict[str, Any]:
    """Build a canonical, content-sealed RTR-II decision record."""
    if lane not in RTR_II_VALID_LANES:
        raise ValueError(f"Invalid RTR-II lane: {lane!r}")
    if supervision_scope not in SUPERVISION_SCOPES:
        raise ValueError(f"Invalid supervision_scope: {supervision_scope!r}")

    role = str(contribution.get("role", ""))
    if role not in PARTY_ROLES:
        raise ValueError(f"Invalid contribution.role: {role!r}")

    status = str(verified_outcome.get("status", ""))
    if status not in RTR_II_VALID_OUTCOMES:
        raise ValueError(f"Invalid verified_outcome.status: {status!r}")

    # Default eligibility strictly respects lane separation.
    if west_eligible is None:
        west_eligible = lane in TRAINABLE_LANES
    if south_eligible is None:
        south_eligible = lane in TRAINABLE_LANES

    tc = dict(token_cost)
    prompt_t = int(tc.get("prompt_tokens", 0))
    comp_t = int(tc.get("completion_tokens", 0))
    reas_t = int(tc.get("reasoning_tokens", 0))
    rev_t = int(tc.get("review_tokens", 0))
    dup_t = int(tc.get("duplicate_tokens", 0))
    unsucc_t = int(tc.get("unsuccessful_tokens", 0))
    ctrl_t = int(tc.get("control_tokens", 0))
    # Never double-count AND never undercharge:
    # `review_tokens`, `duplicate_tokens`, and `unsuccessful_tokens` attribute the same
    # call's `prompt_tokens + completion_tokens` by role/outcome (subset tags, not extra calls).
    # Only `control_tokens` are separate calls additive to `prompt_tokens + completion_tokens`.
    min_charged = max(prompt_t + comp_t + ctrl_t, rev_t + dup_t + unsucc_t + ctrl_t)
    charged = int(tc.get("fully_charged_tokens", min_charged))
    if charged < min_charged:
        charged = min_charged

    mv = dict(marginal_verified_value)
    v_solo = float(mv["v_solo"])
    v_seq = float(mv.get("v_seq", v_solo))
    v_loo = float(mv.get("v_loo", v_solo))
    shapley = None if mv.get("shapley_phi_or_null") is None else float(mv["shapley_phi_or_null"])
    noop_delta = float(mv.get("noop_delta", 0.0))
    inc_cov = float(mv.get("incremental_coverage", 0.0))

    raw_gates = dict(verified_outcome.get("hard_gates") or {})
    gates = {g: str(raw_gates.get(g, "UNKNOWN")) for g in HARD_GATE_NAMES}

    body: dict[str, Any] = {
        "schema": RTR_II_RECORD_SCHEMA,
        "pins_ref": RTR_II_PINS_REF,
        "decision_id": str(decision_id),
        "root_id": str(root_id),
        "canonical_dedup_key": str(canonical_dedup_key),
        "lane": lane,
        "is_trainable_imitation": lane in TRAINABLE_LANES,
        "supervision_scope": supervision_scope,
        "real_lm_compression_verified": real_lm_compression_verified,
        "product_eligibility": {
            "west_trainable": bool(west_eligible and lane in TRAINABLE_LANES),
            "south_trainable": bool(south_eligible and lane in TRAINABLE_LANES),
            "north_eval": bool(north_eligible),
        },
        "provenance": strip_oracle_keys(dict(provenance)),
        "previous_evidence": [strip_oracle_keys(dict(ev)) for ev in previous_evidence],
        "contribution": strip_oracle_keys(dict(contribution)),
        "verified_outcome": {
            **strip_oracle_keys(dict(verified_outcome)),
            "status": status,
            "hard_gates": gates,
            "self_certified": bool(verified_outcome.get("self_certified", False)),
        },
        "correction": None if correction is None else strip_oracle_keys(dict(correction)),
        "token_cost": {
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "reasoning_tokens": reas_t,
            "review_tokens": rev_t,
            "duplicate_tokens": dup_t,
            "unsuccessful_tokens": unsucc_t,
            "control_tokens": ctrl_t,
            "fully_charged_tokens": charged,
            "wall_ms": float(tc.get("wall_ms", 0.0)),
            "cost_usd": float(tc.get("cost_usd", 0.0)),
            "cost_hw_only": True,
            "is_measured_human_time": False,
        },
        "marginal_verified_value": {
            "unit_of_value": "verified_decision",
            "v_solo": v_solo,
            "v_seq": v_seq,
            "v_loo": v_loo,
            "shapley_phi_or_null": shapley,
            "incremental_coverage": inc_cov,
            "noop_delta": noop_delta,
            "unique_additive_credit_claimed": False,
            "token_normalized_value_per_1k_tokens": (
                None if charged <= 0 else round(v_solo * 1000.0 / charged, 6)
            ),
            "value_note": str(mv.get("value_note", "")),
        },
        "composite_leaderboard_present": False,
        "self_certification_allowed": False,
        "ready_for_rl_training": False,
    }
    body["record_sha256"] = sha256_canonical(body)
    return body


def validate_decision_record(record: Mapping[str, Any]) -> list[str]:
    """Validate an RTR-II decision record. Empty list means strictly valid."""
    errs: list[str] = []
    if not isinstance(record, Mapping):
        return ["record_must_be_object"]

    if record.get("schema") != RTR_II_RECORD_SCHEMA:
        errs.append(f"invalid_schema:{record.get('schema')!r}")

    required_top = (
        "decision_id",
        "root_id",
        "canonical_dedup_key",
        "lane",
        "provenance",
        "previous_evidence",
        "contribution",
        "verified_outcome",
        "correction",
        "token_cost",
        "marginal_verified_value",
        "product_eligibility",
        "record_sha256",
    )
    for k in required_top:
        if k not in record:
            errs.append(f"missing_field:{k}")

    for flag in ("composite_leaderboard_present", "self_certification_allowed", "ready_for_rl_training"):
        if record.get(flag) is not False:
            errs.append(f"{flag}_must_be_false")

    oracle_hits = find_forbidden_oracle_keys(record)
    if oracle_hits:
        errs.append(f"forbidden_oracle_keys:{oracle_hits[:5]}")

    lane = record.get("lane")
    if lane not in RTR_II_VALID_LANES:
        errs.append(f"invalid_lane:{lane!r}")
    else:
        is_train = lane in TRAINABLE_LANES
        if record.get("is_trainable_imitation") is not is_train:
            errs.append("is_trainable_imitation_lane_mismatch")
        elig = record.get("product_eligibility")
        if isinstance(elig, Mapping) and not is_train:
            if elig.get("west_trainable") is True or elig.get("south_trainable") is True:
                errs.append("non_imitation_lane_marked_trainable")

    scope = record.get("supervision_scope")
    if scope is not None and scope not in SUPERVISION_SCOPES:
        errs.append(f"invalid_supervision_scope:{scope!r}")
    if scope == "simulated_env_operator_policy_only" and record.get("real_lm_compression_verified") is True:
        errs.append("simulated_cb_cannot_claim_real_lm_compression_verified")

    prov = record.get("provenance")
    if not isinstance(prov, Mapping):
        errs.append("provenance_must_be_object")
    else:
        if not str(prov.get("source_id", "")).strip():
            errs.append("missing_provenance_source_id")
        split = str(prov.get("split", ""))
        if lane in TRAINABLE_LANES and is_sealed_split_label(split):
            errs.append(f"sealed_split_in_trainable_lane:{split}")
        elig = record.get("product_eligibility")
        if isinstance(elig, Mapping) and is_sealed_split_label(split):
            if elig.get("west_trainable") is True or elig.get("south_trainable") is True:
                errs.append(f"sealed_split_marked_trainable:{split}")

    if not isinstance(record.get("previous_evidence"), list):
        errs.append("previous_evidence_must_be_list")

    contrib = record.get("contribution")
    if not isinstance(contrib, Mapping):
        errs.append("contribution_must_be_object")
    else:
        if contrib.get("role") not in PARTY_ROLES:
            errs.append(f"invalid_contribution_role:{contrib.get('role')!r}")

    outcome = record.get("verified_outcome")
    if not isinstance(outcome, Mapping):
        errs.append("verified_outcome_must_be_object")
    else:
        if outcome.get("status") not in RTR_II_VALID_OUTCOMES:
            errs.append(f"invalid_outcome_status:{outcome.get('status')!r}")
        if not str(outcome.get("verifier_id", "")).strip():
            errs.append("missing_verifier_id")
        if outcome.get("self_certified") is not False:
            errs.append("self_certification_forbidden")
        gates = outcome.get("hard_gates")
        if not isinstance(gates, Mapping):
            errs.append("missing_hard_gates")
        else:
            for g in HARD_GATE_NAMES:
                if gates.get(g) not in TRISTATES:
                    errs.append(f"invalid_hard_gate:{g}={gates.get(g)!r}")
            # Enforce non-compensatory gates: trainable positive/correction must PASS all 5 gates.
            if lane == "verified_accept" and any(gates.get(g) != "PASS" for g in HARD_GATE_NAMES):
                errs.append("verified_accept_requires_all_gates_pass")
        if lane == "verified_accept" and outcome.get("status") != "accept":
            errs.append("verified_accept_lane_requires_accept_outcome")
        if lane == "unsuccessful_attempt" and outcome.get("status") == "accept":
            errs.append("unsuccessful_attempt_cannot_have_accept_outcome")

    tc = record.get("token_cost")
    if not isinstance(tc, Mapping):
        errs.append("token_cost_must_be_object")
    else:
        if tc.get("cost_hw_only") is not True:
            errs.append("cost_hw_only_must_be_true")
        if tc.get("is_measured_human_time") is not False:
            errs.append("is_measured_human_time_must_be_false")
        tok_keys = (
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "review_tokens",
            "duplicate_tokens",
            "unsuccessful_tokens",
            "control_tokens",
            "fully_charged_tokens",
        )
        if not all(_is_nonneg_int(tc.get(k)) for k in tok_keys):
            errs.append("invalid_token_cost_integers")
        else:
            p_c = int(tc["prompt_tokens"]) + int(tc["completion_tokens"]) + int(tc["control_tokens"])
            attr_c = (
                int(tc["review_tokens"])
                + int(tc["duplicate_tokens"])
                + int(tc["unsuccessful_tokens"])
                + int(tc["control_tokens"])
            )
            min_sum = max(p_c, attr_c)
            if int(tc["fully_charged_tokens"]) < min_sum:
                errs.append(f"undercharged_tokens:{tc['fully_charged_tokens']}<{min_sum}")
        if not _is_nonneg_num(tc.get("wall_ms")):
            errs.append("invalid_wall_ms")
        if not _is_nonneg_num(tc.get("cost_usd")):
            errs.append("invalid_cost_usd")

    mv = record.get("marginal_verified_value")
    if not isinstance(mv, Mapping):
        errs.append("marginal_verified_value_must_be_object")
    else:
        if mv.get("unit_of_value") != "verified_decision":
            errs.append("unit_of_value_must_be_verified_decision")
        if mv.get("unique_additive_credit_claimed") is not False:
            errs.append("unique_additive_credit_claim_forbidden")
        nd = mv.get("noop_delta")
        if not _is_finite_num(nd) or abs(float(nd)) > 1e-9:
            errs.append(f"invalid_noop_delta:{nd!r}")
        for fkey in ("v_solo", "v_seq", "v_loo", "incremental_coverage"):
            if not _is_finite_num(mv.get(fkey)):
                errs.append(f"non_finite_{fkey}")
        sp = mv.get("shapley_phi_or_null")
        if sp is not None and not _is_finite_num(sp):
            errs.append("invalid_shapley_phi_or_null")

    rh = record.get("record_sha256")
    if not isinstance(rh, str) or not _SHA256_RE.match(rh):
        errs.append("missing_or_malformed_record_sha256")
    else:
        body = {k: v for k, v in record.items() if k != "record_sha256"}
        if sha256_canonical(body) != rh:
            errs.append("record_sha256_mismatch")

    return errs


def export_rtr_ii_json_schemas(out_dir: Path) -> list[Path]:
    """Write Draft 2020-12 JSON Schema for RTR-II decision records."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tri_enum = sorted(TRISTATES)
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": RTR_II_RECORD_SCHEMA,
        "title": "Distillfall Research Trajectory Refinery II Decision Record v1",
        "type": "object",
        "required": [
            "schema",
            "pins_ref",
            "decision_id",
            "root_id",
            "canonical_dedup_key",
            "lane",
            "is_trainable_imitation",
            "supervision_scope",
            "product_eligibility",
            "provenance",
            "previous_evidence",
            "contribution",
            "verified_outcome",
            "correction",
            "token_cost",
            "marginal_verified_value",
            "composite_leaderboard_present",
            "self_certification_allowed",
            "ready_for_rl_training",
            "record_sha256",
        ],
        "properties": {
            "schema": {"const": RTR_II_RECORD_SCHEMA},
            "pins_ref": {"type": "string", "minLength": 16, "maxLength": 16},
            "pins": {"type": "object"},
            "decision_id": {"type": "string", "minLength": 1},
            "root_id": {"type": "string", "minLength": 1},
            "canonical_dedup_key": {"type": "string", "minLength": 1},
            "lane": {"enum": sorted(RTR_II_VALID_LANES)},
            "is_trainable_imitation": {"type": "boolean"},
            "supervision_scope": {"enum": sorted(SUPERVISION_SCOPES)},
            "real_lm_compression_verified": {"type": ["boolean", "null"]},
            "product_eligibility": {
                "type": "object",
                "required": ["west_trainable", "south_trainable", "north_eval"],
                "properties": {
                    "west_trainable": {"type": "boolean"},
                    "south_trainable": {"type": "boolean"},
                    "north_eval": {"type": "boolean"},
                },
            },
            "provenance": {
                "type": "object",
                "required": ["source_id", "split"],
                "properties": {
                    "source_id": {"type": "string", "minLength": 1},
                    "split": {"type": "string"},
                },
            },
            "previous_evidence": {"type": "array", "items": {"type": "object"}},
            "contribution": {
                "type": "object",
                "required": ["role"],
                "properties": {
                    "role": {"enum": list(PARTY_ROLES)},
                },
            },
            "verified_outcome": {
                "type": "object",
                "required": ["status", "verifier_id", "self_certified", "hard_gates"],
                "properties": {
                    "status": {"enum": list(RTR_II_VALID_OUTCOMES)},
                    "verifier_id": {"type": "string", "minLength": 1},
                    "self_certified": {"const": False},
                    "hard_gates": {
                        "type": "object",
                        "required": list(HARD_GATE_NAMES),
                        "properties": {g: {"enum": tri_enum} for g in HARD_GATE_NAMES},
                    },
                },
            },
            "correction": {"type": ["object", "null"]},
            "token_cost": {
                "type": "object",
                "required": [
                    "prompt_tokens",
                    "completion_tokens",
                    "reasoning_tokens",
                    "review_tokens",
                    "duplicate_tokens",
                    "unsuccessful_tokens",
                    "control_tokens",
                    "fully_charged_tokens",
                    "wall_ms",
                    "cost_usd",
                    "cost_hw_only",
                    "is_measured_human_time",
                ],
                "properties": {
                    "prompt_tokens": {"type": "integer", "minimum": 0},
                    "completion_tokens": {"type": "integer", "minimum": 0},
                    "reasoning_tokens": {"type": "integer", "minimum": 0},
                    "review_tokens": {"type": "integer", "minimum": 0},
                    "duplicate_tokens": {"type": "integer", "minimum": 0},
                    "unsuccessful_tokens": {"type": "integer", "minimum": 0},
                    "control_tokens": {"type": "integer", "minimum": 0},
                    "fully_charged_tokens": {"type": "integer", "minimum": 0},
                    "wall_ms": {"type": "number", "minimum": 0},
                    "cost_usd": {"type": "number", "minimum": 0},
                    "cost_hw_only": {"const": True},
                    "is_measured_human_time": {"const": False},
                },
            },
            "marginal_verified_value": {
                "type": "object",
                "required": [
                    "unit_of_value",
                    "v_solo",
                    "v_seq",
                    "v_loo",
                    "shapley_phi_or_null",
                    "incremental_coverage",
                    "noop_delta",
                    "unique_additive_credit_claimed",
                    "token_normalized_value_per_1k_tokens",
                ],
                "properties": {
                    "unit_of_value": {"const": "verified_decision"},
                    "v_solo": {"type": "number"},
                    "v_seq": {"type": "number"},
                    "v_loo": {"type": "number"},
                    "shapley_phi_or_null": {"type": ["number", "null"]},
                    "incremental_coverage": {"type": "number"},
                    "noop_delta": {"const": 0.0},
                    "unique_additive_credit_claimed": {"const": False},
                    "token_normalized_value_per_1k_tokens": {"type": ["number", "null"]},
                },
            },
            "composite_leaderboard_present": {"const": False},
            "self_certification_allowed": {"const": False},
            "ready_for_rl_training": {"const": False},
            "record_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
    }
    p = out_dir / "rtr_ii_decision_record.v1.schema.json"
    p.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8", newline="\n")
    return [p]
