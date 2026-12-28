"""RTR-II product exporters from a single validated decision ledger.

Produces all four outputs from the same farm without cross-contaminating lanes:
  - West   : annotation & custody trainable JSONL + strictly separate non-imitation JSONLs
             (disagreement, useful_abstention, unsuccessful_attempt, duplicate_or_quarantined)
  - South  : contribution-quality JSONL (AGONIST-06 compatible, preserving negatives & zeros)
  - North  : party-evaluation receipt (per-role yield, accept/reject/unknown calibration,
             Rogue counterexample yield, AnnotOgre vs DataOgre V3 routing stats, 6/6 controls)
  - Center : acquisition-cost economics (marginal verified value per 1k tokens, per independent
             root, per wall-s, per USD; acquisition-worth verdicts vs AGONIST-05 headroom gate)
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .controls import run_rtr_ii_falsifying_controls
from .schema import (
    NON_IMITATION_LANES,
    PARTY_ROLES,
    RTR_II_CENTER_ECONOMICS_SCHEMA,
    RTR_II_NORTH_RECEIPT_SCHEMA,
    RTR_II_PIN_REFS,
    TRAINABLE_LANES,
    is_sealed_split_label,
    sha256_canonical,
    validate_decision_record,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return sha256_canonical([r["record_sha256"] for r in rows])


def _aggregate_economics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    unique_roots = {r["root_id"] for r in rows}
    unique_dedup = {r["canonical_dedup_key"] for r in rows}
    lane_counts = Counter(r["lane"] for r in rows)
    outcome_counts = Counter(r["verified_outcome"]["status"] for r in rows)
    scope_counts = Counter(r["supervision_scope"] for r in rows)

    total_tok = sum(int(r["token_cost"]["fully_charged_tokens"]) for r in rows)
    prompt_tok = sum(int(r["token_cost"]["prompt_tokens"]) for r in rows)
    comp_tok = sum(int(r["token_cost"]["completion_tokens"]) for r in rows)
    reas_tok = sum(int(r["token_cost"]["reasoning_tokens"]) for r in rows)
    rev_tok = sum(int(r["token_cost"]["review_tokens"]) for r in rows)
    dup_tok = sum(int(r["token_cost"]["duplicate_tokens"]) for r in rows)
    unsucc_tok = sum(int(r["token_cost"]["unsuccessful_tokens"]) for r in rows)
    ctrl_tok = sum(int(r["token_cost"]["control_tokens"]) for r in rows)
    overhead_nonoverlap_tok = sum(
        min(
            int(r["token_cost"]["fully_charged_tokens"]),
            max(int(r["token_cost"]["duplicate_tokens"]), int(r["token_cost"]["unsuccessful_tokens"]))
            + int(r["token_cost"]["control_tokens"]),
        )
        for r in rows
    )
    wall_ms = sum(float(r["token_cost"]["wall_ms"]) for r in rows)
    cost_usd = sum(float(r["token_cost"]["cost_usd"]) for r in rows)

    vals = [float(r["marginal_verified_value"]["v_solo"]) for r in rows]
    pos_mass = sum(v for v in vals if v > 1e-12)
    neg_mass = sum(v for v in vals if v < -1e-12)
    n_pos = sum(1 for v in vals if v > 1e-12)
    n_zero = sum(1 for v in vals if abs(v) <= 1e-12)
    n_neg = sum(1 for v in vals if v < -1e-12)
    net_val = pos_mass + neg_mass

    trainable_n = sum(lane_counts[ln] for ln in TRAINABLE_LANES)
    trainable_unique_roots = {r["root_id"] for r in rows if r["lane"] in TRAINABLE_LANES}
    n = len(rows)

    worth_verdict: str
    if n == 0:
        worth_verdict = "EMPTY_NO_DATA"
    elif trainable_n == 0:
        if lane_counts["eval_receipt_replay"]:
            worth_verdict = "EVAL_REPLAY_NORTH_CENTER_ONLY"
        elif lane_counts["disagreement"] or lane_counts["useful_abstention"]:
            worth_verdict = "AUDIT_OR_ABSTENTION_LANE_ONLY"
        else:
            worth_verdict = "NOT_WORTH_IMITATION_QUARANTINE_OR_FAILED"
    elif net_val <= 0.0:
        worth_verdict = "NEGATIVE_OR_ZERO_NET_VALUE_HOLD"
    elif total_tok > 0 and (net_val * 1000.0 / total_tok) < 0.5:
        worth_verdict = "LOW_YIELD_PER_1K_TOKENS_AUDIT_COST"
    elif len(trainable_unique_roots) / max(1, n) < 0.25:
        worth_verdict = "HEAVILY_DUPLICATED_LOW_ROOT_YIELD"
    else:
        worth_verdict = "POSITIVE_NET_VERIFIED_YIELD"

    return {
        "n_records": n,
        "n_unique_roots": len(unique_roots),
        "n_unique_dedup_keys": len(unique_dedup),
        "n_trainable_records": trainable_n,
        "n_trainable_unique_roots": len(trainable_unique_roots),
        "unique_root_yield_ratio": round(len(unique_roots) / n, 4) if n else 0.0,
        "trainable_root_yield_ratio": round(len(trainable_unique_roots) / n, 4) if n else 0.0,
        "lane_counts": {k: int(lane_counts[k]) for k in sorted(TRAINABLE_LANES | NON_IMITATION_LANES)},
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "supervision_scope_counts": dict(sorted(scope_counts.items())),
        "token_buckets": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "reasoning_tokens": reas_tok,
            "review_tokens": rev_tok,
            "duplicate_tokens": dup_tok,
            "unsuccessful_tokens": unsucc_tok,
            "control_tokens": ctrl_tok,
            "fully_charged_tokens": total_tok,
            "wasted_or_overhead_token_share": (
                round(overhead_nonoverlap_tok / total_tok, 4) if total_tok > 0 else None
            ),
        },
        "verified_value": {
            "n_positive": n_pos,
            "n_zero_preserved": n_zero,
            "n_negative_preserved": n_neg,
            "positive_mass": round(pos_mass, 4),
            "negative_mass": round(neg_mass, 4),
            "net_verified_value": round(net_val, 4),
            "net_value_per_independent_root": round(net_val / len(unique_roots), 4) if unique_roots else None,
            "net_value_per_1k_charged_tokens": round(net_val * 1000.0 / total_tok, 4) if total_tok > 0 else None,
            "net_value_per_wall_s": round(net_val / (wall_ms / 1000.0), 4) if wall_ms > 0 else None,
            "note": "total_value and token_normalized_value reported strictly separately (MECHANISM-03 §1)",
        },
        "wall_s_total": round(wall_ms / 1000.0, 3),
        "cost_usd_total": round(cost_usd, 6),
        "cost_hw_only": True,
        "is_measured_human_time": False,
        "acquisition_worth_verdict": worth_verdict,
    }


def export_four_products(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    run_label: str,
    det_baseline_rate: float | None = None,
    headroom_min_gap: float = 0.10,
    extra_north_notes: dict[str, Any] | None = None,
    extra_source_exclusions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate every record and export West, South, North, and Center artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard fail-closed validation before any export.
    bad = []
    for r in records:
        errs = validate_decision_record(r)
        if errs:
            bad.append((r.get("decision_id"), errs[:3]))
    if bad:
        raise ValueError(f"Refusing to export {len(bad)} invalid RTR-II records; first={bad[:3]}")

    # --- 1. WEST (annotation & custody data + strictly separate non-imitation lanes) ---
    west_dir = out_dir / "west"
    west_trainable = [
        r for r in records
        if r["product_eligibility"]["west_trainable"]
        and r["lane"] in TRAINABLE_LANES
        and not is_sealed_split_label(str(r["provenance"].get("split", "")))
    ]
    west_abstention = [r for r in records if r["lane"] == "useful_abstention"]
    west_disagree = [r for r in records if r["lane"] == "disagreement"]
    west_unsucc = [r for r in records if r["lane"] == "unsuccessful_attempt"]
    west_quarantine = [r for r in records if r["lane"] == "duplicate_or_quarantined"]
    north_replay = [r for r in records if r["lane"] == "eval_receipt_replay"]

    west_hashes = {
        "trainable_annotation_custody_sha256": _write_jsonl(west_dir / "west_annotation_custody.jsonl", west_trainable),
        "useful_abstention_sha256": _write_jsonl(west_dir / "west_useful_abstention.jsonl", west_abstention),
        "disagreement_sha256": _write_jsonl(west_dir / "west_disagreement.jsonl", west_disagree),
        "unsuccessful_attempt_sha256": _write_jsonl(west_dir / "west_unsuccessful_attempt.jsonl", west_unsucc),
        "duplicate_or_quarantined_sha256": _write_jsonl(west_dir / "west_duplicate_or_quarantined.jsonl", west_quarantine),
        "eval_receipt_replay_sha256": _write_jsonl(out_dir / "north_eval_receipt_replay.jsonl", north_replay),
    }

    # --- 2. SOUTH (contribution-quality data; negative & zero values preserved!) ---
    south_dir = out_dir / "south"
    south_trainable = [
        r for r in records
        if r["product_eligibility"]["south_trainable"]
        and r["lane"] in TRAINABLE_LANES
        and not is_sealed_split_label(str(r["provenance"].get("split", "")))
    ]
    # Full contribution audit ledger (all outcomes, negatives & zeros intact — NEVER for raw SFT!)
    south_full_audit = [
        {
            "decision_id": r["decision_id"],
            "root_id": r["root_id"],
            "canonical_dedup_key": r["canonical_dedup_key"],
            "role": r["contribution"]["role"],
            "lane": r["lane"],
            "is_trainable_imitation": r["is_trainable_imitation"],
            "outcome": r["verified_outcome"]["status"],
            "verifier_id": r["verified_outcome"]["verifier_id"],
            "hard_gates": r["verified_outcome"]["hard_gates"],
            "v_solo": r["marginal_verified_value"]["v_solo"],
            "v_seq": r["marginal_verified_value"]["v_seq"],
            "v_loo": r["marginal_verified_value"]["v_loo"],
            "shapley_phi_or_null": r["marginal_verified_value"]["shapley_phi_or_null"],
            "noop_delta": r["marginal_verified_value"]["noop_delta"],
            "fully_charged_tokens": r["token_cost"]["fully_charged_tokens"],
            "token_normalized_value_per_1k_tokens": r["marginal_verified_value"]["token_normalized_value_per_1k_tokens"],
            "supervision_scope": r["supervision_scope"],
            "real_lm_compression_verified": r["real_lm_compression_verified"],
            "record_sha256": r["record_sha256"],
        }
        for r in records
    ]
    south_hashes = {
        "south_trainable_verified_sha256": _write_jsonl(south_dir / "south_trainable_verified.jsonl", south_trainable),
        "south_contribution_audit_sha256": _write_jsonl(south_dir / "south_contribution_audit_full.jsonl", south_full_audit),
    }

    # --- 3. NORTH (party-evaluation receipt + falsifying controls) ---
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_role[str(r["contribution"]["role"])].append(r)

    role_stats: dict[str, Any] = {}
    for role in PARTY_ROLES:
        rr = by_role.get(role, [])
        role_stats[role] = _aggregate_economics(rr)

    # Check Rogue counterexample precision and AnnotOgre vs DataOgre V3 routing split.
    rogue_rows = by_role.get("rogue", [])
    rogue_verified_hits = sum(1 for r in rogue_rows if r["verified_outcome"]["status"] == "accept")
    annot_rows = by_role.get("annotogre", [])
    v3_rows = by_role.get("dataogre_v3", [])

    controls = run_rtr_ii_falsifying_controls()
    north_body: dict[str, Any] = {
        "schema": RTR_II_NORTH_RECEIPT_SCHEMA,
        "run_label": run_label,
        "pins": dict(RTR_II_PIN_REFS),
        "composite_leaderboard_present": False,
        "self_certification_allowed": False,
        "ready_for_rl_training": False,
        "role_summaries": role_stats,
        "party_diagnostics": {
            "rogue_counterexamples_submitted": len(rogue_rows),
            "rogue_counterexamples_verified_hits": rogue_verified_hits,
            "rogue_precision": round(rogue_verified_hits / len(rogue_rows), 4) if rogue_rows else None,
            "annotogre_calls": len(annot_rows),
            "annotogre_tokens": sum(int(r["token_cost"]["fully_charged_tokens"]) for r in annot_rows),
            "dataogre_v3_escalations": len(v3_rows),
            "dataogre_v3_tokens": sum(int(r["token_cost"]["fully_charged_tokens"]) for r in v3_rows),
            "escalation_rate_v3_over_annot": (
                round(len(v3_rows) / len(annot_rows), 4) if annot_rows else None
            ),
        },
        "falsifying_controls": controls,
        "source_exclusions": dict(extra_source_exclusions or {}),
        "notes": dict(extra_north_notes or {}),
    }
    north_body["receipt_sha256"] = sha256_canonical(north_body)
    north_path = out_dir / "north_party_eval_receipt.json"
    north_path.write_text(json.dumps(north_body, indent=2) + "\n", encoding="utf-8", newline="\n")

    # --- 4. CENTER (acquisition-cost economics per source family & overall) ---
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_source[str(r["provenance"].get("source_id", "unknown"))].append(r)

    source_econ = {src: _aggregate_economics(rows) for src, rows in sorted(by_source.items())}
    overall = _aggregate_economics(records)

    headroom: dict[str, Any]
    if det_baseline_rate is not None:
        gap = round(1.0 - float(det_baseline_rate), 4)
        headroom = {
            "det_baseline_rate": round(float(det_baseline_rate), 4),
            "unresolved_gap": gap,
            "min_unresolved_gap_required": headroom_min_gap,
            "meets_agonist05_headroom_gate": gap >= headroom_min_gap,
        }
    else:
        headroom = {"note": "no_det_baseline_rate_supplied_for_this_ledger"}

    center_body: dict[str, Any] = {
        "schema": RTR_II_CENTER_ECONOMICS_SCHEMA,
        "run_label": run_label,
        "pins": dict(RTR_II_PIN_REFS),
        "composite_leaderboard_present": False,
        "cost_hw_only": True,
        "is_measured_human_time": False,
        "ready_for_rl_training": False,
        "overall": overall,
        "by_source_family": source_econ,
        "by_role": role_stats,
        "agonist05_headroom_gate": headroom,
        "artifact_integrity": {
            "west": west_hashes,
            "south": south_hashes,
            "north_receipt_sha256": north_body["receipt_sha256"],
        },
        "lane_non_contamination_check": {
            "west_trainable_count": len(west_trainable),
            "west_abstention_isolated": len(west_abstention),
            "west_disagreement_isolated": len(west_disagree),
            "west_unsuccessful_isolated": len(west_unsucc),
            "west_quarantine_isolated": len(west_quarantine),
            "north_eval_receipt_replay_isolated": len(north_replay),
            "south_trainable_count": len(south_trainable),
            "south_full_audit_count": len(south_full_audit),
            "sealed_split_leaks_in_trainable": sum(
                1 for r in (west_trainable + south_trainable)
                if is_sealed_split_label(str(r["provenance"].get("split", "")))
            ),
            "non_imitation_leaks_in_trainable": sum(
                1 for r in (west_trainable + south_trainable)
                if r["lane"] in NON_IMITATION_LANES
            ),
        },
    }
    center_body["economics_sha256"] = sha256_canonical(center_body)
    center_path = out_dir / "center_economics.json"
    center_path.write_text(json.dumps(center_body, indent=2) + "\n", encoding="utf-8", newline="\n")

    return {
        "west_hashes": west_hashes,
        "south_hashes": south_hashes,
        "north_path": str(north_path),
        "center_path": str(center_path),
        "north_sha256": north_body["receipt_sha256"],
        "center_sha256": center_body["economics_sha256"],
        "overall": overall,
        "controls_all_passed": controls["all_passed"],
    }
