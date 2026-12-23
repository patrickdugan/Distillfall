"""Common trajectory compiler between Distillfall's data registry and sequence packer.

Turns heterogeneous reasoning/agentic trajectories (OpenResearcher Harmony browser episodes,
OpenThoughts3 multi-rollout reasoning, Nemotron-Post-Training-v1, ToolACE, Distillfall
Pocket Goblin companion repairs, and on-policy rollouts) into indivisible, root-tracked
`CompiledDecisionUnit` records suitable for deterministic 8K sequence packing.

Core scientific & hygiene invariants:
  1. One independently verified decision per training unit, retaining the necessary
     preceding evidence (bounded to fit `max_pack_tokens`), chosen action, outcome
     (`positive` | `repair` | `abstention`), optional repair delta, and canonical `root_id`.
  2. Never conflate `status="success"` with independent verification: each unit records
     `verification_status` (`independently_verified` | `source_self_reported_success` |
     `unverified`), and strict admission keeps only `independently_verified` units unless
     the caller explicitly requests structural dry-run compilation.
  3. All variants of a `root_id` (e.g., OpenResearcher `seed_42..seed_57`, OpenThoughts3
     16x rollouts, retries, and repairs) are locked to the exact same split (`train`/`dev`/`test`).
  4. Anti-repetition & coverage gating BEFORE packing: caps variants/repeats per `root_id`
     and checks per-family `min_unique_roots`, `min_supervised_tokens`, and outcome balance
     instead of manufacturing coverage via 30x repetition.
  5. Teacher repairs and published text trajectories stay strictly `is_on_policy_rlvr=False`,
     and published trajectories stay `has_teacher_logits=False`, `has_activation_traces=False`.
  6. Evaluation benchmarks (UniComp/ACBench/LLMCBench/DeepResearch) are blocked from training.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .aux_eval import check_task_contamination
from .aux_registry import (
    AUXILIARY_TEACHER_DATASETS,
    check_dataset_license_gate,
    is_nemotron_external_stub,
)
from .openresearcher_audit import audit_openresearcher_row, find_local_filesystem_paths
from .repair_queue import SplitGuard

COMPILER_SCHEMA = "distillfall.decision_unit.v1"
PACK_MANIFEST_SCHEMA = "distillfall.pack_manifest.v1"
DEFAULT_MAX_PACK_TOKENS = 8192

TokenCounter = Callable[[str], int]
VerifierFn = Callable[[Mapping[str, Any]], tuple[bool, str]]


def approx_token_count(text: str) -> int:
    """Deterministic tokenizer-free estimate (`ceil(chars / 4)`), swappable for a real tokenizer."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def assign_root_split(
    root_id: str,
    *,
    dev_fraction: float = 0.05,
    test_fraction: float = 0.05,
    salt: str = "distillfall_root_split_v1",
) -> str:
    """Deterministically map a canonical `root_id` to `train`, `dev`, or `test`."""
    if dev_fraction < 0.0 or test_fraction < 0.0 or (dev_fraction + test_fraction) >= 1.0:
        raise ValueError("Split fractions must be non-negative and sum to < 1.0")
    h = hashlib.sha256(f"{salt}:{root_id}".encode("utf-8")).hexdigest()[:8]
    bucket = int(h, 16) / float(0xFFFFFFFF)
    if bucket < test_fraction:
        return "test"
    if bucket < (test_fraction + dev_fraction):
        return "dev"
    return "train"


@dataclass(frozen=True)
class CompiledDecisionUnit:
    """Indivisible decision-level training unit emitted by the trajectory compiler."""

    unit_id: str
    source_dataset: str
    family: str
    root_id: str
    variant_id: str
    split: str
    decision_index: int
    preceding_evidence: list[dict[str, Any]]
    evidence_ids: list[str]
    evidence_truncated: bool
    chosen_action: dict[str, Any]
    outcome: str  # "positive" | "repair" | "abstention"
    verification_status: str  # "independently_verified" | "source_self_reported_success" | "unverified"
    verifier_ref: str | None
    repair: dict[str, Any] | None
    source_lane: str
    is_on_policy_rlvr: bool
    modality: str
    has_teacher_logits: bool
    has_activation_traces: bool
    estimated_total_tokens: int
    estimated_supervised_tokens: int
    estimate_method: str = "approx_chars_div_4"
    downstream_eval_family: str | None = None
    schema: str = COMPILER_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FamilyCoveragePolicy:
    """Minimum unique-root and balance floors enforced per family BEFORE packing."""

    min_unique_roots: int = 1
    min_supervised_tokens: int = 1
    max_root_repetition: int = 2
    max_variants_per_root: int = 2
    min_repair_share: float = 0.0
    min_abstention_share: float = 0.0
    max_single_outcome_share: float = 1.0


@dataclass(frozen=True)
class CompiledPack:
    pack_id: str
    split: str
    max_pack_tokens: int
    used_tokens: int
    supervised_tokens: int
    unit_ids: list[str]
    root_ids: list[str]
    families: list[str]


def _make_unit_id(source_dataset: str, root_id: str, variant_id: str, decision_index: int, action: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {
            "src": source_dataset,
            "root": root_id,
            "var": variant_id,
            "idx": decision_index,
            "act": action,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _bounded_evidence_window(
    evidence_items: Sequence[Mapping[str, Any]],
    *,
    prompt_tokens: int,
    action_tokens: int,
    max_pack_tokens: int,
    token_counter: TokenCounter,
    reserve_tokens: int = 64,
) -> tuple[list[dict[str, Any]], bool]:
    """Retain the most recent preceding evidence fitting cleanly inside `max_pack_tokens`."""
    budget = max(0, max_pack_tokens - prompt_tokens - action_tokens - reserve_tokens)
    kept_rev: list[dict[str, Any]] = []
    used = 0
    truncated = False
    for ev in reversed(evidence_items):
        text = str(ev.get("content") or "")
        cost = token_counter(text)
        if used + cost <= budget:
            kept_rev.append(dict(ev))
            used += cost
        elif not kept_rev and budget >= 64:
            # Keep a bounded excerpt of the immediately preceding observation rather than dropping all evidence.
            char_cap = max(64, (budget - used) * 4)
            excerpt = text[:char_cap]
            kept_rev.append({**dict(ev), "content": excerpt, "excerpted": True})
            used += token_counter(excerpt)
            truncated = True
            break
        else:
            truncated = True
            break
    kept_rev.reverse()
    if len(kept_rev) < len(evidence_items):
        truncated = True
    return kept_rev, truncated


def _build_unit(
    *,
    source_dataset: str,
    family: str,
    root_id: str,
    variant_id: str,
    split: str,
    decision_index: int,
    prompt_text: str,
    prior_evidence: Sequence[Mapping[str, Any]],
    chosen_action: Mapping[str, Any],
    reasoning_text: str = "",
    outcome: str,
    verification_status: str,
    verifier_ref: str | None,
    repair: Mapping[str, Any] | None = None,
    source_lane: str,
    is_on_policy_rlvr: bool,
    modality: str,
    has_teacher_logits: bool = False,
    has_activation_traces: bool = False,
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
    token_counter: TokenCounter = approx_token_count,
    downstream_eval_family: str | None = None,
    strip_text: bool = False,
) -> tuple[CompiledDecisionUnit | None, str | None]:
    """Build one indivisible decision unit; refuses to emit if prompt+action alone exceeds pack budget."""
    action_dict = dict(chosen_action)
    action_text = json.dumps(action_dict, sort_keys=True, ensure_ascii=False)
    prompt_toks = token_counter(prompt_text)
    action_toks = token_counter(action_text)
    reason_toks = token_counter(reasoning_text) if reasoning_text else 0
    supervised_toks = action_toks + reason_toks
    if prompt_toks + supervised_toks + 32 > max_pack_tokens:
        return None, "decision_action_exceeds_pack_tokens"

    kept_ev, ev_trunc = _bounded_evidence_window(
        prior_evidence,
        prompt_tokens=prompt_toks,
        action_tokens=supervised_toks,
        max_pack_tokens=max_pack_tokens,
        token_counter=token_counter,
    )
    ev_toks = sum(token_counter(str(e.get("content") or "")) for e in kept_ev)
    ev_ids = [str(e.get("evidence_id") or f"ev_{i}") for i, e in enumerate(kept_ev)]
    total_toks = prompt_toks + ev_toks + supervised_toks

    if strip_text:
        kept_ev = [
            {
                "evidence_id": str(e.get("evidence_id") or f"ev_{i}"),
                "source": e.get("source"),
                "approx_tokens": token_counter(str(e.get("content") or "")),
                "excerpted": bool(e.get("excerpted", False)),
            }
            for i, e in enumerate(kept_ev)
        ]
        action_dict = {
            "action_type": action_dict.get("action_type"),
            "recipient": action_dict.get("recipient"),
            "content_sha256_16": hashlib.sha256(action_text.encode("utf-8")).hexdigest()[:16],
            "approx_tokens": supervised_toks,
        }

    unit = CompiledDecisionUnit(
        unit_id=_make_unit_id(source_dataset, root_id, variant_id, decision_index, action_dict),
        source_dataset=source_dataset,
        family=family,
        root_id=root_id,
        variant_id=variant_id,
        split=split,
        decision_index=decision_index,
        preceding_evidence=kept_ev,
        evidence_ids=ev_ids,
        evidence_truncated=ev_trunc,
        chosen_action=action_dict,
        outcome=outcome,
        verification_status=verification_status,
        verifier_ref=verifier_ref,
        repair=dict(repair) if repair is not None else None,
        source_lane=source_lane,
        is_on_policy_rlvr=bool(is_on_policy_rlvr),
        modality=modality,
        has_teacher_logits=bool(has_teacher_logits),
        has_activation_traces=bool(has_activation_traces),
        estimated_total_tokens=total_toks,
        estimated_supervised_tokens=supervised_toks,
        estimate_method="approx_chars_div_4" if token_counter is approx_token_count else "custom_tokenizer",
        downstream_eval_family=downstream_eval_family,
    )
    return unit, None


# ---------------------------------------------------------------------------
# Heterogeneous trajectory adapters -> CompiledDecisionUnit
# ---------------------------------------------------------------------------

def compile_openresearcher_row(
    row: Mapping[str, Any],
    *,
    config_name: str = "seed_42",
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
    token_counter: TokenCounter = approx_token_count,
    verifier: VerifierFn | None = None,
    require_independent_verifier: bool = True,
    strip_text: bool = False,
    split_override: Mapping[str, str] | None = None,
    blocked_prompt_shingles: Sequence[tuple[str, set[tuple[str, ...]]]] = (),
) -> tuple[list[CompiledDecisionUnit], dict[str, Any]]:
    """Compile one OpenResearcher Harmony episode into decision-level training units."""
    audit = audit_openresearcher_row(
        row,
        config_name=config_name,
        blocked_prompt_shingles=blocked_prompt_shingles,
    )
    qid = row.get("qid")
    root_id = f"openresearcher:qid:{qid}"
    stats: dict[str, Any] = {
        "root_id": root_id,
        "variant_id": config_name,
        "audit_disposition": audit["disposition"],
        "raw_messages": audit["n_messages"],
        "raw_json_chars": audit["json_chars"],
        "candidate_decisions": 0,
        "emitted_units": 0,
        "skipped_reasons": Counter(),
    }
    if audit["disposition"] in ("reject", "quarantine"):
        stats["skipped_reasons"][f"row_{audit['disposition']}"] += 1
        stats["skipped_reasons"] = dict(stats["skipped_reasons"])
        return [], stats

    split = (split_override or {}).get(root_id) or assign_root_split(root_id)
    question = str(row.get("question") or "")
    messages = row.get("messages") or []
    evidence_log: list[dict[str, Any]] = []
    pending_reasoning = ""
    units: list[CompiledDecisionUnit] = []
    decision_idx = 0

    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "")
        channel = str(msg.get("channel") or "")
        recipient = msg.get("recipient")
        content = str(msg.get("content") or "")

        if role == "tool":
            ev_id = f"{root_id}:{config_name}:ev{len(evidence_log)}"
            evidence_log.append({
                "evidence_id": ev_id,
                "source": str(msg.get("name") or "tool"),
                "content": content,
            })
            continue

        if role == "assistant" and not recipient and channel == "analysis":
            pending_reasoning = content
            continue

        is_tool_call = role == "assistant" and bool(recipient) and str(recipient) != "assistant"
        is_final = role == "assistant" and channel == "final"
        if not (is_tool_call or is_final):
            continue

        stats["candidate_decisions"] += 1
        action_type = "final_answer" if is_final else "tool_call"
        family = "deep_research_final" if is_final else "deep_research_browser"
        action = {
            "action_type": action_type,
            "recipient": str(recipient) if recipient else "final",
            "content": content,
        }
        if verifier is not None:
            ok, vref = verifier({"root_id": root_id, "variant_id": config_name, "decision_index": decision_idx, "action": action, "evidence_count": len(evidence_log)})
            v_status = "independently_verified" if ok else "unverified"
        else:
            vref = "trajectory_row_status:success" if audit["status"] == "success" else None
            v_status = "source_self_reported_success" if audit["status"] == "success" else "unverified"

        if require_independent_verifier and v_status != "independently_verified":
            stats["skipped_reasons"]["not_independently_verified"] += 1
            pending_reasoning = ""
            decision_idx += 1
            continue

        unit, skip_reason = _build_unit(
            source_dataset="openresearcher",
            family=family,
            root_id=root_id,
            variant_id=config_name,
            split=split,
            decision_index=decision_idx,
            prompt_text=question,
            prior_evidence=evidence_log,
            chosen_action=action,
            reasoning_text=pending_reasoning,
            outcome="positive",
            verification_status=v_status,
            verifier_ref=vref,
            source_lane="published_teacher_trajectory",
            is_on_policy_rlvr=False,
            modality=AUXILIARY_TEACHER_DATASETS["openresearcher"]["modality"],
            has_teacher_logits=False,
            has_activation_traces=False,
            max_pack_tokens=max_pack_tokens,
            token_counter=token_counter,
            downstream_eval_family="long_context_retrieval",
            strip_text=strip_text,
        )
        pending_reasoning = ""
        decision_idx += 1
        if unit is None:
            stats["skipped_reasons"][skip_reason or "build_failed"] += 1
            continue
        units.append(unit)

    stats["emitted_units"] = len(units)
    stats["skipped_reasons"] = dict(stats["skipped_reasons"])
    return units, stats


def compile_distillfall_repair_record(
    record: Mapping[str, Any],
    *,
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
    token_counter: TokenCounter = approx_token_count,
    split_override: Mapping[str, str] | None = None,
    strip_text: bool = False,
) -> tuple[CompiledDecisionUnit | None, str | None]:
    """Compile an admitted Distillfall/Moonshiner repair record into a `CompiledDecisionUnit`.

    Preserves strict RLVR separation (`is_on_policy_rlvr=False`,
    `source_lane="verified_repair_companion"`) and separates `abstention` from `repair`.
    """
    raw_root = str(record.get("root_id") or "")
    if not raw_root:
        return None, "missing_root_id"
    if not record.get("verifier_passed", False):
        return None, "verifier_not_passed"

    root_id = raw_root if ":" in raw_root else f"pgrws:{raw_root}"
    split = (split_override or {}).get(root_id) or str(record.get("split") or assign_root_split(root_id))
    action_obj = record.get("repaired_action") or record.get("chosen_action") or {}
    if not isinstance(action_obj, Mapping):
        return None, "invalid_action"

    act_name = str(action_obj.get("action") or action_obj.get("action_type") or "").lower()
    outcome = "abstention" if act_name in ("abstain", "escalate") else "repair"
    family = str(record.get("family") or ("abstention_escalation" if outcome == "abstention" else "compaction_routing"))
    ev_items = [
        {"evidence_id": str(eid), "source": "pocket_goblin_acp", "content": str(eid)}
        for eid in (record.get("evidence_ids") or [])
    ]
    repair_meta = {
        "failure_id": record.get("failure_id"),
        "repair_stage": record.get("repair_stage", "teacher_minimal_repair"),
        "backend": record.get("backend"),
        "delta": record.get("delta"),
    }
    return _build_unit(
        source_dataset="distillfall_pgrws",
        family=family,
        root_id=root_id,
        variant_id=str(record.get("repair_id") or record.get("attempt") or "repair_1"),
        split=split,
        decision_index=int(record.get("decision_index", 0)),
        prompt_text=str(record.get("compacted_state") or record.get("active_goal") or ""),
        prior_evidence=ev_items,
        chosen_action=action_obj,
        reasoning_text=str(record.get("rationale") or ""),
        outcome=outcome,
        verification_status="independently_verified",
        verifier_ref=str(record.get("verifier_receipt_id") or "pocket_goblin_verifier"),
        repair=repair_meta,
        source_lane="verified_repair_companion",
        is_on_policy_rlvr=False,
        modality="verified_repair_companion",
        has_teacher_logits=False,
        has_activation_traces=False,
        max_pack_tokens=max_pack_tokens,
        token_counter=token_counter,
        downstream_eval_family=family,
        strip_text=strip_text,
    )


def compile_generic_trajectory_row(
    row: Mapping[str, Any],
    *,
    source_dataset: str,
    family: str,
    root_id: str,
    variant_id: str = "v0",
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
    token_counter: TokenCounter = approx_token_count,
    verifier: VerifierFn | None = None,
    require_independent_verifier: bool = True,
    allow_blocked_license_inspection: bool = False,
    split_override: Mapping[str, str] | None = None,
    downstream_eval_family: str | None = None,
    strip_text: bool = False,
) -> tuple[list[CompiledDecisionUnit], dict[str, Any]]:
    """Compile OpenThoughts3, Nemotron-v1, ToolACE, or AgentInstruct rows under registry gates."""
    stats: dict[str, Any] = {
        "source_dataset": source_dataset,
        "root_id": root_id,
        "variant_id": variant_id,
        "emitted_units": 0,
        "skipped_reasons": Counter(),
    }
    if source_dataset in AUXILIARY_TEACHER_DATASETS:
        lic_ok, lic_reason = check_dataset_license_gate(source_dataset)
        if not lic_ok and not allow_blocked_license_inspection:
            stats["skipped_reasons"][lic_reason] += 1
            stats["skipped_reasons"] = dict(stats["skipped_reasons"])
            return [], stats

    if source_dataset == "nemotron_post_training_v1":
        is_stub, stub_reason = is_nemotron_external_stub(row)
        if is_stub:
            stats["skipped_reasons"][stub_reason] += 1
            stats["skipped_reasons"] = dict(stats["skipped_reasons"])
            return [], stats

    clean_ok, contam_reason = check_task_contamination(str(row.get("task") or row.get("category") or ""))
    if not clean_ok:
        stats["skipped_reasons"][contam_reason] += 1
        stats["skipped_reasons"] = dict(stats["skipped_reasons"])
        return [], stats

    msgs = row.get("messages") or row.get("conversations") or []
    blob = json.dumps(msgs, ensure_ascii=False)
    if find_local_filesystem_paths(blob):
        stats["skipped_reasons"]["local_filesystem_path_detected"] += 1
        stats["skipped_reasons"] = dict(stats["skipped_reasons"])
        return [], stats

    canonical_root = root_id if ":" in root_id else f"{source_dataset}:{root_id}"
    split = (split_override or {}).get(canonical_root) or assign_root_split(canonical_root)
    prompt_parts = [
        str(m.get("content") or m.get("value") or "")
        for m in msgs
        if isinstance(m, Mapping) and str(m.get("role") or m.get("from") or "").lower() in ("user", "human")
    ]
    prompt_text = "\n".join(p for p in prompt_parts if p).strip() or str(row.get("question") or row.get("prompt") or "")
    evidence_log: list[dict[str, Any]] = []
    units: list[CompiledDecisionUnit] = []
    d_idx = 0

    for m in msgs:
        if not isinstance(m, Mapping):
            continue
        role = str(m.get("role") or m.get("from") or "").lower()
        content = str(m.get("content") or m.get("value") or "")
        if role in ("tool", "function", "observation"):
            evidence_log.append({
                "evidence_id": f"{canonical_root}:{variant_id}:ev{len(evidence_log)}",
                "source": str(m.get("name") or role),
                "content": content,
            })
            continue
        if role not in ("assistant", "gpt"):
            continue
        action: dict[str, Any] = {"action_type": "tool_call" if m.get("tool_calls") else "assistant_response", "content": content}
        if m.get("tool_calls"):
            action["tool_calls"] = m["tool_calls"]
        if verifier is not None:
            ok, vref = verifier({"root_id": canonical_root, "variant_id": variant_id, "decision_index": d_idx, "action": action})
            v_status = "independently_verified" if ok else "unverified"
        else:
            vref = None
            v_status = "unverified"
        if require_independent_verifier and v_status != "independently_verified":
            stats["skipped_reasons"]["not_independently_verified"] += 1
            d_idx += 1
            continue
        unit, skip_reason = _build_unit(
            source_dataset=source_dataset,
            family=family,
            root_id=canonical_root,
            variant_id=variant_id,
            split=split,
            decision_index=d_idx,
            prompt_text=prompt_text,
            prior_evidence=evidence_log,
            chosen_action=action,
            outcome="positive",
            verification_status=v_status,
            verifier_ref=vref,
            source_lane="published_teacher_trajectory",
            is_on_policy_rlvr=False,
            modality="published_text_trajectory_only",
            has_teacher_logits=False,
            has_activation_traces=False,
            max_pack_tokens=max_pack_tokens,
            token_counter=token_counter,
            downstream_eval_family=downstream_eval_family or family,
            strip_text=strip_text,
        )
        d_idx += 1
        if unit is None:
            stats["skipped_reasons"][skip_reason or "build_failed"] += 1
            continue
        units.append(unit)

    stats["emitted_units"] = len(units)
    stats["skipped_reasons"] = dict(stats["skipped_reasons"])
    return units, stats


# ---------------------------------------------------------------------------
# Split locking, coverage telemetry, anti-repetition gating & 8K packing
# ---------------------------------------------------------------------------

def assert_no_root_split_leakage(units: Sequence[CompiledDecisionUnit]) -> None:
    """Raise ValueError if ANY `root_id` appears in more than one split."""
    splits_by_root: dict[str, set[str]] = defaultdict(set)
    for u in units:
        splits_by_root[u.root_id].add(u.split)
    leaked = {rid: sorted(s) for rid, s in sorted(splits_by_root.items()) if len(s) > 1}
    if leaked:
        sample = dict(list(leaked.items())[:5])
        raise ValueError(f"Root split leakage detected across {len(leaked)} roots: {sample}")


def compute_family_telemetry(
    units: Sequence[CompiledDecisionUnit],
    *,
    downstream_gains_by_family: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate unique roots, supervised-token yield, outcome balance, repetition, and gains per family."""
    by_fam: dict[str, list[CompiledDecisionUnit]] = defaultdict(list)
    for u in units:
        by_fam[u.family].append(u)

    gains_map = downstream_gains_by_family or {}
    out: dict[str, dict[str, Any]] = {}
    for fam, f_units in sorted(by_fam.items()):
        root_counts = Counter(u.root_id for u in f_units)
        variant_sets: dict[str, set[str]] = defaultdict(set)
        for u in f_units:
            variant_sets[u.root_id].add(u.variant_id)
        outcomes = Counter(u.outcome for u in f_units)
        v_statuses = Counter(u.verification_status for u in f_units)
        total_toks = sum(u.estimated_total_tokens for u in f_units)
        sup_toks = sum(u.estimated_supervised_tokens for u in f_units)
        n = len(f_units)
        out[fam] = {
            "total_units": n,
            "unique_roots": len(root_counts),
            "max_variants_per_root": max((len(v) for v in variant_sets.values()), default=0),
            "max_root_repetition": max(root_counts.values(), default=0),
            "mean_units_per_root": round(n / float(len(root_counts)), 2) if root_counts else 0.0,
            "estimated_total_tokens": total_toks,
            "estimated_supervised_tokens": sup_toks,
            "supervised_token_yield": round(sup_toks / float(total_toks), 4) if total_toks else 0.0,
            "outcome_counts": dict(sorted(outcomes.items())),
            "outcome_shares": {k: round(v / float(n), 4) for k, v in sorted(outcomes.items())} if n else {},
            "verification_statuses": dict(sorted(v_statuses.items())),
            "downstream_gains": dict(gains_map[fam]) if fam in gains_map else {"status": "unmeasured"},
        }
    return out


def check_family_coverage_gates(
    telemetry: Mapping[str, Mapping[str, Any]],
    *,
    default_policy: FamilyCoveragePolicy = FamilyCoveragePolicy(),
    per_family_policies: Mapping[str, FamilyCoveragePolicy] | None = None,
) -> dict[str, dict[str, Any]]:
    """Enforce minimum unique-root, token, and outcome-balance floors without 30x repetition."""
    overrides = per_family_policies or {}
    gates: dict[str, dict[str, Any]] = {}
    for fam, stats in sorted(telemetry.items()):
        pol = overrides.get(fam, default_policy)
        reasons: list[str] = []
        if int(stats.get("unique_roots", 0)) < pol.min_unique_roots:
            reasons.append(f"insufficient_unique_roots:{stats.get('unique_roots', 0)}<{pol.min_unique_roots}")
        if int(stats.get("estimated_supervised_tokens", 0)) < pol.min_supervised_tokens:
            reasons.append(f"insufficient_supervised_tokens:{stats.get('estimated_supervised_tokens', 0)}<{pol.min_supervised_tokens}")
        if int(stats.get("max_root_repetition", 0)) > pol.max_root_repetition:
            reasons.append(f"excessive_root_repetition:{stats.get('max_root_repetition', 0)}>{pol.max_root_repetition}")
        if int(stats.get("max_variants_per_root", 0)) > pol.max_variants_per_root:
            reasons.append(f"excessive_variants_per_root:{stats.get('max_variants_per_root', 0)}>{pol.max_variants_per_root}")
        shares = stats.get("outcome_shares") or {}
        if float(shares.get("repair", 0.0)) < pol.min_repair_share:
            reasons.append(f"low_repair_share:{shares.get('repair', 0.0):.4f}<{pol.min_repair_share:.4f}")
        if float(shares.get("abstention", 0.0)) < pol.min_abstention_share:
            reasons.append(f"low_abstention_share:{shares.get('abstention', 0.0):.4f}<{pol.min_abstention_share:.4f}")
        max_share = max((float(v) for v in shares.values()), default=0.0)
        if max_share > pol.max_single_outcome_share:
            reasons.append(f"outcome_imbalance:{max_share:.4f}>{pol.max_single_outcome_share:.4f}")
        gates[fam] = {
            "passed": len(reasons) == 0,
            "status": "pass" if not reasons else "insufficient_coverage_or_repetition_violation",
            "reasons": reasons,
            "policy": asdict(pol),
        }
    return gates


def pack_decision_units(
    units: Sequence[CompiledDecisionUnit],
    *,
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
    default_policy: FamilyCoveragePolicy = FamilyCoveragePolicy(),
    per_family_policies: Mapping[str, FamilyCoveragePolicy] | None = None,
    split_guard: SplitGuard | None = None,
    require_independent_verifier: bool = True,
    downstream_gains_by_family: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Filter, verify split isolation, gate coverage, and deterministically bin-pack into `max_pack_tokens`."""
    assert_no_root_split_leakage(units)
    overrides = per_family_policies or {}
    skipped: Counter[str] = Counter()
    kept: list[CompiledDecisionUnit] = []
    variants_seen: dict[tuple[str, str], list[str]] = defaultdict(list)
    root_unit_counts: Counter[tuple[str, str]] = Counter()

    for u in sorted(units, key=lambda x: (x.split, x.family, x.root_id, x.variant_id, x.decision_index, x.unit_id)):
        if u.split == "train" and split_guard is not None:
            ok, reason = split_guard.check({"root_id": u.root_id, "project_id": u.source_dataset, "active_goal": ""})
            if not ok:
                skipped[f"split_guard:{reason}"] += 1
                continue
        if require_independent_verifier and u.verification_status != "independently_verified":
            skipped["not_independently_verified"] += 1
            continue
        if u.estimated_total_tokens > max_pack_tokens:
            skipped["oversized_unit"] += 1
            continue
        pol = overrides.get(u.family, default_policy)
        vkey = (u.family, u.root_id)
        if u.variant_id not in variants_seen[vkey]:
            if len(variants_seen[vkey]) >= pol.max_variants_per_root:
                skipped["variant_cap_exceeded"] += 1
                continue
            variants_seen[vkey].append(u.variant_id)
        if root_unit_counts[vkey] >= pol.max_root_repetition:
            skipped["root_repetition_cap_exceeded"] += 1
            continue
        root_unit_counts[vkey] += 1
        kept.append(u)

    telemetry = compute_family_telemetry(kept, downstream_gains_by_family=downstream_gains_by_family)
    coverage_gates = check_family_coverage_gates(
        telemetry,
        default_policy=default_policy,
        per_family_policies=overrides,
    )

    packs: list[CompiledPack] = []
    by_split: dict[str, list[CompiledDecisionUnit]] = defaultdict(list)
    for u in kept:
        by_split[u.split].append(u)

    for sp, s_units in sorted(by_split.items()):
        bins: list[list[CompiledDecisionUnit]] = []
        bin_used: list[int] = []
        for u in sorted(s_units, key=lambda x: (-x.estimated_total_tokens, x.unit_id)):
            placed = False
            for idx in range(len(bins)):
                if bin_used[idx] + u.estimated_total_tokens <= max_pack_tokens:
                    bins[idx].append(u)
                    bin_used[idx] += u.estimated_total_tokens
                    placed = True
                    break
            if not placed:
                bins.append([u])
                bin_used.append(u.estimated_total_tokens)
        for bi, b_units in enumerate(bins):
            packs.append(CompiledPack(
                pack_id=f"{sp}_p{bi:04d}",
                split=sp,
                max_pack_tokens=max_pack_tokens,
                used_tokens=sum(x.estimated_total_tokens for x in b_units),
                supervised_tokens=sum(x.estimated_supervised_tokens for x in b_units),
                unit_ids=[x.unit_id for x in b_units],
                root_ids=sorted({x.root_id for x in b_units}),
                families=sorted({x.family for x in b_units}),
            ))

    total_pack_toks = sum(p.used_tokens for p in packs)
    total_cap_toks = len(packs) * max_pack_tokens
    return {
        "schema": PACK_MANIFEST_SCHEMA,
        "max_pack_tokens": max_pack_tokens,
        "root_split_verified": True,
        "input_units": len(units),
        "packed_units": len(kept),
        "skipped_counts": dict(sorted(skipped.items())),
        "pack_count": len(packs),
        "pack_utilization": round(total_pack_toks / float(total_cap_toks), 4) if total_cap_toks else 0.0,
        "all_coverage_gates_passed": all(g["passed"] for g in coverage_gates.values()) if coverage_gates else False,
        "family_telemetry": telemetry,
        "coverage_gates": coverage_gates,
        "packs": [asdict(p) for p in packs],
    }


def compile_openresearcher_sample_receipt(
    sample_path: Path,
    *,
    config_name: str = "seed_42",
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
    min_unique_roots: int = 100,
    max_root_repetition: int = 2,
    max_variants_per_root: int = 2,
) -> dict[str, Any]:
    """Emit a scrubbed dry-run compilation receipt from an OpenResearcher sample JSON.

    Compiles structural decision units (`require_independent_verifier=False`, `strip_text=True`)
    solely to measure how many units fit inside `8,192`-token packs and demonstrate coverage gating
    without committing raw episode text or treating `status="success"` as verified labels.
    """
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    items = [x["row"] if isinstance(x, Mapping) and "row" in x else x for x in (raw["rows"] if isinstance(raw, Mapping) else raw)]

    all_units: list[CompiledDecisionUnit] = []
    row_stats: list[dict[str, Any]] = []
    for r in items:
        units, st = compile_openresearcher_row(
            r,
            config_name=config_name,
            max_pack_tokens=max_pack_tokens,
            require_independent_verifier=False,
            strip_text=True,
        )
        all_units.extend(units)
        row_stats.append(st)

    policy = FamilyCoveragePolicy(
        min_unique_roots=min_unique_roots,
        min_supervised_tokens=1,
        max_root_repetition=max_root_repetition,
        max_variants_per_root=max_variants_per_root,
    )
    packed_structural = pack_decision_units(
        all_units,
        max_pack_tokens=max_pack_tokens,
        default_policy=policy,
        require_independent_verifier=False,
    )
    packed_strict = pack_decision_units(
        all_units,
        max_pack_tokens=max_pack_tokens,
        default_policy=policy,
        require_independent_verifier=True,
    )
    return {
        "schema": "distillfall.trajectory_compile_receipt.v1",
        "source_dataset": "OpenResearcher/OpenResearcher-Dataset",
        "config_name": config_name,
        "max_pack_tokens": max_pack_tokens,
        "sampled_episodes": len(items),
        "raw_candidate_decisions": sum(s["candidate_decisions"] for s in row_stats),
        "compiled_structural_units": len(all_units),
        "strict_independently_verified_units": packed_strict["packed_units"],
        "strict_skipped_counts": packed_strict["skipped_counts"],
        "structural_pack_summary": {
            "packed_units_after_anti_repetition_cap": packed_structural["packed_units"],
            "skipped_counts": packed_structural["skipped_counts"],
            "pack_count": packed_structural["pack_count"],
            "pack_utilization": packed_structural["pack_utilization"],
            "all_coverage_gates_passed": packed_structural["all_coverage_gates_passed"],
            "family_telemetry": packed_structural["family_telemetry"],
            "coverage_gates": packed_structural["coverage_gates"],
        },
        "row_stats": row_stats,
        "scrubbed_note": (
            "No raw episode text, answers, or author paths are stored. "
            "OpenResearcher rows are source-self-reported `status=success`, NOT independently verified, "
            "so strict admission keeps 0 units until an independent verifier receipt is supplied."
        ),
    }
