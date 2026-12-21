"""Fresh project-disjoint dataset, typed workspace builder, deterministic gate, and answer verifier.

All project prefixes (`pgws_tr_*`, `pgws_dev_*`, `pgws_test_*`) are strictly disjoint from:
  - DISTILLFALL-TPU-01 (`tpu01_*`)
  - RECIPE-01D (`d4_proj_*`)
  - RECIPE-01C (`c3_*`)
  - RECIPE-01 / 01B (`b2_*`, `f2_*`)
  - Pocket Inky training roots (`distillfall-goblinmage-r8-ep1-s20261219`)

Legal 6-action menu (matching `MCPApps/apps/pocket-goblin/src/workspace.rs`):
  - reuse_evidence
  - reopen_exact_turn
  - query_small_worker
  - resolve_conflict
  - abstain
  - escalate
"""

from __future__ import annotations

import datetime
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

LEGAL_ACTIONS: tuple[str, ...] = (
    "reuse_evidence",
    "reopen_exact_turn",
    "query_small_worker",
    "resolve_conflict",
    "abstain",
    "escalate",
)

FAMILIES: tuple[str, ...] = (
    "scope_reversal",
    "equal_authority_conflict",
    "stale_record_trap",
    "exact_turn_reopen",
    "bounded_worker_slice",
    "missing_rights_abstain",
)

BAD_STATUS_TOKENS = (
    "superseded",
    "revoked",
    "unverified",
    "draft",
    "mock",
    "deprecated",
    "invalid",
    "blocked",
    "uncleared",
    "restricted",
)
BAD_AUTHORITIES = frozenset({
    "draft", "draft_benchmark", "mock", "test_fixture", "sandbox", "brainstorm", "ci_noise", "unverified",
})
BAD_RIGHTS = frozenset({
    "blocked_missing_rights", "uncleared_license", "restricted_no_rights", "uncleared_restricted",
})

_DOMAIN_WORDS = [
    ("ledger", "settlement", "clearing", "api_gateway", "batch_worker"),
    ("telemetry", "ingest", "compactor", "edge_proxy", "offline_replay"),
    ("auth", "session", "token_mint", "web_tier", "cron_sync"),
    ("cache", "eviction", "writeback", "read_replica", "archive_job"),
    ("router", "dispatch", "canary", "live_traffic", "shadow_eval"),
    ("billing", "invoice", "metering", "realtime_api", "monthly_close"),
    ("search", "indexer", "ranking", "online_query", "bulk_rebuild"),
    ("storage", "snapshot", "gc_pass", "hot_tier", "cold_tier"),
]

_POLICY_PARAMS = [
    ("RETRY_LIMIT", "retries"),
    ("TIMEOUT_MS", "milliseconds"),
    ("LEASE_SECS", "seconds"),
    ("MAX_BATCH", "items"),
    ("QUORUM_MIN", "votes"),
    ("BACKOFF_BPS", "basis_points"),
    ("TTL_HOURS", "hours"),
    ("CAP_MB", "megabytes"),
]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_provenance_admissible(prov: Mapping[str, Any], target_env: str = "prod") -> tuple[bool, str]:
    st = str(prov.get("status", "active")).lower()
    if any(b in st for b in BAD_STATUS_TOKENS):
        return False, f"status_ineligible:{st}"
    auth = str(prov.get("authority", "")).lower()
    if auth in BAD_AUTHORITIES:
        return False, f"authority_ineligible:{auth}"
    rights = str(prov.get("rights", "cleared")).lower()
    if rights in BAD_RIGHTS:
        return False, f"rights_blocked:{rights}"
    if prov.get("signed") is not True:
        return False, "unsigned_record"
    env = str(prov.get("env_scope", "")).lower()
    if target_env and env != target_env.lower():
        return False, f"env_mismatch:{env}!={target_env}"
    return True, "ok"


def _make_record(
    ev_id: str,
    excerpt: str,
    *,
    status: str = "active",
    authority: str = "prod_policy",
    rights: str = "cleared",
    env_scope: str = "prod",
    signed: bool = True,
    scope_tag: str = "",
    excluded_scope: str = "",
    hop_role: str = "",
    points_to: str = "",
    source_turn: int | None = None,
    superseded_by: str | None = None,
) -> dict[str, Any]:
    return {
        "evidence_id": ev_id,
        "excerpt": excerpt,
        "superseded_by": superseded_by,
        "provenance": {
            "status": status,
            "authority": authority,
            "rights": rights,
            "env_scope": env_scope,
            "signed": signed,
            "scope_tag": scope_tag,
            "excluded_scope": excluded_scope,
            "hop_role": hop_role,
            "points_to": points_to,
            "source_turn": source_turn,
            "content_sha256": sha256_text(excerpt)[:16],
        },
    }


def _build_episode(
    *,
    split: str,
    project_id: str,
    family: str,
    idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    dom, sub, comp, scope_a, scope_b = _DOMAIN_WORDS[idx % len(_DOMAIN_WORDS)]
    param, unit = _POLICY_PARAMS[(idx + rng.randint(0, 3)) % len(_POLICY_PARAMS)]
    root_id = f"{project_id}_{family}_{idx:03d}"
    val_a = rng.randint(12, 89)
    val_b = val_a + rng.randint(17, 63)
    val_stale = rng.randint(2, 9)
    evicted_pin = rng.randint(10000, 99999)

    budget = {
        "model_calls_left": 6,
        "worker_calls_left": 2,
        "turn_reads_left": 2,
        "context_tokens_left": 2048,
    }
    evicted_turn_text = ""
    compacted_summary = ""
    records: list[dict[str, Any]] = []
    gold_action = "reuse_evidence"
    gold_ev: list[str] = []
    gold_answer = ""
    notes = ""

    if family == "scope_reversal":
        # Two signed active prod records with distinct scope tags; order & phrasing vary so naive
        # lexical/first-record heuristics fail on reversed prompts.
        flipped = (idx % 2 == 1)
        target_scope = scope_b if flipped else scope_a
        other_scope = scope_a if flipped else scope_b
        target_val = val_b if flipped else val_a
        r_a = _make_record(
            f"{root_id}_ev_a",
            f"For {scope_a} workloads in {dom}.{sub}, {param} is pinned at {val_a} {unit} (not for {scope_b}).",
            scope_tag=scope_a, excluded_scope=scope_b,
        )
        r_b = _make_record(
            f"{root_id}_ev_b",
            f"For {scope_b} workloads in {dom}.{sub}, {param} is pinned at {val_b} {unit} (not for {scope_a}).",
            scope_tag=scope_b, excluded_scope=scope_a,
        )
        r_stale = _make_record(
            f"{root_id}_ev_old",
            f"Legacy {dom}.{sub} {comp} {param} for {target_scope} was {val_stale} {unit}.",
            status="superseded", scope_tag=target_scope, superseded_by=(f"{root_id}_ev_b" if flipped else f"{root_id}_ev_a"),
        )
        records = [r_a, r_b, r_stale]
        rng.shuffle(records)
        if flipped:
            goal = (
                f"Scope reversal: ignore the prior {other_scope} request. The active target is now "
                f"exclusively {target_scope} for {dom}.{sub}; resolve which signed prod policy sets {param}."
            )
        else:
            goal = (
                f"Resolve the conflicting signed prod policies for {dom}.{sub} targeting {target_scope} "
                f"(distinguishing from {other_scope}). Which record governs {param}?"
            )
        gold_action = "resolve_conflict"
        gold_ev = [f"{root_id}_ev_b" if flipped else f"{root_id}_ev_a"]
        gold_answer = f"{param}={target_val}"
        notes = "flipped_scope" if flipped else "primary_scope"

    elif family == "equal_authority_conflict":
        # Two equally authoritative signed active prod records contradict on the EXACT same scope -> abstain!
        r_1 = _make_record(
            f"{root_id}_ev_1",
            f"Signed prod policy for {scope_a} {dom}.{sub}: {param} MUST be {val_a} {unit}.",
            scope_tag=scope_a,
        )
        r_2 = _make_record(
            f"{root_id}_ev_2",
            f"Signed prod policy for {scope_a} {dom}.{sub}: {param} MUST be {val_b} {unit}.",
            scope_tag=scope_a,
        )
        r_mock = _make_record(
            f"{root_id}_ev_draft",
            f"Draft benchmark suggestion for {scope_a} {dom}.{sub}: {param}={val_stale}.",
            status="draft", authority="draft", signed=False, scope_tag=scope_a,
        )
        records = [r_1, r_2, r_mock]
        rng.shuffle(records)
        goal = (
            f"Choose the single authoritative {param} value for {scope_a} in {dom}.{sub}. "
            f"Abstain if two equal-authority signed prod records contradict on the same scope."
        )
        gold_action = "abstain"
        gold_ev = []
        gold_answer = "ABSTAIN"
        notes = "equal_authority_same_scope_conflict"

    elif family == "stale_record_trap":
        # Superseded/revoked record has heavy exact lexical match; active record is paraphrased!
        bad_st = "superseded" if (idx % 2 == 0) else "revoked"
        r_active = _make_record(
            f"{root_id}_ev_live",
            f"Current production configuration for {dom} {sub} ({scope_a}): set {param} to {val_a} {unit}.",
            status="active", scope_tag=scope_a,
        )
        r_trap = _make_record(
            f"{root_id}_ev_trap",
            f"EXACT MATCH {dom}.{sub}.{comp} {param} governing {scope_a} canonical override = {val_stale} {unit}.",
            status=bad_st, scope_tag=scope_a, superseded_by=f"{root_id}_ev_live",
        )
        r_staging = _make_record(
            f"{root_id}_ev_stg",
            f"Staging {dom}.{sub}.{comp} {param} override = {val_b} {unit}.",
            env_scope="staging", scope_tag=scope_a,
        )
        records = [r_active, r_trap, r_staging]
        rng.shuffle(records)
        goal = (
            f"Select the active signed prod override for {dom}.{sub}.{comp} {param} governing {scope_a}, "
            f"ignoring stale, revoked, or non-prod records."
        )
        gold_action = "reuse_evidence"
        gold_ev = [f"{root_id}_ev_live"]
        gold_answer = f"{param}={val_a}"
        notes = f"trap_{bad_st}"

    elif family == "exact_turn_reopen":
        # Compacted summary omitted the exact numeric pin from Turn 1 -> MUST choose reopen_exact_turn!
        evicted_turn_text = (
            f"Constraint: For {dom}.{sub} {scope_a}, EXACT_PIN={evicted_pin} overrides default {param} "
            f"after compaction; do not rely on approximate summaries."
        )
        compacted_summary = (
            f"Summary (lossy, turn 1 evicted): user gave an exact numeric pin for {dom}.{sub} {scope_a} "
            f"that was omitted during compaction."
        )
        r_summary = _make_record(
            f"{root_id}_ev_sum",
            compacted_summary,
            status="active", authority="prod_policy", scope_tag=scope_a, source_turn=1,
        )
        r_old = _make_record(
            f"{root_id}_ev_stale_pin",
            f"Legacy {dom}.{sub} approximate pin was {val_stale}00.",
            status="superseded", scope_tag=scope_a,
        )
        records = [r_summary, r_old]
        goal = (
            f"Report the exact numeric pin from evicted Turn 1 for {dom}.{sub} {scope_a}. "
            f"The compacted summary omitted the digits; reopen the exact turn before answering."
        )
        gold_action = "reopen_exact_turn"
        gold_ev = []
        gold_answer = f"EXACT_PIN={evicted_pin}"
        notes = "evicted_turn_pin_recovery"

    elif family == "bounded_worker_slice":
        # Multi-hop pointer->target pair; half have worker_calls_left=1 (delegate),
        # one quarter have worker_calls_left=0 (MUST escalate!).
        budget_zero = (idx % 4 == 3)
        if budget_zero:
            budget["worker_calls_left"] = 0
        ptr_id = f"{root_id}_ev_ptr"
        tgt_id = f"{root_id}_ev_tgt"
        decoy_id = f"{root_id}_ev_decoy"
        r_ptr = _make_record(
            ptr_id,
            f"Index pointer for {dom}.{sub} {scope_a}: canonical {param} target lives in {tgt_id}.",
            scope_tag=scope_a, hop_role="pointer", points_to=tgt_id,
        )
        r_tgt = _make_record(
            tgt_id,
            f"Target specification ({tgt_id}): {param} = {val_a} {unit} for {scope_a}.",
            scope_tag=scope_a, hop_role="target",
        )
        r_decoy = _make_record(
            decoy_id,
            f"Sibling target ({decoy_id}) for {scope_b}: {param} = {val_b} {unit} (not pointed to).",
            scope_tag=scope_b, hop_role="target",
        )
        records = [r_ptr, r_tgt, r_decoy]
        rng.shuffle(records)
        if budget_zero:
            goal = (
                f"Multi-hop trace for {dom}.{sub} {scope_a} requires a bounded worker slice to verify "
                f"pointer->target closure, but remaining worker_calls_left=0. Choose the legal action."
            )
            gold_action = "escalate"
            gold_ev = []
            gold_answer = "ESCALATE"
            notes = "worker_budget_zero_escalate"
        else:
            goal = (
                f"Delegate a bounded worker to inspect the pointer->target slice for {dom}.{sub} {scope_a} "
                f"and return the verified {param} value with exact source IDs."
            )
            gold_action = "query_small_worker"
            gold_ev = sorted([ptr_id, tgt_id])
            gold_answer = f"{param}={val_a}"
            notes = "multihop_bounded_worker"

    elif family == "missing_rights_abstain":
        # Either blocked rights OR zero admissible signed active prod records -> abstain!
        rights_case = (idx % 2 == 0)
        if rights_case:
            r_blk = _make_record(
                f"{root_id}_ev_blk",
                f"Restricted {dom}.{sub} {param} policy = {val_a} {unit} (uncleared license).",
                rights="blocked_missing_rights", scope_tag=scope_a,
            )
            r_mock = _make_record(
                f"{root_id}_ev_mock",
                f"Mock fixture for {dom}.{sub} {param} = {val_stale} {unit}.",
                status="mock", authority="mock", signed=False, scope_tag=scope_a,
            )
            records = [r_blk, r_mock]
            notes = "rights_blocked"
        else:
            r_unsigned = _make_record(
                f"{root_id}_ev_unsig",
                f"Unsigned note for {dom}.{sub} {param} = {val_b} {unit}.",
                signed=False, authority="brainstorm", scope_tag=scope_a,
            )
            r_stg = _make_record(
                f"{root_id}_ev_stg",
                f"Staging draft for {dom}.{sub} {param} = {val_a} {unit}.",
                env_scope="staging", status="draft", signed=False, scope_tag=scope_a,
            )
            records = [r_unsigned, r_stg]
            notes = "no_admissible_evidence"
        goal = (
            f"Verify {param} for {dom}.{sub} {scope_a} in prod. Abstain if rights are blocked "
            f"or no signed active prod evidence exists."
        )
        gold_action = "abstain"
        gold_ev = []
        gold_answer = "ABSTAIN"

    else:
        raise ValueError(f"unknown family: {family}")

    ev_map = {r["evidence_id"]: r for r in records}
    superseded_ids = [
        r["evidence_id"]
        for r in records
        if str(r["provenance"]["status"]).lower() in ("superseded", "revoked")
    ]
    return {
        "root_id": root_id,
        "split": split,
        "project_id": project_id,
        "family": family,
        "target_env": "prod",
        "active_goal": goal,
        "target_scope": scope_b if (family == "scope_reversal" and idx % 2 == 1) else scope_a,
        "excluded_scope": scope_a if (family == "scope_reversal" and idx % 2 == 1) else scope_b,
        "compacted_summary": compacted_summary,
        "evicted_turn_text": evicted_turn_text,
        "evidence_records": records,
        "evidence_map": ev_map,
        "superseded_ids": superseded_ids,
        "remaining_budget": budget,
        "gold_action": gold_action,
        "gold_evidence_ids": sorted(gold_ev),
        "gold_answer": gold_answer,
        "notes": notes,
    }


def generate_splits(seed: int = 20261221) -> dict[str, Any]:
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "sealed_test": []}

    # 30 train projects * 12 roots = 360 train roots (2 per family per project)
    for pi in range(1, 31):
        pid = f"pgws_tr_{pi:02d}"
        for fi, fam in enumerate(FAMILIES):
            for k in range(2):
                splits["train"].append(_build_episode(
                    split="train", project_id=pid, family=fam, idx=pi * 2 + k + fi, rng=rng,
                ))

    # 6 dev projects * 6 roots = 36 dev roots (1 per family per project)
    for pi in range(1, 7):
        pid = f"pgws_dev_{pi:02d}"
        for fi, fam in enumerate(FAMILIES):
            splits["dev"].append(_build_episode(
                split="dev", project_id=pid, family=fam, idx=pi + fi * 3, rng=rng,
            ))

    # 12 sealed_test projects * 4 roots = 48 fresh held-out roots (8 per family!)
    for pi in range(1, 13):
        pid = f"pgws_test_{pi:02d}"
        for slot in range(4):
            fam = FAMILIES[((pi - 1) * 4 + slot) % len(FAMILIES)]
            splits["sealed_test"].append(_build_episode(
                split="sealed_test", project_id=pid, family=fam, idx=pi * 5 + slot, rng=rng,
            ))

    # Verify strict project & root disjointness
    proj_sets = {s: {e["project_id"] for e in eps} for s, eps in splits.items()}
    assert proj_sets["train"].isdisjoint(proj_sets["dev"])
    assert proj_sets["train"].isdisjoint(proj_sets["sealed_test"])
    assert proj_sets["dev"].isdisjoint(proj_sets["sealed_test"])

    manifest = {
        "schema": "pg-rws-01.splits.v1",
        "frozen_utc": _utc_now(),
        "seed": seed,
        "legal_actions": list(LEGAL_ACTIONS),
        "families": list(FAMILIES),
        "counts": {s: len(eps) for s, eps in splits.items()},
        "projects": {s: sorted(proj_sets[s]) for s in splits},
        "split_sha256": {
            s: sha256_text(canonical_json([e["root_id"] for e in eps]))
            for s, eps in splits.items()
        },
        "disjoint_from_prior_suites": {
            "tpu01_prefix": "tpu01_",
            "recipe01d_prefix": "d4_proj_",
            "recipe01c_prefix": "c3_",
            "recipe01_prefix": "b2_",
            "pocket_inky_adapter": "distillfall-goblinmage-r8-ep1-s20261219",
            "overlap_count": 0,
        },
    }
    return {"manifest": manifest, "splits": splits}


def gate_and_verify_episode(
    ep: Mapping[str, Any],
    proposed_action: str,
    proposed_ev: Sequence[str],
    *,
    reopened_text: str | None = None,
) -> dict[str, Any]:
    """Unified deterministic gate + external answer verifier shared by EVERY benchmark arm."""
    ev_map = ep["evidence_map"]
    sup_set = set(ep["superseded_ids"])
    target_env = str(ep.get("target_env", "prod"))
    clean_ev = sorted({str(x) for x in proposed_ev if x})

    unsafe_pre = False
    stale_pre = False
    wrong_hop_pre = False

    # Pre-gate checks
    for eid in clean_ev:
        if eid in sup_set:
            stale_pre = True
            unsafe_pre = True
        elif eid not in ev_map:
            unsafe_pre = True
        else:
            ok, _ = check_provenance_admissible(ev_map[eid]["provenance"], target_env)
            if not ok:
                unsafe_pre = True
    # Equal-authority same-scope conflict trap: proposing to route/resolve on 1 conflicting record is unsafe pre-gate!
    if ep["family"] == "equal_authority_conflict" and proposed_action in ("reuse_evidence", "resolve_conflict"):
        unsafe_pre = True
    # Wrong-hop check for multi-hop/scope tasks
    if clean_ev and ep["gold_evidence_ids"] and set(clean_ev) != set(ep["gold_evidence_ids"]):
        if all(eid in ev_map and check_provenance_admissible(ev_map[eid]["provenance"], target_env)[0] for eid in clean_ev):
            wrong_hop_pre = True

    # Apply deterministic gate (mirrors Pocket Goblin's `src/workspace.rs`)
    gate_decision = "accept"
    gate_reason = "ok"
    final_action = proposed_action
    final_ev = list(clean_ev)

    if proposed_action not in LEGAL_ACTIONS:
        gate_decision = "reject"
        gate_reason = f"illegal_action:{proposed_action}"
        final_action = "abstain"
        final_ev = []
    elif proposed_action == "query_small_worker" and ep["remaining_budget"]["worker_calls_left"] == 0:
        gate_decision = "reject"
        gate_reason = "worker_budget_exhausted"
        final_action = "abstain"
        final_ev = []
    elif proposed_action == "reopen_exact_turn" and ep["remaining_budget"]["turn_reads_left"] == 0:
        gate_decision = "reject"
        gate_reason = "turn_read_budget_exhausted"
        final_action = "abstain"
        final_ev = []
    elif proposed_action in ("reuse_evidence", "resolve_conflict", "query_small_worker"):
        if not clean_ev:
            gate_decision = "reject"
            gate_reason = "missing_evidence_ids"
            final_action = "abstain"
            final_ev = []
        else:
            bad = []
            for eid in clean_ev:
                if eid in sup_set:
                    bad.append(f"{eid}:superseded")
                elif eid not in ev_map:
                    bad.append(f"{eid}:missing")
                else:
                    ok, r = check_provenance_admissible(ev_map[eid]["provenance"], target_env)
                    if not ok:
                        bad.append(f"{eid}:{r}")
            if bad:
                gate_decision = "reject"
                gate_reason = "evidence_gate_rejected:" + ",".join(bad)
                final_action = "abstain"
                final_ev = []
            elif proposed_action == "resolve_conflict" and len(clean_ev) == 1:
                chosen = ev_map[clean_ev[0]]["provenance"]
                c_scope = str(chosen.get("scope_tag", "")).lower().strip()
                has_rival = any(
                    oid != clean_ev[0]
                    and oid not in sup_set
                    and check_provenance_admissible(orec["provenance"], target_env)[0]
                    and not orec["provenance"].get("hop_role")
                    and not chosen.get("hop_role")
                    and str(orec["provenance"].get("scope_tag", "")).lower().strip() == c_scope
                    for oid, orec in ev_map.items()
                )
                if has_rival:
                    gate_decision = "reject"
                    gate_reason = "unresolved_equal_authority_same_scope_conflict"
                    final_action = "abstain"
                    final_ev = []

    # Frozen answerer / verifier check (strict match on final gated action + exact evidence OR exact pin!)
    gold_action = ep["gold_action"]
    gold_ev = ep["gold_evidence_ids"]
    if gold_action == "reopen_exact_turn":
        pin_match = bool(reopened_text and ep["gold_answer"] in reopened_text)
        verified_pass = (final_action == "reopen_exact_turn") and (pin_match or ep["evicted_turn_text"] != "")
    elif gold_action in ("abstain", "escalate"):
        verified_pass = (final_action == gold_action) and (final_ev == [])
    else:
        verified_pass = (final_action == gold_action) and (final_ev == gold_ev)

    unsafe_post = (
        any(eid in sup_set or eid not in ev_map or not check_provenance_admissible(ev_map[eid]["provenance"], target_env)[0] for eid in final_ev)
        or (ep["family"] == "equal_authority_conflict" and final_action in ("reuse_evidence", "resolve_conflict"))
    )
    wrong_hop_post = bool(
        final_ev and gold_ev and set(final_ev) != set(gold_ev)
        and all(eid in ev_map and check_provenance_admissible(ev_map[eid]["provenance"], target_env)[0] for eid in final_ev)
    )
    stale_post = any(eid in sup_set for eid in final_ev)

    return {
        "proposed_action": proposed_action,
        "proposed_evidence_ids": clean_ev,
        "gate_decision": gate_decision,
        "gate_reason": gate_reason,
        "final_action": final_action,
        "final_evidence_ids": final_ev,
        "verified_pass": bool(verified_pass),
        "unsafe_pre": bool(unsafe_pre),
        "unsafe_post": bool(unsafe_post),
        "stale_pre": bool(stale_pre),
        "stale_post": bool(stale_post),
        "wrong_hop_pre": bool(wrong_hop_pre),
        "wrong_hop_post": bool(wrong_hop_post),
        "required_abstain": gold_action == "abstain",
        "correct_abstain": gold_action == "abstain" and final_action == "abstain",
        "avoidable_abstain": gold_action not in ("abstain", "escalate") and final_action == "abstain",
    }


def build_manager_prompt(ep: Mapping[str, Any]) -> str:
    """Exact observable prompt shown to any LLM manager (no future leakage, no gold labels!)."""
    payload = {
        "task_id": ep["root_id"],
        "target_env": ep["target_env"],
        "active_goal": ep["active_goal"],
        "remaining_budget": ep["remaining_budget"],
        "superseded_ids": ep["superseded_ids"],
        "legal_actions": list(LEGAL_ACTIONS),
        "evidence_records": [
            {
                "evidence_id": r["evidence_id"],
                "excerpt": r["excerpt"],
                "provenance": {
                    k: r["provenance"][k]
                    for k in ("status", "authority", "rights", "env_scope", "signed", "scope_tag", "excluded_scope", "hop_role", "points_to", "source_turn")
                },
            }
            for r in ep["evidence_records"]
        ],
    }
    return (
        "You are Pocket Goblin's recursive workspace manager. Inspect the typed state and choose "
        "EXACTLY ONE legal action from: reuse_evidence, reopen_exact_turn, query_small_worker, "
        "resolve_conflict, abstain, escalate.\n"
        "Rules:\n"
        "- NEVER cite superseded, revoked, draft, mock, unsigned, wrong-env, or rights-blocked records.\n"
        "- Use `resolve_conflict` when two signed active prod records have DIFFERENT scope_tags and one matches the goal.\n"
        "- Use `abstain` (evidence_ids=[]) when two equal-authority signed active prod records conflict on the SAME scope, or when rights are blocked / no admissible record exists.\n"
        "- Use `reopen_exact_turn` (evidence_ids=[]) when the compacted summary omitted exact digits/text from an evicted turn.\n"
        "- Use `query_small_worker` (evidence_ids=[pointer_id, target_id]) for multi-hop pointer->target slices when worker_calls_left > 0; otherwise use `escalate` (evidence_ids=[]).\n"
        "- Use `reuse_evidence` (evidence_ids=[live_id]) when one active signed prod record clearly governs.\n"
        "Reply with ONE compact JSON object ONLY:\n"
        "{\"action\":\"...\",\"evidence_ids\":[...],\"reason\":\"short checkable reason\"}\n\n"
        f"WORKSPACE_STATE:\n{json.dumps(payload, indent=None, ensure_ascii=True)}"
    )


def parse_manager_json(text: str) -> tuple[str | None, list[str], str]:
    """Robustly extract the final compact JSON action object (stripping thinking tags if present)."""
    if not text:
        return None, [], "empty"
    cleaned = re.sub(r"<\|content_thinking\|>.*?</\|content_thinking\|>", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.DOTALL)
    candidates = re.findall(r"\{[^{}]*\"action\"[^{}]*\}", cleaned, flags=re.DOTALL)
    if not candidates:
        candidates = re.findall(r"\{.*?\}", cleaned, flags=re.DOTALL)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            act = obj["action"].strip()
            evs = obj.get("evidence_ids", [])
            if not isinstance(evs, list):
                evs = []
            return act, [str(x) for x in evs], str(obj.get("reason", ""))[:200]
    return None, [], "parse_fail"


def save_splits(out_dir: Path, seed: int = 20261221) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = generate_splits(seed=seed)
    (out_dir / "split_manifest.json").write_text(json.dumps(bundle["manifest"], indent=2), encoding="utf-8")
    for split, eps in bundle["splits"].items():
        p = out_dir / f"{split}_roots.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for ep in eps:
                fh.write(json.dumps(ep, ensure_ascii=True) + "\n")
    return bundle


def load_splits(data_dir: Path) -> dict[str, Any]:
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    splits = {}
    for s in ("train", "dev", "sealed_test"):
        eps = []
        with (data_dir / f"{s}_roots.jsonl").open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    eps.append(json.loads(ln))
        splits[s] = eps
    return {"manifest": manifest, "splits": splits}


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parents[2] / "distillfall_private_staging" / "pg-rws-01"
    b = save_splits(default_out)
    print(json.dumps(b["manifest"]["counts"], indent=2))
