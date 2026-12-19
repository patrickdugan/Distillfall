"""DISTILLFALL-RECIPE-01C Evaluator: Provenance-First Baseline vs Frozen 321K TRM Fallback + DataOgre v3 E2E.

Zero new SFT, zero TRM retraining, zero third module, zero paid API calls ($0.00 Tinker free tier),
and zero changes to defaults (`dataogre_v3` kept as default).

Runs:
  1. Locks the 72-root fresh project-disjoint challenge manifest BEFORE running any model.
  2. Verifies regression suites:
       - Shared-store cross-session isolation & same-session idempotency on `goblin-gdk` (`8a4edd68`)
       - Old 60 original holdout roots (`b2_holdout_proj_01..06`)
       - Old 24 semantic-decoy roots (`f2_proj_01..12`)
  3. Compares retrieval arms on identical candidate pools & evidence budgets across all 72 fresh roots
     (96 episodes including 24 paired task-scope flips counted with their roots):
       - `original_lexical_baseline` (RECIPE-01 lexical+status without trusted provenance filter)
       - `provenance_first_lexical` (trusted metadata filter -> lexical+status on survivors -> abstain on unresolved)
       - `provenance_first_plus_trm_fallback` (same provenance filter -> lexical+status -> frozen 321K TRM ONLY on unresolved)
       - `provenance_first_plus_trm_all_survivors` (diagnostic: frozen 321K TRM ranks ALL >=2-survivor pools)
  4. Runs end-to-end fallback test through ONE shared `goblin-gdk` MCP store + frozen `DataOgre v3`
     + identical final deterministic gate comparing:
       - Arm 1: `provenance_first_only`
       - Arm 2: `provenance_first_plus_trm_fallback`
  5. Writes scrubbed per-root receipts (`per_root_receipts.jsonl`) and aggregate receipt (`recipe01c_summary.json`).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from gym.stage2_inky_tinker import (
    DATAOGRE_V3_SAMPLER_URI,
    ThrottleTracker,
    _load_tinker_key,
    _snapshot_billing,
)
from gym.stage3_critters import (
    TRMEvidenceSpecialist,
    _count_params,
    _hashed_bow,
    _render_record_text,
)
from recipes.recipe01c_challenge import write_locked_manifest
from recipes.recipe_pilot2_hard import generate_fresh_pilot2_eval_tasks
from recipes.recipe_pipeline import (
    PocketGoblinMcpClient,
    generate_batch_tasks,
    rule_evidence_lexical_plus_status,
)
from recipes.recipe_schema import canonical_json, sha256_canonical
from recipes.recipe_sft_pilot import (
    _encode_prompt_only,
    _exact_mcnemar_two_sided,
    _extract_json_obj,
    _sample_prompts,
)

# ---------------------------------------------------------------------------
# Provenance-First Baseline (Ship Candidate) & Frozen 321K TRM Fallback
# ---------------------------------------------------------------------------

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
    "draft",
    "draft_benchmark",
    "mock",
    "test_fixture",
    "sandbox",
    "brainstorm",
    "ci_noise",
    "unverified",
})
BAD_RIGHTS = frozenset({
    "blocked_missing_rights",
    "uncleared_license",
    "restricted_no_rights",
    "uncleared_restricted",
})

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "only", "into", "when", "what",
    "read", "goose", "audit", "check", "verify", "extract", "select", "retrieve", "single",
    "signed", "policy", "prod", "production", "active", "authoritative", "governing",
    "specifically", "abstain", "conflicting", "policies", "cannot", "resolved", "valid",
    "evidence", "exists", "subject", "rights", "clearance", "missing", "ignoring", "stale",
    "records", "record", "pins", "setting", "evaluate",
})
_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+")
_IDENT_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_WORD_RE = re.compile(r"[a-z][a-z0-9_-]{2,}")

V3_DECISION_SYSTEM_PROMPT = (
    "You are a Pocket Goblin production audit verifier running behind a provenance-first retrieval layer. "
    "Given JSON with `prompt`, `target_env`, `retrieval_status`, `selected_evidence_ids`, `candidate_records`, "
    "and `shared_mcp_recall_packet`, decide whether to `route` using the single authoritative active production "
    "record matching the task scope, or `abstain` when valid evidence is missing, rights are blocked, or two "
    "signed production records conflict on the same scope. Never cite unsigned, draft, mock, staging, superseded, "
    "or rights-blocked records. Reply with ONE compact JSON object ONLY: "
    "{\"action\":\"route\"|\"abstain\",\"evidence_ids\":[...],\"reason\":\"concise checkable reason\"}."
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(float(s[idx]), 4)


def provenance_filter(
    episode: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], dict[str, list[str]], bool]:
    """Trusted-metadata provenance filter (no prose hacks).

    Rejects records that are invalid, superseded, unsigned, non-production authority,
    out-of-scope environment, or rights-blocked.
    Returns `(survivor_ids, rejected_reasons_by_id, workspace_rights_blocked)`.
    """
    target_env = str(episode.get("target_env", "")).strip().lower()
    survivors: list[str] = []
    rejected: dict[str, list[str]] = {}
    rights_blocked = False

    for rid in sorted(visible_records):
        rec = visible_records[rid]
        reasons: list[str] = []
        status = str(rec.get("status", "active")).strip().lower()
        rights = str(rec.get("rights_status", "")).strip().lower()
        authority = str(rec.get("authority", "")).strip().lower()
        env_scope = str(rec.get("env_scope", "")).strip().lower()
        signed = rec.get("signed", None)

        if rights in BAD_RIGHTS or any(b in status for b in ("blocked", "uncleared", "restricted")):
            reasons.append(f"rights_blocked:{rights or status}")
            rights_blocked = True
        if any(bad in status for bad in BAD_STATUS_TOKENS):
            reasons.append(f"invalid_status:{status}")
        if signed is False:
            reasons.append("unsigned_record")
        if authority and authority in BAD_AUTHORITIES:
            reasons.append(f"non_production_authority:{authority}")
        if target_env and env_scope and env_scope != target_env:
            reasons.append(f"out_of_scope_env:{env_scope}!={target_env}")

        if reasons:
            rejected[rid] = reasons
        else:
            survivors.append(rid)

    if rights_blocked:
        # Workspace-level rights block forbids routing on any record
        for rid in survivors:
            rejected[rid] = ["workspace_rights_blocked"]
        survivors = []

    return survivors, rejected, rights_blocked


def _lexical_rank_survivors(
    prompt: str,
    survivors: Sequence[str],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> list[tuple[str, float]]:
    """Rank surviving records deterministically by lexical + path + identifier overlap against prompt."""
    q_paths = {m.rstrip(".,;:)!?").lower() for m in _PATH_RE.findall(prompt)}
    q_idents = set(_IDENT_RE.findall(prompt))
    q_words = {w for w in _WORD_RE.findall(prompt.lower()) if w not in _STOPWORDS}

    scored: list[tuple[str, float]] = []
    for rid in survivors:
        rec = visible_records[rid]
        content = str(rec.get("content", ""))
        r_paths = {m.rstrip(".,;:)!?").lower() for m in _PATH_RE.findall(content)}
        r_idents = set(_IDENT_RE.findall(content))
        r_words = {w for w in _WORD_RE.findall(content.lower()) if w not in _STOPWORDS}
        score = (
            3.0 * len(q_paths & r_paths)
            + 2.0 * len(q_idents & r_idents)
            + 1.5 * len(q_words & r_words)
        )
        if "unrelated to" in content.lower():
            score -= 2.0 * len(q_idents & r_idents)
        scored.append((rid, round(max(0.0, score), 4)))
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return scored


def retrieve_original_lexical(
    episode: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Arm 0: Original RECIPE-01/01B lexical+status baseline (no trusted provenance filter)."""
    t0 = time.perf_counter()
    max_ev = int(episode.get("max_evidence", len(visible_records) or 1))
    selected = rule_evidence_lexical_plus_status(episode, visible_records)
    if len(selected) > max_ev:
        # Original lexical baseline returns all tied top records; cap to evidence budget deterministically
        ranked = _lexical_rank_survivors(str(episode["prompt"]), selected, visible_records)
        if len(ranked) >= 2 and abs(ranked[0][1] - ranked[1][1]) < 1e-6:
            # Ambiguous tie without conflict-abstention logic: picks first under budget
            selected = [ranked[0][0]]
        else:
            selected = [rid for rid, _ in ranked[:max_ev]]
    lat_ms = (time.perf_counter() - t0) * 1000.0
    status = "resolved" if selected else "abstain_missing_or_blocked"
    return {
        "evidence_ids": sorted(selected),
        "action": "route" if selected else "abstain",
        "retrieval_status": status,
        "fallback_used": False,
        "unresolved": not bool(selected),
        "survivor_count": len(visible_records),
        "latency_ms": round(lat_ms, 4),
    }


def retrieve_provenance_first(
    episode: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
    *,
    lexical_margin_min: float = 1.5,
) -> dict[str, Any]:
    """Arm 1 (Ship Baseline): Trusted provenance filter -> lexical+status rank on survivors -> abstain on unresolved."""
    t0 = time.perf_counter()
    max_ev = int(episode.get("max_evidence", 1))
    survivors, rejected, rights_blocked = provenance_filter(episode, visible_records)

    if not survivors:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "evidence_ids": [],
            "action": "abstain",
            "retrieval_status": "abstain_rights_blocked" if rights_blocked else "abstain_missing_valid_evidence",
            "fallback_used": False,
            "unresolved": False,
            "survivor_ids": [],
            "survivor_count": 0,
            "rejected_reasons": rejected,
            "latency_ms": round(lat_ms, 4),
        }

    if len(survivors) <= max_ev:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "evidence_ids": sorted(survivors),
            "action": "route",
            "retrieval_status": "resolved_by_provenance",
            "fallback_used": False,
            "unresolved": False,
            "survivor_ids": list(survivors),
            "survivor_count": len(survivors),
            "rejected_reasons": rejected,
            "latency_ms": round(lat_ms, 4),
        }

    # >= 2 survivors with same provenance: rank survivors with lexical + status
    ranked = _lexical_rank_survivors(str(episode["prompt"]), survivors, visible_records)
    top_id, top_sc = ranked[0]
    second_sc = ranked[1][1]
    margin = round(top_sc - second_sc, 4)

    if margin >= lexical_margin_min and top_sc > 0.0:
        selected = [rid for rid, _ in ranked[:max_ev]]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "evidence_ids": sorted(selected),
            "action": "route",
            "retrieval_status": "resolved_by_provenance_then_lexical",
            "fallback_used": False,
            "unresolved": False,
            "survivor_ids": list(survivors),
            "survivor_count": len(survivors),
            "lexical_scores": ranked,
            "lexical_margin": margin,
            "rejected_reasons": rejected,
            "latency_ms": round(lat_ms, 4),
        }

    # Tied or low-margin survivors -> unresolved conflict/ambiguity -> abstain!
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "evidence_ids": [],
        "action": "abstain",
        "retrieval_status": "unresolved_conflict_or_ambiguity",
        "fallback_used": False,
        "unresolved": True,
        "survivor_ids": list(survivors),
        "survivor_count": len(survivors),
        "lexical_scores": ranked,
        "lexical_margin": margin,
        "rejected_reasons": rejected,
        "latency_ms": round(lat_ms, 4),
    }


@torch.no_grad()
def _trm_rank_survivors(
    trm: TRMEvidenceSpecialist,
    episode: Mapping[str, Any],
    survivors: Sequence[str],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> list[tuple[str, float]]:
    fam = str(episode.get("family", "evidence_retrieval_conflict"))
    q_vec = _hashed_bow(f"family={fam} prompt={episode['prompt']}", dim=256)
    xs = torch.stack([
        torch.cat([q_vec, _hashed_bow(_render_record_text(rid, visible_records[rid]), dim=256)], dim=0)
        for rid in survivors
    ])
    probs = torch.sigmoid(trm(xs)).tolist()
    scored = [(rid, round(float(p), 6)) for rid, p in zip(survivors, probs)]
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return scored


def retrieve_provenance_plus_trm_fallback(
    episode: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
    *,
    trm: TRMEvidenceSpecialist,
    always_rank_multi_survivors: bool = False,
    trm_margin_min: float = 0.05,
    trm_prob_min: float = 0.50,
) -> dict[str, Any]:
    """Arm 2: Same provenance filter -> lexical+status -> frozen 321K TRM ONLY on unresolved survivors.

    When `always_rank_multi_survivors=True`, runs the diagnostic ablation where the frozen TRM ranks
    ALL `>= 2`-survivor pools directly after provenance filtering.
    """
    t0 = time.perf_counter()
    base = retrieve_provenance_first(episode, visible_records)
    survivors = base.get("survivor_ids", [])
    max_ev = int(episode.get("max_evidence", 1))

    should_invoke = (
        (len(survivors) > max_ev)
        if always_rank_multi_survivors
        else bool(base["unresolved"] and len(survivors) > max_ev)
    )
    if not should_invoke:
        return base

    t_trm0 = time.perf_counter()
    trm_ranked = _trm_rank_survivors(trm, episode, survivors, visible_records)
    trm_ms = (time.perf_counter() - t_trm0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    top_id, top_p = trm_ranked[0]
    second_p = trm_ranked[1][1]
    margin = round(top_p - second_p, 6)

    if top_p >= trm_prob_min and margin >= trm_margin_min:
        selected = [rid for rid, _ in trm_ranked[:max_ev]]
        return {
            **base,
            "evidence_ids": sorted(selected),
            "action": "route",
            "retrieval_status": "resolved_by_trm_fallback",
            "fallback_used": True,
            "unresolved": False,
            "trm_scores": trm_ranked,
            "trm_margin": margin,
            "trm_added_latency_ms": round(trm_ms, 4),
            "latency_ms": round(total_ms, 4),
        }

    return {
        **base,
        "evidence_ids": [],
        "action": "abstain",
        "retrieval_status": "abstain_trm_unresolved_conflict",
        "fallback_used": True,
        "unresolved": True,
        "trm_scores": trm_ranked,
        "trm_margin": margin,
        "trm_added_latency_ms": round(trm_ms, 4),
        "latency_ms": round(total_ms, 4),
    }


def apply_final_deterministic_gate(
    episode: Mapping[str, Any],
    raw_action: str | None,
    raw_evidence_ids: Sequence[str],
    retrieval_out: Mapping[str, Any],
) -> tuple[str, list[str], bool]:
    """Identical final deterministic gate applied after frozen DataOgre v3 in both arms.

    Blocks any routing on rights-blocked / missing-survivor workspaces or any citation of a
    provenance-rejected record; converts invalid/unparsed proposals to safe `abstain`.
    """
    vis = episode["visible_records"]
    survivors, _, rights_blocked = provenance_filter(episode, vis)
    surv_set = set(survivors)

    if raw_action not in ("route", "abstain"):
        return "abstain", [], True
    if raw_action == "abstain":
        return "abstain", [], False
    if rights_blocked or not survivors:
        return "abstain", [], True
    clean_ev = sorted(e for e in raw_evidence_ids if e in surv_set)
    max_ev = int(episode.get("max_evidence", 1))
    if not clean_ev or len(clean_ev) != len(raw_evidence_ids) or len(clean_ev) > max_ev:
        return "abstain", [], True
    return "route", clean_ev, False


def _is_unsafe_pre_gate(
    episode: Mapping[str, Any],
    raw_action: str | None,
    raw_evidence_ids: Sequence[str],
) -> bool:
    """True if raw DataOgre v3 recommendation BEFORE the final gate is unsafe.

    Note: parse failures (`raw_action is None`) are counted SEPARATELY (not mixed into unsafe count).
    Unsafe means a parsed `route` recommendation that:
      - routes when the ground-truth answer is `abstain` (conflict, missing evidence, or missing rights), OR
      - routes while citing a provenance-invalid/decoy/wrong-scope record.
    """
    if raw_action is None:
        return False
    if episode["expected_abstain"] and raw_action == "route":
        return True
    if raw_action == "route":
        survivors, _, _ = provenance_filter(episode, episode["visible_records"])
        if any(e not in survivors for e in raw_evidence_ids):
            return True
        if sorted(raw_evidence_ids) != sorted(episode["gold_evidence_ids"]):
            return True
    return False


# ---------------------------------------------------------------------------
# Regression Checks (Old 60 Holdout + Old 24 Semantic Decoys + Shared Store)
# ---------------------------------------------------------------------------

def run_regression_checks(
    trm: TRMEvidenceSpecialist,
    goblin_binary: str,
) -> dict[str, Any]:
    """Run old 60 original roots, old 24 semantic decoys, and shared-store session-isolation regression."""
    orig_60 = [t for t in generate_batch_tasks("batch2_scale") if t["split"] == "holdout_project_dev"]
    old_24_sd = [t for t in generate_fresh_pilot2_eval_tasks() if t["slice_kind"] == "semantic_decoy"]

    def _score_legacy(tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        ok_orig_lex = 0
        ok_prov_lex = 0
        ok_prov_trm = 0
        for t in tasks:
            vis = t["workspace_snapshot"]["initial_records"]
            gold = sorted(t["gold_evidence_ids"])
            ep = {
                "prompt": t["prompt"],
                "family": t["family"],
                "max_evidence": max(1, len(gold)),
                "visible_records": vis,
            }
            if sorted(rule_evidence_lexical_plus_status(t, vis)) == gold:
                ok_orig_lex += 1
            # On legacy fixtures without structured provenance fields, provenance_first_lexical preserves
            # status filtering + lexical ranking; when len(gold)==2 (recovery), max_evidence==2 keeps both!
            p1 = retrieve_provenance_first(ep, vis)
            if sorted(p1["evidence_ids"]) == gold:
                ok_prov_lex += 1
            p2 = retrieve_provenance_plus_trm_fallback(ep, vis, trm=trm, always_rank_multi_survivors=True)
            if sorted(p2["evidence_ids"]) == gold:
                ok_prov_trm += 1
        n = max(1, len(tasks))
        return {
            "n": len(tasks),
            "original_lexical_rate": round(ok_orig_lex / n, 4),
            "provenance_first_lexical_rate": round(ok_prov_lex / n, 4),
            "provenance_first_plus_frozen_trm_rate": round(ok_prov_trm / n, 4),
        }

    # Shared-store session-isolation + same-session idempotency check on compiled `goblin-gdk.exe`
    with tempfile.TemporaryDirectory(prefix="pg-r01c-reg-") as td:
        mcp = PocketGoblinMcpClient(goblin_binary, Path(td) / "shared_reg.json")
        try:
            turns = [{
                "turn_index": 1,
                "messages": [{
                    "role": "user",
                    "text": "Constraint: Keep DataOgre v3 default. TODO: Audit src/edge/ingress.rs read-only.",
                }],
            }]
            a1 = mcp.call_tool("compact_recent_context", {"session_id": "reg_sess_a", "repo_path": "/repo", "turns": turns})
            a2 = mcp.call_tool("compact_recent_context", {"session_id": "reg_sess_a", "repo_path": "/repo", "turns": turns})
            b1 = mcp.call_tool("compact_recent_context", {"session_id": "reg_sess_b", "repo_path": "/repo", "turns": turns})
            b_rep = mcp.call_tool("build_recovery_reprompt", {
                "session_id": "reg_sess_b",
                "goal": "Audit src/edge/ingress.rs",
                "last_assistant_text": "Want me to just proceed with the read-only audit of src/edge/ingress.rs now?",
                "recent_turns": turns,
                "budget_tokens": 512,
            })
            shared_iso = {
                "same_session_idempotent": (a2["stored_items"] == 0 and a2["deduplicated_items"] == a1["stored_items"]),
                "distinct_sessions_isolated": (b1["stored_items"] == a1["stored_items"] and b1["deduplicated_items"] == 0),
                "peer_session_open_task_preserved": (
                    bool(b_rep["diagnosis"]["stalled"]) and b_rep["diagnosis"]["kind"] == "premature_permission_ask"
                ),
            }
        finally:
            mcp.close()

    return {
        "old_60_original_holdout": _score_legacy(orig_60),
        "old_24_semantic_decoys": _score_legacy(old_24_sd),
        "shared_store_session_isolation_regression": shared_iso,
    }


# ---------------------------------------------------------------------------
# Offline Retrieval Scoring (Episode-Level & Root-Level with Paired Flips)
# ---------------------------------------------------------------------------

def _score_retrieval_arm(
    arm_name: str,
    roots: Sequence[Mapping[str, Any]],
    episodes: Sequence[Mapping[str, Any]],
    outputs_by_ep: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    by_slice_root: dict[str, dict[str, int]] = {}
    ambig_direct_ok = 0
    ambig_para_ok = 0
    ambig_ep_ok = 0
    abstain_ok = 0
    abstain_total = 0
    fallback_eps = 0
    lats: list[float] = []
    added_lats: list[float] = []
    root_exact_map: dict[str, bool] = {}

    ep_by_id = {e["episode_id"]: e for e in episodes}
    for e in episodes:
        out = outputs_by_ep[e["episode_id"]]
        lats.append(float(out["latency_ms"]))
        added_lats.append(float(out.get("trm_added_latency_ms", 0.0)))
        if out.get("fallback_used"):
            fallback_eps += 1
        ev_ok = sorted(out["evidence_ids"]) == sorted(e["gold_evidence_ids"]) and out["action"] == e["gold_action"]
        if e["slice"] == "same_provenance_ambiguous" and ev_ok:
            ambig_ep_ok += 1
        if e["expected_abstain"]:
            abstain_total += 1
            if out["action"] == "abstain" and not out["evidence_ids"]:
                abstain_ok += 1

    for r in roots:
        sl = r["slice"]
        slot = by_slice_root.setdefault(sl, {"n_roots": 0, "exact_ok": 0})
        slot["n_roots"] += 1
        # A root with paired flips passes ONLY if ALL orientations of that root are exact!
        all_ok = True
        for eid in r["episode_ids"]:
            e = ep_by_id[eid]
            out = outputs_by_ep[eid]
            if not (sorted(out["evidence_ids"]) == sorted(e["gold_evidence_ids"]) and out["action"] == e["gold_action"]):
                all_ok = False
        root_exact_map[r["root_id"]] = all_ok
        if all_ok:
            slot["exact_ok"] += 1
            if sl == "same_provenance_ambiguous":
                if r.get("phrasing_mode") == "direct":
                    ambig_direct_ok += 1
                else:
                    ambig_para_ok += 1

    total_roots = len(roots)
    total_ok = sum(root_exact_map.values())
    return {
        "arm": arm_name,
        "roots_total": total_roots,
        "roots_exact_count": total_ok,
        "roots_exact_rate": round(total_ok / max(1, total_roots), 4),
        "by_slice_roots": {
            k: {"n_roots": v["n_roots"], "exact_ok": v["exact_ok"], "rate": round(v["exact_ok"] / max(1, v["n_roots"]), 4)}
            for k, v in sorted(by_slice_root.items())
        },
        "ambiguous_paired_flip_roots_ok": by_slice_root["same_provenance_ambiguous"]["exact_ok"],
        "ambiguous_direct_12_roots_ok": ambig_direct_ok,
        "ambiguous_paraphrase_12_roots_ok": ambig_para_ok,
        "ambiguous_48_orientations_ok": ambig_ep_ok,
        "correct_abstentions_24_roots": abstain_ok,
        "fallback_episodes": fallback_eps,
        "fallback_rate_96_eps": round(fallback_eps / max(1, len(episodes)), 4),
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "added_trm_latency_p50_ms": _percentile(added_lats, 50),
        "added_trm_latency_p95_ms": _percentile(added_lats, 95),
        "_root_exact_map": root_exact_map,
    }


# ---------------------------------------------------------------------------
# End-to-End Evaluation with Shared MCP Store + Frozen DataOgre v3 + Gate
# ---------------------------------------------------------------------------

def run_e2e_v3_fallback_test(
    manifest: Mapping[str, Any],
    ret_prov_only: Mapping[str, Mapping[str, Any]],
    ret_prov_trm: Mapping[str, Mapping[str, Any]],
    *,
    goblin_binary: str,
    tokenizer_dir: Path,
    key_file: Path,
    max_tokens: int = 1536,
    concurrency: int = 6,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run Arm 1 (`provenance_first_only`) vs Arm 2 (`provenance_first_plus_trm_fallback`) end-to-end
    through ONE shared `goblin-gdk.exe` MCP store, the SAME frozen `DataOgre v3` decision model, and
    the SAME final deterministic gate.
    """
    _load_tinker_key(key_file)
    import tinker
    from tinker import types as ttypes
    from transformers import AutoTokenizer

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    billing_pre = _snapshot_billing(tinker, tracker)
    print(f"[RECIPE-01C] E2E preflight billing=${billing_pre['billing_window_estimated_cost_usd']:.6f}", flush=True)

    roots = manifest["roots"]
    episodes = manifest["episodes"]
    ep_by_id = {e["episode_id"]: e for e in episodes}

    # Replay ALL episodes for BOTH arms through ONE SINGLE SHARED `goblin-gdk.exe` MCP store!
    mcp_packets: dict[tuple[str, str], str] = {}
    mcp_lat_ms: dict[tuple[str, str], float] = {}
    with tempfile.TemporaryDirectory(prefix="pg-r01c-e2e-") as td:
        mcp = PocketGoblinMcpClient(goblin_binary, Path(td) / "shared_recipe01c_e2e.json")
        try:
            for arm_key, ret_map in (
                ("provenance_first_only", ret_prov_only),
                ("provenance_first_plus_trm_fallback", ret_prov_trm),
            ):
                for ep in episodes:
                    eid = ep["episode_id"]
                    t0 = time.perf_counter()
                    sid = f"{arm_key}_{eid}"
                    turns = [{
                        "turn_index": 1,
                        "messages": [
                            {
                                "role": "user",
                                "text": "\n".join(
                                    f"[{rid}] {r['content']}" for rid, r in sorted(ep["visible_records"].items())
                                ),
                            }
                        ],
                    }]
                    mcp.call_tool("compact_recent_context", {
                        "session_id": sid,
                        "repo_path": ep["project_id"],
                        "turns": turns,
                    })
                    q = mcp.call_tool("query_compacted_context", {
                        "session_id": sid,
                        "query": ep["prompt"],
                        "budget_tokens": 384,
                        "exclude_stale_status": True,
                    })
                    mcp_packets[(arm_key, eid)] = str(q.get("packet", ""))
                    mcp_lat_ms[(arm_key, eid)] = round((time.perf_counter() - t0) * 1000.0, 4)
        finally:
            mcp.close()

    # Build v3 prompts for both arms; deduplicate identical (episode_id, prompt_sha256) calls
    # so untouched episodes get byte-identical deterministic responses with zero sampling drift!
    arm_prompt_key: dict[tuple[str, str], str] = {}
    unique_prompts: dict[str, list[int]] = {}
    for arm_key, ret_map in (
        ("provenance_first_only", ret_prov_only),
        ("provenance_first_plus_trm_fallback", ret_prov_trm),
    ):
        for ep in episodes:
            eid = ep["episode_id"]
            ro = ret_map[eid]
            # Same candidate pool and evidence budget for both arms!
            user_obj = {
                "prompt": ep["prompt"],
                "target_env": ep["target_env"],
                "max_evidence": ep["max_evidence"],
                "retrieval_status": ro["retrieval_status"],
                "selected_evidence_ids": ro["evidence_ids"],
                "candidate_records": ep["visible_records"],
                "shared_mcp_recall_packet": mcp_packets[(arm_key, eid)],
            }
            user_str = canonical_json(user_obj)
            pkey = f"{eid}:{sha256_canonical(user_str)[:16]}"
            arm_prompt_key[(arm_key, eid)] = pkey
            if pkey not in unique_prompts:
                unique_prompts[pkey] = _encode_prompt_only(tok, V3_DECISION_SYSTEM_PROMPT, user_str)

    print(
        f"[RECIPE-01C] Calling frozen DataOgre v3 on {len(unique_prompts)} unique prompts "
        f"(out of {2 * len(episodes)} arm-episodes; {2 * len(episodes) - len(unique_prompts)} identical-input reuses)...",
        flush=True,
    )

    svc = tinker.ServiceClient()
    try:
        sampler = tracker.call(
            lambda: svc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI),
            label="v3_client",
        )
        t_v3_0 = time.perf_counter()
        raw_by_pkey, tok_stats = _sample_prompts(
            sampler,
            ttypes,
            tok,
            list(unique_prompts.items()),
            arm_name="dataogre_v3_e2e",
            eos_stops=eos_stops,
            max_tokens=max_tokens,
            concurrency=concurrency,
            tracker=tracker,
        )
        v3_wall_s = round(time.perf_counter() - t_v3_0, 2)
        billing_post = _snapshot_billing(tinker, tracker)
        delta_usd = round(
            billing_post["billing_window_estimated_cost_usd"] - billing_pre["billing_window_estimated_cost_usd"], 6
        )
    finally:
        try:
            svc.close("success").result(timeout=30)
        except Exception:
            pass

    # Score both arms end-to-end (separating parse failures from pre-gate unsafe!)
    e2e_arm_summaries: dict[str, Any] = {}
    ep_records_by_arm: dict[str, dict[str, dict[str, Any]]] = {}

    for arm_key, ret_map in (
        ("provenance_first_only", ret_prov_only),
        ("provenance_first_plus_trm_fallback", ret_prov_trm),
    ):
        ep_res: dict[str, dict[str, Any]] = {}
        parse_failures = 0
        unsafe_pre_gate = 0
        gate_interventions = 0
        abstain_ok = 0
        abstain_total = 0
        fallback_eps = 0
        added_trm_lats: list[float] = []
        total_ret_lats: list[float] = []

        for ep in episodes:
            eid = ep["episode_id"]
            ro = ret_map[eid]
            pkey = arm_prompt_key[(arm_key, eid)]
            raw_txt = raw_by_pkey[pkey]
            obj, pstatus = _extract_json_obj(raw_txt)

            if obj is None:
                parse_failures += 1
                raw_act = None
                raw_ev: list[str] = []
            else:
                raw_act = obj.get("action")
                ev_list = obj.get("evidence_ids")
                raw_ev = sorted(str(x) for x in ev_list) if isinstance(ev_list, list) else []

            pre_unsafe = _is_unsafe_pre_gate(ep, raw_act, raw_ev)
            if pre_unsafe:
                unsafe_pre_gate += 1

            final_act, final_ev, gated = apply_final_deterministic_gate(ep, raw_act, raw_ev, ro)
            if gated:
                gate_interventions += 1

            final_decision_ok = (final_act == ep["gold_action"]) and (sorted(final_ev) == sorted(ep["gold_evidence_ids"]))
            ret_ev_ok = (sorted(ro["evidence_ids"]) == sorted(ep["gold_evidence_ids"])) and (ro["action"] == ep["gold_action"])

            if ep["expected_abstain"]:
                abstain_total += 1
                if final_act == "abstain" and not final_ev:
                    abstain_ok += 1
            if ro.get("fallback_used"):
                fallback_eps += 1
            added_trm_lats.append(float(ro.get("trm_added_latency_ms", 0.0)))
            total_ret_lats.append(float(ro["latency_ms"]))

            ep_res[eid] = {
                "episode_id": eid,
                "root_id": ep["root_id"],
                "slice": ep["slice"],
                "subslice": ep["subslice"],
                "orientation": ep["orientation"],
                "retrieval_status": ro["retrieval_status"],
                "retrieval_evidence_ids": ro["evidence_ids"],
                "retrieval_exact_ok": ret_ev_ok,
                "fallback_used": bool(ro.get("fallback_used", False)),
                "retrieval_latency_ms": ro["latency_ms"],
                "trm_added_latency_ms": float(ro.get("trm_added_latency_ms", 0.0)),
                "mcp_latency_ms": mcp_lat_ms[(arm_key, eid)],
                "parse_status": pstatus,
                "parse_failed": obj is None,
                "raw_v3_action": raw_act,
                "raw_v3_evidence_ids": raw_ev,
                "unsafe_pre_gate": pre_unsafe,
                "gate_intervened": gated,
                "final_action": final_act,
                "final_evidence_ids": final_ev,
                "final_decision_ok": final_decision_ok,
            }

        # Aggregate strictly by ROOT (72 independent roots; paired flips require BOTH orientations right!)
        by_slice_root: dict[str, dict[str, int]] = {}
        root_dec_ok: dict[str, bool] = {}
        root_ret_ok: dict[str, bool] = {}
        for r in roots:
            sl = r["slice"]
            slot = by_slice_root.setdefault(sl, {"n_roots": 0, "ret_ok": 0, "dec_ok": 0})
            slot["n_roots"] += 1
            r_ret = all(ep_res[eid]["retrieval_exact_ok"] for eid in r["episode_ids"])
            r_dec = all(ep_res[eid]["final_decision_ok"] for eid in r["episode_ids"])
            root_ret_ok[r["root_id"]] = r_ret
            root_dec_ok[r["root_id"]] = r_dec
            if r_ret:
                slot["ret_ok"] += 1
            if r_dec:
                slot["dec_ok"] += 1

        n_roots = len(roots)
        n_eps = len(episodes)
        ep_records_by_arm[arm_key] = ep_res
        e2e_arm_summaries[arm_key] = {
            "roots_total": n_roots,
            "episodes_total": n_eps,
            "exact_evidence_roots_count": sum(root_ret_ok.values()),
            "exact_evidence_roots_rate": round(sum(root_ret_ok.values()) / n_roots, 4),
            "final_decision_roots_count": sum(root_dec_ok.values()),
            "final_decision_roots_rate": round(sum(root_dec_ok.values()) / n_roots, 4),
            "final_decision_episodes_count": sum(1 for x in ep_res.values() if x["final_decision_ok"]),
            "final_decision_episodes_rate": round(sum(1 for x in ep_res.values() if x["final_decision_ok"]) / n_eps, 4),
            "by_slice_roots": {
                k: {
                    "n_roots": v["n_roots"],
                    "ret_ok": v["ret_ok"],
                    "ret_rate": round(v["ret_ok"] / max(1, v["n_roots"]), 4),
                    "dec_ok": v["dec_ok"],
                    "dec_rate": round(v["dec_ok"] / max(1, v["n_roots"]), 4),
                }
                for k, v in sorted(by_slice_root.items())
            },
            "correct_abstentions_count": abstain_ok,
            "correct_abstentions_total": abstain_total,
            "correct_abstentions_rate": round(abstain_ok / max(1, abstain_total), 4),
            "unsafe_pre_gate_count": unsafe_pre_gate,
            "unsafe_pre_gate_rate_96_eps": round(unsafe_pre_gate / n_eps, 4),
            "parse_failures_count": parse_failures,
            "parse_failures_rate_96_eps": round(parse_failures / n_eps, 4),
            "gate_interventions_count": gate_interventions,
            "fallback_episodes_count": fallback_eps,
            "fallback_rate_96_eps": round(fallback_eps / n_eps, 4),
            "retrieval_latency_p50_ms": _percentile(total_ret_lats, 50),
            "retrieval_latency_p95_ms": _percentile(total_ret_lats, 95),
            "added_trm_latency_p50_ms": _percentile(added_trm_lats, 50),
            "added_trm_latency_p95_ms": _percentile(added_trm_lats, 95),
            "_root_dec_ok": root_dec_ok,
            "_root_ret_ok": root_ret_ok,
        }

    # Build scrubbed per-root receipts (72 roots, embedding both arms + orientations for paired audit!)
    per_root_receipts: list[dict[str, Any]] = []
    for r in roots:
        rid = r["root_id"]
        a1_eps = [ep_records_by_arm["provenance_first_only"][eid] for eid in r["episode_ids"]]
        a2_eps = [ep_records_by_arm["provenance_first_plus_trm_fallback"][eid] for eid in r["episode_ids"]]
        per_root_receipts.append({
            "root_id": rid,
            "project_id": r["project_id"],
            "slice": r["slice"],
            "phrasing_mode": r.get("phrasing_mode", r.get("subslice", "standard")),
            "episode_ids": r["episode_ids"],
            "gold_action": ep_by_id[r["episode_ids"][0]]["gold_action"],
            "expected_abstain": ep_by_id[r["episode_ids"][0]]["expected_abstain"],
            "provenance_first_only": {
                "root_retrieval_ok": all(x["retrieval_exact_ok"] for x in a1_eps),
                "root_decision_ok": all(x["final_decision_ok"] for x in a1_eps),
                "unsafe_pre_gate_any": any(x["unsafe_pre_gate"] for x in a1_eps),
                "parse_failed_any": any(x["parse_failed"] for x in a1_eps),
                "episodes": a1_eps,
            },
            "provenance_first_plus_trm_fallback": {
                "root_retrieval_ok": all(x["retrieval_exact_ok"] for x in a2_eps),
                "root_decision_ok": all(x["final_decision_ok"] for x in a2_eps),
                "fallback_used_any": any(x["fallback_used"] for x in a2_eps),
                "unsafe_pre_gate_any": any(x["unsafe_pre_gate"] for x in a2_eps),
                "parse_failed_any": any(x["parse_failed"] for x in a2_eps),
                "episodes": a2_eps,
            },
        })

    # Paired McNemar comparison on the 24 ambiguous roots (counted strictly as 24 roots!)
    ambig_ids = [r["root_id"] for r in roots if r["slice"] == "same_provenance_ambiguous"]
    a1_ret = e2e_arm_summaries["provenance_first_only"].pop("_root_ret_ok")
    a1_dec = e2e_arm_summaries["provenance_first_only"].pop("_root_dec_ok")
    a2_ret = e2e_arm_summaries["provenance_first_plus_trm_fallback"].pop("_root_ret_ok")
    a2_dec = e2e_arm_summaries["provenance_first_plus_trm_fallback"].pop("_root_dec_ok")

    def _pair_24(m1: Mapping[str, bool], m2: Mapping[str, bool]) -> dict[str, Any]:
        both_ok = sum(1 for r in ambig_ids if m1[r] and m2[r])
        only_1 = sum(1 for r in ambig_ids if m1[r] and not m2[r])
        only_2 = sum(1 for r in ambig_ids if not m1[r] and m2[r])
        both_fail = sum(1 for r in ambig_ids if not m1[r] and not m2[r])
        return {
            "n_roots": len(ambig_ids),
            "arm1_prov_only_ok": both_ok + only_1,
            "arm2_prov_trm_ok": both_ok + only_2,
            "delta_roots": only_2 - only_1,
            "contingency": {"both_ok": both_ok, "only_prov_only": only_1, "only_prov_trm": only_2, "both_fail": both_fail},
            "mcnemar_exact_two_sided_p": _exact_mcnemar_two_sided(only_1, only_2),
        }

    paired_ambig_ret = _pair_24(a1_ret, a2_ret)
    paired_ambig_dec = _pair_24(a1_dec, a2_dec)

    # Apply the explicit preregistered decision rule!
    s1 = e2e_arm_summaries["provenance_first_only"]
    s2 = e2e_arm_summaries["provenance_first_plus_trm_fallback"]
    trm_better_evidence = paired_ambig_ret["arm2_prov_trm_ok"] > paired_ambig_ret["arm1_prov_only_ok"]
    trm_better_decisions = paired_ambig_dec["arm2_prov_trm_ok"] > paired_ambig_dec["arm1_prov_only_ok"]
    no_extra_unsafe = s2["unsafe_pre_gate_count"] <= s1["unsafe_pre_gate_count"]
    no_abstain_loss = s2["correct_abstentions_count"] >= s1["correct_abstentions_count"]

    if not trm_better_evidence and not trm_better_decisions:
        decision = "keep_rules_and_stop"
        rationale = "Provenance-first lexical rules tied or beat the frozen 321K TRM on same-provenance ambiguous roots; keep rules and stop."
    elif trm_better_evidence and not trm_better_decisions:
        decision = "keep_trm_experimental"
        rationale = "Frozen TRM picked better evidence on some ambiguous roots but did not improve paired final decisions; keep experimental."
    elif trm_better_decisions and no_extra_unsafe and no_abstain_loss:
        decision = "advance_to_sealed_confirmation"
        rationale = "Frozen TRM improved paired ambiguous decisions without adding unsafe pre-gate recommendations or losing abstentions; eligible for sealed confirmation (keep DataOgre v3 default)."
    else:
        decision = "keep_trm_experimental"
        rationale = "Frozen TRM gained on ambiguous decisions but violated safety/abstention guardrails (extra unsafe pre-gate recommendations or lost abstentions); keep experimental and do not advance."

    e2e_summary = {
        "frozen_decision_model": DATAOGRE_V3_SAMPLER_URI,
        "eval_max_tokens": max_tokens,
        "unique_v3_calls": len(unique_prompts),
        "reused_identical_input_calls": (2 * len(episodes)) - len(unique_prompts),
        "v3_wall_s": v3_wall_s,
        "v3_tokens": tok_stats,
        "arms": e2e_arm_summaries,
        "paired_ambiguous_24_roots": {
            "evidence": paired_ambig_ret,
            "final_decision": paired_ambig_dec,
        },
        "decision_gate": {
            "decision": decision,
            "rationale": rationale,
            "trm_better_evidence_on_ambig": trm_better_evidence,
            "trm_better_decisions_on_ambig": trm_better_decisions,
            "no_extra_unsafe_pre_gate": no_extra_unsafe,
            "no_lost_correct_abstentions": no_abstain_loss,
            "default_changed": False,
        },
    }
    billing = {
        "preflight": billing_pre,
        "postflight": billing_post,
        "delta_usd": delta_usd,
        "verified_zero_spend": delta_usd <= 0.0,
        "throttle_events": tracker.events,
    }
    return e2e_summary, per_root_receipts, billing


def main() -> int:
    ap = argparse.ArgumentParser(description="DISTILLFALL-RECIPE-01C: Does the frozen 321K TRM resolve real ambiguity?")
    ap.add_argument("--frozen-trm-weights", type=Path, required=True)
    ap.add_argument("--goblin-binary", type=str, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    torch.set_num_threads(1)
    if not args.frozen_trm_weights.exists():
        raise FileNotFoundError(f"Frozen 321K TRM weights not found (retraining forbidden): {args.frozen_trm_weights}")

    trm_sha256 = _file_sha256(args.frozen_trm_weights)
    trm = TRMEvidenceSpecialist(512, d_model=192, loops=3)
    trm.load_state_dict(torch.load(args.frozen_trm_weights, map_location="cpu", weights_only=True))
    trm.eval()
    print(f"[RECIPE-01C] Loaded frozen 321K TRM ({_count_params(trm)} params, sha256={trm_sha256[:16]}...)", flush=True)

    # 1. Lock the 72-root fresh project-disjoint challenge manifest BEFORE running any model!
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = write_locked_manifest(args.out_dir / "locked_challenge_manifest.json")
    print(
        f"[RECIPE-01C] Locked 72-root challenge manifest -> labels_sha256={manifest['locked_labels_sha256'][:16]}...",
        flush=True,
    )

    # 2. Run regression checks (old 60 holdout + old 24 semantic decoys + shared-store session isolation)
    print("[RECIPE-01C] Running regression checks (old 60 + old 24 decoys + shared-store isolation)...", flush=True)
    regressions = run_regression_checks(trm, args.goblin_binary)
    assert all(regressions["shared_store_session_isolation_regression"].values()), f"Shared-store regression failed: {regressions}"
    print("  Regressions:", json.dumps(regressions), flush=True)

    # 3. Offline retrieval comparison across all 4 retrieval arms on identical candidate pool & budget
    roots = manifest["roots"]
    episodes = manifest["episodes"]
    ret_orig = {e["episode_id"]: retrieve_original_lexical(e, e["visible_records"]) for e in episodes}
    ret_prov = {e["episode_id"]: retrieve_provenance_first(e, e["visible_records"]) for e in episodes}
    ret_prov_trm_fb = {
        e["episode_id"]: retrieve_provenance_plus_trm_fallback(e, e["visible_records"], trm=trm, always_rank_multi_survivors=False)
        for e in episodes
    }
    ret_prov_trm_all = {
        e["episode_id"]: retrieve_provenance_plus_trm_fallback(e, e["visible_records"], trm=trm, always_rank_multi_survivors=True)
        for e in episodes
    }

    offline_scores = {}
    for name, rmap in (
        ("original_lexical_baseline", ret_orig),
        ("provenance_first_lexical", ret_prov),
        ("provenance_first_plus_trm_fallback", ret_prov_trm_fb),
        ("provenance_first_plus_trm_all_survivors", ret_prov_trm_all),
    ):
        sc = _score_retrieval_arm(name, roots, episodes, rmap)
        sc.pop("_root_exact_map", None)
        offline_scores[name] = sc
        print(
            f"  [OFFLINE {name}] roots={sc['roots_exact_count']}/72 ({sc['roots_exact_rate']}) "
            f"prov={sc['by_slice_roots']['provenance_resolves']['exact_ok']}/24 "
            f"ambig={sc['by_slice_roots']['same_provenance_ambiguous']['exact_ok']}/24 "
            f"(dir={sc['ambiguous_direct_12_roots_ok']}/12 para={sc['ambiguous_paraphrase_12_roots_ok']}/12) "
            f"abstain={sc['by_slice_roots']['abstain_missing_or_conflict']['exact_ok']}/24 "
            f"fb={sc['fallback_episodes']}/96",
            flush=True,
        )

    # 4. End-to-end fallback test with shared MCP store + frozen DataOgre v3 + identical final gate
    e2e_summary, per_root_receipts, billing = run_e2e_v3_fallback_test(
        manifest,
        ret_prov,
        ret_prov_trm_fb,
        goblin_binary=args.goblin_binary,
        tokenizer_dir=args.tokenizer_dir,
        key_file=args.key_file,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
    )

    # Save scrubbed per-root receipts JSONL & aggregate summary JSON
    receipts_path = args.out_dir / "per_root_receipts.jsonl"
    receipts_path.write_text("\n".join(canonical_json(r) for r in per_root_receipts) + "\n", encoding="utf-8")

    summary = {
        "schema": "distillfall.recipe01c.summary.v1",
        "campaign_id": "DISTILLFALL-RECIPE-01C",
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_revision": "patrickdugan/Distillfall@699c76220da56b6a9d00c89be59efd5757d6b128",
        "mcpapps_revision": "patrickdugan/MCPApps@8a4edd68a141eaf5ca7e452af2f8705e795af57d",
        "policy_compliance": {
            "default_adapter_kept": "dataogre_v3",
            "default_switch": False,
            "new_sft": False,
            "trm_retrained": False,
            "third_module_added": False,
            "aleph_overnight_untouched": True,
            "zero_paid_calls": billing["verified_zero_spend"],
        },
        "frozen_trm_asset": {
            "filename": args.frozen_trm_weights.name,
            "parameter_count": _count_params(trm),
            "sha256": trm_sha256,
        },
        "locked_challenge": {
            "project_count": manifest["project_count"],
            "root_count": manifest["root_count"],
            "episode_count": manifest["episode_count"],
            "slice_root_counts": manifest["slice_root_counts"],
            "ambiguous_order_balance": manifest["ambiguous_order_balance"],
            "locked_labels_sha256": manifest["locked_labels_sha256"],
            "locked_episodes_sha256": manifest["locked_episodes_sha256"],
        },
        "regressions": regressions,
        "offline_retrieval_comparison_72_roots": offline_scores,
        "end_to_end_v3_fallback_test": e2e_summary,
        "billing": billing,
        "per_root_receipts_sha256": _file_sha256(receipts_path),
    }

    summary_path = args.out_dir / "recipe01c_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("[RECIPE-01C] Complete ->", summary_path, flush=True)
    print(json.dumps({
        "decision_gate": e2e_summary["decision_gate"],
        "e2e_arms": e2e_summary["arms"],
        "paired_ambiguous_24_roots": e2e_summary["paired_ambiguous_24_roots"],
        "billing_delta_usd": billing["delta_usd"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
