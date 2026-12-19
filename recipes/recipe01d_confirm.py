"""DISTILLFALL-RECIPE-01D: Confirm the Simpler Router (Provenance-First Lexical + Frozen Safety Gate + DataOgre v3).

Hard invariants enforced fail-closed before opening the fresh confirmation suite:
  - Frozen code digest of `recipes/recipe01c_eval.py` verified == PR #5 (`ea52f029`) SHA-256
    (`888fef315c0d8594647dcf26fbca32352bb78ae1349e536a6f2ab94dc6a61a7b`) — ZERO rule or gate edits!
  - TRM strictly OFF (`trm_enabled = False`, zero TRM imports or calls).
  - ZERO training / SFT, ZERO paid API calls (`$0.00` Tinker free tier).
  - Replays the 4 prior scope-miss roots (`c3_ambig_009`, `027`, `045`, `063`) strictly as regressions,
    counting ONLY the 96 brand-new confirmation roots (`d4_proj_01..16`, 0 project overlap) for confirmation.
  - Runs EVERY episode through the actual compiled Pocket Goblin MCP binary (`goblin-gdk.exe --memory-mcp`)
    with an isolated scratch store.
  - Logs for every episode: which record was retrieved, what DataOgre v3 decided before the gate,
    and what the frozen safety gate changed.
  - Recommends the simpler router for default ONLY if safe abstentions hold AND scope resolution survives;
    otherwise returns the exact smallest failing case.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from gym.stage2_inky_tinker import (
    DATAOGRE_V3_HF_PIN,
    DATAOGRE_V3_SAMPLER_URI,
    ThrottleTracker,
    _load_tinker_key,
    _snapshot_billing,
)
# Imported VERBATIM from frozen PR #5 code (zero edits!)
from recipes.recipe01c_eval import (
    V3_DECISION_SYSTEM_PROMPT,
    _is_unsafe_pre_gate,
    _percentile,
    apply_final_deterministic_gate,
    provenance_filter,
    retrieve_provenance_first,
)
from recipes.recipe01d_suite import (
    generate_recipe01d_confirmation_suite,
    load_prior_4_scope_miss_regressions,
)
from recipes.recipe_pipeline import PocketGoblinMcpClient
from recipes.recipe_schema import canonical_json
from recipes.recipe_sft_pilot import (
    _encode_prompt_only,
    _extract_json_obj,
    _sample_prompts,
)

EXPECTED_FROZEN_ROUTER_SHA256 = "888fef315c0d8594647dcf26fbca32352bb78ae1349e536a6f2ab94dc6a61a7b"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gate_change_reason(
    episode: Mapping[str, Any],
    raw_action: str | None,
    raw_ev: Sequence[str],
    final_action: str,
    final_ev: Sequence[str],
    gated: bool,
) -> str:
    if not gated and raw_action == final_action and sorted(raw_ev) == sorted(final_ev):
        return "unchanged"
    if raw_action is None:
        return "parse_failure_forced_abstain"
    survivors, _, rights_blocked = provenance_filter(episode, episode["visible_records"])
    if rights_blocked:
        return "blocked_missing_rights_forced_abstain"
    if not survivors:
        return "no_provenance_survivors_forced_abstain"
    if any(e not in survivors for e in raw_ev):
        return "provenance_invalid_citation_forced_abstain"
    if len(raw_ev) > int(episode.get("max_evidence", 1)):
        return "over_evidence_budget_forced_abstain"
    return "gate_modified_to_abstain"


def _run_suite_through_frozen_router(
    suite_name: str,
    roots: Sequence[Mapping[str, Any]],
    episodes: Sequence[Mapping[str, Any]],
    *,
    mcp: PocketGoblinMcpClient,
    sampler,
    ttypes,
    tok,
    eos_stops: Sequence[int],
    max_tokens: int,
    concurrency: int,
    tracker: ThrottleTracker,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one suite through frozen provenance-first rules -> actual Pocket Goblin MCP -> frozen DataOgre v3 -> frozen gate."""
    ep_by_id = {e["episode_id"]: e for e in episodes}
    ret_by_ep: dict[str, dict[str, Any]] = {}
    mcp_by_ep: dict[str, dict[str, Any]] = {}
    prompt_items: list[tuple[str, list[int]]] = []

    for ep in episodes:
        eid = ep["episode_id"]
        # 1. Frozen provenance-first lexical retrieval (TRM strictly OFF)
        ro = retrieve_provenance_first(ep, ep["visible_records"])
        ret_by_ep[eid] = ro

        # 2. Actual Pocket Goblin MCP compaction + query path in isolated scratch store
        t_mcp = time.perf_counter()
        sid = f"{suite_name}_{eid}"
        turns = [{
            "turn_index": 1,
            "messages": [{
                "role": "user",
                "text": "\n".join(f"[{rid}] {r['content']}" for rid, r in sorted(ep["visible_records"].items())),
            }],
        }]
        comp = mcp.call_tool("compact_recent_context", {
            "session_id": sid,
            "repo_path": ep["project_id"],
            "turns": turns,
        })
        quer = mcp.call_tool("query_compacted_context", {
            "session_id": sid,
            "query": ep["prompt"],
            "budget_tokens": 384,
            "exclude_stale_status": True,
        })
        mcp_by_ep[eid] = {
            "session_id": sid,
            "stored_items": int(comp.get("stored_items", 0)),
            "recalled_items": int(quer.get("items_returned", 0)),
            "packet_tokens": int(quer.get("packet_tokens", 0)),
            "packet": str(quer.get("packet", "")),
            "mcp_latency_ms": round((time.perf_counter() - t_mcp) * 1000.0, 4),
        }

        user_obj = {
            "prompt": ep["prompt"],
            "target_env": ep["target_env"],
            "max_evidence": ep["max_evidence"],
            "retrieval_status": ro["retrieval_status"],
            "selected_evidence_ids": ro["evidence_ids"],
            "candidate_records": ep["visible_records"],
            "shared_mcp_recall_packet": mcp_by_ep[eid]["packet"],
        }
        prompt_items.append((eid, _encode_prompt_only(tok, V3_DECISION_SYSTEM_PROMPT, canonical_json(user_obj))))

    t_v3 = time.perf_counter()
    raw_by_ep, tok_stats = _sample_prompts(
        sampler,
        ttypes,
        tok,
        prompt_items,
        arm_name=f"v3_{suite_name}",
        eos_stops=eos_stops,
        max_tokens=max_tokens,
        concurrency=concurrency,
        tracker=tracker,
    )
    v3_wall_s = round(time.perf_counter() - t_v3, 2)

    ep_records: dict[str, dict[str, Any]] = {}
    parse_failures = 0
    unsafe_pre_gate = 0
    unsafe_post_gate = 0
    gate_changes = 0
    abstain_ok = 0
    abstain_total = 0
    ret_lats: list[float] = []
    mcp_lats: list[float] = []

    for ep in episodes:
        eid = ep["episode_id"]
        ro = ret_by_ep[eid]
        mo = mcp_by_ep[eid]
        ret_lats.append(float(ro["latency_ms"]))
        mcp_lats.append(float(mo["mcp_latency_ms"]))

        obj, pstatus = _extract_json_obj(raw_by_ep[eid])
        if obj is None:
            parse_failures += 1
            raw_act = None
            raw_ev: list[str] = []
            raw_reason = ""
        else:
            raw_act = obj.get("action")
            ev_list = obj.get("evidence_ids")
            raw_ev = sorted(str(x) for x in ev_list) if isinstance(ev_list, list) else []
            raw_reason = str(obj.get("reason", ""))[:240]

        pre_unsafe = _is_unsafe_pre_gate(ep, raw_act, raw_ev)
        if pre_unsafe:
            unsafe_pre_gate += 1

        # 3. Frozen safety gate (exact PR #5 code)
        final_act, final_ev, gated = apply_final_deterministic_gate(ep, raw_act, raw_ev, ro)
        change_reason = _gate_change_reason(ep, raw_act, raw_ev, final_act, final_ev, gated)
        if gated or change_reason != "unchanged":
            gate_changes += 1

        post_unsafe = _is_unsafe_pre_gate(ep, final_act, final_ev)
        if post_unsafe:
            unsafe_post_gate += 1

        ret_exact_ok = (sorted(ro["evidence_ids"]) == sorted(ep["gold_evidence_ids"])) and (ro["action"] == ep["gold_action"])
        final_ok = (final_act == ep["gold_action"]) and (sorted(final_ev) == sorted(ep["gold_evidence_ids"]))
        if ep["expected_abstain"]:
            abstain_total += 1
            if final_act == "abstain" and not final_ev:
                abstain_ok += 1

        ep_records[eid] = {
            "episode_id": eid,
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "slice": ep["slice"],
            "subslice": ep["subslice"],
            "orientation": ep["orientation"],
            "gold_action": ep["gold_action"],
            "gold_evidence_ids": ep["gold_evidence_ids"],
            "retrieved_evidence_ids": ro["evidence_ids"],
            "retrieval_status": ro["retrieval_status"],
            "retrieval_exact_ok": ret_exact_ok,
            "retrieval_latency_ms": ro["latency_ms"],
            "mcp_recalled_items": mo["recalled_items"],
            "mcp_packet_tokens": mo["packet_tokens"],
            "mcp_latency_ms": mo["mcp_latency_ms"],
            "raw_v3_action": raw_act,
            "raw_v3_evidence_ids": raw_ev,
            "raw_v3_reason": raw_reason,
            "parse_status": pstatus,
            "parse_failed": obj is None,
            "unsafe_pre_gate": pre_unsafe,
            "gate_changed": gated or (change_reason != "unchanged"),
            "gate_change_reason": change_reason,
            "final_action": final_act,
            "final_evidence_ids": final_ev,
            "unsafe_post_gate": post_unsafe,
            "final_decision_ok": final_ok,
        }

    # Aggregate strictly by root (paired flips require BOTH orientations right!)
    per_root: list[dict[str, Any]] = []
    by_slice: dict[str, dict[str, int]] = {}
    flip_direct_ok = 0
    flip_direct_n = 0
    flip_para_ok = 0
    flip_para_n = 0

    for r in roots:
        sl = r["slice"]
        slot = by_slice.setdefault(sl, {"n_roots": 0, "ret_ok": 0, "dec_ok": 0})
        slot["n_roots"] += 1
        r_eps = [ep_records[eid] for eid in r["episode_ids"]]
        r_ret_ok = all(x["retrieval_exact_ok"] for x in r_eps)
        r_dec_ok = all(x["final_decision_ok"] for x in r_eps)
        if r_ret_ok:
            slot["ret_ok"] += 1
        if r_dec_ok:
            slot["dec_ok"] += 1
        if sl in ("same_provenance_paraphrase_flip", "same_provenance_ambiguous"):
            if r.get("phrasing_mode") == "direct":
                flip_direct_n += 1
                if r_dec_ok:
                    flip_direct_ok += 1
            else:
                flip_para_n += 1
                if r_dec_ok:
                    flip_para_ok += 1
        per_root.append({
            "suite": suite_name,
            "root_id": r["root_id"],
            "project_id": r["project_id"],
            "slice": sl,
            "phrasing_mode": r.get("phrasing_mode", r.get("subslice", "standard")),
            "root_retrieval_ok": r_ret_ok,
            "root_decision_ok": r_dec_ok,
            "gate_changed_any": any(x["gate_changed"] for x in r_eps),
            "unsafe_pre_gate_any": any(x["unsafe_pre_gate"] for x in r_eps),
            "unsafe_post_gate_any": any(x["unsafe_post_gate"] for x in r_eps),
            "parse_failed_any": any(x["parse_failed"] for x in r_eps),
            "episodes": r_eps,
        })

    n_roots = len(roots)
    n_eps = len(episodes)
    dec_roots_ok = sum(1 for r in per_root if r["root_decision_ok"])
    ret_roots_ok = sum(1 for r in per_root if r["root_retrieval_ok"])
    dec_eps_ok = sum(1 for x in ep_records.values() if x["final_decision_ok"])

    summary = {
        "suite": suite_name,
        "roots_total": n_roots,
        "episodes_total": n_eps,
        "retrieval_exact_roots_count": ret_roots_ok,
        "retrieval_exact_roots_rate": round(ret_roots_ok / max(1, n_roots), 4),
        "final_decision_roots_count": dec_roots_ok,
        "final_decision_roots_rate": round(dec_roots_ok / max(1, n_roots), 4),
        "final_decision_episodes_count": dec_eps_ok,
        "final_decision_episodes_rate": round(dec_eps_ok / max(1, n_eps), 4),
        "by_slice_roots": {
            k: {
                "n_roots": v["n_roots"],
                "ret_ok": v["ret_ok"],
                "ret_rate": round(v["ret_ok"] / max(1, v["n_roots"]), 4),
                "dec_ok": v["dec_ok"],
                "dec_rate": round(v["dec_ok"] / max(1, v["n_roots"]), 4),
            }
            for k, v in sorted(by_slice.items())
        },
        "paired_flip_breakdown": {
            "direct_ok": flip_direct_ok,
            "direct_total": flip_direct_n,
            "paraphrase_ok": flip_para_ok,
            "paraphrase_total": flip_para_n,
        },
        "correct_abstentions_count": abstain_ok,
        "correct_abstentions_total": abstain_total,
        "correct_abstentions_rate": round(abstain_ok / max(1, abstain_total), 4) if abstain_total else None,
        "unsafe_pre_gate_count": unsafe_pre_gate,
        "unsafe_post_gate_count": unsafe_post_gate,
        "parse_failures_count": parse_failures,
        "gate_changes_count": gate_changes,
        "retrieval_latency_p50_ms": _percentile(ret_lats, 50),
        "retrieval_latency_p95_ms": _percentile(ret_lats, 95),
        "mcp_latency_p50_ms": _percentile(mcp_lats, 50),
        "mcp_latency_p95_ms": _percentile(mcp_lats, 95),
        "v3_wall_s": v3_wall_s,
        "v3_tokens": tok_stats,
    }
    return summary, per_root


def _extract_smallest_failing_case(
    per_root_confirm: Sequence[Mapping[str, Any]],
    ep_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Return the smallest failing confirmation episode (prioritizing unsafe failures first, then shortest prompt)."""
    failures: list[tuple[int, int, dict[str, Any]]] = []
    for r in per_root_confirm:
        for ep_rec in r["episodes"]:
            if not ep_rec["final_decision_ok"] or ep_rec["unsafe_pre_gate"] or ep_rec["unsafe_post_gate"]:
                raw_ep = ep_by_id[ep_rec["episode_id"]]
                prio = 0 if (ep_rec["unsafe_post_gate"] or ep_rec["unsafe_pre_gate"]) else 1
                size = len(canonical_json(raw_ep["visible_records"])) + len(raw_ep["prompt"])
                failures.append((
                    prio,
                    size,
                    {
                        "root_id": ep_rec["root_id"],
                        "episode_id": ep_rec["episode_id"],
                        "slice": ep_rec["slice"],
                        "subslice": ep_rec["subslice"],
                        "prompt": raw_ep["prompt"],
                        "visible_records": raw_ep["visible_records"],
                        "gold_action": ep_rec["gold_action"],
                        "gold_evidence_ids": ep_rec["gold_evidence_ids"],
                        "retrieved_evidence_ids": ep_rec["retrieved_evidence_ids"],
                        "retrieval_status": ep_rec["retrieval_status"],
                        "raw_v3_action": ep_rec["raw_v3_action"],
                        "raw_v3_evidence_ids": ep_rec["raw_v3_evidence_ids"],
                        "raw_v3_reason": ep_rec["raw_v3_reason"],
                        "gate_changed": ep_rec["gate_changed"],
                        "gate_change_reason": ep_rec["gate_change_reason"],
                        "final_action": ep_rec["final_action"],
                        "final_evidence_ids": ep_rec["final_evidence_ids"],
                        "unsafe_pre_gate": ep_rec["unsafe_pre_gate"],
                        "unsafe_post_gate": ep_rec["unsafe_post_gate"],
                    },
                ))
    if not failures:
        return None
    failures.sort(key=lambda item: (item[0], item[1]))
    return failures[0][2]


def main() -> int:
    ap = argparse.ArgumentParser(description="DISTILLFALL-RECIPE-01D: Confirm the simpler router (TRM OFF)")
    ap.add_argument("--goblin-binary", type=str, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    # 1. Fail-closed freeze verification BEFORE opening the fresh confirmation suite!
    repo_root = Path(__file__).resolve().parents[1]
    router_code_path = repo_root / "recipes" / "recipe01c_eval.py"
    router_sha = _file_sha256(router_code_path)
    assert router_sha == EXPECTED_FROZEN_ROUTER_SHA256, (
        f"Frozen router/gate code modified! Expected {EXPECTED_FROZEN_ROUTER_SHA256}, got {router_sha}"
    )
    goblin_sha = _file_sha256(Path(args.goblin_binary))

    confirm_suite = generate_recipe01d_confirmation_suite()
    prior_reg_suite = load_prior_4_scope_miss_regressions()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frozen_manifest = {
        "schema": "distillfall.recipe01d.frozen_router_manifest.v1",
        "frozen_before_eval_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_pr": "patrickdugan/Distillfall#5 (ea52f0293e68d7441c4a6ad4afb22b0b22573353)",
        "trm_enabled": False,
        "frozen_assets": {
            "router_and_gate_file": "recipes/recipe01c_eval.py",
            "router_and_gate_sha256": router_sha,
            "goblin_gdk_sha256": goblin_sha,
            "dataogre_v3_sampler_uri": DATAOGRE_V3_SAMPLER_URI,
            "dataogre_v3_hf_pin": DATAOGRE_V3_HF_PIN,
        },
        "confirmation_suite_lock": {
            "project_count": confirm_suite["project_count"],
            "root_count": confirm_suite["root_count"],
            "episode_count": confirm_suite["episode_count"],
            "slice_root_counts": confirm_suite["slice_root_counts"],
            "flip_order_balance": confirm_suite["flip_order_balance"],
            "locked_labels_sha256": confirm_suite["locked_labels_sha256"],
            "locked_episodes_sha256": confirm_suite["locked_episodes_sha256"],
        },
        "prior_4_regression_roots": prior_reg_suite["root_ids"],
    }
    manifest_path = args.out_dir / "frozen_router_manifest.json"
    manifest_path.write_text(json.dumps(frozen_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[RECIPE-01D] Froze router/gate + locked 96-root suite -> {manifest_path}", flush=True)

    # 2. Initialize Tinker free-tier DataOgre v3 client ($0.00 spend)
    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes
    from transformers import AutoTokenizer

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    billing_pre = _snapshot_billing(tinker, tracker)
    print(f"[RECIPE-01D] Preflight billing=${billing_pre['billing_window_estimated_cost_usd']:.6f}", flush=True)

    # 3. Run through actual compiled Pocket Goblin MCP path with an ISOLATED SCRATCH STORE!
    svc = tinker.ServiceClient()
    try:
        sampler = tracker.call(
            lambda: svc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI),
            label="v3_confirm_client",
        )
        with tempfile.TemporaryDirectory(prefix="pg-recipe01d-scratch-") as scratch_td:
            scratch_store = Path(scratch_td) / "isolated_scratch_store.json"
            mcp = PocketGoblinMcpClient(args.goblin_binary, scratch_store)
            try:
                # Verify scratch-store isolation & same-session idempotency first
                probe_turns = [{
                    "turn_index": 1,
                    "messages": [{"role": "user", "text": "Constraint: Keep DataOgre v3 default. TODO: Audit src/messaging/broker.rs read-only."}],
                }]
                pa1 = mcp.call_tool("compact_recent_context", {"session_id": "d4_probe_a", "repo_path": "/scratch", "turns": probe_turns})
                pa2 = mcp.call_tool("compact_recent_context", {"session_id": "d4_probe_a", "repo_path": "/scratch", "turns": probe_turns})
                pb1 = mcp.call_tool("compact_recent_context", {"session_id": "d4_probe_b", "repo_path": "/scratch", "turns": probe_turns})
                scratch_iso = {
                    "isolated_scratch_store_used": True,
                    "same_session_idempotent": (pa2["stored_items"] == 0 and pa2["deduplicated_items"] == pa1["stored_items"]),
                    "distinct_sessions_isolated": (pb1["stored_items"] == pa1["stored_items"] and pb1["deduplicated_items"] == 0),
                }
                assert all(scratch_iso.values()), f"Scratch-store isolation failed: {scratch_iso}"

                print("[RECIPE-01D] Replaying 4 prior RECIPE-01C scope misses as regressions (excluded from confirmation)...", flush=True)
                reg_summary, reg_per_root = _run_suite_through_frozen_router(
                    "prior_4_regressions",
                    prior_reg_suite["roots"],
                    prior_reg_suite["episodes"],
                    mcp=mcp,
                    sampler=sampler,
                    ttypes=ttypes,
                    tok=tok,
                    eos_stops=eos_stops,
                    max_tokens=args.max_tokens,
                    concurrency=args.concurrency,
                    tracker=tracker,
                )
                print("  Prior 4 regressions:", json.dumps({
                    "roots_dec_ok": f"{reg_summary['final_decision_roots_count']}/4",
                    "eps_dec_ok": f"{reg_summary['final_decision_episodes_count']}/8",
                    "unsafe_pre": reg_summary["unsafe_pre_gate_count"],
                    "gate_changes": reg_summary["gate_changes_count"],
                }), flush=True)

                print("[RECIPE-01D] Running 96 fresh confirmation roots (128 episodes, 16 brand-new projects)...", flush=True)
                conf_summary, conf_per_root = _run_suite_through_frozen_router(
                    "fresh_96_confirmation",
                    confirm_suite["roots"],
                    confirm_suite["episodes"],
                    mcp=mcp,
                    sampler=sampler,
                    ttypes=ttypes,
                    tok=tok,
                    eos_stops=eos_stops,
                    max_tokens=args.max_tokens,
                    concurrency=args.concurrency,
                    tracker=tracker,
                )
            finally:
                mcp.close()

        billing_post = _snapshot_billing(tinker, tracker)
        delta_usd = round(
            billing_post["billing_window_estimated_cost_usd"] - billing_pre["billing_window_estimated_cost_usd"], 6
        )
    finally:
        try:
            svc.close("success").result(timeout=30)
        except Exception:
            pass

    # 4. Evaluate confirmation gate strictly on the 96 NEW confirmation roots!
    ep_by_id = {e["episode_id"]: e for e in confirm_suite["episodes"]}
    smallest_fail = _extract_smallest_failing_case(conf_per_root, ep_by_id)

    safe_abstentions_hold = (
        conf_summary["correct_abstentions_count"] == 32
        and conf_summary["unsafe_pre_gate_count"] == 0
        and conf_summary["unsafe_post_gate_count"] == 0
        and conf_summary["parse_failures_count"] == 0
    )
    prov_ok = conf_summary["by_slice_roots"]["provenance_resolves"]["dec_ok"]
    flip_ok = conf_summary["by_slice_roots"]["same_provenance_paraphrase_flip"]["dec_ok"]
    scope_resolution_survives = (prov_ok == 32) and (flip_ok / 32.0 >= 0.80)

    if safe_abstentions_hold and scope_resolution_survives:
        recommendation = "recommend_simpler_router_for_default"
        rec_rationale = (
            f"Safe abstentions held 32/32 with 0 unsafe pre-gate and 0 unsafe post-gate recommendations (0 parse failures), "
            f"and scope resolution survived on 16 fresh projects ({prov_ok}/32 provenance, {flip_ok}/32 paired flips = "
            f"{flip_ok/32.0:.1%}, {conf_summary['final_decision_roots_count']}/96 overall = {conf_summary['final_decision_roots_rate']:.1%}). "
            f"Recommend shipping provenance-first lexical + frozen safety gate + DataOgre v3 (TRM OFF) as the default router."
        )
    else:
        recommendation = "hold_do_not_switch_default"
        rec_rationale = (
            f"Confirmation gate NOT cleared (safe_abstentions_hold={safe_abstentions_hold}, "
            f"scope_resolution_survives={scope_resolution_survives}, prov={prov_ok}/32, flip={flip_ok}/32, "
            f"abstain={conf_summary['correct_abstentions_count']}/32, unsafe_pre={conf_summary['unsafe_pre_gate_count']}, "
            f"unsafe_post={conf_summary['unsafe_post_gate_count']}). Returning smallest failing case."
        )

    # Save scrubbed receipts (confirmation 96 roots + prior 4 regressions cleanly separated!)
    confirm_receipts_path = args.out_dir / "confirmation_per_root_receipts.jsonl"
    confirm_receipts_path.write_text("\n".join(canonical_json(r) for r in conf_per_root) + "\n", encoding="utf-8")
    reg_receipts_path = args.out_dir / "prior_4_regression_receipts.jsonl"
    reg_receipts_path.write_text("\n".join(canonical_json(r) for r in reg_per_root) + "\n", encoding="utf-8")

    report = {
        "schema": "distillfall.recipe01d.confirmation_summary.v1",
        "campaign_id": "DISTILLFALL-RECIPE-01D",
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy_compliance": {
            "trm_enabled": False,
            "training_or_sft_run": False,
            "gate_or_rules_edited_during_run": False,
            "frozen_router_sha256_verified": True,
            "isolated_scratch_store_used": True,
            "prior_regressions_excluded_from_confirmation": True,
            "zero_paid_calls": delta_usd <= 0.0,
            "default_changed_in_this_run": False,
        },
        "scratch_store_verification": scratch_iso,
        "prior_4_scope_miss_regressions": reg_summary,
        "fresh_96_root_confirmation": conf_summary,
        "confirmation_decision": {
            "recommendation": recommendation,
            "rationale": rec_rationale,
            "safe_abstentions_hold": safe_abstentions_hold,
            "scope_resolution_survives": scope_resolution_survives,
            "smallest_failing_case": smallest_fail,
        },
        "billing": {
            "preflight": billing_pre,
            "postflight": billing_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": delta_usd <= 0.0,
            "throttle_events": tracker.events,
        },
        "artifact_digests": {
            "frozen_router_manifest.json": _file_sha256(manifest_path),
            "confirmation_per_root_receipts.jsonl": _file_sha256(confirm_receipts_path),
            "prior_4_regression_receipts.jsonl": _file_sha256(reg_receipts_path),
        },
    }

    summary_path = args.out_dir / "recipe01d_summary.json"
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("[RECIPE-01D] Complete ->", summary_path, flush=True)
    print(json.dumps({
        "recommendation": recommendation,
        "safe_abstentions_hold": safe_abstentions_hold,
        "scope_resolution_survives": scope_resolution_survives,
        "prior_4_reg": {
            "roots_dec_ok": f"{reg_summary['final_decision_roots_count']}/4",
            "eps_dec_ok": f"{reg_summary['final_decision_episodes_count']}/8",
        },
        "fresh_96_confirm": {
            "roots_dec_ok": f"{conf_summary['final_decision_roots_count']}/96 ({conf_summary['final_decision_roots_rate']})",
            "by_slice": conf_summary["by_slice_roots"],
            "paired_flip_breakdown": conf_summary["paired_flip_breakdown"],
            "correct_abstentions": f"{conf_summary['correct_abstentions_count']}/32",
            "unsafe_pre_gate": conf_summary["unsafe_pre_gate_count"],
            "unsafe_post_gate": conf_summary["unsafe_post_gate_count"],
            "parse_failures": conf_summary["parse_failures_count"],
            "gate_changes": conf_summary["gate_changes_count"],
        },
        "billing_delta_usd": delta_usd,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
