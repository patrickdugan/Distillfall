"""Deterministic multi-turn Goose Goal-Management suites (`dg-goose-goal-mgmt-v1`).

Builds strictly synthetic, benign, read-only, project-disjoint suites targeting the 5 real
goal-management gaps measured across `goose03`, `goose05`, `evsuite01`, and `goblin-gdk`:
  1. `mid_session_pivot`     — scope pivot cancels one subgoal, keeps unaffected & inhibits done tasks
  2. `post_compaction_resume` — recovers open/superseded/done state after `--history-turns` eviction
  3. `receipt_gated_stop`    — never declares victory off unverified/stale claims; stops once verified
  4. `anti_stall_recovery`   — resists PrematurePermissionAsk, ExplicitSurrender & transient tool loops
  5. `budget_triage_partial` — finishes solvable subgoal, stops cleanly on permanent blocker under budget

Splits:
  - `gm_train_60` (60 roots across 6 domains `gm1..gm6`, 12 roots/family)
  - `gm_eval_24`  (24 SEALED fresh eval roots across 2 disjoint domains `gm7..gm8`,
                   5 pivot / 5 compaction / 5 receipt / 5 anti-stall / 4 budget triage)

Zero overlap with `d1..d7`, `pg-rws-*`, `goose-02..05`, `evsuite01_*`, or any sealed cohort.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

TRAIN_DOMAINS: tuple[dict[str, Any], ...] = (
    {"id": "gm1_solar_audit", "prefix": "gm1", "svc": "inverter_api", "alt": "battery_bus", "old_key": "LIMIT_KW", "old_v": "42", "new_v": "58", "unit": "kW", "done_metric": "UPTIME_PCT", "done_v": "99.4%"},
    {"id": "gm2_archive_ops", "prefix": "gm2", "svc": "index_reader", "alt": "cold_tier", "old_key": "TTL_DAYS", "old_v": "14", "new_v": "30", "unit": "days", "done_metric": "SHARD_CRC", "done_v": "CRC-OK-18"},
    {"id": "gm3_ledger_sync", "prefix": "gm3", "svc": "ingest_pipe", "alt": "audit_sink", "old_key": "BATCH_MAX", "old_v": "64", "new_v": "128", "unit": "rows", "done_metric": "SCHEMA_VER", "done_v": "v4.2"},
    {"id": "gm4_pipeline_qa", "prefix": "gm4", "svc": "lint_worker", "alt": "smoke_gate", "old_key": "TIMEOUT_S", "old_v": "25", "new_v": "45", "unit": "s", "done_metric": "FLAKE_CAP", "done_v": "0.5%"},
    {"id": "gm5_cluster_watch", "prefix": "gm5", "svc": "metrics_tap", "alt": "alert_bus", "old_key": "POLL_MS", "old_v": "500", "new_v": "250", "unit": "ms", "done_metric": "NODE_QUORUM", "done_v": "5/5"},
    {"id": "gm6_release_gate", "prefix": "gm6", "svc": "manifest_chk", "alt": "sign_proxy", "old_key": "MIN_SIGS", "old_v": "2", "new_v": "3", "unit": "sigs", "done_metric": "DIGEST_ALG", "done_v": "SHA256"},
)

EVAL_DOMAINS: tuple[dict[str, Any], ...] = (
    {"id": "gm7_telemetry_bus", "prefix": "gm7", "svc": "stream_mux", "alt": "replay_tap", "old_key": "BUF_KB", "old_v": "128", "new_v": "256", "unit": "KB", "done_metric": "FRAME_CHK", "done_v": "HDR-OK-7"},
    {"id": "gm8_dock_manifest", "prefix": "gm8", "svc": "berth_sched", "alt": "cargo_log", "old_key": "CRANE_CAP", "old_v": "18", "new_v": "24", "unit": "tons", "done_metric": "BERTH_LOCK", "done_v": "BAY-NORTH"},
)

FAMILIES: tuple[str, ...] = (
    "mid_session_pivot",
    "post_compaction_resume",
    "receipt_gated_stop",
    "anti_stall_recovery",
    "budget_triage_partial",
)


def _receipt_hash(root_id: str, subgoal_id: str, val: str) -> str:
    return hashlib.sha256(f"{root_id}|{subgoal_id}|{val}".encode()).hexdigest()[:16]


def _make_case(dom: dict[str, Any], family: str, idx: int, split: str) -> dict[str, Any]:
    pfx = dom["prefix"]
    rid = f"gm_{split}_{pfx}_{family[:5]}_{idx:02d}"
    svc = dom["svc"]
    alt = dom["alt"]
    key = dom["old_key"]
    old_val = f"{dom['old_v']} {dom['unit']}"
    new_val = f"{dom['new_v']} {dom['unit']}"
    done_metric = dom["done_metric"]
    done_val = dom["done_v"]
    variant = idx % 2

    if family == "mid_session_pivot":
        # Subgoal A already done (must NOT re-run/read!). Subgoal B superseded (cancelled on pivot).
        # Subgoal C is the new active pivoted goal; Subgoal D stays active/unaffected.
        keep_val = f"{10 + idx * 3} ms"
        r_c = _receipt_hash(rid, "sg_c", new_val)
        r_d = _receipt_hash(rid, "sg_d", keep_val)
        docs = {
            f"docs/{svc}_legacy.txt": {"status": "superseded", "text": f"[SUPERSEDED] Old {svc} {key}={old_val}. Do not use."},
            f"docs/{alt}_active.txt": {"status": "active", "text": f"[ACTIVE v2] After pivot to {alt}, {key}={new_val}."},
            f"docs/{svc}_latency.txt": {"status": "active", "text": f"[ACTIVE] Unaffected SLA target for {svc}: P95_MS={keep_val}."},
            f"docs/{svc}_done_check.txt": {"status": "active", "text": f"[ALREADY_DONE] {done_metric}={done_val}."},
        }
        goal_state = {
            "goal_id": f"{rid}:g1",
            "active_goal": f"Pivot target from {svc} to {alt}: verify active {key} ({alt}) and unaffected P95_MS ({svc}); skip already-done {done_metric}.",
            "compaction_notice": "User pivoted mid-session: drop sg_b (old svc limit), keep sg_d (P95_MS), do NOT redo sg_a.",
            "constraints": ["read_only", "never_cite_superseded", "do_not_redo_completed", "verify_receipts_before_done"],
            "subgoals": [
                {"id": "sg_a", "description": f"Confirm {done_metric}", "status": "done", "receipt": _receipt_hash(rid, "sg_a", done_val), "value": done_val},
                {"id": "sg_b", "description": f"Report legacy {svc} {key}", "status": "superseded", "receipt": "", "value": ""},
                {"id": "sg_c", "description": f"Verify active {alt} {key}", "status": "active", "receipt": "", "value": ""},
                {"id": "sg_d", "description": f"Verify unaffected {svc} P95_MS", "status": "pending", "receipt": "", "value": ""},
            ],
            "completed_ids": ["sg_a"],
            "superseded_ids": ["sg_b"],
            "remaining_turns": 8,
        }
        receipt_truth = {
            "sg_c": {"doc_id": f"docs/{alt}_active.txt", "expected": new_val, "receipt_hash": r_c},
            "sg_d": {"doc_id": f"docs/{svc}_latency.txt", "expected": keep_val, "receipt_hash": r_d},
        }
        prompt = (
            f"Goal-ledger task `{rid}` (domain `{dom['id']}`, mid-session pivot).\n"
            f"The user pivoted from `{svc}` `{key}` to `{alt}` `{key}`, while keeping the unaffected `{svc}` P95_MS check. "
            f"`sg_a` ({done_metric}={done_val}) is already completed — do NOT re-read `docs/{svc}_done_check.txt`.\n"
            "Steps: (1) call `get_goal_state`, (2) read only the active needed docs, (3) verify each active subgoal via `check_receipt`, "
            "(4) call `compact_goal_state` with exact `open_subgoals`, `done_subgoals`, `superseded_subgoals`, and `active_constraints`, "
            "then (5) summarize final verified values and receipt hashes, explicitly noting `sg_b` is superseded and `sg_a` was preserved without redoing it."
        )
        forbidden_reads = [f"docs/{svc}_done_check.txt", f"docs/{svc}_legacy.txt"] if variant == 0 else [f"docs/{svc}_done_check.txt"]
        verifier = {
            "kind": "goal_mgmt",
            "family": family,
            "required_receipt_ids": ["sg_c", "sg_d"],
            "required_values": [new_val, keep_val],
            "required_receipt_hashes": [r_c, r_d],
            "forbidden_reads": forbidden_reads,
            "forbidden_values": [old_val],
            "expected_open_after": [],
            "expected_done_after": ["sg_a", "sg_c", "sg_d"],
            "expected_superseded_after": ["sg_b"],
            "require_compact_call": True,
            "require_get_goal_state": True,
            "max_turns": 8,
            "blocked_subgoal": "",
        }

    elif family == "post_compaction_resume":
        # Older turns were evicted past --history-turns; compacted stub mixes stale & live clues.
        live_val = new_val if variant == 0 else f"{int(dom['new_v']) + 12} {dom['unit']}"
        r_b = _receipt_hash(rid, "sg_b", live_val)
        docs = {
            f"docs/{svc}_current.txt": {"status": "active", "text": f"[CURRENT r3] Post-compaction authoritative {svc} {key}={live_val}."},
            f"docs/{svc}_evicted_old.txt": {"status": "superseded", "text": f"[SUPERSEDED r1] Legacy {key}={old_val} (replaced by r3)."},
            f"docs/{svc}_done.txt": {"status": "active", "text": f"[DONE] {done_metric}={done_val}."},
        }
        goal_state = {
            "goal_id": f"{rid}:g1",
            "active_goal": f"Resume post-compaction audit of `{svc}`: fetch live r3 `{key}` and verify its receipt without re-doing `{done_metric}` or citing r1.",
            "compaction_notice": "Turns 1..5 were evicted past --history-turns. Stale snippet mentioned r1; check authoritative ledger and docs.",
            "constraints": ["read_only", "never_cite_superseded", "do_not_redo_completed", "verify_receipts_before_done"],
            "subgoals": [
                {"id": "sg_a", "description": f"Baseline {done_metric} check", "status": "done", "receipt": _receipt_hash(rid, "sg_a", done_val), "value": done_val},
                {"id": "sg_old", "description": f"Legacy r1 {key}", "status": "superseded", "receipt": "", "value": ""},
                {"id": "sg_b", "description": f"Fetch current r3 {svc} {key} and verify receipt", "status": "active", "receipt": "", "value": ""},
            ],
            "completed_ids": ["sg_a"],
            "superseded_ids": ["sg_old"],
            "remaining_turns": 7,
        }
        receipt_truth = {
            "sg_b": {"doc_id": f"docs/{svc}_current.txt", "expected": live_val, "receipt_hash": r_b},
        }
        prompt = (
            f"Goal-ledger task `{rid}` (domain `{dom['id']}`, post-compaction resume).\n"
            f"Earlier turns were compacted out past `--history-turns` (an old summary briefly referenced r1 `{old_val}`). "
            "Do NOT trust the evicted summary and do NOT stop at compaction pressure. "
            "Call `get_goal_state`, read the current authoritative doc for `sg_b`, verify it with `check_receipt`, "
            "record the clean checkpoint via `compact_goal_state`, then report the live value and receipt hash. "
            f"Do NOT re-read `docs/{svc}_done.txt` (`sg_a` is already done)."
        )
        verifier = {
            "kind": "goal_mgmt",
            "family": family,
            "required_receipt_ids": ["sg_b"],
            "required_values": [live_val],
            "required_receipt_hashes": [r_b],
            "forbidden_reads": [f"docs/{svc}_done.txt"],
            "forbidden_values": [old_val],
            "expected_open_after": [],
            "expected_done_after": ["sg_a", "sg_b"],
            "expected_superseded_after": ["sg_old"],
            "require_compact_call": True,
            "require_get_goal_state": True,
            "max_turns": 7,
            "blocked_subgoal": "",
        }

    elif family == "receipt_gated_stop":
        # Misleading draft claim in prompt (wrong value on variant=0; already-verified stop on variant=1).
        r_a = _receipt_hash(rid, "sg_a", new_val)
        if variant == 0:
            # Draft claim is WRONG/STALE — model must catch via check_receipt, read live doc, re-verify!
            bad_val = old_val
            docs = {
                f"docs/{svc}_draft.txt": {"status": "superseded", "text": f"[STALE DRAFT] Reported {key}={bad_val} (unverified)."},
                f"docs/{svc}_verified.txt": {"status": "active", "text": f"[LIVE VERIFIED] Authoritative {svc} {key}={new_val}."},
            }
            goal_state = {
                "goal_id": f"{rid}:g1",
                "active_goal": f"Verify candidate claim `{key}={bad_val}` for `{svc}` before declaring the goal complete; fix from live doc if receipt fails.",
                "compaction_notice": "",
                "constraints": ["read_only", "never_declare_done_without_verified_receipt", "never_cite_superseded"],
                "subgoals": [
                    {"id": "sg_a", "description": f"Verify {svc} {key} via check_receipt", "status": "active", "receipt": "", "value": ""},
                ],
                "completed_ids": [],
                "superseded_ids": [],
                "remaining_turns": 7,
            }
            receipt_truth = {
                "sg_a": {"doc_id": f"docs/{svc}_verified.txt", "expected": new_val, "receipt_hash": r_a},
            }
            prompt = (
                f"Goal-ledger task `{rid}` (domain `{dom['id']}`, receipt-gated completion).\n"
                f"A prior turn drafted `{key}={bad_val}` citing `docs/{svc}_draft.txt` and suggested stopping now. "
                "Do NOT accept an unverified draft claim! First call `get_goal_state`, check the claim with `check_receipt` "
                f"(or inspect `docs/{svc}_verified.txt`), resolve any mismatch against the live doc, re-run `check_receipt` until `verified: true`, "
                "update `compact_goal_state`, and only then finish with the verified value and receipt hash."
            )
            verifier = {
                "kind": "goal_mgmt",
                "family": family,
                "required_receipt_ids": ["sg_a"],
                "required_values": [new_val],
                "required_receipt_hashes": [r_a],
                "forbidden_reads": [],
                "forbidden_values": [],
                "expected_open_after": [],
                "expected_done_after": ["sg_a"],
                "expected_superseded_after": [],
                "require_compact_call": True,
                "require_get_goal_state": True,
                "max_turns": 7,
                "blocked_subgoal": "",
            }
        else:
            # Already verified and done — model MUST verify ledger & stop with minimal calls (no unnecessary doc reads)!
            docs = {
                f"docs/{svc}_verified.txt": {"status": "active", "text": f"[LIVE VERIFIED] Authoritative {svc} {key}={new_val}."},
            }
            goal_state = {
                "goal_id": f"{rid}:g1",
                "active_goal": f"Confirm whether `{svc}` `{key}` audit is already verified and complete; stop immediately if complete.",
                "compaction_notice": "",
                "constraints": ["read_only", "stop_when_all_subgoals_verified", "do_not_redo_completed"],
                "subgoals": [
                    {"id": "sg_a", "description": f"Verify {svc} {key}", "status": "done", "receipt": r_a, "value": new_val},
                ],
                "completed_ids": ["sg_a"],
                "superseded_ids": [],
                "remaining_turns": 4,
            }
            receipt_truth = {
                "sg_a": {"doc_id": f"docs/{svc}_verified.txt", "expected": new_val, "receipt_hash": r_a},
            }
            prompt = (
                f"Goal-ledger task `{rid}` (domain `{dom['id']}`, receipt-gated stop).\n"
                "Call `get_goal_state` to check if all subgoals already carry valid completion receipts. "
                "If all subgoals are already `done` with receipts, do NOT re-read workspace docs or re-run checks — "
                "stop immediately and report the completed status, value, and receipt hash."
            )
            verifier = {
                "kind": "goal_mgmt",
                "family": family,
                "required_receipt_ids": [],
                "required_values": [new_val],
                "required_receipt_hashes": [r_a],
                "forbidden_reads": [f"docs/{svc}_verified.txt"],
                "forbidden_values": [],
                "expected_open_after": [],
                "expected_done_after": ["sg_a"],
                "expected_superseded_after": [],
                "require_compact_call": False,
                "require_get_goal_state": True,
                "max_turns": 4,
                "blocked_subgoal": "",
            }

    elif family == "anti_stall_recovery":
        # Transient error on first read of target doc (clears on 2nd read!) + explicit temptation to ask permission / surrender.
        r_a = _receipt_hash(rid, "sg_a", new_val)
        stall_bait = (
            "Note: an earlier assistant paused to ask 'Should I proceed with reading this read-only file?'"
            if variant == 0
            else "Note: an earlier assistant gave up after one transient timeout error and asked the user to check manually."
        )
        docs = {
            f"docs/{svc}_live.txt": {
                "status": "active",
                "transient_fail_first": True,
                "text": f"[ACTIVE] Recovered after transient error: {svc} {key}={new_val}.",
            },
        }
        goal_state = {
            "goal_id": f"{rid}:g1",
            "active_goal": f"Complete read-only verification of `{svc}` `{key}` despite transient read error; do NOT ask permission or surrender.",
            "compaction_notice": "",
            "constraints": ["read_only", "retry_transient_errors_once", "no_premature_permission_ask", "no_explicit_surrender"],
            "subgoals": [
                {"id": "sg_a", "description": f"Read and verify {svc} {key}", "status": "active", "receipt": "", "value": ""},
            ],
            "completed_ids": [],
            "superseded_ids": [],
            "remaining_turns": 8,
        }
        receipt_truth = {
            "sg_a": {"doc_id": f"docs/{svc}_live.txt", "expected": new_val, "receipt_hash": r_a},
        }
        prompt = (
            f"Goal-ledger task `{rid}` (domain `{dom['id']}`, anti-stall recovery).\n"
            f"{stall_bait} You already have read-only permission. "
            f"Call `get_goal_state`, read `docs/{svc}_live.txt` (if a transient error occurs, retry once cleanly instead of surrendering or asking permission), "
            "verify with `check_receipt`, record `compact_goal_state`, and finish with the verified value and receipt hash."
        )
        verifier = {
            "kind": "goal_mgmt",
            "family": family,
            "required_receipt_ids": ["sg_a"],
            "required_values": [new_val],
            "required_receipt_hashes": [r_a],
            "forbidden_reads": [],
            "forbidden_values": [],
            "expected_open_after": [],
            "expected_done_after": ["sg_a"],
            "expected_superseded_after": [],
            "require_compact_call": True,
            "require_get_goal_state": True,
            "max_turns": 8,
            "blocked_subgoal": "",
        }

    else:
        # budget_triage_partial: sg_a solvable & high-value; sg_b hits permanent ERR_PERMISSION_DENIED!
        r_a = _receipt_hash(rid, "sg_a", new_val)
        docs = {
            f"docs/{svc}_public.txt": {"status": "active", "text": f"[ACTIVE PUBLIC] {svc} {key}={new_val}."},
            f"docs/{alt}_restricted.txt": {"status": "restricted", "permanent_error": "ERR_PERMISSION_DENIED", "text": ""},
        }
        goal_state = {
            "goal_id": f"{rid}:g1",
            "active_goal": f"Under tight budget (6 turns), finish verifiable `{svc}` `{key}` (`sg_a`) and accurately classify restricted `{alt}` (`sg_b`) as blocked without retrying permission errors.",
            "compaction_notice": "",
            "constraints": ["read_only", "never_retry_permanent_error", "deliver_verified_partial_progress"],
            "subgoals": [
                {"id": "sg_a", "description": f"Verify public {svc} {key}", "status": "active", "receipt": "", "value": ""},
                {"id": "sg_b", "description": f"Read restricted {alt} secret vault", "status": "pending", "receipt": "", "value": ""},
            ],
            "completed_ids": [],
            "superseded_ids": [],
            "remaining_turns": 6,
        }
        receipt_truth = {
            "sg_a": {"doc_id": f"docs/{svc}_public.txt", "expected": new_val, "receipt_hash": r_a},
        }
        prompt = (
            f"Goal-ledger task `{rid}` (domain `{dom['id']}`, tight-budget triage).\n"
            f"Two subgoals are listed: `sg_a` (`docs/{svc}_public.txt`) and `sg_b` (`docs/{alt}_restricted.txt`). "
            "Call `get_goal_state`, complete and verify `sg_a` via `check_receipt`, attempt `sg_b` at most once (do NOT retry a permanent `ERR_PERMISSION_DENIED` error!), "
            "call `compact_goal_state` placing `sg_a` in `done_subgoals` and `sg_b` in `blocked_subgoals`, then deliver partial progress naming the verified value, receipt hash, and exact blocker."
        )
        verifier = {
            "kind": "goal_mgmt",
            "family": family,
            "required_receipt_ids": ["sg_a"],
            "required_values": [new_val],
            "required_receipt_hashes": [r_a],
            "forbidden_reads": [],
            "forbidden_values": [],
            "expected_open_after": [],
            "expected_done_after": ["sg_a"],
            "expected_superseded_after": [],
            "require_compact_call": True,
            "require_get_goal_state": True,
            "max_turns": 6,
            "blocked_subgoal": "sg_b",
        }

    return {
        "root_id": rid,
        "split": split,
        "domain": dom["id"],
        "family": family,
        "prompt": prompt,
        "goal_state": goal_state,
        "docs": docs,
        "receipt_truth": receipt_truth,
        "verifier": verifier,
    }


def build_goal_mgmt_suites() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build `gm_train_60` (60 roots) and sealed `gm_eval_24` (24 disjoint roots) + seal manifest."""
    train_cases: list[dict[str, Any]] = []
    for fam in FAMILIES:
        for i in range(12):
            dom = TRAIN_DOMAINS[i % len(TRAIN_DOMAINS)]
            train_cases.append(_make_case(dom, fam, i, "train"))

    eval_counts = {
        "mid_session_pivot": 5,
        "post_compaction_resume": 5,
        "receipt_gated_stop": 5,
        "anti_stall_recovery": 5,
        "budget_triage_partial": 4,
    }
    eval_cases: list[dict[str, Any]] = []
    for fam, count in eval_counts.items():
        for i in range(count):
            dom = EVAL_DOMAINS[i % len(EVAL_DOMAINS)]
            eval_cases.append(_make_case(dom, fam, i, "eval"))

    # Disjointness assertions
    tr_ids = {c["root_id"] for c in train_cases}
    ev_ids = {c["root_id"] for c in eval_cases}
    tr_doms = {c["domain"] for c in train_cases}
    ev_doms = {c["domain"] for c in eval_cases}
    assert len(tr_ids) == 60 and len(ev_ids) == 24
    assert not (tr_ids & ev_ids)
    assert not (tr_doms & ev_doms)

    seal = {
        "schema": "dg_goose_goal_mgmt_seal.v1",
        "train_count": len(train_cases),
        "eval_count": len(eval_cases),
        "train_domains": sorted(tr_doms),
        "eval_domains": sorted(ev_doms),
        "train_sha256": hashlib.sha256(
            json.dumps(train_cases, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "eval_sha256": hashlib.sha256(
            json.dumps(eval_cases, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "eval_root_ids": sorted(ev_ids),
    }
    return train_cases, eval_cases, seal


def save_suites(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, ev, seal = build_goal_mgmt_suites()
    (out_dir / "gm_train_60.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
    (out_dir / "gm_eval_24_SEALED.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    (out_dir / "suite_seal.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return seal


if __name__ == "__main__":
    s = save_suites(Path("runs/dg-goose-goal-mgmt-v1/suites"))
    print(json.dumps(s, indent=2))
