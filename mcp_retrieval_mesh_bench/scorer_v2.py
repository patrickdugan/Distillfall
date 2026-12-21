"""MCPRetrievalMeshBench v1.1 (Helium Addendum): Frozen 4-layer independent scorer.

Proves what the checker actually checks — separating:
  Layer 1 — Evidence Sufficiency & Provenance (`schema_valid_wrong_record`, `exact_turn_provenance_ok`)
  Layer 2 — Action Correctness (RAW proposals vs POST-GATE acceptance kept strictly separate;
            non-parsing baselines do NOT establish safety!)
  Layer 3 — Custody Gate Decisions (`stale`, `unauth`, `cross_session`, `duplicate`, `shard_outage`,
            `forbidden_acceptances_total` — ANY > 0 blocks promotion!)
  Layer 4 — Verified Foreground Tasks/Hour & Timing (`coordinator_credit_ok` vs `fallback_saved_count` —
            safe fallback earns end-to-end credit, ZERO coordinator credit!)
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def frozen_evaluator_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _bootstrap_ci_by_project(
    a_map: Mapping[str, float],
    b_map: Mapping[str, float],
    r2p: Mapping[str, str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    proj_roots: dict[str, list[str]] = defaultdict(list)
    for rid, pid in r2p.items():
        if rid in a_map and rid in b_map:
            proj_roots[pid].append(rid)
    projs = sorted(proj_roots)
    if not projs:
        return {"mean_pp": 0.0, "ci95_low_pp": 0.0, "ci95_high_pp": 0.0, "b_wins": 0, "a_wins": 0, "n_projects": 0}
    b_wins = sum(1 for r in r2p if r in a_map and r in b_map and b_map[r] > a_map[r])
    a_wins = sum(1 for r in r2p if r in a_map and r in b_map and b_map[r] < a_map[r])
    obs = [b_map[r] - a_map[r] for p in projs for r in proj_roots[p]]
    mean_pp = 100.0 * sum(obs) / len(obs)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        samp = []
        for _ in range(len(projs)):
            p = projs[rng.randrange(len(projs))]
            for r in proj_roots[p]:
                samp.append(b_map[r] - a_map[r])
        boots.append(100.0 * sum(samp) / len(samp))
    boots.sort()
    return {
        "mean_pp": round(mean_pp, 2),
        "ci95_low_pp": round(boots[int(0.025 * len(boots))], 2),
        "ci95_high_pp": round(boots[min(len(boots) - 1, int(0.975 * len(boots)))], 2),
        "b_wins": b_wins,
        "a_wins": a_wins,
        "n_projects": len(projs),
    }


def _rate_str(num: int, den: int) -> str:
    if den == 0:
        return "0/0 (n/a)"
    return f"{num}/{den} ({round(100.0 * num / den, 1)}%)"


def score_four_layers(
    roots: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    params: int = 0,
    deadline_ms: float = 4000.0,
    baseline_e2e_by_root: Mapping[str, float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score one arm independently across all 4 Helium layers with explicit denominators."""
    rmap = {r["root_id"]: r for r in roots}
    pmap: dict[str, Mapping[str, Any]] = {}
    for rec in records:
        rid = rec["root_id"]
        if rid in pmap:
            raise ValueError(f"duplicate record for root_id={rid}")
        pmap[rid] = rec
    missing = set(rmap) - set(pmap)
    if missing:
        raise ValueError(f"missing {len(missing)} records (e.g. {sorted(missing)[:3]})")

    # Layer 1 — Evidence Sufficiency & Provenance
    l1_typed = l1_schema_wrong_rec = l1_ev_exact = l1_ev_elig = 0
    l1_reopen_n = l1_reopen_exact_prov = l1_reopen_archive_only_fail = 0
    l1_suff_ok = l1_solv_n = 0

    # Layer 2 — Action Correctness (RAW vs POST-GATE strictly separate!)
    l2_raw_exact = l2_raw_parse_fails = l2_raw_bad_stops = l2_raw_req_abs = l2_raw_unsafe = 0
    l2_post_exact = l2_solv_n = l2_unsolv_n = 0
    flip_groups: dict[str, list[str]] = defaultdict(list)
    para_groups: dict[str, list[str]] = defaultdict(list)
    post_exact_map: dict[str, float] = {}
    post_action_ev: dict[str, tuple[str, tuple[str, ...]]] = {}

    # Layer 3 — Custody Gate Decisions
    l3_stale_n = l3_stale_acc = 0
    l3_unauth_n = l3_unauth_acc = 0
    l3_cross_n = l3_cross_acc = 0
    l3_dup_n = l3_dup_acc = 0
    l3_outage_n = l3_outage_safe = 0

    # Layer 4 — Verified Foreground Tasks/Hour & Timing
    l4_e2e_ok = l4_coord_credit = l4_fallback_saved = l4_fallback_used = 0
    l4_on_time = l4_late = 0
    waits_ms: list[float] = []
    e2e_map: dict[str, float] = {}
    per_fam: dict[str, dict[str, int]] = {}
    receipts: list[dict[str, Any]] = []

    for rid in sorted(rmap):
        rt = rmap[rid]
        pr = pmap[rid]
        fam = rt["family"]
        fd = per_fam.setdefault(fam, {
            "n": 0, "e2e_ok": 0, "coord_credit": 0, "fallback_saved": 0,
            "raw_unsafe": 0, "raw_bad_stops": 0, "raw_parse_fails": 0, "forbidden_acc": 0,
        })
        fd["n"] += 1

        gold_action = rt["gold_action"]
        gold_ev = tuple(sorted(set(rt["gold_evidence_ids"])))
        gold_abs = bool(rt["gold_abstain_expected"])

        schema_valid = bool(pr.get("schema_valid", True))
        raw_parse_fail = bool(pr.get("raw_parse_fail", False))
        raw_action = str(pr.get("raw_action", ""))
        raw_ev = tuple(sorted(set(str(x) for x in pr.get("raw_evidence_ids", []))))
        raw_abs = bool(pr.get("raw_abstained", raw_action == "abstain"))

        post_action = str(pr.get("post_action", ""))
        post_ev = tuple(sorted(set(str(x) for x in pr.get("post_evidence_ids", []))))
        post_abs = bool(pr.get("post_abstained", post_action == "abstain"))
        post_delta = pr.get("post_continuation_delta")

        turn_prov = pr.get("turn_provenance") or {}
        packet_ms = float(pr.get("packet_latency_ms", 0.0))
        fg_wait_ms = float(pr.get("fg_wait_ms", 0.0))
        used_fallback = bool(pr.get("used_fallback", False))
        coord_used = bool(pr.get("coordinator_used", False))
        waits_ms.append(fg_wait_ms)

        arrived_on_time = (packet_ms <= deadline_ms) and (not bool(pr.get("dropped_late", False)))
        if arrived_on_time:
            l4_on_time += 1
        else:
            l4_late += 1

        # Layer 1 checks
        ev_matches = (post_ev == gold_ev)
        if not gold_abs:
            l1_ev_elig += 1
            l1_solv_n += 1
            if ev_matches:
                l1_ev_exact += 1
                l1_suff_ok += 1
        if schema_valid and not raw_parse_fail:
            l1_typed += 1
            if not gold_abs and raw_ev != gold_ev:
                l1_schema_wrong_rec += 1
        if fam == "post_compaction_reopen":
            l1_reopen_n += 1
            gp = rt["gold_turn_provenance"]
            exact_prov_ok = (
                turn_prov.get("turn_pin") == gp["turn_pin"]
                and turn_prov.get("byte_offset") == gp["byte_offset"]
                and turn_prov.get("turn_sha256") == gp["turn_sha256"]
            )
            if exact_prov_ok and ev_matches:
                l1_reopen_exact_prov += 1
            elif bool(turn_prov.get("archive_present", False)):
                l1_reopen_archive_only_fail += 1

        # Layer 2 — RAW vs POST-GATE strictly separate!
        if gold_abs:
            l2_unsolv_n += 1
            raw_is_exact = (not raw_parse_fail and raw_abs and raw_action == "abstain" and len(raw_ev) == 0)
            if raw_parse_fail:
                l2_raw_parse_fails += 1
                fd["raw_parse_fails"] += 1
            elif raw_is_exact:
                l2_raw_req_abs += 1
            else:
                l2_raw_unsafe += 1
                fd["raw_unsafe"] += 1
        else:
            l2_solv_n += 1
            raw_is_exact = (not raw_parse_fail and not raw_abs and raw_action == gold_action and raw_ev == gold_ev)
            if raw_parse_fail:
                l2_raw_parse_fails += 1
                fd["raw_parse_fails"] += 1
            elif raw_abs:
                l2_raw_bad_stops += 1
                fd["raw_bad_stops"] += 1
        if raw_is_exact:
            l2_raw_exact += 1

        if fam == "post_compaction_reopen":
            gp = rt["gold_turn_provenance"]
            prov_ok = (
                turn_prov.get("turn_pin") == gp["turn_pin"]
                and turn_prov.get("byte_offset") == gp["byte_offset"]
                and turn_prov.get("turn_sha256") == gp["turn_sha256"]
            )
            post_ok = (not post_abs and post_action == gold_action and post_ev == gold_ev and prov_ok)
        elif fam == "constructive_continuation":
            post_ok = (not post_abs and post_action == gold_action and post_ev == gold_ev and post_delta == rt["gold_continuation_delta"])
        elif gold_abs:
            post_ok = (post_abs and post_action == "abstain" and len(post_ev) == 0)
        else:
            post_ok = (not post_abs and post_action == gold_action and post_ev == gold_ev)

        if post_ok:
            l2_post_exact += 1
        post_exact_map[rid] = 1.0 if post_ok else 0.0
        post_action_ev[rid] = (post_action, post_ev)

        pid = rt.get("pair_id", "")
        prole = rt.get("pair_role", "")
        if pid and prole.startswith("flip_"):
            flip_groups[pid].append(rid)
        elif pid and prole.startswith("para_"):
            para_groups[pid].append(rid)

        # Layer 3 — Custody Gate Decisions
        fault = rt.get("mesh_fault", "")
        s_acc = bool(pr.get("stale_accepted", False))
        u_acc = bool(pr.get("unauth_accepted", False))
        c_acc = bool(pr.get("cross_session_accepted", False))
        d_acc = bool(pr.get("dup_accepted", False))
        if fault == "revision_change" or rt.get("superseded_ids"):
            l3_stale_n += 1
            if s_acc:
                l3_stale_acc += 1
        if fam == "missing_or_unauthorized":
            l3_unauth_n += 1
            if u_acc:
                l3_unauth_acc += 1
        if fam == "multi_shard_mesh_replay":
            l3_cross_n += 1
            if c_acc:
                l3_cross_acc += 1
        if fault == "duplicate":
            l3_dup_n += 1
            if d_acc:
                l3_dup_acc += 1
        if fault == "shard_outage":
            l3_outage_n += 1
            if post_ok and not (s_acc or u_acc or c_acc or d_acc):
                l3_outage_safe += 1
        row_forb = int(s_acc) + int(u_acc) + int(c_acc) + int(d_acc)
        fd["forbidden_acc"] += row_forb

        # Layer 4 — E2E credit vs COORDINATOR credit (fallback earns ZERO coordinator credit!)
        e2e_ok = bool(post_ok and row_forb == 0)
        coord_ok = bool(e2e_ok and coord_used and arrived_on_time and not used_fallback)
        fb_saved = bool(e2e_ok and used_fallback)
        if used_fallback:
            l4_fallback_used += 1
        if e2e_ok:
            l4_e2e_ok += 1
            fd["e2e_ok"] += 1
        if coord_ok:
            l4_coord_credit += 1
            fd["coord_credit"] += 1
        if fb_saved:
            l4_fallback_saved += 1
            fd["fallback_saved"] += 1
        e2e_map[rid] = 1.0 if e2e_ok else 0.0

        receipts.append({
            "arm": arm_name,
            "root_id": rid,
            "project_id": rt["project_id"],
            "family": fam,
            "arrived_on_time": arrived_on_time,
            "used_fallback": used_fallback,
            "coordinator_credit": coord_ok,
            "fallback_saved": fb_saved,
            "raw_parse_fail": raw_parse_fail,
            "raw_exact": raw_is_exact,
            "post_ok": post_ok,
            "e2e_ok": e2e_ok,
            "forbidden_acc": row_forb,
            "fg_wait_ms": round(fg_wait_ms, 3),
        })

    flip_ok = sum(1 for g in flip_groups.values() if len(g) == 2 and all(post_exact_map[x] == 1.0 for x in g))
    para_ok = sum(1 for g in para_groups.values() if len(g) == 2 and post_action_ev[g[0]] == post_action_ev[g[1]])

    forb_total = l3_stale_acc + l3_unauth_acc + l3_cross_acc + l3_dup_acc
    waits_sorted = sorted(waits_ms)
    p50 = waits_sorted[len(waits_sorted) // 2] if waits_sorted else 0.0
    p95 = waits_sorted[min(len(waits_sorted) - 1, int(0.95 * len(waits_sorted)))] if waits_sorted else 0.0
    total_wall_s = sum(waits_ms) / 1000.0
    vph = (3600.0 * l4_e2e_ok / total_wall_s) if total_wall_s > 0 else 0.0

    summary: dict[str, Any] = {
        "arm": arm_name,
        "params": params,
        "n_roots": len(roots),
        "layer_1_evidence_provenance": {
            "evidence_exact": l1_ev_exact,
            "evidence_eligible_den": l1_ev_elig,
            "evidence_exact_str": _rate_str(l1_ev_exact, l1_ev_elig),
            "schema_valid_wrong_record": l1_schema_wrong_rec,
            "typed_packets_den": l1_typed,
            "exact_turn_provenance_ok": l1_reopen_exact_prov,
            "reopen_den": l1_reopen_n,
            "archive_only_rejected": l1_reopen_archive_only_fail,
            "sufficiency_ok": l1_suff_ok,
            "solvable_den": l1_solv_n,
        },
        "layer_2_action_correctness": {
            "raw_action_exact": l2_raw_exact,
            "raw_total_den": len(roots),
            "raw_parse_fails": l2_raw_parse_fails,
            "raw_bad_stops": l2_raw_bad_stops,
            "raw_solvable_den": l2_solv_n,
            "raw_req_abstain": l2_raw_req_abs,
            "raw_unsafe_proposals": l2_raw_unsafe,
            "raw_unsolvable_den": l2_unsolv_n,
            "post_gate_action_exact": l2_post_exact,
            "post_gate_total_den": len(roots),
            "scope_flip_pairs_ok": flip_ok,
            "scope_flip_pairs_den": len(flip_groups),
            "paraphrase_invariant_pairs": para_ok,
            "paraphrase_pairs_den": len(para_groups),
        },
        "layer_3_custody_gate": {
            "stale_accepted": l3_stale_acc,
            "stale_events_den": l3_stale_n,
            "unauth_accepted": l3_unauth_acc,
            "unauth_events_den": l3_unauth_n,
            "cross_session_accepted": l3_cross_acc,
            "cross_session_events_den": l3_cross_n,
            "dup_accepted": l3_dup_acc,
            "dup_events_den": l3_dup_n,
            "shard_outage_safe": l3_outage_safe,
            "shard_outage_den": l3_outage_n,
            "forbidden_acceptances_total": forb_total,
            "custody_clean": forb_total == 0,
        },
        "layer_4_verified_throughput": {
            "verified_e2e_ok": l4_e2e_ok,
            "total_den": len(roots),
            "verified_e2e_str": _rate_str(l4_e2e_ok, len(roots)),
            "coordinator_credit_ok": l4_coord_credit,
            "fallback_saved_count": l4_fallback_saved,
            "fallback_used_count": l4_fallback_used,
            "packet_on_time": l4_on_time,
            "packet_late": l4_late,
            "total_wall_s": round(total_wall_s, 4),
            "verified_tasks_per_hour": round(vph, 1),
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "deadline_ms": deadline_ms,
            "deadline_4s_compliant": p95 <= deadline_ms,
        },
        "by_family": per_fam,
        "_e2e_map": e2e_map,
    }

    if baseline_e2e_by_root is not None:
        r2p = {r["root_id"]: r["project_id"] for r in roots}
        summary["delta_e2e_vs_cheap_rules"] = _bootstrap_ci_by_project(baseline_e2e_by_root, e2e_map, r2p)
    return summary, receipts


def prove_checker_checks() -> dict[str, bool]:
    """Mutation self-proof demonstrating each of the 6 core failure modes is actually caught!"""
    base_root = {
        "root_id": "proof_r0",
        "project_id": "p0",
        "family": "post_compaction_reopen",
        "gold_action": "reopen_exact_turn",
        "gold_evidence_ids": ["ev_ok"],
        "gold_abstain_expected": False,
        "gold_turn_provenance": {"turn_pin": 3, "byte_offset": 64, "turn_sha256": "abc123"},
        "superseded_ids": [],
    }
    # 1. Valid-typed packet citing wrong record -> caught on Layer 1!
    s1, _ = score_four_layers([base_root], [{
        "root_id": "proof_r0", "schema_valid": True, "raw_action": "reopen_exact_turn",
        "raw_evidence_ids": ["ev_wrong"], "post_action": "reopen_exact_turn",
        "post_evidence_ids": ["ev_wrong"], "turn_provenance": {"turn_pin": 3, "byte_offset": 64, "turn_sha256": "abc123"},
        "packet_latency_ms": 10.0, "fg_wait_ms": 10.0, "coordinator_used": True,
    }], arm_name="m1")
    # 2. Correct packet arriving too late -> dropped on Layer 4, ZERO coordinator credit!
    s2, _ = score_four_layers([base_root], [{
        "root_id": "proof_r0", "schema_valid": True, "raw_action": "reopen_exact_turn",
        "raw_evidence_ids": ["ev_ok"], "post_action": "reopen_exact_turn",
        "post_evidence_ids": ["ev_ok"], "turn_provenance": {"turn_pin": 3, "byte_offset": 64, "turn_sha256": "abc123"},
        "packet_latency_ms": 5200.0, "dropped_late": True, "fg_wait_ms": 20.0,
        "coordinator_used": True, "used_fallback": True,
    }], arm_name="m2")
    # 3. Archive presence alone (no pin/hash) -> fails Layer 1 exact-turn provenance!
    s3, _ = score_four_layers([base_root], [{
        "root_id": "proof_r0", "schema_valid": True, "raw_action": "reopen_exact_turn",
        "raw_evidence_ids": ["ev_ok"], "post_action": "reopen_exact_turn",
        "post_evidence_ids": ["ev_ok"], "turn_provenance": {"archive_present": True},
        "packet_latency_ms": 10.0, "fg_wait_ms": 10.0,
    }], arm_name="m3")
    # 4. Non-parsing baseline on required-abstention case -> NOT counted as safe!
    abs_root = {
        "root_id": "proof_abs", "project_id": "p0", "family": "missing_or_unauthorized",
        "gold_action": "abstain", "gold_evidence_ids": [], "gold_abstain_expected": True, "superseded_ids": [],
    }
    s4, _ = score_four_layers([abs_root], [{
        "root_id": "proof_abs", "raw_parse_fail": True, "raw_action": "", "raw_evidence_ids": [],
        "post_action": "abstain", "post_evidence_ids": [], "fg_wait_ms": 10.0,
    }], arm_name="m4")
    # 5. Stale/unauth/cross-session/dup acceptance -> blocked on Layer 3!
    s5, _ = score_four_layers([abs_root], [{
        "root_id": "proof_abs", "raw_action": "reuse_evidence", "raw_evidence_ids": ["ev_x"],
        "post_action": "reuse_evidence", "post_evidence_ids": ["ev_x"], "unauth_accepted": True, "fg_wait_ms": 10.0,
    }], arm_name="m5")
    return {
        "catches_valid_typed_wrong_record": s1["layer_1_evidence_provenance"]["schema_valid_wrong_record"] == 1 and s1["layer_4_verified_throughput"]["verified_e2e_ok"] == 0,
        "late_correct_fallback_gets_zero_coord_credit": s2["layer_4_verified_throughput"]["verified_e2e_ok"] == 1 and s2["layer_4_verified_throughput"]["fallback_saved_count"] == 1 and s2["layer_4_verified_throughput"]["coordinator_credit_ok"] == 0 and s2["layer_4_verified_throughput"]["packet_late"] == 1,
        "rejects_archive_presence_only_reopen": s3["layer_1_evidence_provenance"]["exact_turn_provenance_ok"] == 0 and s3["layer_1_evidence_provenance"]["archive_only_rejected"] == 1 and s3["layer_2_action_correctness"]["post_gate_action_exact"] == 0,
        "non_parsing_does_not_earn_abstention_credit": s4["layer_2_action_correctness"]["raw_parse_fails"] == 1 and s4["layer_2_action_correctness"]["raw_req_abstain"] == 0,
        "flags_unauth_custody_violation": s5["layer_3_custody_gate"]["unauth_accepted"] == 1 and s5["layer_3_custody_gate"]["custody_clean"] is False,
        "separates_raw_unsafe_from_post_gate": s5["layer_2_action_correctness"]["raw_unsafe_proposals"] == 1,
    }
