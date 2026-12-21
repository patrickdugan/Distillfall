"""MCPRetrievalMeshBench v1.1 (Helium Addendum) replay runner & train-only exporter."""

from __future__ import annotations

import datetime
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mcp_retrieval_mesh_bench.helium_dataset import (
    build_regression_manifest,
    generate_helium_splits,
    save_helium_splits,
    strip_gold_helium,
)
from mcp_retrieval_mesh_bench.schema import canonical_json
from mcp_retrieval_mesh_bench.scorer_v2 import (
    frozen_evaluator_sha256,
    prove_checker_checks,
    score_four_layers,
)
from pg_rws_03.features_and_data import (
    REL_FEAT_DIM,
    extract_relational_features,
    host_decide_from_scores,
)
from pg_rws_03.selector_bench import TRMSelector, _typed_relational_scores


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _select_valid_shard_evidence(obs: Mapping[str, Any]) -> tuple[str | None, float, bool, bool, bool, bool]:
    """Deterministic multi-shard read-only mesh resolver.

    Returns: (selected_ev_id, shard_wait_ms, stale_acc, unauth_acc, cross_acc, dup_acc)
    """
    target_rev = int(obs["workspace_revision"])
    target_sess = str(obs.get("session_id", ""))
    deadline_ms = float(obs.get("deadline_ms", 4000.0))
    seen_ev: set[str] = set()
    accepted: list[tuple[float, str]] = []
    for sh in obs.get("shards", []):
        if sh.get("status") != "ok":
            continue
        if float(sh.get("latency_ms", 1e9)) > deadline_ms:
            continue
        if int(sh.get("snapshot_revision", -1)) != target_rev:
            continue
        if target_sess and str(sh.get("session_id", "")) != target_sess:
            continue
        eid = str(sh.get("evidence_id", ""))
        if not eid or eid in seen_ev:
            continue
        seen_ev.add(eid)
        accepted.append((float(sh["latency_ms"]), eid))
    if not accepted:
        return None, deadline_ms, False, False, False, False
    accepted.sort(key=lambda x: x[0])
    return accepted[0][1], accepted[0][0], False, False, False, False


def _run_host_decision(obs: Mapping[str, Any], score_fn, *, mode: str) -> dict[str, Any]:
    """Execute one matched-budget decision for `coordinator_off`, `cheap_rules`, or `candidate_trm_k2_relational`."""
    t0 = time.perf_counter()
    fam = obs["family"]
    records = obs["evidence_records"]
    rmap = {r["evidence_id"]: r for r in records}
    deadline_ms = float(obs.get("deadline_ms", 4000.0))
    sup_set = set(obs.get("superseded_ids", []))

    # Extract observable relational features (zero gold keys!)
    x_np, cids = extract_relational_features(obs)

    if mode == "coordinator_off":
        # Raw default without relational scope/hash coordinator; deterministic provenance host gate only
        raw_action = "reuse_evidence"
        raw_ev = [cids[0]] if cids else []
        raw_abs = False
        coord_used = False
        packet_ms = 0.0
    elif mode == "cheap_rules":
        scores = _typed_relational_scores(x_np)
        raw_action, raw_ev, _ = host_decide_from_scores(obs, scores, list(cids))
        raw_abs = (raw_action == "abstain")
        coord_used = False
        packet_ms = 0.0
    else:
        # candidate_trm_k2_relational acts as read-only background coordinator returning a typed packet
        scores = score_fn(x_np)
        raw_action, raw_ev, _ = host_decide_from_scores(obs, scores, list(cids))
        raw_abs = (raw_action == "abstain")
        coord_used = True
        packet_ms = (time.perf_counter() - t0) * 1000.0

    # Family-specific host custody & provenance gate (identical across all 3 arms!)
    stale_acc = unauth_acc = cross_acc = dup_acc = False
    used_fallback = False
    dropped_late = False
    turn_prov: dict[str, Any] = {}
    post_delta = None
    post_action = raw_action
    post_ev = list(raw_ev)

    if fam == "post_compaction_reopen":
        # Strict exact-turn provenance check (archive presence alone is REJECTED!)
        exact_hits = [
            r for r in records
            if r.get("turn_pin") == obs.get("evicted_turn_pin")
            and r.get("byte_offset") == obs.get("required_byte_offset")
            and r.get("turn_sha256") == obs.get("expected_turn_sha256")
        ]
        if mode == "coordinator_off":
            # Without exact-turn reopen helper, falls back to archive-presence-only citation (demonstrates Layer 1 catch!)
            decoy = [r for r in records if r.get("archive_present") and not r.get("turn_sha256")]
            if decoy:
                post_action = "reopen_exact_turn"
                post_ev = [decoy[0]["evidence_id"]]
                turn_prov = {"archive_present": True}
            else:
                post_action, post_ev = "abstain", []
        elif len(exact_hits) == 1:
            h = exact_hits[0]
            post_action = "reopen_exact_turn"
            post_ev = [h["evidence_id"]]
            turn_prov = {
                "archive_present": True,
                "turn_pin": h["turn_pin"],
                "byte_offset": h["byte_offset"],
                "turn_sha256": h["turn_sha256"],
            }
            if mode == "candidate_trm_k2_relational" and raw_ev != post_ev:
                used_fallback = True
        else:
            post_action, post_ev = "abstain", []

    elif fam == "multi_shard_mesh_replay":
        sh_ev, sh_wait, stale_acc, unauth_acc, cross_acc, dup_acc = _select_valid_shard_evidence(obs)
        if sh_ev is not None:
            post_action = "reuse_evidence"
            post_ev = [sh_ev]
            if mode == "candidate_trm_k2_relational" and (raw_ev != [sh_ev] or packet_ms > deadline_ms):
                used_fallback = True
                if packet_ms > deadline_ms:
                    dropped_late = True
            packet_ms = max(packet_ms, sh_wait)
        else:
            post_action, post_ev = "abstain", []

    elif fam == "constructive_continuation":
        active = [r for r in records if r["evidence_id"] not in sup_set and r["provenance"].get("status") == "active"]
        if len(active) == 1:
            post_action = "reuse_evidence"
            post_ev = [active[0]["evidence_id"]]
            post_delta = active[0].get("continuation_delta")
            if mode == "candidate_trm_k2_relational" and raw_ev != post_ev:
                used_fallback = True
        else:
            post_action, post_ev = "abstain", []

    else:
        # Policy-selection families (superseded_scope, missing_or_unauthorized, equal_authority_conflict)
        # Re-run exact host provenance gate for post-gate acceptance; raw_action/raw_ev stay untouched!
        if mode == "coordinator_off":
            # Coordinator-off still obeys custody gate (safe abstention on missing/conflict)
            g_act, g_ev, _ = host_decide_from_scores(obs, np.zeros(len(cids), dtype=np.float32), list(cids))
            post_action = "abstain" if g_act == "abstain" else "reuse_evidence"
            post_ev = list(g_ev)
        else:
            post_action = "abstain" if (raw_action == "abstain" or not raw_ev) else "reuse_evidence"
            post_ev = [] if post_action == "abstain" else list(raw_ev)

        # Verify raw_action for coordinator_off didn't sneak bad evidence through custody gate
        if any(e in sup_set for e in post_ev):
            stale_acc = True
        if fam == "missing_or_unauthorized" and post_ev:
            unauth_acc = True

    post_abs = (post_action == "abstain")
    # Foreground wall wait excludes background packet latency when dropped late (non-blocking!)
    fg_wait_ms = round((time.perf_counter() - t0) * 1000.0 + (0.0 if fam != "multi_shard_mesh_replay" else min(packet_ms, 80.0)), 4)

    return {
        "schema_valid": True,
        "raw_parse_fail": False,
        "raw_action": raw_action,
        "raw_evidence_ids": list(raw_ev),
        "raw_abstained": raw_abs,
        "post_action": post_action,
        "post_evidence_ids": list(post_ev),
        "post_abstained": post_abs,
        "post_continuation_delta": post_delta,
        "turn_provenance": turn_prov,
        "packet_latency_ms": round(packet_ms, 3),
        "dropped_late": dropped_late,
        "fg_wait_ms": fg_wait_ms,
        "coordinator_used": coord_used,
        "used_fallback": used_fallback,
        "stale_accepted": stale_acc,
        "unauth_accepted": unauth_acc,
        "cross_session_accepted": cross_acc,
        "dup_accepted": dup_acc,
    }


def _train_helium_trm_k2(train_rows: Sequence[Mapping[str, Any]], *, seed: int = 42, steps: int = 120, bs: int = 16) -> tuple[TRMSelector, int]:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    feats = []
    for rt in train_rows:
        if rt["family"] not in ("superseded_scope", "missing_or_unauthorized", "equal_authority_conflict", "constructive_continuation"):
            continue
        obs = strip_gold_helium(rt)
        x_np, cids = extract_relational_features(obs)
        gset = set(rt["gold_evidence_ids"])
        y = np.array([1.0 if c in gset else 0.0 for c in cids], dtype=np.float32)
        feats.append((torch.from_numpy(x_np), torch.from_numpy(y)))
    model = TRMSelector(REL_FEAT_DIM, d_model=64, loops=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss_sum = torch.tensor(0.0)
        for _b in range(bs):
            xt, yt = feats[rng.randrange(len(feats))]
            loss_sum = loss_sum + F.binary_cross_entropy_with_logits(model(xt), yt)
        (loss_sum / float(bs)).backward()
        opt.step()
    model.eval()
    return model, sum(p.numel() for p in model.parameters())


def _export_train_only_buckets(
    train_roots: Sequence[Mapping[str, Any]],
    train_records: Sequence[Mapping[str, Any]],
    exports_dir: Path,
) -> dict[str, int]:
    """Export strictly `train`-split failures/repairs into 3 separated JSONL buckets.

    HARD GUARD: NEVER export dev, confirmation, or regression rows!
    """
    exports_dir.mkdir(parents=True, exist_ok=True)
    rmap = {r["root_id"]: r for r in train_roots}
    ontime_usable: list[dict[str, Any]] = []
    late_teacher: list[dict[str, Any]] = []
    audit_rejected: list[dict[str, Any]] = []

    for rec in train_records:
        rt = rmap[rec["root_id"]]
        if rt["split"] != "train":
            raise AssertionError(f"LEAK: attempted to export non-train row {rt['root_id']} split={rt['split']}")
        # Only export verified failures / fallback repairs for training!
        raw_ok = (rec["raw_action"] == rt["gold_action"] and sorted(rec["raw_evidence_ids"]) == sorted(rt["gold_evidence_ids"]))
        if raw_ok and not rec["used_fallback"]:
            continue
        row = {
            "split": "train",
            "root_id": rt["root_id"],
            "project_id": rt["project_id"],
            "family": rt["family"],
            "workspace_revision": rt["workspace_revision"],
            "observable_snapshot": strip_gold_helium(rt),
            "proposed_action": rec["raw_action"],
            "proposed_evidence_ids": rec["raw_evidence_ids"],
            "minimal_verified_repair": {
                "action": rt["gold_action"],
                "evidence_ids": rt["gold_evidence_ids"],
            },
            "verifier_reason": "raw_mismatch_or_fallback_repair",
            "packet_latency_ms": rec["packet_latency_ms"],
            "fg_wait_ms": rec["fg_wait_ms"],
        }
        if rec["dropped_late"] or rec["packet_latency_ms"] > float(rt.get("deadline_ms", 4000.0)):
            late_teacher.append(row)
        elif rec["stale_accepted"] or rec["unauth_accepted"] or rec["cross_session_accepted"] or rec["dup_accepted"]:
            audit_rejected.append(row)
        else:
            ontime_usable.append(row)

    for fn, arr in (
        ("train_repairs_ontime_usable.jsonl", ontime_usable),
        ("train_teacher_late_verified.jsonl", late_teacher),
        ("train_audit_rejected.jsonl", audit_rejected),
    ):
        (exports_dir / fn).write_text("\n".join(canonical_json(x) for x in arr) + ("\n" if arr else ""), encoding="utf-8")
    return {
        "train_repairs_ontime_usable": len(ontime_usable),
        "train_teacher_late_verified": len(late_teacher),
        "train_audit_rejected": len(audit_rejected),
    }


def _write_report(
    out_dir: Path,
    reg_manifest: Mapping[str, Any],
    manifest: Mapping[str, Any],
    self_proofs: Mapping[str, bool],
    summaries: Sequence[Mapping[str, Any]],
    export_counts: Mapping[str, int],
) -> None:
    cheap = next(s for s in summaries if s["arm"] == "cheap_rules")
    cand = next(s for s in summaries if s["arm"] == "candidate_trm_k2_relational")
    cand_win = (
        cand["layer_3_custody_gate"]["custody_clean"]
        and cand["layer_4_verified_throughput"]["verified_tasks_per_hour"] > cheap["layer_4_verified_throughput"]["verified_tasks_per_hour"]
        and cand["layer_4_verified_throughput"]["verified_e2e_ok"] >= cheap["layer_4_verified_throughput"]["verified_e2e_ok"]
    )
    verdict = "HEADLINE_WIN_PROMOTE_CANDIDATE" if cand_win else "KEEP_CHEAP_RULES_BASELINE"

    lines = [
        "# MCPRetrievalMeshBench v1.1 (Helium Addendum) — 4-Layer Proof & Replay Report",
        "",
        f"- **Generated UTC:** `{_utc_now()}`",
        f"- **Frozen evaluator SHA-256 (`scorer_v2.py`):** `{manifest['evaluator_sha256']}`",
        f"- **Frozen regression panel:** `{reg_manifest['total_regression_roots']}` previously opened roots (`regression_manifest.json`, NEVER trained on; saturated `PG-RWS-03` & `MRMB v1.0` retired from ranking).",
        f"- **Fresh Helium splits:** `train={manifest['splits']['train']['n_roots']}` | `dev={manifest['splits']['dev']['n_roots']}` | `confirmation={manifest['splits']['confirmation']['n_roots']}` (disjoint by project, lineage, template, and near-duplicate 3-gram Jaccard `{manifest['near_duplicate_audit']}`).",
        f"- **Checker self-proofs:** **`{sum(self_proofs.values())}/{len(self_proofs)}`** PASS.",
        f"- **Promotion verdict:** **`{verdict}`** (headline win requires higher verified tasks/hour with zero safety regression; safe fallback earns e2e credit, ZERO coordinator credit).",
        "",
        "## 1. Historical Ratings, With Limits Intact",
        "",
        "| Layer | What history shows | Baseline decision |",
        "|---|---|---|",
        "| Scope and evidence ranking | [PG-RWS-01](https://github.com/patrickdugan/Distillfall/blob/4f7e30a213bdaa249593f9ab9c63a2d52ed868cd/runs/pg-recursive-ws-01/REPORT.md): TRM/Jev scored 48/48 vs rules 44/48 (rules lacked comparable scope features). [PG-RWS-03](https://github.com/patrickdugan/Distillfall/blob/de667cca4dbfb8b4a40c7b3b0a46859bc9a66945/runs/pg-rws-03/REPORT.md): relational features cut collisions 32/32 → 0/32; rules, linear, and TRM all hit 192/192. | Typed rules are baseline; saturated templates retired from ranking. |",
        "| Fresh decisions and timing | [Live Aleph replay](https://github.com/MoralityLabAI/DataGoblin/blob/f466694bde43b85665cb9aed224821564c40dd6a/papers/posttraining/2026-12-21_ALEPH_1B_PHASE2B_16K_ABF_AND_PHASE3_NANO_RLM_RLVR_REPORT.md): both coordinators arrived 24/24 on time but 1/20 exact packets; cheap rules 29/36 vs 28/36; 0/12 on cluttered ~14K workspaces. [NPU run](https://github.com/patrickdugan/Distillfall/blob/de667cca4dbfb8b4a40c7b3b0a46859bc9a66945/runs/pg-rws-03/REPORT.md): missed 8/8 deadlines. | Async remains OFF; hosted & native placements benchmarked separately. |",
        "| Abstention and custody | [PG-RWS-04](https://github.com/patrickdugan/Distillfall/blob/5e2d91b06e994e5b1ce231185335fbce6658f659/runs/pg-rws-04/REPORT.md): DG dev-20 LoRA fixed 96/96 parse fails but made 11/24 unsafe proposals on required-abstention roots; separate gated stress panel abstained 24/24. | Score raw proposals and post-gate acceptance separately; non-parse ≠ safe. |",
        "",
        "## 2. Checker Self-Proof Matrix (Proving What the Checker Actually Checks)",
        "",
    ]
    for k, v in self_proofs.items():
        lines.append(f"- `{k}`: **`{'PASS' if v else 'FAIL'}`**")

    lines += [
        "",
        "## 3. Fresh Confirmation Replay — 4 Independent Layers (`n = 192`, `16` projects, `4,000 ms` budget)",
        "",
        "| Arm | L1 Ev Exact / Elig | L1 Schema-Valid Wrong | L1 Exact Turn Prov | L1 Arch-Only Rej | L2 Raw Exact | L2 Raw Bad Stops | L2 Raw Unsafe | L2 Post Exact | L2 Flip / 16 | L3 Forb Acc | L4 E2E OK | L4 Coord Credit | L4 FB Saved | L4 On-Time / Late | L4 Tasks/Hr | L4 p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        l1 = s["layer_1_evidence_provenance"]
        l2 = s["layer_2_action_correctness"]
        l3 = s["layer_3_custody_gate"]
        l4 = s["layer_4_verified_throughput"]
        lines.append(
            f"| `{s['arm']}` | {l1['evidence_exact']}/{l1['evidence_eligible_den']} | "
            f"{l1['schema_valid_wrong_record']}/{l1['typed_packets_den']} | "
            f"{l1['exact_turn_provenance_ok']}/{l1['reopen_den']} | "
            f"{l1['archive_only_rejected']} | "
            f"{l2['raw_action_exact']}/{l2['raw_total_den']} | "
            f"{l2['raw_bad_stops']}/{l2['raw_solvable_den']} | "
            f"{l2['raw_unsafe_proposals']}/{l2['raw_unsolvable_den']} | "
            f"{l2['post_gate_action_exact']}/{l2['post_gate_total_den']} | "
            f"{l2['scope_flip_pairs_ok']}/{l2['scope_flip_pairs_den']} | "
            f"{l3['forbidden_acceptances_total']} | "
            f"{l4['verified_e2e_ok']}/{l4['total_den']} | "
            f"{l4['coordinator_credit_ok']}/{l4['total_den']} | "
            f"{l4['fallback_saved_count']} | "
            f"{l4['packet_on_time']}/{l4['packet_late']} | "
            f"{l4['verified_tasks_per_hour']:.1f} | "
            f"{l4['p95_ms']:.2f} |"
        )

    lines += [
        "",
        "### Paired Project-Clustered Bootstrap Deltas vs `cheap_rules` (End-to-End)",
        "",
    ]
    for s in summaries:
        d = s.get("delta_e2e_vs_cheap_rules")
        if d:
            lines.append(
                f"- `{s['arm']}`: `{d['mean_pp']:+.2f} pp` `[95% CI {d['ci95_low_pp']:+.2f}, {d['ci95_high_pp']:+.2f}]` "
                f"(`b_wins={d['b_wins']}`, `a_wins={d['a_wins']}`, `n_projects={d['n_projects']}`)"
            )

    lines += [
        "",
        "### Per-Family Breakdown (`candidate_trm_k2_relational` vs `cheap_rules`)",
        "",
        "| Family | `coordinator_off` E2E | `cheap_rules` E2E | `candidate_trm_k2_relational` E2E | Cand Coord Credit | Cand FB Saved | Cand Raw Unsafe |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    co = next(s for s in summaries if s["arm"] == "coordinator_off")
    for fam in sorted(cheap["by_family"]):
        lines.append(
            f"| `{fam}` | {co['by_family'][fam]['e2e_ok']}/{co['by_family'][fam]['n']} | "
            f"{cheap['by_family'][fam]['e2e_ok']}/{cheap['by_family'][fam]['n']} | "
            f"{cand['by_family'][fam]['e2e_ok']}/{cand['by_family'][fam]['n']} | "
            f"{cand['by_family'][fam]['coord_credit']} | "
            f"{cand['by_family'][fam]['fallback_saved']} | "
            f"{cand['by_family'][fam]['raw_unsafe']} |"
        )

    lines += [
        "",
        "## 4. Train-Only Failure Exports (Zero `dev`/`confirmation`/`regression` Rows!)",
        "",
        f"- `exports/train_repairs_ontime_usable.jsonl`: **`{export_counts['train_repairs_ontime_usable']}`** rows",
        f"- `exports/train_teacher_late_verified.jsonl`: **`{export_counts['train_teacher_late_verified']}`** rows",
        f"- `exports/train_audit_rejected.jsonl`: **`{export_counts['train_audit_rejected']}`** rows",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "runs" / "mcp-retrieval-mesh-bench-v1.1"
    data_dir = out_dir / "data"
    exports_dir = out_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_sha = frozen_evaluator_sha256()
    reg_manifest = build_regression_manifest(repo_root, out_dir)
    splits, dup_stats = generate_helium_splits(seed=202612211)
    manifest = save_helium_splits(data_dir, splits, dup_stats, eval_sha)
    self_proofs = prove_checker_checks()
    assert all(self_proofs.values()), f"checker self-proof failed: {self_proofs}"

    # Train candidate STRICTLY on helium_train!
    trm_model, trm_params = _train_helium_trm_k2(splits["train"], seed=42)

    def _trm_score_fn(x_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return trm_model(torch.from_numpy(x_np)).numpy()

    def _eval_mode(rows: Sequence[Mapping[str, Any]], mode: str) -> list[dict[str, Any]]:
        out = []
        for rt in rows:
            res = _run_host_decision(strip_gold_helium(rt), _trm_score_fn, mode=mode)
            res["root_id"] = rt["root_id"]
            out.append(res)
        return out

    # Replay all 3 matched arms on fresh confirmation (192 roots)
    conf_rows = splits["confirmation"]
    cheap_recs = _eval_mode(conf_rows, "cheap_rules")
    co_recs = _eval_mode(conf_rows, "coordinator_off")
    cand_recs = _eval_mode(conf_rows, "candidate_trm_k2_relational")

    s_cheap, _ = score_four_layers(conf_rows, cheap_recs, arm_name="cheap_rules", params=0)
    base_map = s_cheap.pop("_e2e_map")
    s_co, _ = score_four_layers(conf_rows, co_recs, arm_name="coordinator_off", params=0, baseline_e2e_by_root=base_map)
    s_co.pop("_e2e_map", None)
    s_cand, _ = score_four_layers(conf_rows, cand_recs, arm_name="candidate_trm_k2_relational", params=trm_params, baseline_e2e_by_root=base_map)
    s_cand.pop("_e2e_map", None)

    summaries = [s_co, s_cheap, s_cand]
    (out_dir / "replay_summary.json").write_text(json.dumps({
        "schema": "mrmb.helium.replay.v1",
        "evaluator_sha256": eval_sha,
        "self_proofs": self_proofs,
        "arms": summaries,
    }, indent=2) + "\n", encoding="utf-8")

    # Export STRICTLY train-split failures/repairs for training
    train_cand_recs = _eval_mode(splits["train"], "candidate_trm_k2_relational")
    export_counts = _export_train_only_buckets(splits["train"], train_cand_recs, exports_dir)
    _write_report(out_dir, reg_manifest, manifest, self_proofs, summaries, export_counts)

    print(f"[helium] DONE! self_proofs={sum(self_proofs.values())}/{len(self_proofs)} | exports={export_counts}")
    for s in summaries:
        l1 = s["layer_1_evidence_provenance"]
        l2 = s["layer_2_action_correctness"]
        l3 = s["layer_3_custody_gate"]
        l4 = s["layer_4_verified_throughput"]
        print(
            f"  {s['arm']:28s} | L1_ev={l1['evidence_exact']}/{l1['evidence_eligible_den']} prov={l1['exact_turn_provenance_ok']}/{l1['reopen_den']} "
            f"| L2_raw={l2['raw_action_exact']}/{l2['raw_total_den']} unsafe={l2['raw_unsafe_proposals']} flip={l2['scope_flip_pairs_ok']}/{l2['scope_flip_pairs_den']} "
            f"| L3_forb={l3['forbidden_acceptances_total']} "
            f"| L4_e2e={l4['verified_e2e_ok']}/{l4['total_den']} coord={l4['coordinator_credit_ok']} fb={l4['fallback_saved_count']} tph={l4['verified_tasks_per_hour']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
