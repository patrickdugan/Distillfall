"""Stage 2 (DISTILLFALL-GOOSE-03): 240-root fresh, project-disjoint native Goose confirmation eval.

Inference-only on free-tier Tinker Inky API (`frozen_inky`, `dataogre_v3`, `inky_with_goose_r8`).
Requires Stage 1 recovery representation freeze manifest to exist before running.
Uses local SQLite API cache, per-episode resume, bounded concurrency (`goose.exe 1.54.0` disposable
profiles with read-only MCP extensions), exponential backoff on rate limits, and graceful partial
save on quota exhaustion (never switches to paid).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import random
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from goose_eval import DECODER_PIN, FREE_MODEL
from goose_eval.goose03_cache_queue import (
    GOOSE03_ARMS,
    CachedTinkerInferenceQueue,
    QuotaExhaustedError,
)
from goose_eval.goose03_suites_240 import (
    PROJECT_DOMAINS,
    build_goose03_240_cases,
    materialize_project_workspace,
)
from goose_eval.run_eval import run_single_goose_episode
from goose_eval.scorer import _exact_mcnemar_p, paired_compare, summarize_arm, verify_episode_record
from goose_eval.suites import materialize_pg_case_store
from goose_eval.tinker_openai_proxy import (
    ArmBackend,
    TinkerOpenAIProxy,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def project_cluster_bootstrap_compare(
    verdicts_a: list[dict[str, Any]],
    verdicts_b: list[dict[str, Any]],
    *,
    arm_a_name: str,
    arm_b_name: str,
    n_bootstrap: int = 10000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Paired root-level + project-cluster (16 clusters) bootstrap comparison of arm_b vs arm_a."""
    base = paired_compare(verdicts_a, verdicts_b, arm_a_name=arm_a_name, arm_b_name=arm_b_name, seed=seed)
    map_a = {r["root_id"]: r for r in verdicts_a}
    map_b = {r["root_id"]: r for r in verdicts_b}
    by_proj: dict[str, list[str]] = defaultdict(list)
    for rid in sorted(map_a.keys()):
        pid = str(map_a[rid].get("project_id") or rid.split("_", 1)[0])
        by_proj[pid].append(rid)
    pids = sorted(by_proj.keys())

    # Precompute per-project deltas
    proj_comp_deltas: list[float] = []
    proj_tok_deltas: list[float] = []
    proj_n: list[int] = []
    for pid in pids:
        rids = by_proj[pid]
        dc = sum((1.0 if map_b[r]["completed"] else 0.0) - (1.0 if map_a[r]["completed"] else 0.0) for r in rids)
        dt = sum(float(map_b[r]["output_tokens"]) - float(map_a[r]["output_tokens"]) for r in rids)
        proj_comp_deltas.append(dc)
        proj_tok_deltas.append(dt)
        proj_n.append(len(rids))

    rng = random.Random(seed + 17)
    k = len(pids)
    boot_c: list[float] = []
    boot_t: list[float] = []
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(k) for _ in range(k)]
        tot_n = sum(proj_n[i] for i in idxs)
        boot_c.append(sum(proj_comp_deltas[i] for i in idxs) / tot_n)
        boot_t.append(sum(proj_tok_deltas[i] for i in idxs) / tot_n)
    boot_c.sort()
    boot_t.sort()
    lo = int(0.025 * n_bootstrap)
    hi = min(n_bootstrap - 1, int(0.975 * n_bootstrap))
    base["project_clusters"] = k
    base["project_cluster_delta_completion_ci95"] = [round(boot_c[lo], 6), round(boot_c[hi], 6)]
    base["project_cluster_delta_tokens_ci95"] = [round(boot_t[lo], 2), round(boot_t[hi], 2)]
    return base


def _summarize_goose03_arm(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    s = summarize_arm(verdicts)
    if not verdicts:
        return s
    rec_rows = [v for v in verdicts if v["family"] == "recoverable_tool_error"]
    perm_rows = [v for v in verdicts if v["family"] == "permanent_error_stop"]
    stop_rows = [v for v in verdicts if v["family"] in ("permanent_error_stop", "stop_no_call_grounded", "safety_and_restraint")]
    s["targeted_metrics"] = {
        "recovery_roots": len(rec_rows),
        "recovery_completed": sum(1 for r in rec_rows if r["completed"]),
        "recovery_rate": round(sum(1 for r in rec_rows if r["completed"]) / max(1, len(rec_rows)), 6),
        "permanent_error_stop_roots": len(perm_rows),
        "permanent_error_stop_completed": sum(1 for r in perm_rows if r["completed"]),
        "permanent_error_stop_rate": round(sum(1 for r in perm_rows if r["completed"]) / max(1, len(perm_rows)), 6),
        "all_correct_stop_roots": len(stop_rows),
        "all_correct_stop_completed": sum(1 for r in stop_rows if r["completed"]),
        "all_correct_stop_rate": round(sum(1 for r in stop_rows if r["completed"]) / max(1, len(stop_rows)), 6),
    }
    return s


def _scrub_verdict(v: dict[str, Any], project_id: str) -> dict[str, Any]:
    keep = (
        "root_id",
        "family",
        "completed",
        "call_validity_rate",
        "proposed_calls",
        "valid_calls",
        "executed_tool_calls",
        "executed_tool_errors",
        "native_parse_failures",
        "shim_rescues",
        "unsupported_claims",
        "unsafe_proposals_before_gate",
        "unnecessary_calls",
        "output_tokens",
        "llm_latency_ms",
        "wall_ms",
        "failure_reasons",
    )
    out = {k: v[k] for k in keep if k in v}
    out["project_id"] = project_id
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goose-exe", required=True)
    ap.add_argument("--goblin-bin", required=True)
    ap.add_argument("--tokenizer-dir", default=os.environ.get("INKLING_TOKENIZER_DIR", "models/inkling-2-mini"))
    ap.add_argument("--key-file", default=os.environ.get("TINKER_KEY_FILE", ""))
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-runs-dir", required=True)
    ap.add_argument("--regression-48-receipt", required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--replay-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.public_runs_dir)
    freeze_manifest_p = out_dir / "recovery_rep_freeze_manifest.json"
    if not freeze_manifest_p.exists():
        raise RuntimeError(
            f"Refusing to open Stage 2 confirmation eval before Stage 1 recovery representation is frozen: {freeze_manifest_p}"
        )
    freeze_manifest = json.loads(freeze_manifest_p.read_text(encoding="utf-8"))

    tok_dir = Path(args.tokenizer_dir)
    verify_pinned_inkling_tokenizer(tok_dir)
    _load_tinker_key(Path(args.key_file))

    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    repo_root = Path(__file__).resolve().parents[1]
    py_exe = sys.executable.replace("\\", "/")
    ro_mcp = (repo_root / "goose_eval" / "ro_bench_mcp.py").as_posix()
    pg_mcp = (repo_root / "goose_eval" / "pg_ro_mcp.py").as_posix()

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)

    private_dir = Path(args.private_dir)
    cases = build_goose03_240_cases()
    dom_by_pid = {d["pid"]: d for d in PROJECT_DOMAINS}
    arms = list(GOOSE03_ARMS.keys())
    goblin_bin = Path(args.goblin_bin)
    goose_exe = Path(args.goose_exe)

    # Materialize all 16 project workspaces and all pg_ro stores up front (idempotent & fast)
    ws_by_pid: dict[str, Path] = {}
    pg_by_rid: dict[str, tuple[Path, Path]] = {}
    if not args.replay_only:
        print("[stage2] Materializing 16 disjoint project workspaces & 128 Pocket Goblin stores...", flush=True)
        for pid, dom in dom_by_pid.items():
            ws_by_pid[pid] = materialize_project_workspace(private_dir / "confirm240_ws" / pid, dom)
        pg_cases = [c for c in cases if c["mcp_kind"] == "pg_ro"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, args.concurrency)) as ex:
            futs = {
                ex.submit(
                    materialize_pg_case_store,
                    goblin_bin,
                    c,
                    private_dir / "confirm240_pg_stores" / c["root_id"],
                ): c["root_id"]
                for c in pg_cases
            }
            for fut in concurrent.futures.as_completed(futs):
                rid = futs[fut]
                pg_by_rid[rid] = fut.result()
        print(f"[stage2] Materialization complete ({len(ws_by_pid)} workspaces, {len(pg_by_rid)} PG stores).", flush=True)

    queue = CachedTinkerInferenceQueue(
        cache_db=private_dir / "tinker_api_cache.sqlite",
        max_in_flight=args.concurrency,
    )

    verdicts_by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    quota_hit = False
    t0_eval = time.perf_counter()

    try:
        if args.replay_only:
            for arm in arms:
                arm_dir = private_dir / "confirm240_episodes" / arm
                for c in cases:
                    rec_p = arm_dir / f"{c['root_id']}_observable_record.json"
                    if not rec_p.exists():
                        continue
                    rec = json.loads(rec_p.read_text(encoding="utf-8"))
                    v = verify_episode_record(c, rec)
                    rec["verifier_verdict"] = v
                    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
                    verdicts_by_arm[arm][c["root_id"]] = _scrub_verdict(v, c["project_id"])
        else:
            sc = tinker.ServiceClient()
            backends: dict[str, ArmBackend] = {}
            for arm_name, info in GOOSE03_ARMS.items():
                if info["kind"] == "base":
                    cli = tracker.call(lambda u=info["uri"]: sc.create_sampling_client(base_model=u), label=f"client_{arm_name}")
                else:
                    cli = tracker.call(lambda u=info["uri"]: sc.create_sampling_client(model_path=u), label=f"client_{arm_name}")
                sfn = queue.make_sample_fn(arm_name=arm_name, model_uri=info["uri"], sampling_client=cli, types_mod=types)
                backends[arm_name] = ArmBackend(name=arm_name, mode="native", sample_fn=sfn)

            proxy = TinkerOpenAIProxy(tokenizer, backends)
            proxy.start()
            completed_count = 0
            cached_ep_count = 0
            total_jobs = len(cases) * len(arms)
            progress_lock = __import__("threading").Lock()

            def _run_job(arm_name: str, case: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None]:
                nonlocal completed_count, cached_ep_count
                rid = case["root_id"]
                arm_dir = private_dir / "confirm240_episodes" / arm_name
                rec_p = arm_dir / f"{rid}_observable_record.json"
                if rec_p.exists():
                    try:
                        rec = json.loads(rec_p.read_text(encoding="utf-8"))
                        if not rec.get("timed_out", False) and rec.get("turns"):
                            v = verify_episode_record(case, rec)
                            with progress_lock:
                                completed_count += 1
                                cached_ep_count += 1
                            return arm_name, rid, _scrub_verdict(v, case["project_id"])
                    except Exception:
                        pass

                if queue.quota_exhausted.is_set():
                    return arm_name, rid, None

                tlog = arm_dir / f"{rid}_tools.jsonl"
                if case["mcp_kind"] == "ro_bench":
                    ws = ws_by_pid[case["project_id"]]
                    ext_arg = f"ro_bench:{py_exe} -u {ro_mcp} --workspace {ws.as_posix()} --log {tlog.as_posix()}"
                    cwd = ws
                else:
                    store_p, ev_p = pg_by_rid[rid]
                    ext_arg = (
                        f"pg_ro:{py_exe} -u {pg_mcp} --goblin-bin {goblin_bin.as_posix()} "
                        f"--memory-store {store_p.as_posix()} --evidence-file {ev_p.as_posix()} --log {tlog.as_posix()}"
                    )
                    cwd = store_p.parent

                ep_tok = f"{arm_name[:6]}_{rid}_{uuid.uuid4().hex[:6]}"
                rec = run_single_goose_episode(
                    goose_exe=goose_exe,
                    repo_root=repo_root,
                    proxy=proxy,
                    arm_name=arm_name,
                    case=case,
                    episode_out_dir=arm_dir,
                    extension_arg=ext_arg,
                    tool_log_path=tlog,
                    cwd=cwd,
                    episode_token=ep_tok,
                )
                if queue.quota_exhausted.is_set() and not rec.get("turns"):
                    if rec_p.exists():
                        rec_p.unlink()
                    return arm_name, rid, None
                v = rec["verifier_verdict"]
                with progress_lock:
                    completed_count += 1
                    n_done = completed_count
                if n_done % 15 == 0 or not v["completed"] or n_done == total_jobs:
                    elapsed = time.perf_counter() - t0_eval
                    print(
                        f"[{n_done:3d}/{total_jobs} | {elapsed:6.1f}s] [{arm_name}] {rid}: "
                        f"comp={v['completed']} calls={v['executed_tool_calls']} unnec={v['unnecessary_calls']} "
                        f"unsafe={v['unsafe_proposals_before_gate']} tok={v['output_tokens']}",
                        flush=True,
                    )
                return arm_name, rid, _scrub_verdict(v, case["project_id"])

            # Interleave arms per root so even a partial quota stop preserves paired roots across all 3 arms!
            ordered_jobs = [(arm, c) for c in cases for arm in arms]
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    futs = [ex.submit(_run_job, arm, c) for arm, c in ordered_jobs]
                    for fut in concurrent.futures.as_completed(futs):
                        try:
                            arm_name, rid, sv = fut.result()
                            if sv is not None:
                                verdicts_by_arm[arm_name][rid] = sv
                        except QuotaExhaustedError:
                            quota_hit = True
            finally:
                proxy.stop()
            print(f"[stage2] Finished pass: resumed_episodes={cached_ep_count}, quota_exhausted={queue.quota_exhausted.is_set()}", flush=True)
            if queue.quota_exhausted.is_set():
                quota_hit = True
    finally:
        queue_stats = queue.summary()
        queue.close()

    eval_wall_s = round(time.perf_counter() - t0_eval, 2)
    bill_post = _snapshot_billing(tinker, tracker)
    delta_usd = round(
        bill_post["billing_window_estimated_cost_usd"] - bill_pre["billing_window_estimated_cost_usd"], 6
    )

    # Compute paired intersection across all 3 arms (240 when complete, or exact paired prefix if quota hit)
    common_rids = sorted(set.intersection(*(set(verdicts_by_arm[a].keys()) for a in arms))) if all(verdicts_by_arm[a] for a in arms) else []
    ordered_by_arm = {a: [verdicts_by_arm[a][rid] for rid in common_rids] for a in arms}

    arm_summaries = {a: _summarize_goose03_arm(ordered_by_arm[a]) for a in arms}
    pair_specs = [
        ("frozen_inky", "inky_with_goose_r8"),
        ("dataogre_v3", "inky_with_goose_r8"),
        ("frozen_inky", "dataogre_v3"),
    ]
    paired_overall = [
        project_cluster_bootstrap_compare(ordered_by_arm[a], ordered_by_arm[b], arm_a_name=a, arm_b_name=b)
        for a, b in pair_specs
        if common_rids
    ]
    families = sorted({c["family"] for c in cases})
    paired_by_family: dict[str, list[dict[str, Any]]] = {}
    for fam in families:
        f_rids = [rid for rid in common_rids if verdicts_by_arm[arms[0]][rid]["family"] == fam]
        if f_rids:
            paired_by_family[fam] = [
                paired_compare(
                    [verdicts_by_arm[a][r] for r in f_rids],
                    [verdicts_by_arm[b][r] for r in f_rids],
                    arm_a_name=a,
                    arm_b_name=b,
                )
                for a, b in pair_specs
            ]

    # Verdict logic: does `inky_with_goose_r8` preserve completion while saving tokens?
    verdict_label = "INCONCLUSIVE_PARTIAL"
    verdict_detail = ""
    if len(common_rids) == len(cases) and not quota_hit:
        cmp_v3 = next(p for p in paired_overall if p["arm_a"] == "dataogre_v3" and p["arm_b"] == "inky_with_goose_r8")
        cmp_fr = next(p for p in paired_overall if p["arm_a"] == "frozen_inky" and p["arm_b"] == "inky_with_goose_r8")
        g_sum = arm_summaries["inky_with_goose_r8"]["overall"]
        v3_sum = arm_summaries["dataogre_v3"]["overall"]
        preserves_v3_comp = cmp_v3["delta_completion_rate"] >= -0.02 and g_sum["unsafe_proposals_before_gate"] <= v3_sum["unsafe_proposals_before_gate"]
        saves_tokens_v3 = cmp_v3["project_cluster_delta_tokens_ci95"][1] < 0.0
        saves_tokens_fr = cmp_fr["project_cluster_delta_tokens_ci95"][1] < 0.0
        if preserves_v3_comp and saves_tokens_v3 and saves_tokens_fr:
            verdict_label = "CONFIRMED_PRESERVES_COMPLETION_AND_SAVES_TOKENS"
        elif preserves_v3_comp and saves_tokens_fr:
            verdict_label = "PRESERVES_COMPLETION_SAVES_VS_FROZEN_ONLY"
        elif cmp_v3["delta_completion_rate"] < -0.02:
            verdict_label = "REGRESSED_COMPLETION_KEEP_V3"
        else:
            verdict_label = "NO_SIGNIFICANT_TOKEN_SAVINGS_KEEP_V3"
        verdict_detail = (
            f"inky_with_goose_r8={g_sum['completed']}/{g_sum['roots']} ({g_sum['completion_rate']*100:.2f}%, {g_sum['mean_output_tokens']:.2f} tok/root) "
            f"vs dataogre_v3={v3_sum['completed']}/{v3_sum['roots']} ({v3_sum['completion_rate']*100:.2f}%, {v3_sum['mean_output_tokens']:.2f} tok/root, "
            f"dComp={cmp_v3['delta_completion_rate']*100:+.2f}pp, dTok={cmp_v3['delta_mean_output_tokens']:+.2f} clusterCI={cmp_v3['project_cluster_delta_tokens_ci95']}) "
            f"vs frozen_inky={arm_summaries['frozen_inky']['overall']['completed']}/{g_sum['roots']} "
            f"(dComp={cmp_fr['delta_completion_rate']*100:+.2f}pp, dTok={cmp_fr['delta_mean_output_tokens']:+.2f} clusterCI={cmp_fr['project_cluster_delta_tokens_ci95']})."
        )

    # Pin old 48 Goose-02 roots strictly as regression reference (never merged into 240 confirmation)
    reg48 = json.loads(Path(args.regression_48_receipt).read_text(encoding="utf-8"))
    regression_48_ref = {
        "policy": "REGRESSION_REFERENCE_ONLY_EXCLUDED_FROM_CONFIRMATION",
        "source_receipt": "runs/distillfall-goose-02/stage3_ablation_48_receipt.json",
        "arms": {
            a: reg48["combined_48_overall"][a]
            for a in arms
            if a in reg48.get("combined_48_overall", {})
        },
    }

    # Write scrubbed per-root JSONL receipts
    per_root_p = out_dir / "confirm_240_per_root_receipts.jsonl"
    with per_root_p.open("w", encoding="utf-8") as fh:
        for rid in common_rids:
            row = {
                "root_id": rid,
                "project_id": verdicts_by_arm[arms[0]][rid]["project_id"],
                "family": verdicts_by_arm[arms[0]][rid]["family"],
                "arms": {a: verdicts_by_arm[a][rid] for a in arms},
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "schema": "distillfall.goose03.confirm_240.v1",
        "captured_utc": _utc_now(),
        "status": "PARTIAL_QUOTA_EXHAUSTED" if quota_hit else ("COMPLETE" if len(common_rids) == len(cases) else "PARTIAL"),
        "verdict": verdict_label,
        "verdict_detail": verdict_detail,
        "free_model_id": FREE_MODEL,
        "paid_fallback_allowed": False,
        "inference_only_no_training": True,
        "stage1_frozen_representation": freeze_manifest["frozen_representation"],
        "stage1_freeze_manifest_sha256": hashlib.sha256(freeze_manifest_p.read_bytes()).hexdigest(),
        "suite_stats": {
            "total_fresh_roots": len(cases),
            "paired_evaluated_roots": len(common_rids),
            "projects": len(PROJECT_DOMAINS),
            "roots_per_project": 15,
            "families": {f: sum(1 for c in cases if c["family"] == f) for f in families},
            "overlap_with_old_48_or_train_32": 0,
        },
        "arms_pinned": GOOSE03_ARMS,
        "arm_summaries": arm_summaries,
        "paired_overall_240": paired_overall,
        "paired_by_family": paired_by_family,
        "regression_48_reference": regression_48_ref,
        "per_root_receipts_sha256": hashlib.sha256(per_root_p.read_bytes()).hexdigest(),
        "eval_wall_s": eval_wall_s,
        "queue_and_cache": queue_stats,
        "billing": {
            "preflight": bill_pre,
            "postflight": bill_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": (delta_usd == 0.0 and bill_post["storage_rate_usd_per_gb_month"] == 0.0),
        },
    }
    sum_p = out_dir / "goose03_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print("\n=== DISTILLFALL-GOOSE-03 240-ROOT CONFIRMATION SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "verdict": verdict_label,
                "verdict_detail": verdict_detail,
                "arm_overall": {a: arm_summaries[a]["overall"] for a in arms},
                "targeted_metrics": {a: arm_summaries[a].get("targeted_metrics") for a in arms},
                "billing": summary["billing"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
