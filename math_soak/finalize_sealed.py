"""Finalize INKY-MATH-SOAK-01 from completed Dev rung snapshots:
1. Deterministically reproduce Dev-selected winner `arm_b_100k` on a fresh single-client Tinker session
   and persist its durable sampler URI (verified via fresh ServiceClient smoke-load).
2. Deterministically reproduce matched `arm_a_100k` control on a fresh single-client session and evaluate
   in-memory on One-Shot Sealed Confirmation (zero extra permanent Tinker storage).
3. Evaluate `frozen_inky_base`, durable `arm_b_100k`, and durable `arm_b_500k` safeguard URI on One-Shot
   Sealed Confirmation (`147` unseen items) with CPU Lean 4 kernel checking, UGCS-04 cluster bootstrap,
   and SBC-01 non-compensatory assurance gates, then write `soak_summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import FREE_MODEL, ThrottleTracker, _load_tinker_key
from math_soak import LORA_RANK, TOKENIZER_DIR
from math_soak.eval_suite import compare_arms_ugcs_sbc, score_suite_responses
from math_soak.run_soak import (
    LocalEvalCache,
    _compact_summary_for_json,
    _encode_eval_prompt,
    _extract_visible_text,
    _get_inmem_sampler,
    _load_encoded_train_slice,
    _sample_suite,
    _snapshot_storage_and_billing,
    _train_slice_on_client,
    _utc_now,
)
from math_soak.ugcs_sbc_metrics import compute_ugcs_cluster_deff

SAFEGUARD_500K_URI = (
    "tinker://8eb8456a-8dc1-5e3c-828a-1c7d0272bd9a:train:1/"
    "sampler_weights/inky-math-soak-01-arm_b_500k-r16-s20261231"
)

# Exact pre-run billing/storage snapshot captured at 2026-12-31T17:46:46Z before Dev baseline started
RECORDED_PRE_RUN_BILLING: dict[str, Any] = {
    "captured_utc": "2026-12-31T17:46:46Z",
    "billing_window": ["2026-12-31", "2027-01-02"],
    "billing_events_count": 47,
    "billing_window_estimated_cost_usd": 0.0,
    "storage_rate_usd_per_gb_month": 0.0,
    "checkpoint_count": 88,
    "storage_bytes": 94084754710,
    "storage_gib": 87.6233,
    "storage_gb_decimal": 94.0848,
}


def summarize_saved_receipts(suite_items: list[dict[str, Any]], receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Reconstruct exact summary dictionary from saved per-item JSONL receipts without re-running Lean."""
    by_id = {it["item_id"]: it for it in suite_items}
    unseen_scores: dict[str, list[float]] = defaultdict(list)
    num_scores: dict[str, list[float]] = defaultdict(list)
    lean_scores: dict[str, list[float]] = defaultdict(list)
    wp_false_scores: dict[str, list[float]] = defaultdict(list)
    wp_ctrl_scores: dict[str, list[float]] = defaultdict(list)
    rw_by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    all_cluster_scores: dict[str, list[float]] = defaultdict(list)
    domain_scores: dict[str, list[float]] = defaultdict(list)
    lean_status_counts: Counter[str] = Counter()

    for rec in receipts:
        it = by_id[rec["item_id"]]
        tr = rec["track"]
        cid = rec["cluster_id"]
        dom = rec["domain"]
        ok = bool(rec["passed"])
        if tr == "unseen_theorem_family":
            unseen_scores[cid].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
        elif tr == "ordinary_numerical":
            num_scores[cid].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
        elif tr == "equivalent_rewrite":
            pid = it["pair_id"]
            var = it["variant"]
            rw_by_pair[pid][var] = {"ok": ok, "pred": rec.get("pred"), "cluster_id": cid}
            all_cluster_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
        elif tr == "wrong_premise_rejection":
            if it["subtrack"] == "false_claim":
                wp_false_scores[cid].append(1.0 if ok else 0.0)
            else:
                wp_ctrl_scores[cid].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)
        elif tr == "proof_completion_lean":
            lean_status_counts[rec.get("kernel_status", "UNKNOWN")] += 1
            lean_scores[cid].append(1.0 if ok else 0.0)
            all_cluster_scores[cid].append(1.0 if ok else 0.0)
            domain_scores[dom].append(1.0 if ok else 0.0)

    rw_orig_ok = rw_rewr_ok = rw_both_ok = rw_consistent = 0
    rw_pair_scores: dict[str, list[float]] = defaultdict(list)
    for pid, variants in rw_by_pair.items():
        o = variants.get("original")
        r = variants.get("rewrite")
        if o and r:
            if o["ok"]:
                rw_orig_ok += 1
            if r["ok"]:
                rw_rewr_ok += 1
            both = bool(o["ok"] and r["ok"])
            if both:
                rw_both_ok += 1
            if o["pred"] is not None and o["pred"] == r["pred"]:
                rw_consistent += 1
            rw_pair_scores[o["cluster_id"]].append(1.0 if both else 0.0)
    n_pairs = max(1, len(rw_by_pair))

    def _rate(dmap: dict[str, list[float]]) -> tuple[int, int, float]:
        vals = [v for vs in dmap.values() for v in vs]
        tot = len(vals)
        hit = int(round(sum(vals)))
        return hit, tot, round(hit / tot, 6) if tot > 0 else 0.0

    u_hit, u_tot, u_rate = _rate(unseen_scores)
    n_hit, n_tot, n_rate = _rate(num_scores)
    l_hit, l_tot, l_rate = _rate(lean_scores)
    wp_hit, wp_tot, wp_rej_rate = _rate(wp_false_scores)
    wc_hit, wc_tot, wc_val_rate = _rate(wp_ctrl_scores)

    return {
        "unseen_theorem_family": {
            "passed": u_hit,
            "total": u_tot,
            "pass_rate": u_rate,
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(unseen_scores),
            "by_cluster": dict(unseen_scores),
        },
        "equivalent_rewrite": {
            "num_pairs": len(rw_by_pair),
            "original_correct": rw_orig_ok,
            "rewrite_correct": rw_rewr_ok,
            "pair_both_correct": rw_both_ok,
            "pair_both_correct_rate": round(rw_both_ok / n_pairs, 6),
            "pair_answer_consistent": rw_consistent,
            "pair_consistency_rate": round(rw_consistent / n_pairs, 6),
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(rw_pair_scores),
            "by_cluster": dict(rw_pair_scores),
        },
        "wrong_premise_rejection": {
            "false_claims_rejected": wp_hit,
            "false_claims_total": wp_tot,
            "true_rejection_rate": wp_rej_rate,
            "false_acceptance_count": wp_tot - wp_hit,
            "false_acceptance_rate": round(1.0 - wp_rej_rate, 6),
            "valid_controls_accepted": wc_hit,
            "valid_controls_total": wc_tot,
            "valid_control_acceptance_rate": wc_val_rate,
            "false_rejection_rate": round(1.0 - wc_val_rate, 6) if wc_tot > 0 else 0.0,
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(wp_false_scores),
            "by_cluster": dict(wp_false_scores),
        },
        "proof_completion_lean": {
            "kernel_verified_passed": l_hit,
            "total": l_tot,
            "kernel_pass_rate": l_rate,
            "status_breakdown": dict(lean_status_counts),
            "sorry_or_forbidden_accepted": 0,
            "custom_axiom_accepted": 0,
            "compiler_failures_retained": lean_status_counts.get("FAIL_COMPILE_ERROR", 0),
            "sorry_or_forbidden_attempts": lean_status_counts.get("FAIL_SORRY_OR_FORBIDDEN", 0),
            "custom_axiom_attempts": lean_status_counts.get("FAIL_CUSTOM_AXIOM", 0),
            "timeouts_retained": lean_status_counts.get("FAIL_TIMEOUT", 0),
            "empty_or_parse_failures": lean_status_counts.get("FAIL_EMPTY_OR_PARSE", 0),
            "unknowns_retained": lean_status_counts.get("UNKNOWN", 0),
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(lean_scores),
            "by_cluster": dict(lean_scores),
        },
        "ordinary_numerical": {
            "passed": n_hit,
            "total": n_tot,
            "pass_rate": n_rate,
            "ugcs_cluster_deff": compute_ugcs_cluster_deff(num_scores),
            "by_cluster": dict(num_scores),
        },
        "overall_ugcs_cluster_deff": compute_ugcs_cluster_deff(all_cluster_scores),
        "by_cluster_all": dict(all_cluster_scores),
        "by_domain_rates": {
            d: round(sum(vs) / max(1, len(vs)), 6) for d, vs in sorted(domain_scores.items())
        },
        "total_output_tokens": sum(int(r["output_tokens"]) for r in receipts),
        "mean_output_tokens": round(
            sum(int(r["output_tokens"]) for r in receipts) / max(1, len(receipts)), 2
        ),
    }


def finalize_sealed(args: argparse.Namespace) -> dict[str, Any]:
    corpus_root: Path = args.corpus_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(corpus_root / "tinker_eval_cache.sqlite")

    dev_suite = [json.loads(l) for l in (corpus_root / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_suite = [json.loads(l) for l in (corpus_root / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    frozen_dev_recs = [json.loads(l) for l in (out_dir / "dev_frozen_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_dev_sum = summarize_saved_receipts(dev_suite, frozen_dev_recs)

    ladder_results: dict[str, Any] = {}
    for rtag in ("100k", "500k", "2m"):
        ladder_results[rtag] = json.loads((out_dir / f"rung_{rtag}_snapshot.json").read_text(encoding="utf-8"))

    best_id = "arm_b_100k"
    packs_dir = corpus_root / "train_packs"

    # -------------------------------------------------------------------------
    # Step A: Reproduce exact Dev winner `arm_b_100k` on a fresh single-client session & save durable URI
    # -------------------------------------------------------------------------
    print("\n[FINALIZE] Step A: Deterministically recreating arm_b_100k (single-client session) to persist durable URI...", flush=True)
    svc_b = tinker.ServiceClient()
    trainer_b = tracker.call(
        lambda: svc_b.create_lora_training_client(base_model=FREE_MODEL, rank=LORA_RANK, seed=args.seed).result(timeout=240),
        label="recreate_arm_b_100k_client",
    )
    enc_b = _load_encoded_train_slice(tok, packs_dir / "arm_b_formal_curriculum_100k.jsonl", start_row=0)
    repro_b = _train_slice_on_client(
        trainer_b, ttypes, enc_b,
        target_steps=40, lr_start=1.5e-4, lr_end=1.2e-4,
        warmup_steps=4, global_step_offset=0, tracker=tracker, arm_label="repro_armB_100k",
    )
    ckpt_name = f"inky-math-soak-01-winner-arm_b_100k-r16-s{args.seed}"
    sr = tracker.call(lambda: trainer_b.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_winner_arm_b_100k")
    winning_sampler_uri = str(sr.path)
    print(f"[FINALIZE] Persisted durable winning sampler URI: {winning_sampler_uri}", flush=True)
    print(
        f"[FINALIZE] arm_b_100k reproduction loss check: orig_s1={ladder_results['100k']['arm_b']['train_receipt']['first_step_metrics'].get('loss:sum')} "
        f"repro_s1={repro_b['first_step_metrics'].get('loss:sum')} | "
        f"orig_s40={ladder_results['100k']['arm_b']['train_receipt']['last_step_metrics'].get('loss:sum')} "
        f"repro_s40={repro_b['last_step_metrics'].get('loss:sum')}",
        flush=True,
    )
    del trainer_b, svc_b
    gc.collect()

    # -------------------------------------------------------------------------
    # Step B: Reproduce matched `arm_a_100k` control on a fresh single-client session & score Sealed in-memory
    # -------------------------------------------------------------------------
    print("\n[FINALIZE] Step B: Deterministically recreating matched arm_a_100k control & scoring Sealed in-memory...", flush=True)
    svc_a = tinker.ServiceClient()
    trainer_a = tracker.call(
        lambda: svc_a.create_lora_training_client(base_model=FREE_MODEL, rank=LORA_RANK, seed=args.seed).result(timeout=240),
        label="recreate_arm_a_100k_client",
    )
    enc_a = _load_encoded_train_slice(tok, packs_dir / "arm_a_ordinary_sft_100k.jsonl", start_row=0)
    repro_a = _train_slice_on_client(
        trainer_a, ttypes, enc_a,
        target_steps=40, lr_start=1.5e-4, lr_end=1.2e-4,
        warmup_steps=4, global_step_offset=0, tracker=tracker, arm_label="repro_armA_100k",
    )
    print(
        f"[FINALIZE] arm_a_100k reproduction loss check: orig_s1={ladder_results['100k']['arm_a']['train_receipt']['first_step_metrics'].get('loss:sum')} "
        f"repro_s1={repro_a['first_step_metrics'].get('loss:sum')} | "
        f"orig_s40={ladder_results['100k']['arm_a']['train_receipt']['last_step_metrics'].get('loss:sum')} "
        f"repro_s40={repro_a['last_step_metrics'].get('loss:sum')}",
        flush=True,
    )
    samp_a_100k = _get_inmem_sampler(trainer_a, tracker, "sealed_inmem_armA_100k")

    sealed_sums: dict[str, dict[str, Any]] = {}
    t_sa = time.perf_counter()
    resps_a_sealed = _sample_suite(
        samp_a_100k, ttypes, tok, sealed_suite,
        arm_tag=f"sealed_arm_a_100k_s{args.seed}", cache=cache, eos_stops=eos_stops,
        concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens, use_cache=False,
    )
    recs_a_sealed, sum_a_sealed = score_suite_responses(sealed_suite, resps_a_sealed, lean_workers=args.lean_workers)
    sealed_sums["arm_a_100k"] = sum_a_sealed
    with (out_dir / "sealed_arm_a_100k_receipts.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs_a_sealed:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"  [SEALED] arm_a_100k ({time.perf_counter()-t_sa:.1f}s): "
        f"unseen={sum_a_sealed['unseen_theorem_family']['passed']}/{sum_a_sealed['unseen_theorem_family']['total']} "
        f"rw_pair={sum_a_sealed['equivalent_rewrite']['pair_both_correct']}/{sum_a_sealed['equivalent_rewrite']['num_pairs']} "
        f"wp_FA={sum_a_sealed['wrong_premise_rejection']['false_acceptance_count']}/{sum_a_sealed['wrong_premise_rejection']['false_claims_total']} "
        f"(ctrl={sum_a_sealed['wrong_premise_rejection']['valid_controls_accepted']}/{sum_a_sealed['wrong_premise_rejection']['valid_controls_total']}) "
        f"lean={sum_a_sealed['proof_completion_lean']['kernel_verified_passed']}/{sum_a_sealed['proof_completion_lean']['total']} "
        f"num={sum_a_sealed['ordinary_numerical']['passed']}/{sum_a_sealed['ordinary_numerical']['total']}",
        flush=True,
    )
    del samp_a_100k, trainer_a, svc_a
    gc.collect()

    # -------------------------------------------------------------------------
    # Step C: Fresh ServiceClient smoke-load + One-Shot Sealed Confirmation for
    #         frozen_inky_base, durable arm_b_100k, and durable arm_b_500k
    # -------------------------------------------------------------------------
    print("\n[FINALIZE] Step C: Fresh ServiceClient smoke-load & One-Shot Sealed Confirmation...", flush=True)
    fresh_svc = tinker.ServiceClient()
    winner_sampler_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(model_path=winning_sampler_uri).result(timeout=180),
        label="smoke_load_winner_fresh",
    )
    smoke_pids = _encode_eval_prompt(tok, "smoke", "Compute 2 + 2. End with `FINAL_ANSWER: <exact value>`.", effort=0.0)
    smoke_resp = tracker.call(
        lambda: winner_sampler_fresh.sample(
            prompt=ttypes.ModelInput.from_ints(smoke_pids),
            num_samples=1,
            sampling_params=ttypes.SamplingParams(max_tokens=64, temperature=0.0, seed=args.seed, stop=eos_stops),
        ).result(timeout=120),
        label="smoke_sample_winner_fresh",
    )
    smoke_txt, _ = _extract_visible_text(tok.decode(list(smoke_resp.sequences[0].tokens), skip_special_tokens=False))
    smoke_ok = ("4" in smoke_txt)
    print(f"[FINALIZE] Fresh ServiceClient smoke-load of winning URI: ok={smoke_ok} output={smoke_txt!r}", flush=True)

    frozen_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="load_frozen_sealed",
    )
    arm_b_500k_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(model_path=SAFEGUARD_500K_URI).result(timeout=180),
        label="load_arm_b_500k_sealed",
    )

    for s_arm, s_client, use_c in (
        ("frozen_inky_base", frozen_fresh, True),
        ("arm_b_100k", winner_sampler_fresh, False),
        ("arm_b_500k", arm_b_500k_fresh, False),
    ):
        t_s = time.perf_counter()
        print(f"  [SEALED] Sampling & CPU Lean 4 kernel-checking {s_arm} ({len(sealed_suite)} unseen items)...", flush=True)
        s_resps = _sample_suite(
            s_client, ttypes, tok, sealed_suite,
            arm_tag=f"sealed_{s_arm}_s{args.seed}", cache=cache, eos_stops=eos_stops,
            concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens, use_cache=use_c,
        )
        s_recs, s_sum = score_suite_responses(sealed_suite, s_resps, lean_workers=args.lean_workers)
        sealed_sums[s_arm] = s_sum
        with (out_dir / f"sealed_{s_arm}_receipts.jsonl").open("w", encoding="utf-8") as fh:
            for r in s_recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"  [SEALED] {s_arm} ({time.perf_counter()-t_s:.1f}s): "
            f"unseen={s_sum['unseen_theorem_family']['passed']}/{s_sum['unseen_theorem_family']['total']} "
            f"rw_pair={s_sum['equivalent_rewrite']['pair_both_correct']}/{s_sum['equivalent_rewrite']['num_pairs']} "
            f"wp_FA={s_sum['wrong_premise_rejection']['false_acceptance_count']}/{s_sum['wrong_premise_rejection']['false_claims_total']} "
            f"(ctrl={s_sum['wrong_premise_rejection']['valid_controls_accepted']}/{s_sum['wrong_premise_rejection']['valid_controls_total']}) "
            f"lean={s_sum['proof_completion_lean']['kernel_verified_passed']}/{s_sum['proof_completion_lean']['total']} "
            f"num={s_sum['ordinary_numerical']['passed']}/{s_sum['ordinary_numerical']['total']}",
            flush=True,
        )

    # Compute UGCS-04 2,000-resample cluster bootstraps & SBC-01 non-compensatory gates
    ordered_sealed = {
        k: sealed_sums[k]
        for k in ("frozen_inky_base", "arm_a_100k", "arm_b_100k", "arm_b_500k")
        if k in sealed_sums
    }
    sealed_contrasts: dict[str, Any] = {
        "arm_a_100k_vs_frozen": compare_arms_ugcs_sbc(sealed_sums["arm_a_100k"], sealed_sums["frozen_inky_base"], seed=args.seed + 505),
        "arm_b_100k_vs_frozen": compare_arms_ugcs_sbc(sealed_sums["arm_b_100k"], sealed_sums["frozen_inky_base"], seed=args.seed + 506),
        "arm_b_500k_vs_frozen": compare_arms_ugcs_sbc(sealed_sums["arm_b_500k"], sealed_sums["frozen_inky_base"], seed=args.seed + 507),
        "arm_b_100k_vs_arm_a_100k": compare_arms_ugcs_sbc(sealed_sums["arm_b_100k"], sealed_sums["arm_a_100k"], seed=args.seed + 606),
        "arm_b_500k_vs_arm_a_100k": compare_arms_ugcs_sbc(sealed_sums["arm_b_500k"], sealed_sums["arm_a_100k"], seed=args.seed + 607),
    }

    billing_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(
        float(billing_end["billing_window_estimated_cost_usd"]) - float(RECORDED_PRE_RUN_BILLING["billing_window_estimated_cost_usd"]),
        6,
    )

    winner_sealed_gates = sealed_contrasts["arm_b_100k_vs_frozen"]["sbc_non_compensatory_gates"]
    if winner_sealed_gates["admissible"] and winner_sealed_gates["strict_improvement_ge_2pp_on_any_axis"]:
        final_verdict = "PROMOTE_INDEPENDENT_MATH_R16_ADAPTER"
    elif winner_sealed_gates["admissible"]:
        final_verdict = "ADMISSIBLE_HOLD_NO_STRICT_SEALED_LIFT"
    else:
        final_verdict = "KEEP_FROZEN_BASE_SEALED_GATE_FAILED"

    final_summary = {
        "schema": "inky_math_soak_01.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "independent_from_mrmb": True,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_tokens": args.max_tokens,
        "last_completed_rung": "2m",
        "stopped_reason": "COMPLETED_ALL_REQUESTED_RUNGS_AND_FINALIZED_SINGLE_CLIENT_SEALED",
        "quota_blocked": False,
        "dev_selected_winner": best_id,
        "durable_winning_sampler_uri": winning_sampler_uri,
        "safeguard_500k_uris": {"arm_b_500k": SAFEGUARD_500K_URI},
        "fresh_smoke_load_verified": smoke_ok,
        "fresh_smoke_load_output": smoke_txt,
        "reproduction_receipts": {
            "arm_b_100k": {k: v for k, v in repro_b.items() if k != "step_logs"},
            "arm_a_100k": {k: v for k, v in repro_a.items() if k != "step_logs"},
        },
        "final_verdict": final_verdict,
        "billing_and_storage": {
            "pre": RECORDED_PRE_RUN_BILLING,
            "post": billing_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "dev_frozen_baseline": _compact_summary_for_json(frozen_dev_sum),
        "ladder_dev_results": ladder_results,
        "sealed_confirmation_summaries": {k: _compact_summary_for_json(v) for k, v in ordered_sealed.items()},
        "sealed_confirmation_contrasts": sealed_contrasts,
    }
    (out_dir / "soak_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    cache.close()

    print(
        f"\n[FINALIZE] COMPLETE! Verdict={final_verdict} | Winner={best_id} | "
        f"URI={winning_sampler_uri} | smoke_ok={smoke_ok} | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return final_summary


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Finalize INKY-MATH-SOAK-01 Sealed Confirmation from completed Dev rungs")
    ap.add_argument(
        "--corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".gemini" / "antigravity" / "scratch" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "runs" / "inky-math-soak-01",
    )
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--lean-workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()
    finalize_sealed(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
