"""INKY-MATH-SOAK-02 Orchestrator: Stage-2 Targeted Arithmetic Scratchpad & Answer-Format Repair Replay.

Starts directly from the persisted `arm_b_100k` r=16 Tinker :free adapter URI via
`ServiceClient.create_training_client_from_state(...)`, compares matched:
  - Arm R1 (`arm_r1_targeted_anchored`): 45% worked step-by-step rational arithmetic + 15% train MCQ
    format anchor + 40% train Lean proof-state / negative-example anchor
  - Arm R2 (`arm_r2_arith_format_only`): 75% worked step-by-step rational arithmetic + 25% train MCQ
    format anchor + 0% formal proof/negative anchor (causal ablation control)
across a `50K -> 100K` Stage-2 supervised-token ladder (one TrainingClient at a time, zero multi-client
contention, zero intermediate permanent storage), selects on Dev via SBC-01 non-compensatory gates,
persists ONE durable winning sampler URI with fresh ServiceClient smoke-load, and evaluates both:
  1. Historical `sealed_v1` regression (`147` items, apples-to-apples repair check vs `arm_b_100k`)
  2. One-Shot Fresh `sealed_v2` Confirmation (`~148` brand-new unseen items across 5 new subfamilies &
     unused `sealed_eval` Lean 4 proofs).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import FREE_MODEL, ThrottleTracker, _load_tinker_key
from math_soak import LORA_RANK, TOKENIZER_DIR
from math_soak.eval_suite import compare_arms_ugcs_sbc, score_suite_responses
from math_soak.finalize_sealed import summarize_saved_receipts
from math_soak.run_soak import (
    LocalEvalCache,
    _compact_summary_for_json,
    _encode_eval_prompt,
    _extract_visible_text,
    _get_inmem_sampler,
    _is_billing_or_quota_error,
    _load_encoded_train_slice,
    _pick_better_admissible,
    _sample_suite,
    _snapshot_storage_and_billing,
    _train_slice_on_client,
    _utc_now,
)

PARENT_100K_URI = (
    "tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/"
    "sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231"
)


def _train_single_arm_ladder_from_parent(
    tinker_mod,
    ttypes,
    tok,
    packs_dir: Path,
    dev_suite: list[dict[str, Any]],
    frozen_dev_sum: dict[str, Any],
    parent_dev_sum: dict[str, Any],
    *,
    arm_key: str,
    pack_prefix: str,
    parent_uri: str,
    cache: LocalEvalCache,
    eos_stops: list[int],
    out_dir: Path,
    tracker: ThrottleTracker,
    concurrency: int,
    lean_workers: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Train one Stage-2 arm across 50K -> 100K on an isolated single-client session and eval in-memory on Dev."""
    print(f"\n================ STAGE-2 ARM: {arm_key} (from parent arm_b_100k) ================", flush=True)
    svc = tinker_mod.ServiceClient()
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240),
        label=f"resume_{arm_key}_from_100k",
    )

    rungs_spec = [
        ("50k", 50_000, 25, 6.0e-5, 2.0e-5, 3),
        ("100k", 100_000, 25, 2.0e-5, 5.0e-6, 0),
    ]
    cursor = 0
    gstep = 0
    cum_sup = 0
    results: dict[str, Any] = {}

    for r_idx, (rtag, target_toks, slice_steps, lr_hi, lr_lo, warmup) in enumerate(rungs_spec):
        pack_path = packs_dir / f"{pack_prefix}_{rtag}.jsonl"
        rows_total = sum(1 for ln in pack_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        enc_slice = _load_encoded_train_slice(tok, pack_path, start_row=cursor)
        print(
            f"[{arm_key}_{rtag}] Slice rows={len(enc_slice)} ({sum(e['target_tokens'] for e in enc_slice):,} sup tok, +{slice_steps} steps)",
            flush=True,
        )
        t_rec = _train_slice_on_client(
            trainer, ttypes, enc_slice,
            target_steps=slice_steps, lr_start=lr_hi, lr_end=lr_lo,
            warmup_steps=warmup, global_step_offset=gstep, tracker=tracker, arm_label=f"{arm_key}_{rtag}",
        )
        cursor = rows_total
        gstep = t_rec["global_step_end"]
        cum_sup += t_rec["supervised_tokens_trained"]

        # In-memory Dev evaluation (0 bytes permanent storage!)
        samp = _get_inmem_sampler(trainer, tracker, f"inmem_{arm_key}_{rtag}")
        t_e0 = time.perf_counter()
        resps = _sample_suite(
            samp, ttypes, tok, dev_suite,
            arm_tag=f"soak02_dev_{arm_key}_{rtag}_s{seed}", cache=cache, eos_stops=eos_stops,
            concurrency=concurrency, tracker=tracker, seed=seed, max_tokens=max_tokens, use_cache=False,
        )
        recs, sm = score_suite_responses(dev_suite, resps, lean_workers=lean_workers)
        cmp_vs_frozen = compare_arms_ugcs_sbc(sm, frozen_dev_sum, seed=seed + r_idx * 19)
        cmp_vs_parent = compare_arms_ugcs_sbc(sm, parent_dev_sum, seed=seed + r_idx * 19 + 1)
        g = cmp_vs_frozen["sbc_non_compensatory_gates"]
        print(
            f"  [DEV {arm_key}_{rtag}] ({time.perf_counter()-t_e0:.1f}s) "
            f"unseen={sm['unseen_theorem_family']['passed']}/{sm['unseen_theorem_family']['total']} "
            f"rw_pair={sm['equivalent_rewrite']['pair_both_correct']}/{sm['equivalent_rewrite']['num_pairs']} "
            f"wp_FA={sm['wrong_premise_rejection']['false_acceptance_count']}/{sm['wrong_premise_rejection']['false_claims_total']} "
            f"(ctrl={sm['wrong_premise_rejection']['valid_controls_accepted']}/{sm['wrong_premise_rejection']['valid_controls_total']}) "
            f"lean={sm['proof_completion_lean']['kernel_verified_passed']}/{sm['proof_completion_lean']['total']} "
            f"(to={sm['proof_completion_lean']['timeouts_retained']} sorry={sm['proof_completion_lean']['sorry_or_forbidden_attempts']}) "
            f"num={sm['ordinary_numerical']['passed']}/{sm['ordinary_numerical']['total']} "
            f"mean_tok={sm['mean_output_tokens']} | SBC_ADMISSIBLE={g['admissible']} failed={g['failed_gates']}",
            flush=True,
        )
        with (out_dir / f"dev_{arm_key}_{rtag}_receipts.jsonl").open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        results[f"{arm_key}_{rtag}"] = {
            "arm": arm_key,
            "rung": rtag,
            "stage2_supervised_tokens": cum_sup,
            "train_receipt": {k: v for k, v in t_rec.items() if k != "step_logs"},
            "summary": sm,
            "vs_frozen": cmp_vs_frozen,
            "vs_parent_100k": cmp_vs_parent,
            "gates": g,
        }
        # Persist progressive snapshot
        snap = {
            k: {
                "arm": v["arm"],
                "rung": v["rung"],
                "stage2_supervised_tokens": v["stage2_supervised_tokens"],
                "train_receipt": v["train_receipt"],
                "dev_summary": _compact_summary_for_json(v["summary"]),
                "vs_frozen": v["vs_frozen"],
                "vs_parent_100k": v["vs_parent_100k"],
            }
            for k, v in results.items()
        }
        (out_dir / f"dev_snapshot_{arm_key}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    del trainer, svc
    gc.collect()
    return results


def _retrain_exact_candidate(
    tinker_mod,
    ttypes,
    tok,
    packs_dir: Path,
    *,
    arm_key: str,
    pack_prefix: str,
    rung: str,
    parent_uri: str,
    tracker: ThrottleTracker,
) -> tuple[Any, Any, dict[str, Any]]:
    """Deterministically recreate a specific Stage-2 candidate (50K or 100K) on a fresh single-client session."""
    svc = tinker_mod.ServiceClient()
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240),
        label=f"repro_{arm_key}_{rung}_client",
    )
    rungs_to_run = [("50k", 25, 6.0e-5, 2.0e-5, 3)]
    if rung == "100k":
        rungs_to_run.append(("100k", 25, 2.0e-5, 5.0e-6, 0))
    cursor = 0
    gstep = 0
    last_rec: dict[str, Any] = {}
    for rtag, slice_steps, lr_hi, lr_lo, warmup in rungs_to_run:
        pack_path = packs_dir / f"{pack_prefix}_{rtag}.jsonl"
        rows_total = sum(1 for ln in pack_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        enc_slice = _load_encoded_train_slice(tok, pack_path, start_row=cursor)
        last_rec = _train_slice_on_client(
            trainer, ttypes, enc_slice,
            target_steps=slice_steps, lr_start=lr_hi, lr_end=lr_lo,
            warmup_steps=warmup, global_step_offset=gstep, tracker=tracker, arm_label=f"repro_{arm_key}_{rtag}",
        )
        cursor = rows_total
        gstep = last_rec["global_step_end"]
    return svc, trainer, {k: v for k, v in last_rec.items() if k != "step_logs"}


def run_soak02(args: argparse.Namespace) -> dict[str, Any]:
    v1_corpus: Path = args.v1_corpus_root
    v1_run_dir: Path = args.v1_run_dir
    soak02_corpus: Path = args.soak02_corpus_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(soak02_corpus / "tinker_eval_cache_soak02.sqlite")

    dev_suite = [json.loads(l) for l in (v1_corpus / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_v1_suite = [json.loads(l) for l in (v1_corpus / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_v2_suite = [json.loads(l) for l in (soak02_corpus / "sealed_eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Reconstruct exact frozen & parent_100k baselines from saved soak-01 receipts (0 redundant API calls!)
    frozen_dev_sum = summarize_saved_receipts(
        dev_suite,
        [json.loads(l) for l in (v1_run_dir / "dev_frozen_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
    )
    parent_dev_sum = summarize_saved_receipts(
        dev_suite,
        [json.loads(l) for l in (v1_run_dir / "dev_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
    )
    frozen_v1_sum = summarize_saved_receipts(
        sealed_v1_suite,
        [json.loads(l) for l in (v1_run_dir / "sealed_frozen_inky_base_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
    )
    parent_v1_sum = summarize_saved_receipts(
        sealed_v1_suite,
        [json.loads(l) for l in (v1_run_dir / "sealed_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
    )

    billing_start = _snapshot_storage_and_billing(tinker, tracker)
    print(f"[SOAK02] Pre-run billing & storage: {json.dumps(billing_start)}", flush=True)

    packs_dir = soak02_corpus / "train_packs"

    # -------------------------------------------------------------------------
    # Step 1: Run Arm R1 (Targeted + Formal Anchor) then Arm R2 (No-Formal Control) sequentially on Dev
    # -------------------------------------------------------------------------
    r1_cands = _train_single_arm_ladder_from_parent(
        tinker, ttypes, tok, packs_dir, dev_suite, frozen_dev_sum, parent_dev_sum,
        arm_key="arm_r1_anchored", pack_prefix="arm_r1_targeted_anchored",
        parent_uri=args.parent_uri, cache=cache, eos_stops=eos_stops, out_dir=out_dir,
        tracker=tracker, concurrency=args.concurrency, lean_workers=args.lean_workers,
        max_tokens=args.max_tokens, seed=args.seed,
    )
    r2_cands = _train_single_arm_ladder_from_parent(
        tinker, ttypes, tok, packs_dir, dev_suite, frozen_dev_sum, parent_dev_sum,
        arm_key="arm_r2_no_formal_ctrl", pack_prefix="arm_r2_arith_format_only",
        parent_uri=args.parent_uri, cache=cache, eos_stops=eos_stops, out_dir=out_dir,
        tracker=tracker, concurrency=args.concurrency, lean_workers=args.lean_workers,
        max_tokens=args.max_tokens, seed=args.seed + 100,
    )

    all_cands = {**r1_cands, **r2_cands}

    def _pick_best_in(pool: dict[str, dict[str, Any]]) -> str:
        best: str | None = None
        for cid, info in pool.items():
            if best is None:
                best = cid
            else:
                prev = pool[best]
                best = _pick_better_admissible(best, prev["summary"], prev["gates"], cid, info["summary"], info["gates"])
        assert best is not None
        return best

    best_r1 = _pick_best_in(r1_cands)
    best_r2 = _pick_best_in(r2_cands)
    best_overall = _pick_best_in(all_cands)
    other_best = best_r2 if best_overall.startswith("arm_r1") else best_r1
    print(
        f"\n[SOAK02] Dev non-compensatory selection: best_overall={best_overall} "
        f"(best_r1={best_r1}, best_r2={best_r2})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Step 2: Persist ONE durable sampler URI for best_overall & fresh ServiceClient smoke-load
    # -------------------------------------------------------------------------
    win_info = all_cands[best_overall]
    win_prefix = "arm_r1_targeted_anchored" if win_info["arm"] == "arm_r1_anchored" else "arm_r2_arith_format_only"
    print(f"\n[SOAK02] Recreating Dev winner {best_overall} to persist single durable sampler URI...", flush=True)
    svc_w, trainer_w, repro_win_rec = _retrain_exact_candidate(
        tinker, ttypes, tok, packs_dir,
        arm_key=win_info["arm"], pack_prefix=win_prefix, rung=win_info["rung"],
        parent_uri=args.parent_uri, tracker=tracker,
    )
    st_mid = _snapshot_storage_and_billing(tinker, tracker)
    winning_sampler_uri: str | None = None
    if st_mid["storage_gb_decimal"] < 99.0:
        ckpt_name = f"inky-math-soak-02-winner-{best_overall}-r16-s{args.seed}"
        sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_soak02_winner")
        winning_sampler_uri = str(sr.path)
        print(f"[SOAK02] Persisted durable winning sampler URI: {winning_sampler_uri}", flush=True)
    else:
        raise RuntimeError(f"Storage headroom too low ({st_mid['storage_gb_decimal']} GB >= 99.0 GB) to persist durable URI safely.")
    del trainer_w, svc_w
    gc.collect()

    # -------------------------------------------------------------------------
    # Step 3: Evaluate matched opposing control arm (other_best) in-memory on v1 regression & v2 fresh sealed (0 extra storage!)
    # -------------------------------------------------------------------------
    ctrl_info = all_cands[other_best]
    ctrl_prefix = "arm_r1_targeted_anchored" if ctrl_info["arm"] == "arm_r1_anchored" else "arm_r2_arith_format_only"
    print(f"\n[SOAK02] Recreating matched control {other_best} for in-memory Sealed v1 + Fresh Sealed v2 evaluation...", flush=True)
    svc_c, trainer_c, repro_ctrl_rec = _retrain_exact_candidate(
        tinker, ttypes, tok, packs_dir,
        arm_key=ctrl_info["arm"], pack_prefix=ctrl_prefix, rung=ctrl_info["rung"],
        parent_uri=args.parent_uri, tracker=tracker,
    )
    samp_ctrl = _get_inmem_sampler(trainer_c, tracker, f"inmem_sealed_{other_best}")

    v1_sums: dict[str, dict[str, Any]] = {
        "frozen_inky_base": frozen_v1_sum,
        "parent_arm_b_100k": parent_v1_sum,
    }
    v2_sums: dict[str, dict[str, Any]] = {}

    def _eval_and_save(suite_tag: str, suite_items: list[dict[str, Any]], arm_label: str, client, use_c: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        print(f"  [{suite_tag.upper()}] Sampling & CPU Lean 4 kernel-checking {arm_label} ({len(suite_items)} items)...", flush=True)
        resps = _sample_suite(
            client, ttypes, tok, suite_items,
            arm_tag=f"soak02_{suite_tag}_{arm_label}_s{args.seed}", cache=cache, eos_stops=eos_stops,
            concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens, use_cache=use_c,
        )
        recs, sm = score_suite_responses(suite_items, resps, lean_workers=args.lean_workers)
        with (out_dir / f"{suite_tag}_{arm_label}_receipts.jsonl").open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"  [{suite_tag.upper()}] {arm_label} ({time.perf_counter()-t0:.1f}s): "
            f"unseen={sm['unseen_theorem_family']['passed']}/{sm['unseen_theorem_family']['total']} "
            f"rw_pair={sm['equivalent_rewrite']['pair_both_correct']}/{sm['equivalent_rewrite']['num_pairs']} "
            f"wp_FA={sm['wrong_premise_rejection']['false_acceptance_count']}/{sm['wrong_premise_rejection']['false_claims_total']} "
            f"(ctrl={sm['wrong_premise_rejection']['valid_controls_accepted']}/{sm['wrong_premise_rejection']['valid_controls_total']}) "
            f"lean={sm['proof_completion_lean']['kernel_verified_passed']}/{sm['proof_completion_lean']['total']} "
            f"(to={sm['proof_completion_lean']['timeouts_retained']} sorry={sm['proof_completion_lean']['sorry_or_forbidden_attempts']}) "
            f"num={sm['ordinary_numerical']['passed']}/{sm['ordinary_numerical']['total']} "
            f"mean_tok={sm['mean_output_tokens']}",
            flush=True,
        )
        return sm

    v1_sums[other_best] = _eval_and_save("sealed_v1_reg", sealed_v1_suite, other_best, samp_ctrl, False)
    v2_sums[other_best] = _eval_and_save("sealed_v2", sealed_v2_suite, other_best, samp_ctrl, False)
    del samp_ctrl, trainer_c, svc_c
    gc.collect()

    # -------------------------------------------------------------------------
    # Step 4: Fresh ServiceClient smoke-load + Sealed v1 regression + One-Shot Fresh Sealed v2 Confirmation
    # -------------------------------------------------------------------------
    print("\n[SOAK02] Fresh ServiceClient smoke-load & Sealed v1/v2 evaluation...", flush=True)
    fresh_svc = tinker.ServiceClient()
    winner_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(model_path=winning_sampler_uri).result(timeout=180),
        label="smoke_load_soak02_winner",
    )
    smoke_pids = _encode_eval_prompt(tok, "smoke", "Evaluate (2 * (1/4)) / (1 - 3/8) as an exact reduced fraction. End with `FINAL_ANSWER: <exact value>`.", effort=0.0)
    smoke_resp = tracker.call(
        lambda: winner_fresh.sample(
            prompt=ttypes.ModelInput.from_ints(smoke_pids),
            num_samples=1,
            sampling_params=ttypes.SamplingParams(max_tokens=256, temperature=0.0, seed=args.seed, stop=eos_stops),
        ).result(timeout=120),
        label="smoke_sample_soak02_winner",
    )
    smoke_txt, _ = _extract_visible_text(tok.decode(list(smoke_resp.sequences[0].tokens), skip_special_tokens=False))
    smoke_ok = ("4/5" in smoke_txt)
    print(f"[SOAK02] Fresh ServiceClient smoke-load (2*(1/4)/(1-3/8) == 4/5): ok={smoke_ok} output={smoke_txt!r}", flush=True)

    frozen_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="load_frozen_v2",
    )
    parent_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(model_path=args.parent_uri).result(timeout=180),
        label="load_parent_100k_v2",
    )

    # Historical Sealed v1 regression for winner
    v1_sums[best_overall] = _eval_and_save("sealed_v1_reg", sealed_v1_suite, best_overall, winner_fresh, False)

    # One-Shot Fresh Sealed Confirmation v2 for frozen_inky_base, parent_arm_b_100k, and winner
    v2_sums["frozen_inky_base"] = _eval_and_save("sealed_v2", sealed_v2_suite, "frozen_inky_base", frozen_fresh, True)
    v2_sums["parent_arm_b_100k"] = _eval_and_save("sealed_v2", sealed_v2_suite, "parent_arm_b_100k", parent_fresh, False)
    v2_sums[best_overall] = _eval_and_save("sealed_v2", sealed_v2_suite, best_overall, winner_fresh, False)

    # Compute UGCS-04 2,000-resample cluster bootstraps & SBC-01 non-compensatory gates
    v1_order = ["frozen_inky_base", "parent_arm_b_100k", other_best, best_overall]
    v2_order = ["frozen_inky_base", "parent_arm_b_100k", other_best, best_overall]

    v1_contrasts = {
        f"{best_overall}_vs_frozen": compare_arms_ugcs_sbc(v1_sums[best_overall], v1_sums["frozen_inky_base"], seed=args.seed + 701),
        f"{best_overall}_vs_parent_100k": compare_arms_ugcs_sbc(v1_sums[best_overall], v1_sums["parent_arm_b_100k"], seed=args.seed + 702),
        f"{other_best}_vs_frozen": compare_arms_ugcs_sbc(v1_sums[other_best], v1_sums["frozen_inky_base"], seed=args.seed + 703),
        f"{best_overall}_vs_{other_best}": compare_arms_ugcs_sbc(v1_sums[best_overall], v1_sums[other_best], seed=args.seed + 704),
    }
    v2_contrasts = {
        "parent_arm_b_100k_vs_frozen": compare_arms_ugcs_sbc(v2_sums["parent_arm_b_100k"], v2_sums["frozen_inky_base"], seed=args.seed + 800),
        f"{best_overall}_vs_frozen": compare_arms_ugcs_sbc(v2_sums[best_overall], v2_sums["frozen_inky_base"], seed=args.seed + 801),
        f"{best_overall}_vs_parent_100k": compare_arms_ugcs_sbc(v2_sums[best_overall], v2_sums["parent_arm_b_100k"], seed=args.seed + 802),
        f"{other_best}_vs_frozen": compare_arms_ugcs_sbc(v2_sums[other_best], v2_sums["frozen_inky_base"], seed=args.seed + 803),
        f"{best_overall}_vs_{other_best}": compare_arms_ugcs_sbc(v2_sums[best_overall], v2_sums[other_best], seed=args.seed + 804),
    }

    billing_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(
        float(billing_end["billing_window_estimated_cost_usd"]) - float(billing_start["billing_window_estimated_cost_usd"]),
        6,
    )

    v2_gates_win = v2_contrasts[f"{best_overall}_vs_frozen"]["sbc_non_compensatory_gates"]
    v1_gates_win = v1_contrasts[f"{best_overall}_vs_frozen"]["sbc_non_compensatory_gates"]
    if v2_gates_win["admissible"] and v2_gates_win["strict_improvement_ge_2pp_on_any_axis"]:
        if v1_gates_win["admissible"]:
            final_verdict = "PROMOTE_INDEPENDENT_MATH_R16_SOAK02"
        else:
            final_verdict = "PROMOTE_CONDITIONAL_V2_PASS_V1_REGRESSION_NOTE"
    elif v2_gates_win["admissible"]:
        final_verdict = "ADMISSIBLE_HOLD_NO_STRICT_V2_LIFT"
    else:
        final_verdict = "KEEP_FROZEN_BASE_V2_SEALED_GATE_FAILED"

    dev_compact = {
        cid: {
            "arm": info["arm"],
            "rung": info["rung"],
            "stage2_supervised_tokens": info["stage2_supervised_tokens"],
            "train_receipt": info["train_receipt"],
            "dev_summary": _compact_summary_for_json(info["summary"]),
            "vs_frozen": info["vs_frozen"],
            "vs_parent_100k": info["vs_parent_100k"],
        }
        for cid, info in all_cands.items()
    }

    summary = {
        "schema": "inky_math_soak_02.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "independent_from_mrmb": True,
        "parent_adapter_uri": args.parent_uri,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "dev_selected_winner": best_overall,
        "dev_selected_control": other_best,
        "durable_winning_sampler_uri": winning_sampler_uri,
        "fresh_smoke_load_verified": smoke_ok,
        "fresh_smoke_load_output": smoke_txt,
        "reproduction_receipts": {
            best_overall: repro_win_rec,
            other_best: repro_ctrl_rec,
        },
        "final_verdict": final_verdict,
        "billing_and_storage": {
            "pre": billing_start,
            "post": billing_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "dev_baselines": {
            "frozen_inky_base": _compact_summary_for_json(frozen_dev_sum),
            "parent_arm_b_100k": _compact_summary_for_json(parent_dev_sum),
        },
        "dev_stage2_candidates": dev_compact,
        "sealed_v1_regression_summaries": {k: _compact_summary_for_json(v1_sums[k]) for k in v1_order},
        "sealed_v1_regression_contrasts": v1_contrasts,
        "sealed_v2_confirmation_summaries": {k: _compact_summary_for_json(v2_sums[k]) for k in v2_order},
        "sealed_v2_confirmation_contrasts": v2_contrasts,
    }
    (out_dir / "soak02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()

    print(
        f"\n[SOAK02] COMPLETE! Verdict={final_verdict} | Winner={best_overall} | "
        f"URI={winning_sampler_uri} | smoke_ok={smoke_ok} | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return summary


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="INKY-MATH-SOAK-02 Stage-2 targeted replay from arm_b_100k")
    ap.add_argument(
        "--v1-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument("--v1-run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-01")
    ap.add_argument(
        "--soak02-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK02_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_02_corpus"))),
    )
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-02")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--parent-uri", type=str, default=PARENT_100K_URI)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--lean-workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20270101)
    args = ap.parse_args()
    run_soak02(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
