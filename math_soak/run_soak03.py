"""INKY-MATH-SOAK-03 Process-Isolated Orchestrator:
Verified Long Native Traces (Arm S1) vs Exact Length-Matched Non-Multistep Control (Arm S2),
both retaining the 40% Arm B formal anchor & 15% train MCQ anchor, starting from `arm_b_100k`,
with frozen-base SBC-01 non-compensatory comparison at EVERY checkpoint.

Run stages in isolated Python processes to prevent Tinker SDK heartbeat leaks:
  --stage train_s1              : Train Arm S1 (50K -> 100K) & eval Dev vs frozen_inky_base
  --stage train_s2              : Train Arm S2 (50K -> 100K) & eval Dev vs frozen_inky_base
  --stage select_and_save_winner: Non-compensatory Dev selection vs frozen + persist 1 durable URI
  --stage eval_other_inmem      : Eval opposing best arm in-memory on Sealed v2 reg + Fresh Sealed v3
  --stage eval_final_sealed     : Fresh ServiceClient smoke-load + Sealed v2 reg + Fresh Sealed v3 + summary
"""

from __future__ import annotations

import argparse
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
    _load_encoded_train_slice,
    _pick_better_admissible,
    _sample_suite,
    _snapshot_storage_and_billing,
    _train_slice_on_client,
    _utc_now,
)
from math_soak.run_soak02 import PARENT_100K_URI


def _retrain_exact_soak03_candidate(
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
    """Deterministically recreate a specific SOAK-03 candidate (60K or 120K) on an isolated session."""
    svc = tinker_mod.ServiceClient()
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240),
        label=f"repro_{arm_key}_{rung}_client",
    )
    rungs_to_run = [("60k", 25, 8.0e-5, 3.0e-5, 3)]
    if rung == "120k":
        rungs_to_run.append(("120k", 25, 3.0e-5, 8.0e-6, 0))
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


def _eval_and_save(
    suite_tag: str,
    suite_items: list[dict[str, Any]],
    arm_label: str,
    client,
    ttypes,
    tok,
    cache: LocalEvalCache,
    eos_stops: list[int],
    out_dir: Path,
    tracker: ThrottleTracker,
    concurrency: int,
    lean_workers: int,
    lean_timeout_s: int,
    max_tokens: int,
    seed: int,
    use_cache: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"  [{suite_tag.upper()}] Sampling & CPU Lean 4 kernel-checking {arm_label} ({len(suite_items)} items, lean_workers={lean_workers}, timeout={lean_timeout_s}s)...", flush=True)
    resps = _sample_suite(
        client, ttypes, tok, suite_items,
        arm_tag=f"soak03_{suite_tag}_{arm_label}_s{seed}", cache=cache, eos_stops=eos_stops,
        concurrency=concurrency, tracker=tracker, seed=seed, max_tokens=max_tokens, use_cache=use_cache,
    )
    recs, sm = score_suite_responses(suite_items, resps, lean_workers=lean_workers, lean_timeout_s=lean_timeout_s)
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


def _train_arm_dev_ladder(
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
    lean_timeout_s: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Train one arm across 60K -> 120K in an isolated process, comparing vs frozen_inky_base at every rung."""
    if arm_key == "arm_s1_native_long" and not (out_dir / "pre_billing_snapshot.json").exists():
        b_pre = _snapshot_storage_and_billing(tinker_mod, tracker)
        (out_dir / "pre_billing_snapshot.json").write_text(json.dumps(b_pre, indent=2), encoding="utf-8")
        print(f"[SOAK03] Pre-run billing & storage: {json.dumps(b_pre)}", flush=True)

    print(f"\n================ SOAK-03 ARM: {arm_key} (from parent arm_b_100k) ================", flush=True)
    svc = tinker_mod.ServiceClient()
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240),
        label=f"resume_{arm_key}_from_100k",
    )

    rungs_spec = [
        ("60k", 60_000, 25, 8.0e-5, 3.0e-5, 3),
        ("120k", 120_000, 25, 3.0e-5, 8.0e-6, 0),
    ]
    cursor = 0
    gstep = 0
    cum_sup = 0
    snap: dict[str, Any] = {}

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

        samp = _get_inmem_sampler(trainer, tracker, f"inmem_{arm_key}_{rtag}")
        sm = _eval_and_save(
            "dev", dev_suite, f"{arm_key}_{rtag}", samp, ttypes, tok, cache, eos_stops,
            out_dir, tracker, concurrency, lean_workers, lean_timeout_s, max_tokens, seed, False,
        )
        cmp_frozen = compare_arms_ugcs_sbc(sm, frozen_dev_sum, seed=seed + r_idx * 23)
        cmp_parent = compare_arms_ugcs_sbc(sm, parent_dev_sum, seed=seed + r_idx * 23 + 1)
        gf = cmp_frozen["sbc_non_compensatory_gates"]
        gp = cmp_parent["sbc_non_compensatory_gates"]
        print(
            f"  [DEV {arm_key}_{rtag} vs FROZEN] SBC_ADMISSIBLE={gf['admissible']} failed={gf['failed_gates']} "
            f"deltas={gf['axis_deltas_vs_base']} | vs PARENT admissible={gp['admissible']}",
            flush=True,
        )
        snap[f"{arm_key}_{rtag}"] = {
            "arm": arm_key,
            "rung": rtag,
            "stage2_supervised_tokens": cum_sup,
            "train_receipt": {k: v for k, v in t_rec.items() if k != "step_logs"},
            "dev_summary": _compact_summary_for_json(sm),
            "vs_frozen": cmp_frozen,
            "vs_parent_100k": cmp_parent,
        }
        (out_dir / f"dev_snapshot_{arm_key}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    return snap


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Process-isolated INKY-MATH-SOAK-03 orchestrator")
    ap.add_argument(
        "--stage",
        choices=["train_s1", "train_s2", "select_and_save_winner", "eval_other_inmem", "eval_final_sealed"],
        required=True,
    )
    ap.add_argument(
        "--v1-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument("--v1-run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-01")
    ap.add_argument(
        "--v2-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK02_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_02_corpus"))),
    )
    ap.add_argument("--v2-run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-02")
    ap.add_argument(
        "--v3-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK03_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_03_corpus"))),
    )
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-03")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--parent-uri", type=str, default=PARENT_100K_URI)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--lean-workers", type=int, default=2)
    ap.add_argument("--lean-timeout-s", type=int, default=90)
    ap.add_argument("--max-tokens", type=int, default=960)
    ap.add_argument("--seed", type=int, default=20270102)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = args.v3_corpus_root / "train_packs"

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(args.v3_corpus_root / "tinker_eval_cache_soak03.sqlite")

    dev_suite = [json.loads(l) for l in (args.v1_corpus_root / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v1_run_dir / "dev_frozen_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    parent_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v1_run_dir / "dev_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])

    if args.stage == "train_s1":
        _train_arm_dev_ladder(
            tinker, ttypes, tok, packs_dir, dev_suite, frozen_dev_sum, parent_dev_sum,
            arm_key="arm_s1_native_long", pack_prefix="arm_s1_native_long",
            parent_uri=args.parent_uri, cache=cache, eos_stops=eos_stops, out_dir=out_dir,
            tracker=tracker, concurrency=args.concurrency, lean_workers=args.lean_workers,
            lean_timeout_s=args.lean_timeout_s, max_tokens=args.max_tokens, seed=args.seed,
        )
        cache.close()
        return 0

    if args.stage == "train_s2":
        _train_arm_dev_ladder(
            tinker, ttypes, tok, packs_dir, dev_suite, frozen_dev_sum, parent_dev_sum,
            arm_key="arm_s2_length_matched_ctrl", pack_prefix="arm_s2_length_matched_ctrl",
            parent_uri=args.parent_uri, cache=cache, eos_stops=eos_stops, out_dir=out_dir,
            tracker=tracker, concurrency=args.concurrency, lean_workers=args.lean_workers,
            lean_timeout_s=args.lean_timeout_s, max_tokens=args.max_tokens, seed=args.seed + 100,
        )
        cache.close()
        return 0

    # Load Dev snapshots for selection
    dev_s1 = json.loads((out_dir / "dev_snapshot_arm_s1_native_long.json").read_text(encoding="utf-8"))
    dev_s2 = json.loads((out_dir / "dev_snapshot_arm_s2_length_matched_ctrl.json").read_text(encoding="utf-8"))
    all_dev = {**dev_s1, **dev_s2}

    def _pick_best(pool: dict[str, Any]) -> str:
        best: str | None = None
        for cid, info in pool.items():
            sm = info["dev_summary"]
            gt = info["vs_frozen"]["sbc_non_compensatory_gates"]
            if best is None:
                best = cid
            else:
                prev = pool[best]
                best = _pick_better_admissible(best, prev["dev_summary"], prev["vs_frozen"]["sbc_non_compensatory_gates"], cid, sm, gt)
        assert best is not None
        return best

    best_s1 = _pick_best(dev_s1)
    best_s2 = _pick_best(dev_s2)
    best_overall = _pick_best(all_dev)
    other_best = best_s2 if best_overall.startswith("arm_s1") else best_s1

    if args.stage == "select_and_save_winner":
        print(f"[STAGE 3] Dev non-compensatory selection vs FROZEN: best_overall={best_overall} (best_s1={best_s1}, best_s2={best_s2})", flush=True)
        win_info = all_dev[best_overall]
        win_prefix = "arm_s1_native_long" if win_info["arm"] == "arm_s1_native_long" else "arm_s2_length_matched_ctrl"
        svc_w, trainer_w, repro_rec = _retrain_exact_soak03_candidate(
            tinker, ttypes, tok, packs_dir,
            arm_key=win_info["arm"], pack_prefix=win_prefix, rung=win_info["rung"],
            parent_uri=args.parent_uri, tracker=tracker,
        )
        st_mid = _snapshot_storage_and_billing(tinker, tracker)
        assert st_mid["storage_gb_decimal"] < 99.0, f"Storage headroom too low: {st_mid}"
        ckpt_name = f"inky-math-soak-03-winner-{best_overall}-r16-s{args.seed}"
        sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_soak03_winner")
        uri = str(sr.path)
        meta = {
            "best_overall": best_overall,
            "other_best": other_best,
            "best_s1": best_s1,
            "best_s2": best_s2,
            "durable_winning_sampler_uri": uri,
            "reproduction_receipt": repro_rec,
            "saved_at_utc": _utc_now(),
        }
        (out_dir / "winner_selection_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[STAGE 3] Persisted durable winning sampler URI: {uri}", flush=True)
        cache.close()
        return 0

    sealed_v2_suite = [json.loads(l) for l in (args.v2_corpus_root / "sealed_eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_v3_suite = [json.loads(l) for l in (args.v3_corpus_root / "sealed_eval_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage == "eval_other_inmem":
        sel = json.loads((out_dir / "winner_selection_receipt.json").read_text(encoding="utf-8"))
        ob = sel["other_best"]
        ob_info = all_dev[ob]
        ob_prefix = "arm_s1_native_long" if ob_info["arm"] == "arm_s1_native_long" else "arm_s2_length_matched_ctrl"
        print(f"[STAGE 4] Recreating opposing best arm {ob} for in-memory Sealed v2 reg + Fresh Sealed v3 eval (0 extra storage)...", flush=True)
        svc_c, trainer_c, repro_rec = _retrain_exact_soak03_candidate(
            tinker, ttypes, tok, packs_dir,
            arm_key=ob_info["arm"], pack_prefix=ob_prefix, rung=ob_info["rung"],
            parent_uri=args.parent_uri, tracker=tracker,
        )
        samp_c = _get_inmem_sampler(trainer_c, tracker, f"inmem_sealed_{ob}")
        _eval_and_save("sealed_v2_reg", sealed_v2_suite, ob, samp_c, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, args.max_tokens, args.seed, False)
        _eval_and_save("sealed_v3", sealed_v3_suite, ob, samp_c, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, args.max_tokens, args.seed, False)
        (out_dir / "other_arm_repro_receipt.json").write_text(json.dumps({"arm_id": ob, "reproduction_receipt": repro_rec}, indent=2), encoding="utf-8")
        print(f"[STAGE 4] Completed in-memory Sealed v2 reg + Fresh Sealed v3 for {ob}.", flush=True)
        cache.close()
        return 0

    # Stage 5: Fresh ServiceClient (0 TrainingClients) smoke-load + Sealed v2 reg + One-Shot Fresh Sealed v3 + Summary!
    print("[STAGE 5] Fresh ServiceClient smoke-load + Sealed v2 reg + One-Shot Fresh Sealed v3 confirmation...", flush=True)
    sel = json.loads((out_dir / "winner_selection_receipt.json").read_text(encoding="utf-8"))
    other_meta = json.loads((out_dir / "other_arm_repro_receipt.json").read_text(encoding="utf-8"))
    best_overall = sel["best_overall"]
    other_best = sel["other_best"]
    winning_uri = sel["durable_winning_sampler_uri"]

    fresh_svc = tinker.ServiceClient()
    winner_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=winning_uri).result(timeout=180), label="smoke_load_soak03_winner")
    smoke_prompt = (
        "Let A = [[1/2, -1], [1/3, 2/3]] and B = [[2, 1/2], [-1, 1/2]]. "
        "Compute the exact squared Frobenius norm ||A (x) B||_F^2 = ||A||_F^2 * ||B||_F^2 as a reduced fraction. "
        "End with `FINAL_ANSWER: <exact value>`."
    )
    # Exact check: ||A||^2 = 1/4 + 1 + 1/9 + 4/9 = 5/4 + 5/9 = 65/36; ||B||^2 = 4 + 1/4 + 1 + 1/4 = 11/2; product = 715/72
    smoke_pids = _encode_eval_prompt(tok, "smoke_s03", smoke_prompt, effort=0.0)
    smoke_resp = tracker.call(
        lambda: winner_fresh.sample(
            prompt=ttypes.ModelInput.from_ints(smoke_pids),
            num_samples=1,
            sampling_params=ttypes.SamplingParams(max_tokens=960, temperature=0.0, seed=args.seed, stop=eos_stops),
        ).result(timeout=120),
        label="smoke_sample_soak03_winner",
    )
    smoke_toks = list(smoke_resp.sequences[0].tokens)
    smoke_txt, _ = _extract_visible_text(tok.decode(smoke_toks, skip_special_tokens=False))
    smoke_ok = ("715/72" in smoke_txt)
    print(f"[STAGE 5] Fresh ServiceClient 8-step Kronecker smoke-load (gold=715/72): ok={smoke_ok} tok={len(smoke_toks)} tail={smoke_txt[-160:]!r}", flush=True)

    frozen_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label="load_frozen_v3")
    parent_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=args.parent_uri).result(timeout=180), label="load_parent_v3")

    # Sealed v2 regression (reuse saved soak-02 frozen, parent, and soak02_arm_r1_anchored_50k receipts!)
    v2_sums: dict[str, dict[str, Any]] = {
        "frozen_inky_base": summarize_saved_receipts(sealed_v2_suite, [json.loads(l) for l in (args.v2_run_dir / "sealed_v2_frozen_inky_base_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
        "parent_arm_b_100k": summarize_saved_receipts(sealed_v2_suite, [json.loads(l) for l in (args.v2_run_dir / "sealed_v2_parent_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
        "soak02_arm_r1_anchored_50k": summarize_saved_receipts(sealed_v2_suite, [json.loads(l) for l in (args.v2_run_dir / "sealed_v2_arm_r1_anchored_50k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
        other_best: summarize_saved_receipts(sealed_v2_suite, [json.loads(l) for l in (out_dir / f"sealed_v2_reg_{other_best}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
    }
    v2_sums[best_overall] = _eval_and_save("sealed_v2_reg", sealed_v2_suite, best_overall, winner_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, args.max_tokens, args.seed, False)

    # One-Shot Fresh Sealed Confirmation v3
    v3_sums: dict[str, dict[str, Any]] = {
        other_best: summarize_saved_receipts(sealed_v3_suite, [json.loads(l) for l in (out_dir / f"sealed_v3_{other_best}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
    }
    v3_sums["frozen_inky_base"] = _eval_and_save("sealed_v3", sealed_v3_suite, "frozen_inky_base", frozen_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, args.max_tokens, args.seed, True)
    v3_sums["parent_arm_b_100k"] = _eval_and_save("sealed_v3", sealed_v3_suite, "parent_arm_b_100k", parent_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, args.max_tokens, args.seed, False)
    v3_sums[best_overall] = _eval_and_save("sealed_v3", sealed_v3_suite, best_overall, winner_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, args.max_tokens, args.seed, False)

    # Identify exact S1 and S2 arm keys for direct multistep-vs-length-control contrast!
    s1_key = best_overall if best_overall.startswith("arm_s1") else other_best
    s2_key = other_best if best_overall.startswith("arm_s1") else best_overall

    v2_order = ["frozen_inky_base", "parent_arm_b_100k", "soak02_arm_r1_anchored_50k", s2_key, s1_key]
    v3_order = ["frozen_inky_base", "parent_arm_b_100k", s2_key, s1_key]

    v2_contrasts = {
        f"{s1_key}_vs_frozen": compare_arms_ugcs_sbc(v2_sums[s1_key], v2_sums["frozen_inky_base"], seed=args.seed + 701),
        f"{s2_key}_vs_frozen": compare_arms_ugcs_sbc(v2_sums[s2_key], v2_sums["frozen_inky_base"], seed=args.seed + 702),
        f"{s1_key}_vs_{s2_key}": compare_arms_ugcs_sbc(v2_sums[s1_key], v2_sums[s2_key], seed=args.seed + 703),
        f"{s1_key}_vs_parent_100k": compare_arms_ugcs_sbc(v2_sums[s1_key], v2_sums["parent_arm_b_100k"], seed=args.seed + 704),
        f"{s1_key}_vs_soak02_r1_50k": compare_arms_ugcs_sbc(v2_sums[s1_key], v2_sums["soak02_arm_r1_anchored_50k"], seed=args.seed + 705),
    }
    v3_contrasts = {
        "parent_arm_b_100k_vs_frozen": compare_arms_ugcs_sbc(v3_sums["parent_arm_b_100k"], v3_sums["frozen_inky_base"], seed=args.seed + 800),
        f"{s1_key}_vs_frozen": compare_arms_ugcs_sbc(v3_sums[s1_key], v3_sums["frozen_inky_base"], seed=args.seed + 801),
        f"{s2_key}_vs_frozen": compare_arms_ugcs_sbc(v3_sums[s2_key], v3_sums["frozen_inky_base"], seed=args.seed + 802),
        f"{s1_key}_vs_{s2_key}": compare_arms_ugcs_sbc(v3_sums[s1_key], v3_sums[s2_key], seed=args.seed + 803),
        f"{s1_key}_vs_parent_100k": compare_arms_ugcs_sbc(v3_sums[s1_key], v3_sums["parent_arm_b_100k"], seed=args.seed + 804),
        f"{s2_key}_vs_parent_100k": compare_arms_ugcs_sbc(v3_sums[s2_key], v3_sums["parent_arm_b_100k"], seed=args.seed + 805),
    }

    b_pre = json.loads((out_dir / "pre_billing_snapshot.json").read_text(encoding="utf-8"))
    b_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(float(b_end["billing_window_estimated_cost_usd"]) - float(b_pre["billing_window_estimated_cost_usd"]), 6)

    v3_gates_win = v3_contrasts[f"{best_overall}_vs_frozen"]["sbc_non_compensatory_gates"]
    v2_gates_win = v2_contrasts[f"{best_overall}_vs_frozen"]["sbc_non_compensatory_gates"]
    if v3_gates_win["admissible"] and v3_gates_win["strict_improvement_ge_2pp_on_any_axis"]:
        final_verdict = "PROMOTE_INDEPENDENT_MATH_R16_SOAK03" if v2_gates_win["admissible"] else "PROMOTE_CONDITIONAL_V3_PASS_V2_REGRESSION_NOTE"
    elif v3_gates_win["admissible"]:
        final_verdict = "ADMISSIBLE_HOLD_NO_STRICT_V3_LIFT"
    else:
        final_verdict = "KEEP_FROZEN_BASE_V3_SEALED_GATE_FAILED"

    summary = {
        "schema": "inky_math_soak_03.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "independent_from_mrmb": True,
        "parent_adapter_uri": args.parent_uri,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "dev_selected_winner": best_overall,
        "dev_selected_other_arm": other_best,
        "s1_selected_key": s1_key,
        "s2_selected_key": s2_key,
        "durable_winning_sampler_uri": winning_uri,
        "fresh_smoke_load_verified": smoke_ok,
        "fresh_smoke_load_tokens": len(smoke_toks),
        "fresh_smoke_load_output": smoke_txt,
        "reproduction_receipts": {
            best_overall: sel["reproduction_receipt"],
            other_best: other_meta["reproduction_receipt"],
        },
        "final_verdict": final_verdict,
        "billing_and_storage": {
            "pre": b_pre,
            "post": b_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "dev_baselines": {
            "frozen_inky_base": _compact_summary_for_json(frozen_dev_sum),
            "parent_arm_b_100k": _compact_summary_for_json(parent_dev_sum),
        },
        "dev_stage2_candidates": all_dev,
        "sealed_v2_regression_summaries": {k: _compact_summary_for_json(v2_sums[k]) for k in v2_order},
        "sealed_v2_regression_contrasts": v2_contrasts,
        "sealed_v3_confirmation_summaries": {k: _compact_summary_for_json(v3_sums[k]) for k in v3_order},
        "sealed_v3_confirmation_contrasts": v3_contrasts,
    }
    (out_dir / "soak03_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()
    print(
        f"\n[SOAK03] COMPLETE! Verdict={final_verdict} | Winner={best_overall} | "
        f"URI={winning_uri} | smoke_ok={smoke_ok} | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
