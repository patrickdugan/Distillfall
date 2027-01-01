"""Process-isolated finalizer for INKY-MATH-SOAK-02 (avoids Tinker SDK in-process session heartbeat leaks).

Run the 3 stages in separate Python processes so each TrainingClient exits cleanly before the next starts:
  1. --stage save_winner         : Recreate Dev winner `arm_r2_no_formal_ctrl_50k` (25 steps) & persist 1 durable URI.
  2. --stage eval_anchored_inmem : Recreate matched `arm_r1_anchored_50k` (25 steps) & eval in-memory on v1+v2.
  3. --stage eval_sealed_final   : Fresh ServiceClient (0 TrainingClients) smoke-load + eval frozen/parent/winner on v1+v2
                                   and write `runs/inky-math-soak-02/soak02_summary.json`.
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
    _sample_suite,
    _snapshot_storage_and_billing,
    _utc_now,
)
from math_soak.run_soak02 import PARENT_100K_URI, _retrain_exact_candidate

RECORDED_SOAK02_PRE_BILLING: dict[str, Any] = {
    "captured_utc": "2027-01-01T08:28:29Z",
    "billing_window": ["2026-12-31", "2027-01-02"],
    "billing_events_count": 187,
    "billing_window_estimated_cost_usd": 0.0,
    "storage_rate_usd_per_gb_month": 0.0,
    "checkpoint_count": 91,
    "storage_bytes": 96301123924,
    "storage_gib": 89.6874,
    "storage_gb_decimal": 96.3011,
}

BEST_OVERALL = "arm_r2_no_formal_ctrl_50k"
OTHER_BEST = "arm_r1_anchored_50k"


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
    max_tokens: int,
    seed: int,
    use_cache: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"  [{suite_tag.upper()}] Sampling & CPU Lean 4 kernel-checking {arm_label} ({len(suite_items)} items)...", flush=True)
    resps = _sample_suite(
        client, ttypes, tok, suite_items,
        arm_tag=f"soak02_{suite_tag}_{arm_label}_s{seed}", cache=cache, eos_stops=eos_stops,
        concurrency=concurrency, tracker=tracker, seed=seed, max_tokens=max_tokens, use_cache=use_cache,
    )
    recs, sm = score_suite_responses(suite_items, resps, lean_workers=lean_workers)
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


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Process-isolated finalizer for INKY-MATH-SOAK-02")
    ap.add_argument("--stage", choices=["save_winner", "eval_anchored_inmem", "eval_sealed_final"], required=True)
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

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = args.soak02_corpus_root / "train_packs"

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(args.soak02_corpus_root / "tinker_eval_cache_soak02.sqlite")

    if args.stage == "save_winner":
        print(f"[STAGE 1] Recreating Dev winner {BEST_OVERALL} in isolated process...", flush=True)
        svc_w, trainer_w, repro_rec = _retrain_exact_candidate(
            tinker, ttypes, tok, packs_dir,
            arm_key="arm_r2_no_formal_ctrl", pack_prefix="arm_r2_arith_format_only", rung="50k",
            parent_uri=args.parent_uri, tracker=tracker,
        )
        st_mid = _snapshot_storage_and_billing(tinker, tracker)
        assert st_mid["storage_gb_decimal"] < 99.0, f"Storage headroom too low: {st_mid}"
        ckpt_name = f"inky-math-soak-02-winner-{BEST_OVERALL}-r16-s{args.seed}"
        sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_soak02_winner")
        uri = str(sr.path)
        meta = {
            "winner_id": BEST_OVERALL,
            "durable_winning_sampler_uri": uri,
            "reproduction_receipt": repro_rec,
            "saved_at_utc": _utc_now(),
        }
        (out_dir / "winner_uri_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[STAGE 1] Saved durable winning sampler URI: {uri}", flush=True)
        cache.close()
        return 0

    sealed_v1_suite = [json.loads(l) for l in (args.v1_corpus_root / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_v2_suite = [json.loads(l) for l in (args.soak02_corpus_root / "sealed_eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage == "eval_anchored_inmem":
        print(f"[STAGE 2] Recreating matched anchored arm {OTHER_BEST} in isolated process (0 extra storage)...", flush=True)
        svc_c, trainer_c, repro_rec = _retrain_exact_candidate(
            tinker, ttypes, tok, packs_dir,
            arm_key="arm_r1_anchored", pack_prefix="arm_r1_targeted_anchored", rung="50k",
            parent_uri=args.parent_uri, tracker=tracker,
        )
        samp_c = _get_inmem_sampler(trainer_c, tracker, f"inmem_sealed_{OTHER_BEST}")
        _eval_and_save("sealed_v1_reg", sealed_v1_suite, OTHER_BEST, samp_c, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.max_tokens, args.seed, False)
        _eval_and_save("sealed_v2", sealed_v2_suite, OTHER_BEST, samp_c, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.max_tokens, args.seed, False)
        (out_dir / "anchored_repro_receipt.json").write_text(json.dumps({"arm_id": OTHER_BEST, "reproduction_receipt": repro_rec}, indent=2), encoding="utf-8")
        print(f"[STAGE 2] Completed in-memory Sealed v1 + Fresh Sealed v2 for {OTHER_BEST}.", flush=True)
        cache.close()
        return 0

    # Stage 3: Fresh ServiceClient (0 TrainingClients) smoke-load + Sealed v1/v2 + full summary!
    print("[STAGE 3] Fresh ServiceClient smoke-load + Sealed v1 regression + Fresh Sealed v2 confirmation...", flush=True)
    win_meta = json.loads((out_dir / "winner_uri_receipt.json").read_text(encoding="utf-8"))
    anch_meta = json.loads((out_dir / "anchored_repro_receipt.json").read_text(encoding="utf-8"))
    winning_sampler_uri = win_meta["durable_winning_sampler_uri"]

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
    print(f"[STAGE 3] Fresh ServiceClient smoke-load (2*(1/4)/(1-3/8) == 4/5): ok={smoke_ok} output={smoke_txt!r}", flush=True)

    frozen_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label="load_frozen_v2")
    parent_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=args.parent_uri).result(timeout=180), label="load_parent_100k_v2")

    dev_suite = [json.loads(l) for l in (args.v1_corpus_root / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v1_run_dir / "dev_frozen_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    parent_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v1_run_dir / "dev_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])

    v1_sums: dict[str, dict[str, Any]] = {
        "frozen_inky_base": summarize_saved_receipts(sealed_v1_suite, [json.loads(l) for l in (args.v1_run_dir / "sealed_frozen_inky_base_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
        "parent_arm_b_100k": summarize_saved_receipts(sealed_v1_suite, [json.loads(l) for l in (args.v1_run_dir / "sealed_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
        OTHER_BEST: summarize_saved_receipts(sealed_v1_suite, [json.loads(l) for l in (out_dir / f"sealed_v1_reg_{OTHER_BEST}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
    }
    v1_sums[BEST_OVERALL] = _eval_and_save("sealed_v1_reg", sealed_v1_suite, BEST_OVERALL, winner_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.max_tokens, args.seed, False)

    v2_sums: dict[str, dict[str, Any]] = {
        OTHER_BEST: summarize_saved_receipts(sealed_v2_suite, [json.loads(l) for l in (out_dir / f"sealed_v2_{OTHER_BEST}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]),
    }
    v2_sums["frozen_inky_base"] = _eval_and_save("sealed_v2", sealed_v2_suite, "frozen_inky_base", frozen_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.max_tokens, args.seed, True)
    v2_sums["parent_arm_b_100k"] = _eval_and_save("sealed_v2", sealed_v2_suite, "parent_arm_b_100k", parent_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.max_tokens, args.seed, False)
    v2_sums[BEST_OVERALL] = _eval_and_save("sealed_v2", sealed_v2_suite, BEST_OVERALL, winner_fresh, ttypes, tok, cache, eos_stops, out_dir, tracker, args.concurrency, args.lean_workers, args.max_tokens, args.seed, False)

    v1_order = ["frozen_inky_base", "parent_arm_b_100k", OTHER_BEST, BEST_OVERALL]
    v2_order = ["frozen_inky_base", "parent_arm_b_100k", OTHER_BEST, BEST_OVERALL]

    v1_contrasts = {
        f"{BEST_OVERALL}_vs_frozen": compare_arms_ugcs_sbc(v1_sums[BEST_OVERALL], v1_sums["frozen_inky_base"], seed=args.seed + 701),
        f"{BEST_OVERALL}_vs_parent_100k": compare_arms_ugcs_sbc(v1_sums[BEST_OVERALL], v1_sums["parent_arm_b_100k"], seed=args.seed + 702),
        f"{OTHER_BEST}_vs_frozen": compare_arms_ugcs_sbc(v1_sums[OTHER_BEST], v1_sums["frozen_inky_base"], seed=args.seed + 703),
        f"{OTHER_BEST}_vs_parent_100k": compare_arms_ugcs_sbc(v1_sums[OTHER_BEST], v1_sums["parent_arm_b_100k"], seed=args.seed + 705),
        f"{BEST_OVERALL}_vs_{OTHER_BEST}": compare_arms_ugcs_sbc(v1_sums[BEST_OVERALL], v1_sums[OTHER_BEST], seed=args.seed + 704),
    }
    v2_contrasts = {
        "parent_arm_b_100k_vs_frozen": compare_arms_ugcs_sbc(v2_sums["parent_arm_b_100k"], v2_sums["frozen_inky_base"], seed=args.seed + 800),
        f"{BEST_OVERALL}_vs_frozen": compare_arms_ugcs_sbc(v2_sums[BEST_OVERALL], v2_sums["frozen_inky_base"], seed=args.seed + 801),
        f"{BEST_OVERALL}_vs_parent_100k": compare_arms_ugcs_sbc(v2_sums[BEST_OVERALL], v2_sums["parent_arm_b_100k"], seed=args.seed + 802),
        f"{OTHER_BEST}_vs_frozen": compare_arms_ugcs_sbc(v2_sums[OTHER_BEST], v2_sums["frozen_inky_base"], seed=args.seed + 803),
        f"{OTHER_BEST}_vs_parent_100k": compare_arms_ugcs_sbc(v2_sums[OTHER_BEST], v2_sums["parent_arm_b_100k"], seed=args.seed + 805),
        f"{BEST_OVERALL}_vs_{OTHER_BEST}": compare_arms_ugcs_sbc(v2_sums[BEST_OVERALL], v2_sums[OTHER_BEST], seed=args.seed + 804),
    }

    dev_r1 = json.loads((out_dir / "dev_snapshot_arm_r1_anchored.json").read_text(encoding="utf-8"))
    dev_r2 = json.loads((out_dir / "dev_snapshot_arm_r2_no_formal_ctrl.json").read_text(encoding="utf-8"))
    dev_cands = {**dev_r1, **dev_r2}

    billing_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(
        float(billing_end["billing_window_estimated_cost_usd"]) - float(RECORDED_SOAK02_PRE_BILLING["billing_window_estimated_cost_usd"]),
        6,
    )

    v2_gates_win = v2_contrasts[f"{BEST_OVERALL}_vs_frozen"]["sbc_non_compensatory_gates"]
    v1_gates_win = v1_contrasts[f"{BEST_OVERALL}_vs_frozen"]["sbc_non_compensatory_gates"]
    if v2_gates_win["admissible"] and v2_gates_win["strict_improvement_ge_2pp_on_any_axis"]:
        final_verdict = "PROMOTE_INDEPENDENT_MATH_R16_SOAK02" if v1_gates_win["admissible"] else "PROMOTE_CONDITIONAL_V2_PASS_V1_REGRESSION_NOTE"
    elif v2_gates_win["admissible"]:
        final_verdict = "ADMISSIBLE_HOLD_NO_STRICT_V2_LIFT"
    else:
        final_verdict = "KEEP_FROZEN_BASE_V2_SEALED_GATE_FAILED"

    summary = {
        "schema": "inky_math_soak_02.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "independent_from_mrmb": True,
        "parent_adapter_uri": args.parent_uri,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "dev_selected_winner": BEST_OVERALL,
        "dev_selected_control": OTHER_BEST,
        "durable_winning_sampler_uri": winning_sampler_uri,
        "fresh_smoke_load_verified": smoke_ok,
        "fresh_smoke_load_output": smoke_txt,
        "reproduction_receipts": {
            BEST_OVERALL: win_meta["reproduction_receipt"],
            OTHER_BEST: anch_meta["reproduction_receipt"],
        },
        "final_verdict": final_verdict,
        "billing_and_storage": {
            "pre": RECORDED_SOAK02_PRE_BILLING,
            "post": billing_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "dev_baselines": {
            "frozen_inky_base": _compact_summary_for_json(frozen_dev_sum),
            "parent_arm_b_100k": _compact_summary_for_json(parent_dev_sum),
        },
        "dev_stage2_candidates": dev_cands,
        "sealed_v1_regression_summaries": {k: _compact_summary_for_json(v1_sums[k]) for k in v1_order},
        "sealed_v1_regression_contrasts": v1_contrasts,
        "sealed_v2_confirmation_summaries": {k: _compact_summary_for_json(v2_sums[k]) for k in v2_order},
        "sealed_v2_confirmation_contrasts": v2_contrasts,
    }
    (out_dir / "soak02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()
    print(f"\n[STAGE 3] COMPLETE! Verdict={final_verdict} | Winner={BEST_OVERALL} | URI={winning_sampler_uri} | smoke_ok={smoke_ok} | delta_usd=${delta_usd:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
