"""INKY-MATH-SOAK-04 Process-Isolated Orchestrator:
Concise Verified Multistep Reasoning (Arm C1, 120K) vs Exact Matched-120K Computeless Control (Arm C2, 120K)
vs Retained SOAK-03 S1 (120K) vs Frozen Inkling-2-Mini & Parent arm_b_100k,
evaluated on One-Shot Fresh Sealed Confirmation v4 at BOTH 960 and 1,536 decode tokens.

Run stages in isolated Python processes to prevent Tinker SDK heartbeat leaks:
  --stage train_c1             : Train Arm C1 (60K -> 120K) & eval Dev vs frozen + retained S1
  --stage train_c2             : Train Arm C2 (60K -> 120K) & eval Dev vs frozen + retained S1
  --stage persist_c1_120k      : Deterministically recreate Arm C1 120K & save 1 durable sampler URI
  --stage eval_c2_120k_inmem   : Recreate matched 120K Arm C2 in-memory & eval Fresh v4 @960 & @1536
  --stage eval_final_sealed_v4 : Fresh ServiceClient smoke-load + all arms on Fresh v4 @960 & @1536 + summary
"""

from __future__ import annotations

import argparse
import hashlib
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
    _sample_suite,
    _snapshot_storage_and_billing,
    _train_slice_on_client,
    _utc_now,
)
from math_soak.run_soak02 import PARENT_100K_URI

RETAINED_SOAK03_S1_URI = (
    "tinker://e7e7f975-5c0a-522f-a84c-5b1ea176f763:train:0/"
    "sampler_weights/inky-math-soak-03-winner-arm_s1_native_long_120k-r16-s20270102"
)


def _sample_suite_uniform(
    sampler,
    ttypes,
    tok,
    suite_items: list[dict[str, Any]],
    *,
    arm_tag: str,
    cache: LocalEvalCache,
    eos_stops: list[int],
    concurrency: int,
    tracker: ThrottleTracker,
    seed: int,
    max_tokens: int,
    use_cache: bool = True,
) -> dict[str, dict[str, Any]]:
    """Sample every track uniformly with `max_tokens` (no 512-token hidden clip on MCQ or wrong-premise)."""
    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, list[int], int, str]] = []

    for it in suite_items:
        iid = it["item_id"]
        pids = _encode_eval_prompt(tok, iid, it["prompt"], effort=0.0)
        mtok = int(max_tokens)
        ck = hashlib.sha256(
            json.dumps({"arm": arm_tag, "p": pids, "m": mtok, "s": seed}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if use_cache:
            hit = cache.get(ck)
            if hit is not None:
                results[iid] = hit
                continue
        pending.append((iid, pids, mtok, ck))

    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = []
        for iid, pids, mtok, ck in chunk:
            sp = ttypes.SamplingParams(max_tokens=int(mtok), temperature=0.0, seed=int(seed), stop=list(eos_stops))
            fut = tracker.call(
                lambda ids=pids, params=sp: sampler.sample(
                    prompt=ttypes.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=params,
                ),
                label=f"{arm_tag}_sub",
            )
            futs.append((iid, len(pids), ck, fut))
        for iid, n_ptok, ck, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=300), label=f"{arm_tag}_res")
            otoks = list(resp.sequences[0].tokens)
            raw = tok.decode(otoks, skip_special_tokens=False)
            vis, tchars = _extract_visible_text(raw)
            rec = {
                "visible_text": vis,
                "thinking_chars": tchars,
                "prompt_tokens": n_ptok,
                "output_tokens": len(otoks),
            }
            if use_cache:
                cache.put(ck, rec)
            results[iid] = rec
    return results


def _retrain_exact_soak04_120k(
    tinker_mod,
    ttypes,
    tok,
    packs_dir: Path,
    *,
    arm_key: str,
    pack_prefix: str,
    parent_uri: str,
    tracker: ThrottleTracker,
) -> tuple[Any, Any, dict[str, Any]]:
    """Deterministically recreate an exact 120K SOAK-04 arm (60K + 60K, 50 steps) on an isolated session."""
    svc = tinker_mod.ServiceClient()
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240),
        label=f"repro_{arm_key}_120k_client",
    )
    rungs_to_run = [
        ("60k", 25, 8.0e-5, 3.0e-5, 3),
        ("120k", 25, 3.0e-5, 8.0e-6, 0),
    ]
    cursor = 0
    gstep = 0
    cum_sup = 0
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
        cum_sup += int(last_rec["supervised_tokens_trained"])
    out_rec = {k: v for k, v in last_rec.items() if k != "step_logs"}
    out_rec["cumulative_supervised_tokens_trained"] = cum_sup
    return svc, trainer, out_rec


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
    uniform_cap: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(
        f"  [{suite_tag.upper()}] Sampling & CPU Lean 4 checking {arm_label} "
        f"({len(suite_items)} items, max_tokens={max_tokens}, uniform={uniform_cap}, lean_workers={lean_workers})...",
        flush=True,
    )
    fn = _sample_suite_uniform if uniform_cap else _sample_suite
    resps = fn(
        client, ttypes, tok, suite_items,
        arm_tag=f"soak04_{suite_tag}_{arm_label}_m{max_tokens}_s{seed}", cache=cache, eos_stops=eos_stops,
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
    s1_dev_sum: dict[str, Any],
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
    if arm_key == "arm_c1_concise_multistep" and not (out_dir / "pre_billing_snapshot.json").exists():
        b_pre = _snapshot_storage_and_billing(tinker_mod, tracker)
        (out_dir / "pre_billing_snapshot.json").write_text(json.dumps(b_pre, indent=2), encoding="utf-8")
        print(f"[SOAK04] Pre-run billing & storage: {json.dumps(b_pre)}", flush=True)

    print(f"\n================ SOAK-04 ARM: {arm_key} (from parent arm_b_100k) ================", flush=True)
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
        cum_sup += int(t_rec["supervised_tokens_trained"])

        samp = _get_inmem_sampler(trainer, tracker, f"inmem_{arm_key}_{rtag}")
        sm = _eval_and_save(
            "dev", dev_suite, f"{arm_key}_{rtag}", samp, ttypes, tok, cache, eos_stops,
            out_dir, tracker, concurrency, lean_workers, lean_timeout_s, max_tokens, seed, False, False,
        )
        cmp_frozen = compare_arms_ugcs_sbc(sm, frozen_dev_sum, seed=seed + r_idx * 23)
        cmp_parent = compare_arms_ugcs_sbc(sm, parent_dev_sum, seed=seed + r_idx * 23 + 1)
        cmp_s1 = compare_arms_ugcs_sbc(sm, s1_dev_sum, seed=seed + r_idx * 23 + 2)
        gf = cmp_frozen["sbc_non_compensatory_gates"]
        gs1 = cmp_s1["sbc_non_compensatory_gates"]
        print(
            f"  [DEV {arm_key}_{rtag} vs FROZEN] SBC_ADMISSIBLE={gf['admissible']} failed={gf['failed_gates']} "
            f"deltas={gf['axis_deltas_vs_base']} | vs S1 admissible={gs1['admissible']}",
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
            "vs_retained_s1_120k": cmp_s1,
        }
        (out_dir / f"dev_snapshot_{arm_key}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    return snap


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Process-isolated INKY-MATH-SOAK-04 orchestrator")
    ap.add_argument(
        "--stage",
        choices=["train_c1", "train_c2", "persist_c1_120k", "eval_c2_120k_inmem", "eval_final_sealed_v4"],
        required=True,
    )
    ap.add_argument(
        "--v1-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument("--v1-run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-01")
    ap.add_argument("--v3-run-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-03")
    ap.add_argument(
        "--v4-corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK04_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_04_corpus"))),
    )
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-04")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--parent-uri", type=str, default=PARENT_100K_URI)
    ap.add_argument("--retained-s1-uri", type=str, default=RETAINED_SOAK03_S1_URI)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--lean-workers", type=int, default=2)
    ap.add_argument("--lean-timeout-s", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20270104)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = args.v4_corpus_root / "train_packs"

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    assert tok.chat_template, f"Tokenizer at {args.tokenizer_dir} missing chat_template!"
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(args.v4_corpus_root / "tinker_eval_cache_soak04.sqlite")

    dev_suite = [json.loads(l) for l in (args.v1_corpus_root / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v1_run_dir / "dev_frozen_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    parent_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v1_run_dir / "dev_arm_b_100k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    s1_dev_sum = summarize_saved_receipts(dev_suite, [json.loads(l) for l in (args.v3_run_dir / "dev_arm_s1_native_long_120k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])

    if args.stage == "train_c1":
        _train_arm_dev_ladder(
            tinker, ttypes, tok, packs_dir, dev_suite, frozen_dev_sum, parent_dev_sum, s1_dev_sum,
            arm_key="arm_c1_concise_multistep", pack_prefix="arm_c1_concise_multistep",
            parent_uri=args.parent_uri, cache=cache, eos_stops=eos_stops, out_dir=out_dir,
            tracker=tracker, concurrency=args.concurrency, lean_workers=args.lean_workers,
            lean_timeout_s=args.lean_timeout_s, max_tokens=960, seed=args.seed,
        )
        cache.close()
        return 0

    if args.stage == "train_c2":
        _train_arm_dev_ladder(
            tinker, ttypes, tok, packs_dir, dev_suite, frozen_dev_sum, parent_dev_sum, s1_dev_sum,
            arm_key="arm_c2_computeless_ctrl", pack_prefix="arm_c2_computeless_ctrl",
            parent_uri=args.parent_uri, cache=cache, eos_stops=eos_stops, out_dir=out_dir,
            tracker=tracker, concurrency=args.concurrency, lean_workers=args.lean_workers,
            lean_timeout_s=args.lean_timeout_s, max_tokens=960, seed=args.seed + 100,
        )
        cache.close()
        return 0

    if args.stage == "persist_c1_120k":
        print("[STAGE 3] Recreating matched-120K arm_c1_concise_multistep_120k and persisting ONE durable sampler URI...", flush=True)
        svc_w, trainer_w, repro_rec = _retrain_exact_soak04_120k(
            tinker, ttypes, tok, packs_dir,
            arm_key="arm_c1_concise_multistep", pack_prefix="arm_c1_concise_multistep",
            parent_uri=args.parent_uri, tracker=tracker,
        )
        st_mid = _snapshot_storage_and_billing(tinker, tracker)
        assert st_mid["storage_gb_decimal"] < 99.3, f"Storage headroom too low: {st_mid}"
        ckpt_name = f"inky-math-soak-04-arm_c1_concise_120k-r16-s{args.seed}"
        sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_soak04_c1_120k")
        uri = str(sr.path)
        meta = {
            "arm_id": "arm_c1_concise_multistep_120k",
            "durable_c1_120k_sampler_uri": uri,
            "retained_soak03_s1_uri": args.retained_s1_uri,
            "reproduction_receipt": repro_rec,
            "saved_at_utc": _utc_now(),
        }
        (out_dir / "c1_120k_persist_receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[STAGE 3] Persisted durable C1 120K URI: {uri}", flush=True)
        cache.close()
        return 0

    sealed_v4_suite = [json.loads(l) for l in (args.v4_corpus_root / "sealed_eval_v4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage == "eval_c2_120k_inmem":
        print("[STAGE 4] Recreating EXACT MATCHED-120K arm_c2_computeless_ctrl_120k in-memory (0 extra storage) for Fresh v4 @960 & @1536...", flush=True)
        svc_c, trainer_c, repro_rec = _retrain_exact_soak04_120k(
            tinker, ttypes, tok, packs_dir,
            arm_key="arm_c2_computeless_ctrl", pack_prefix="arm_c2_computeless_ctrl",
            parent_uri=args.parent_uri, tracker=tracker,
        )
        samp_c = _get_inmem_sampler(trainer_c, tracker, "inmem_sealed_v4_arm_c2_120k")
        _eval_and_save(
            "sealed_v4_m960", sealed_v4_suite, "arm_c2_computeless_ctrl_120k", samp_c, ttypes, tok, cache, eos_stops,
            out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, 960, args.seed, False, True,
        )
        _eval_and_save(
            "sealed_v4_m1536", sealed_v4_suite, "arm_c2_computeless_ctrl_120k", samp_c, ttypes, tok, cache, eos_stops,
            out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s, 1536, args.seed, False, True,
        )
        (out_dir / "c2_120k_repro_receipt.json").write_text(
            json.dumps({"arm_id": "arm_c2_computeless_ctrl_120k", "reproduction_receipt": repro_rec}, indent=2),
            encoding="utf-8",
        )
        print("[STAGE 4] Completed matched-120K C2 Fresh Sealed v4 @960 and @1536.", flush=True)
        cache.close()
        return 0

    # Stage 5: Fresh ServiceClient smoke-load + ALL arms on Fresh Sealed v4 at BOTH 960 and 1,536 tokens!
    print("[STAGE 5] Fresh ServiceClient smoke-load + One-Shot Fresh Sealed v4 @960 & @1536 across ALL 5 arms...", flush=True)
    c1_meta = json.loads((out_dir / "c1_120k_persist_receipt.json").read_text(encoding="utf-8"))
    c2_meta = json.loads((out_dir / "c2_120k_repro_receipt.json").read_text(encoding="utf-8"))
    dev_c1 = json.loads((out_dir / "dev_snapshot_arm_c1_concise_multistep.json").read_text(encoding="utf-8"))
    dev_c2 = json.loads((out_dir / "dev_snapshot_arm_c2_computeless_ctrl.json").read_text(encoding="utf-8"))
    c1_uri = c1_meta["durable_c1_120k_sampler_uri"]

    fresh_svc = tinker.ServiceClient()
    c1_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=c1_uri).result(timeout=180), label="smoke_load_soak04_c1")
    smoke_prompt = (
        "Let A = [[1/2, -1], [1/3, 2/3]] and B = [[2, 1/2], [-1, 1/2]]. "
        "Compute the exact squared Frobenius norm ||A (x) B||_F^2 = ||A||_F^2 * ||B||_F^2 as a reduced fraction. "
        "End with `FINAL_ANSWER: <exact value>`."
    )
    smoke_pids = _encode_eval_prompt(tok, "smoke_s04", smoke_prompt, effort=0.0)
    smoke_resp = tracker.call(
        lambda: c1_fresh.sample(
            prompt=ttypes.ModelInput.from_ints(smoke_pids),
            num_samples=1,
            sampling_params=ttypes.SamplingParams(max_tokens=960, temperature=0.0, seed=args.seed, stop=eos_stops),
        ).result(timeout=120),
        label="smoke_sample_soak04_c1",
    )
    smoke_toks = list(smoke_resp.sequences[0].tokens)
    smoke_txt, _ = _extract_visible_text(tok.decode(smoke_toks, skip_special_tokens=False))
    smoke_ok = ("715/72" in smoke_txt)
    print(f"[STAGE 5] Fresh ServiceClient 8-step Kronecker smoke-load (gold=715/72): ok={smoke_ok} tok={len(smoke_toks)} tail={smoke_txt[-160:]!r}", flush=True)

    frozen_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label="load_frozen_v4")
    parent_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=args.parent_uri).result(timeout=180), label="load_parent_v4")
    s1_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=args.retained_s1_uri).result(timeout=180), label="load_retained_s1_v4")

    arm_order = [
        "frozen_inky_base",
        "parent_arm_b_100k",
        "arm_c2_computeless_ctrl_120k",
        "soak03_s1_native_long_120k",
        "arm_c1_concise_multistep_120k",
    ]
    clients = {
        "frozen_inky_base": frozen_fresh,
        "parent_arm_b_100k": parent_fresh,
        "soak03_s1_native_long_120k": s1_fresh,
        "arm_c1_concise_multistep_120k": c1_fresh,
    }

    v4_sums_by_budget: dict[str, dict[str, dict[str, Any]]] = {}
    v4_contrasts_by_budget: dict[str, dict[str, dict[str, Any]]] = {}

    for budget in (960, 1536):
        bkey = f"m{budget}"
        stag = f"sealed_v4_{bkey}"
        sums: dict[str, dict[str, Any]] = {
            "arm_c2_computeless_ctrl_120k": summarize_saved_receipts(
                sealed_v4_suite,
                [json.loads(l) for l in (out_dir / f"{stag}_arm_c2_computeless_ctrl_120k_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
            )
        }
        for ak in ("frozen_inky_base", "parent_arm_b_100k", "soak03_s1_native_long_120k", "arm_c1_concise_multistep_120k"):
            sums[ak] = _eval_and_save(
                stag, sealed_v4_suite, ak, clients[ak], ttypes, tok, cache, eos_stops,
                out_dir, tracker, args.concurrency, args.lean_workers, args.lean_timeout_s,
                budget, args.seed, use_cache=True, uniform_cap=True,
            )

        b_off = 0 if budget == 960 else 500
        contrasts = {
            "parent_arm_b_100k_vs_frozen": compare_arms_ugcs_sbc(sums["parent_arm_b_100k"], sums["frozen_inky_base"], seed=args.seed + b_off + 1),
            "arm_c2_computeless_120k_vs_frozen": compare_arms_ugcs_sbc(sums["arm_c2_computeless_ctrl_120k"], sums["frozen_inky_base"], seed=args.seed + b_off + 2),
            "soak03_s1_native_long_120k_vs_frozen": compare_arms_ugcs_sbc(sums["soak03_s1_native_long_120k"], sums["frozen_inky_base"], seed=args.seed + b_off + 3),
            "arm_c1_concise_120k_vs_frozen": compare_arms_ugcs_sbc(sums["arm_c1_concise_multistep_120k"], sums["frozen_inky_base"], seed=args.seed + b_off + 4),
            "arm_c1_concise_120k_vs_arm_c2_computeless_120k": compare_arms_ugcs_sbc(sums["arm_c1_concise_multistep_120k"], sums["arm_c2_computeless_ctrl_120k"], seed=args.seed + b_off + 5),
            "soak03_s1_native_long_120k_vs_arm_c2_computeless_120k": compare_arms_ugcs_sbc(sums["soak03_s1_native_long_120k"], sums["arm_c2_computeless_ctrl_120k"], seed=args.seed + b_off + 6),
            "arm_c1_concise_120k_vs_soak03_s1_native_long_120k": compare_arms_ugcs_sbc(sums["arm_c1_concise_multistep_120k"], sums["soak03_s1_native_long_120k"], seed=args.seed + b_off + 7),
            "arm_c1_concise_120k_vs_parent_100k": compare_arms_ugcs_sbc(sums["arm_c1_concise_multistep_120k"], sums["parent_arm_b_100k"], seed=args.seed + b_off + 8),
            "soak03_s1_native_long_120k_vs_parent_100k": compare_arms_ugcs_sbc(sums["soak03_s1_native_long_120k"], sums["parent_arm_b_100k"], seed=args.seed + b_off + 9),
            "arm_c2_computeless_120k_vs_parent_100k": compare_arms_ugcs_sbc(sums["arm_c2_computeless_ctrl_120k"], sums["parent_arm_b_100k"], seed=args.seed + b_off + 10),
        }
        v4_sums_by_budget[bkey] = sums
        v4_contrasts_by_budget[bkey] = contrasts

    # Cross-budget ceiling sensitivity (@1536 vs @960 for each arm)
    ceiling_contrasts = {
        f"{ak}_m1536_vs_m960": compare_arms_ugcs_sbc(
            v4_sums_by_budget["m1536"][ak], v4_sums_by_budget["m960"][ak], seed=args.seed + 900 + idx
        )
        for idx, ak in enumerate(arm_order)
    }

    b_pre = json.loads((out_dir / "pre_billing_snapshot.json").read_text(encoding="utf-8"))
    b_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(float(b_end["billing_window_estimated_cost_usd"]) - float(b_pre["billing_window_estimated_cost_usd"]), 6)

    def _verdict_for(bkey: str, contrast_k: str) -> str:
        g = v4_contrasts_by_budget[bkey][contrast_k]["sbc_non_compensatory_gates"]
        if g["admissible"] and g["strict_improvement_ge_2pp_on_any_axis"]:
            return "PROMOTE_ADMISSIBLE_STRICT_LIFT"
        if g["admissible"]:
            return "ADMISSIBLE_HOLD_NO_STRICT_LIFT"
        return f"KEEP_FROZEN_GATE_FAILED({','.join(g['failed_gates'])})"

    verdicts = {
        "c1_concise_120k_vs_frozen_m960": _verdict_for("m960", "arm_c1_concise_120k_vs_frozen"),
        "c1_concise_120k_vs_frozen_m1536": _verdict_for("m1536", "arm_c1_concise_120k_vs_frozen"),
        "s1_native_long_120k_vs_frozen_m960": _verdict_for("m960", "soak03_s1_native_long_120k_vs_frozen"),
        "s1_native_long_120k_vs_frozen_m1536": _verdict_for("m1536", "soak03_s1_native_long_120k_vs_frozen"),
    }
    c1_pass_960 = verdicts["c1_concise_120k_vs_frozen_m960"] == "PROMOTE_ADMISSIBLE_STRICT_LIFT"
    c1_pass_1536 = verdicts["c1_concise_120k_vs_frozen_m1536"] == "PROMOTE_ADMISSIBLE_STRICT_LIFT"
    s1_pass_960 = verdicts["s1_native_long_120k_vs_frozen_m960"] == "PROMOTE_ADMISSIBLE_STRICT_LIFT"
    s1_pass_1536 = verdicts["s1_native_long_120k_vs_frozen_m1536"] == "PROMOTE_ADMISSIBLE_STRICT_LIFT"

    if c1_pass_960 and c1_pass_1536:
        overall_verdict = "PROMOTE_ARM_C1_CONCISE_120K_BOTH_BUDGETS"
    elif c1_pass_1536 and not c1_pass_960:
        overall_verdict = "PROMOTE_ARM_C1_CONCISE_120K_AT_1536_ONLY"
    elif c1_pass_960 and not c1_pass_1536:
        overall_verdict = "PROMOTE_ARM_C1_CONCISE_120K_AT_960_ONLY"
    elif s1_pass_1536 or s1_pass_960:
        overall_verdict = "RETAIN_SOAK03_S1_120K_ADMISSIBLE"
    else:
        overall_verdict = "KEEP_FROZEN_BASE_V4_SEALED_GATE_FAILED"

    summary = {
        "schema": "inky_math_soak_04.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "independent_from_mrmb": True,
        "parent_adapter_uri": args.parent_uri,
        "retained_soak03_s1_uri": args.retained_s1_uri,
        "durable_c1_120k_sampler_uri": c1_uri,
        "fresh_smoke_load_verified": smoke_ok,
        "fresh_smoke_load_tokens": len(smoke_toks),
        "fresh_smoke_load_output": smoke_txt,
        "seed": args.seed,
        "decode_budgets_tested": [960, 1536],
        "matched_training_budget_tokens": 120_000,
        "reproduction_receipts": {
            "arm_c1_concise_multistep_120k": c1_meta["reproduction_receipt"],
            "arm_c2_computeless_ctrl_120k": c2_meta["reproduction_receipt"],
        },
        "verdicts_by_budget": verdicts,
        "final_verdict": overall_verdict,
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
            "soak03_s1_native_long_120k": _compact_summary_for_json(s1_dev_sum),
        },
        "dev_stage2_candidates": {**dev_c1, **dev_c2},
        "sealed_v4_summaries_by_budget": {
            bkey: {ak: _compact_summary_for_json(v4_sums_by_budget[bkey][ak]) for ak in arm_order}
            for bkey in ("m960", "m1536")
        },
        "sealed_v4_contrasts_by_budget": v4_contrasts_by_budget,
        "sealed_v4_ceiling_contrasts_1536_vs_960": ceiling_contrasts,
    }
    (out_dir / "soak04_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()
    print(
        f"\n[SOAK04] COMPLETE! OverallVerdict={overall_verdict} | Verdicts={json.dumps(verdicts)} | "
        f"C1_URI={c1_uri} | smoke_ok={smoke_ok} ({len(smoke_toks)} tok) | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
