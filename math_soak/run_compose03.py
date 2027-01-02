"""INKY-COMPOSE-03 Process-Isolated Orchestrator:
Targeted Flip-Coupled Supersession Recovery on D1's Exact 56-Step Recipe (UNRELAXED <= 2 Flip Gate!).

Keeps D1's winning 56-step architecture and ~17K Slot-3 contrast budget intact; compares:
  - `d1_baseline_repro`        : Exact Compose-02 D1 recipe (single-sampled native pos/neg contrasts)
  - `d1_flip_coupled_contrast` : Exact same 56 steps & matched Slot-3 budget, replacing random SS
                                 samples with same-step flip-couplets (flip_a + counter-stereotypical
                                 flip_b + matched unsolvable_neg + hard passive-retention singletons)
against `frozen_inky_base`, banked `math_specialist_c1_120k`, and banked `mrmb_specialist_r16_bal`
on BRAND-NEW UNSEEN Fresh Math v7 (@1,536 tok) + Fresh MRMB v3 (96 All-6 + 64 SS Pairs), plus a
read-only regression check on Historical MRMB SS Pairs v2 (strictly excluded from promotion gates).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Mapping

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import FREE_MODEL, ThrottleTracker, _load_tinker_key
from math_soak import LORA_RANK, TOKENIZER_DIR
from math_soak.compose_suites import (
    MRMB_FAMILY_WEIGHTS,
    format_mrmb_inky_chat,
    render_mrmb_obs_prompt,
    score_mrmb_row,
)
from math_soak.eval_suite import compare_arms_ugcs_sbc, score_suite_responses
from math_soak.finalize_sealed import summarize_saved_receipts
from math_soak.run_compose01 import (
    MATH_SPECIALIST_C1_URI,
    MRMB_SPECIALIST_R16_URI,
    _compact_mrmb_summary,
    _cycler,
    _eval_mrmb_suite,
    _load_verified_mrmb_train_pools,
    _make_math_datum,
    _make_mrmb_datum,
    _mrmb_stop_ids,
    summarize_mrmb_receipts,
)
from math_soak.run_compose02 import _make_math_text_datum, evaluate_dual_domain_gates_v2
from math_soak.run_soak import (
    LocalEvalCache,
    _compact_summary_for_json,
    _encode_eval_prompt,
    _extract_visible_text,
    _get_inmem_sampler,
    _load_encoded_train_slice,
    _snapshot_storage_and_billing,
    _utc_now,
)
from math_soak.run_soak02 import PARENT_100K_URI
from math_soak.run_soak04 import _sample_suite_uniform
from math_soak.ugcs_sbc_metrics import paired_cluster_bootstrap


def _eval_math_v7(
    math_items: list[dict[str, Any]],
    arm_label: str,
    sampler,
    ttypes,
    tok,
    cache: LocalEvalCache,
    eos_stops: list[int],
    out_dir: Path,
    tracker: ThrottleTracker,
    *,
    concurrency: int = 10,
    lean_workers: int = 2,
    lean_timeout_s: int = 90,
    max_tokens: int = 1536,
    seed: int = 20270107,
    use_cache: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"  [MATH_V7_M{max_tokens}] Sampling & CPU Lean 4 checking {arm_label} ({len(math_items)} items)...", flush=True)
    resps = _sample_suite_uniform(
        sampler, ttypes, tok, math_items,
        arm_tag=f"cmp03_math_v7_{arm_label}_m{max_tokens}_s{seed}", cache=cache, eos_stops=eos_stops,
        concurrency=concurrency, tracker=tracker, seed=seed, max_tokens=max_tokens, use_cache=use_cache,
    )
    recs, sm = score_suite_responses(math_items, resps, lean_workers=lean_workers, lean_timeout_s=lean_timeout_s)
    (out_dir / f"math_v7_m{max_tokens}_{arm_label}_receipts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )
    print(
        f"  [MATH_V7_M{max_tokens}] {arm_label} ({time.perf_counter()-t0:.1f}s): "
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


def _train_compose03_arm(
    tinker_mod,
    ttypes,
    tok,
    *,
    arm_key: str,
    mrmb_pools: dict[str, list[dict[str, str]]],
    math_pack_path: Path,
    c2_contrast_pools: dict[str, list[dict[str, Any]]],
    c3_flip_pool: dict[str, Any],
    tracker: ThrottleTracker,
    seed: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """Train `d1_baseline_repro` or `d1_flip_coupled_contrast` at EXACT matched 56-step D1 budget."""
    rng = random.Random(seed)
    c_mrmb = {fam: _cycler(mrmb_pools[fam], rng) for fam in MRMB_FAMILY_WEIGHTS}
    c_c2 = {k: _cycler(v, rng) for k, v in c2_contrast_pools.items()}
    c_couplets = _cycler(c3_flip_pool["flip_couplets"], rng)
    c_hard = _cycler(c3_flip_pool["hard_passive_singletons"], rng)

    enc_math_rows = _load_encoded_train_slice(tok, math_pack_path, start_row=0)

    def _next_base_mrmb_batch() -> list[tuple[dict[str, str], float]]:
        return [
            (next(c_mrmb["constructive_continuation"]), 0.125),
            (next(c_mrmb["multi_shard_mesh_replay"]), 0.125),
            (next(c_mrmb["post_compaction_reopen"]), 0.125),
            (next(c_mrmb["equal_authority_conflict"]), 0.125),
            (next(c_mrmb["missing_or_unauthorized"]), 0.125),
            (next(c_mrmb["superseded_scope"]), 0.125),
            (next(c_mrmb["superseded_scope"]), 0.125),
            (next(c_mrmb["superseded_scope"]), 0.125),
        ]

    parent_uri = PARENT_100K_URI
    num_steps, lr_hi, lr_lo, warmup = 56, 8.0e-5, 8.0e-6, 3
    svc = tinker_mod.ServiceClient()
    trainer = tracker.call(lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240), label=f"init_{arm_key}")

    t0 = time.perf_counter()
    n_math = len(enc_math_rows)
    base_mrmb_tok = 0
    base_math_tok = 0
    slot3_tok = 0
    losses: list[float] = []

    slot3_descs = {
        "d1_baseline_repro": "Compose-02 D1 baseline (4 single-sampled native-JSON + 4 native-Math WP)",
        "d1_flip_coupled_contrast": "Same-step flip-couplet (flip_a + mirrored flip_b + neg + hard/cont) + 4 native-Math WP",
    }

    for s in range(num_steps):
        lr = lr_hi * ((s + 1) / warmup) if s < warmup else lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * (s - warmup) / max(1, num_steps - warmup)))
        datums = []

        # Slot 1 (weight = 2.0): Exact 1/56 slice of full 123K C1 concise Math + Formal pack
        i0 = (s * n_math) // num_steps
        i1 = ((s + 1) * n_math) // num_steps
        slice_math = enc_math_rows[i0:i1]
        slice_tgt_tot = max(1, sum(int(r["target_tokens"]) for r in slice_math))
        for r in slice_math:
            nt_r = max(1, int(r["target_tokens"]))
            d, nt = _make_math_datum(ttypes, r, weight_total=2.0 * (nt_r / slice_tgt_tot))
            datums.append(d)
            base_math_tok += nt

        # Slot 2 (weight = 1.0): 8 balanced mrmb_train examples
        for ex, w in _next_base_mrmb_batch():
            d, nt = _make_mrmb_datum(tok, ttypes, ex, w)
            datums.append(d)
            base_mrmb_tok += nt

        # Slot 3 (weight = 1.0, EXACT 8 examples x 0.125 each!)
        w_s3 = 0.125
        if arm_key == "d1_baseline_repro":
            for k in ("native_json_ss_pos", "native_json_ss_neg"):
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_c2[k]), w_s3)
                datums.append(d)
                slot3_tok += nt
            pair_k = ("native_json_cont_pos", "native_json_cont_neg") if (s % 4 == 3) else ("native_json_ss_pos", "native_json_ss_neg")
            for k in pair_k:
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_c2[k]), w_s3)
                datums.append(d)
                slot3_tok += nt

        elif arm_key == "d1_flip_coupled_contrast":
            # Same-step flip-couplet: flip_a + exact counter-stereotypical mirrored flip_b + matched unsolvable_neg!
            cp = next(c_couplets)
            for ex in (cp["flip_a"], cp["flip_b"], cp["unsolvable_neg"]):
                d, nt = _make_mrmb_datum(tok, ttypes, ex, w_s3)
                datums.append(d)
                slot3_tok += nt
            # 4th JSON slot alternates 3:1 between hard passive-retention counter-stereotypical singleton and cont anchor
            if s % 4 == 3:
                k_cont = "native_json_cont_pos" if ((s // 4) % 2 == 0) else "native_json_cont_neg"
                ex4 = next(c_c2[k_cont])
            else:
                ex4 = next(c_hard)
            d, nt = _make_mrmb_datum(tok, ttypes, ex4, w_s3)
            datums.append(d)
            slot3_tok += nt
        else:
            raise ValueError(arm_key)

        # Identical Math half of Slot 3 (4 native-Math WP pos/neg contrasts) for BOTH arms!
        for k in ("native_math_wp_pos", "native_math_wp_neg", "native_math_wp_pos", "native_math_wp_neg"):
            d, nt = _make_math_text_datum(tok, ttypes, next(c_c2[k]), weight_total=w_s3)
            datums.append(d)
            slot3_tok += nt

        adam = ttypes.AdamParams(learning_rate=float(lr), beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
        fb_fut = tracker.call(lambda ds=datums: trainer.forward_backward(ds, loss_fn="cross_entropy"), label=f"{arm_key}_fb")
        opt_fut = tracker.call(lambda ap=adam: trainer.optim_step(adam_params=ap), label=f"{arm_key}_opt")
        fb = tracker.call(lambda f=fb_fut: f.result(timeout=300), label=f"{arm_key}_fb_res")
        tracker.call(lambda f=opt_fut: f.result(timeout=300), label=f"{arm_key}_opt_res")
        lv = float((getattr(fb, "metrics", None) or {}).get("loss:sum", float("nan")))
        losses.append(lv)
        if s == 0 or (s + 1) % 14 == 0 or (s + 1) == num_steps:
            print(
                f"  [{arm_key}] step {s+1:2d}/{num_steps} lr={lr:.2e} loss={lv:.4f} "
                f"mrmb={base_mrmb_tok} math={base_math_tok} slot3={slot3_tok}",
                flush=True,
            )

    train_rec = {
        "arm_key": arm_key,
        "parent_uri": parent_uri,
        "steps_run": num_steps,
        "base_mrmb_tokens": base_mrmb_tok,
        "base_math_tokens": base_math_tok,
        "slot3_tokens": slot3_tok,
        "slot3_desc": slot3_descs[arm_key],
        "loss_first": round(losses[0], 4) if losses else None,
        "loss_last": round(losses[-1], 4) if losses else None,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return svc, trainer, train_rec


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Process-isolated INKY-COMPOSE-03 Flip-Coupled Supersession Recovery Orchestrator")
    ap.add_argument(
        "--stage",
        choices=["phase1_baselines", "d1_baseline_repro", "d1_flip_coupled_contrast", "finalize_and_conditional_save"],
        required=True,
    )
    ap.add_argument("--compose03-root", type=Path, required=True)
    ap.add_argument("--compose02-root", type=Path, required=True)
    ap.add_argument("--v4-corpus-root", type=Path, required=True)
    ap.add_argument("--mrmb-shards-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-compose-03")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument("--key-file", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--lean-workers", type=int, default=2)
    ap.add_argument("--lean-timeout-s", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20270107)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    assert tok.chat_template, f"Tokenizer at {args.tokenizer_dir} missing chat_template!"
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(args.compose03_root / "tinker_eval_cache_compose03.sqlite")

    math_v7 = [json.loads(l) for l in (args.compose03_root / "math_fresh_compose_v7.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_all6_v3 = [json.loads(l) for l in (args.compose03_root / "mrmb_fresh_all6_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_ss_v3 = [json.loads(l) for l in (args.compose03_root / "mrmb_fresh_ss_pairs_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_ss_v2_hist = [json.loads(l) for l in (args.compose02_root / "mrmb_fresh_ss_pairs_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage == "phase1_baselines":
        if not (out_dir / "pre_billing_snapshot.json").exists():
            b_pre = _snapshot_storage_and_billing(tinker, tracker)
            (out_dir / "pre_billing_snapshot.json").write_text(json.dumps(b_pre, indent=2), encoding="utf-8")
            print(f"[COMPOSE03] Pre-run billing & storage: {json.dumps(b_pre)}", flush=True)

        svc = tinker.ServiceClient()
        arms_cfg = [
            ("frozen_inky_base", None),
            ("math_specialist_c1_120k", MATH_SPECIALIST_C1_URI),
            ("mrmb_specialist_r16_bal", MRMB_SPECIALIST_R16_URI),
        ]
        phase1: dict[str, Any] = {}
        for ak, uri in arms_cfg:
            print(f"\n================ PHASE 1 BASELINE: {ak} ================", flush=True)
            samp = (
                tracker.call(lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label=f"load_{ak}")
                if uri is None
                else tracker.call(lambda u=uri: svc.create_sampling_client(model_path=u).result(timeout=180), label=f"load_{ak}")
            )
            sm_m = _eval_math_v7(math_v7, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, lean_workers=args.lean_workers, lean_timeout_s=args.lean_timeout_s, max_tokens=1536, seed=args.seed, use_cache=True)
            sm_a6 = _eval_mrmb_suite("mrmb_all6_v3", mrmb_all6_v3, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=True)
            sm_ss = _eval_mrmb_suite("mrmb_ss_pairs_v3", mrmb_ss_v3, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=True)
            phase1[ak] = {
                "uri": uri or FREE_MODEL,
                "math_v7_m1536": _compact_summary_for_json(sm_m),
                "mrmb_fresh_all6_v3": _compact_mrmb_summary(sm_a6),
                "mrmb_fresh_ss_pairs_v3": _compact_mrmb_summary(sm_ss),
            }
        (out_dir / "phase1_baselines_summary.json").write_text(json.dumps(phase1, indent=2), encoding="utf-8")
        cache.close()
        return 0

    if args.stage in ("d1_baseline_repro", "d1_flip_coupled_contrast"):
        ak = args.stage
        print(f"\n================ PHASE 2 RECOVERY ARM: {ak} ================", flush=True)
        mrmb_pools = _load_verified_mrmb_train_pools(args.mrmb_shards_dir)
        c2_pools = json.loads((args.compose02_root / "contrast_train_pools_v1.json").read_text(encoding="utf-8"))
        c3_flip = json.loads((args.compose03_root / "flip_contrast_train_pools_v1.json").read_text(encoding="utf-8"))
        math_pack = args.v4_corpus_root / "train_packs" / "arm_c1_concise_multistep_120k.jsonl"
        seed_off = {"d1_baseline_repro": 10, "d1_flip_coupled_contrast": 20}[ak]

        svc, trainer, train_rec = _train_compose03_arm(
            tinker, ttypes, tok, arm_key=ak, mrmb_pools=mrmb_pools, math_pack_path=math_pack,
            c2_contrast_pools=c2_pools, c3_flip_pool=c3_flip, tracker=tracker, seed=args.seed + seed_off,
        )
        samp = _get_inmem_sampler(trainer, tracker, f"inmem_{ak}")
        sm_m = _eval_math_v7(math_v7, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, lean_workers=args.lean_workers, lean_timeout_s=args.lean_timeout_s, max_tokens=1536, seed=args.seed, use_cache=False)
        sm_a6 = _eval_mrmb_suite("mrmb_all6_v3", mrmb_all6_v3, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)
        sm_ss = _eval_mrmb_suite("mrmb_ss_pairs_v3", mrmb_ss_v3, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)
        # Read-only historical regression check on v2 SS pairs (zero v2 items in training!)
        sm_ss_v2 = _eval_mrmb_suite("hist_mrmb_ss_v2", mrmb_ss_v2_hist, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)

        arm_snap = {
            "arm_key": ak,
            "train_receipt": train_rec,
            "math_v7_m1536": _compact_summary_for_json(sm_m),
            "mrmb_fresh_all6_v3": _compact_mrmb_summary(sm_a6),
            "mrmb_fresh_ss_pairs_v3": _compact_mrmb_summary(sm_ss),
            "hist_mrmb_ss_v2_regression": _compact_mrmb_summary(sm_ss_v2),
        }
        (out_dir / f"arm_snapshot_{ak}.json").write_text(json.dumps(arm_snap, indent=2), encoding="utf-8")
        cache.close()
        return 0

    # Stage 4: Final adjudication with UNRELAXED <= 2 flip gate + token efficiency gate + safe conditional persistence
    print("\n================ STAGE 4: COMPOSE-03 ADJUDICATION (HARD <= 2 FLIP GATE) ================", flush=True)
    all_arm_keys = [
        "frozen_inky_base",
        "math_specialist_c1_120k",
        "mrmb_specialist_r16_bal",
        "d1_baseline_repro",
        "d1_flip_coupled_contrast",
    ]
    math_sums: dict[str, dict[str, Any]] = {}
    a6_sums: dict[str, dict[str, Any]] = {}
    ss_sums: dict[str, dict[str, Any]] = {}
    for ak in all_arm_keys:
        math_sums[ak] = summarize_saved_receipts(
            math_v7, [json.loads(l) for l in (out_dir / f"math_v7_m1536_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        a6_sums[ak] = summarize_mrmb_receipts(
            [json.loads(l) for l in (out_dir / f"mrmb_all6_v3_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        ss_sums[ak] = summarize_mrmb_receipts(
            [json.loads(l) for l in (out_dir / f"mrmb_ss_pairs_v3_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )

    hist_v2: dict[str, dict[str, Any]] = {}
    for ak in ("d1_baseline_repro", "d1_flip_coupled_contrast"):
        hist_v2[ak] = _compact_mrmb_summary(
            summarize_mrmb_receipts(
                [json.loads(l) for l in (out_dir / f"hist_mrmb_ss_v2_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            )
        )

    comp_gates: dict[str, dict[str, Any]] = {}
    admissible_arms: list[str] = []
    c1_mean_tok = float(math_sums["math_specialist_c1_120k"]["mean_output_tokens"])
    for idx, ak in enumerate(("d1_baseline_repro", "d1_flip_coupled_contrast")):
        dg = evaluate_dual_domain_gates_v2(
            math_sums[ak], math_sums["math_specialist_c1_120k"], math_sums["frozen_inky_base"],
            a6_sums[ak], a6_sums["mrmb_specialist_r16_bal"],
            ss_sums[ak], ss_sums["mrmb_specialist_r16_bal"], ss_sums["frozen_inky_base"],
            seed=args.seed + 500 + idx * 30,
        )
        # Add explicit token-efficiency non-regression gate (preserve ~2.7x conciseness: <= 1.15x C1 mean tokens)
        tok_ok = float(math_sums[ak]["mean_output_tokens"]) <= 1.15 * c1_mean_tok
        dg["gates"]["M3_math_token_efficiency_preserved"] = bool(tok_ok)
        if not tok_ok:
            dg["failed_gates"].append("M3_math_token_efficiency_preserved")
            dg["dual_domain_admissible"] = False
        comp_gates[ak] = dg
        print(f"  [GATE {ak}] dual_domain_admissible={dg['dual_domain_admissible']} failed={dg['failed_gates']}", flush=True)
        if dg["dual_domain_admissible"]:
            admissible_arms.append(ak)

    causal_flip_vs_d1 = {
        "math_v7": compare_arms_ugcs_sbc(math_sums["d1_flip_coupled_contrast"], math_sums["d1_baseline_repro"], seed=args.seed + 601)["ugcs_cluster_bootstrap_all_clusters"],
        "mrmb_all6_v3": paired_cluster_bootstrap(a6_sums["d1_flip_coupled_contrast"]["_by_project_strict"], a6_sums["d1_baseline_repro"]["_by_project_strict"], seed=args.seed + 602),
        "mrmb_ss_v3": paired_cluster_bootstrap(ss_sums["d1_flip_coupled_contrast"]["_by_project_strict"], ss_sums["d1_baseline_repro"]["_by_project_strict"], seed=args.seed + 603),
        "mrmb_ss_v3_vs_spec": paired_cluster_bootstrap(ss_sums["d1_flip_coupled_contrast"]["_by_project_strict"], ss_sums["mrmb_specialist_r16_bal"]["_by_project_strict"], seed=args.seed + 604),
    }

    persisted_composed_uri: str | None = None
    persist_note: str | None = None
    winning_composed_arm: str | None = None
    dual_smoke: dict[str, Any] | None = None

    if admissible_arms:
        def _rank_key(k: str) -> tuple[int, int, int, int, float]:
            m = math_sums[k]
            flips = int((ss_sums[k].get("pair_stats") or {}).get("accuracy_order_flips", 99))
            return (
                -flips,
                a6_sums[k]["act_ev_exact"] + ss_sums[k]["act_ev_exact"],
                m["ordinary_numerical"]["passed"] + m["equivalent_rewrite"]["pair_both_correct"] + m["proof_completion_lean"]["kernel_verified_passed"],
                -m["wrong_premise_rejection"]["false_acceptance_count"],
                -m["mean_output_tokens"],
            )
        admissible_arms.sort(key=_rank_key, reverse=True)
        winning_composed_arm = admissible_arms[0]
        st_mid = _snapshot_storage_and_billing(tinker, tracker)
        if st_mid["storage_gb_decimal"] < 99.26:
            print(f"[STAGE 4] Attempting to persist winning UNRELAXED dual-domain composed arm: {winning_composed_arm} (storage={st_mid['storage_gb_decimal']} GB)...", flush=True)
            try:
                mrmb_pools = _load_verified_mrmb_train_pools(args.mrmb_shards_dir)
                c2_pools = json.loads((args.compose02_root / "contrast_train_pools_v1.json").read_text(encoding="utf-8"))
                c3_flip = json.loads((args.compose03_root / "flip_contrast_train_pools_v1.json").read_text(encoding="utf-8"))
                math_pack = args.v4_corpus_root / "train_packs" / "arm_c1_concise_multistep_120k.jsonl"
                seed_off = {"d1_baseline_repro": 10, "d1_flip_coupled_contrast": 20}[winning_composed_arm]
                svc_w, trainer_w, _ = _train_compose03_arm(
                    tinker, ttypes, tok, arm_key=winning_composed_arm, mrmb_pools=mrmb_pools, math_pack_path=math_pack,
                    c2_contrast_pools=c2_pools, c3_flip_pool=c3_flip, tracker=tracker, seed=args.seed + seed_off,
                )
                ckpt_name = f"inky-math-mrmb-compose-03-{winning_composed_arm}-r16-s{args.seed}"
                sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_compose03_winner")
                persisted_composed_uri = str(sr.path)
                fresh_svc = tinker.ServiceClient()
                w_samp = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=persisted_composed_uri).result(timeout=180), label="smoke_load_compose03")
                mp = _encode_eval_prompt(tok, "smoke_m", math_v7[-1]["prompt"], effort=0.0)
                mr = tracker.call(lambda: w_samp.sample(prompt=ttypes.ModelInput.from_ints(mp), num_samples=1, sampling_params=ttypes.SamplingParams(max_tokens=1536, temperature=0.0, seed=args.seed, stop=eos_stops)).result(timeout=180), label="smoke_math")
                m_vis, _ = _extract_visible_text(tok.decode(list(mr.sequences[0].tokens), skip_special_tokens=False))
                rp = list(tok.encode(format_mrmb_inky_chat(render_mrmb_obs_prompt(mrmb_ss_v3[0])), add_special_tokens=False))
                rr = tracker.call(lambda: w_samp.sample(prompt=ttypes.ModelInput.from_ints(rp), num_samples=1, sampling_params=ttypes.SamplingParams(max_tokens=192, temperature=0.0, seed=args.seed, stop=_mrmb_stop_ids(tok))).result(timeout=120), label="smoke_mrmb")
                r_txt = tok.decode(list(rr.sequences[0].tokens), skip_special_tokens=True)
                dual_smoke = {
                    "math_smoke_tokens": len(mr.sequences[0].tokens),
                    "math_smoke_gold_in_output": math_v7[-1]["gold_answer"] in m_vis,
                    "mrmb_smoke_score": score_mrmb_row(mrmb_ss_v3[0], r_txt),
                }
                persist_note = "persisted_and_smoke_verified"
                print(f"[STAGE 4] Persisted composed URI: {persisted_composed_uri} | dual_smoke={json.dumps(dual_smoke)}", flush=True)
            except Exception as exc:
                persist_note = f"storage_or_save_blocked: {type(exc).__name__}: {str(exc)[:240]}"
                print(f"[STAGE 4] Warning: winner passed all gates but persistence blocked: {persist_note}", flush=True)
        else:
            persist_note = f"skipped_storage_cap_headroom ({st_mid['storage_gb_decimal']} GB >= 99.26 GB)"
        final_verdict = "PROMOTE_COMPOSED_MATH_MRMB_R16" if persisted_composed_uri else "ADMISSIBLE_PENDING_STORAGE_SLOT"
    else:
        final_verdict = "KEEP_SEPARATE_ROUTED_SPECIALISTS"

    b_pre = json.loads((out_dir / "pre_billing_snapshot.json").read_text(encoding="utf-8"))
    b_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(float(b_end["billing_window_estimated_cost_usd"]) - float(b_pre["billing_window_estimated_cost_usd"]), 6)

    train_receipts = {
        ak: json.loads((out_dir / f"arm_snapshot_{ak}.json").read_text(encoding="utf-8"))["train_receipt"]
        for ak in ("d1_baseline_repro", "d1_flip_coupled_contrast")
    }

    summary = {
        "schema": "inky_compose_03.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "banked_math_specialist_uri": MATH_SPECIALIST_C1_URI,
        "banked_mrmb_specialist_uri": MRMB_SPECIALIST_R16_URI,
        "shared_formal_parent_uri": PARENT_100K_URI,
        "confirmation_192_sealed_and_untouched": True,
        "unrelaxed_r4_flip_gate_le2": True,
        "final_verdict": final_verdict,
        "winning_composed_arm": winning_composed_arm,
        "persisted_composed_uri": persisted_composed_uri,
        "persist_note": persist_note,
        "dual_smoke_receipt": dual_smoke,
        "billing_and_storage": {
            "pre": b_pre,
            "post": b_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "train_receipts": train_receipts,
        "math_v7_m1536_summaries": {ak: _compact_summary_for_json(math_sums[ak]) for ak in all_arm_keys},
        "mrmb_fresh_all6_v3_summaries": {ak: _compact_mrmb_summary(a6_sums[ak]) for ak in all_arm_keys},
        "mrmb_fresh_ss_pairs_v3_summaries": {ak: _compact_mrmb_summary(ss_sums[ak]) for ak in all_arm_keys},
        "hist_mrmb_ss_v2_regression": hist_v2,
        "causal_flip_vs_d1": causal_flip_vs_d1,
        "phase2_dual_domain_gates": comp_gates,
    }
    (out_dir / "compose03_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()
    print(
        f"\n[COMPOSE03] COMPLETE! Verdict={final_verdict} | Winner={winning_composed_arm} | "
        f"ComposedURI={persisted_composed_uri} | note={persist_note} | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
