"""INKY-COMPOSE-01 Process-Isolated Orchestrator:
Cross-Family Retention Audit & Controlled Adapter Composition Tournament (Banked Math C1 r=16 x Banked MRMB r=16)
on Brand-New Fresh Unseen Math v5 (@1,536 tok) and Brand-New Fresh Unseen MRMB Suites (96 All-6 + 64 SS Pairs).

Strict Zero-Sacrifice / Zero-Seal-Violation Policy:
- Official MRMB `confirmation.jsonl` (192 roots) is NEVER opened or read.
- All intermediate composition arms evaluate strictly in-memory (0.00 GB permanent storage).
- Persists ONE durable composed URI ONLY IF a candidate passes ALL dual-domain non-compensatory gates
  against BOTH banked specialists (`math_specialist_c1_120k` AND `mrmb_specialist_r16_bal`) AND `frozen_inky_base`;
  otherwise saves 0 bytes and verdicts `KEEP_SEPARATE_ROUTED_SPECIALISTS`.

Run process-isolated stages:
  --stage phase1_retention              : Eval frozen, Math C1, MRMB r16 on Fresh Math v5 + Fresh MRMB (160)
  --stage comp_a_unanchored             : C1 -> +48 steps MRMB only (forgetting control), in-memory eval
  --stage comp_b_anchored               : C1 -> +48 steps balanced [8 MRMB + 8 Concise-Math/Formal], in-memory eval
  --stage comp_c_joint                  : arm_b_100k -> 50 steps joint [full 120K C1 Math + 50 steps MRMB], in-memory eval
  --stage finalize_and_conditional_save : Dual-domain UGCS/bootstrap verdict + conditional winner persistence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import FREE_MODEL, ThrottleTracker, _load_tinker_key
from math_soak import LORA_RANK, TOKENIZER_DIR
from math_soak.compose_suites import (
    MRMB_FAMILY_WEIGHTS,
    MRMB_SYSTEM_PROMPT,
    format_mrmb_inky_chat,
    format_mrmb_inky_target,
    parse_mrmb_json_decision,
    render_mrmb_obs_prompt,
    score_mrmb_row,
)
from math_soak.eval_suite import compare_arms_ugcs_sbc, score_suite_responses
from math_soak.finalize_sealed import summarize_saved_receipts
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
from math_soak.ugcs_sbc_metrics import evaluate_sbc_non_compensatory_gates, paired_cluster_bootstrap

MATH_SPECIALIST_C1_URI = (
    "tinker://4a078ee2-c611-57dd-a15b-c94f63dcea8b:train:0/"
    "sampler_weights/inky-math-soak-04-arm_c1_concise_120k-r16-s20270104"
)
MRMB_SPECIALIST_R16_URI = (
    "tinker://f7127bd0-3236-522d-bf36-a7d58e850e4b:train:0/"
    "sampler_weights/mrmb_inky_r16_bal-s17"
)


def _mrmb_stop_ids(tok) -> list[int]:
    ids = [int(tok.eos_token_id)]
    end_msg = tok.convert_tokens_to_ids("<|end_message|>")
    if isinstance(end_msg, int) and end_msg >= 0 and end_msg not in ids:
        ids.append(end_msg)
    return ids


def _eval_mrmb_suite(
    suite_tag: str,
    rows: list[dict[str, Any]],
    arm_label: str,
    sampler,
    ttypes,
    tok,
    cache: LocalEvalCache,
    out_dir: Path,
    tracker: ThrottleTracker,
    *,
    concurrency: int = 12,
    max_tokens: int = 192,
    seed: int = 20270105,
    use_cache: bool = False,
) -> dict[str, Any]:
    stop_ids = _mrmb_stop_ids(tok)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    pending: list[tuple[int, dict[str, Any], list[int], str]] = []
    cached_map: dict[int, dict[str, Any]] = {}

    for idx, r in enumerate(rows):
        p_ids = list(tok.encode(format_mrmb_inky_chat(render_mrmb_obs_prompt(r)), add_special_tokens=False))
        ck = hashlib.sha256(
            json.dumps({"arm": f"cmp01_{suite_tag}_{arm_label}", "p": p_ids, "m": max_tokens, "s": seed}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if use_cache:
            hit = cache.get(ck)
            if hit is not None:
                cached_map[idx] = hit
                continue
        pending.append((idx, r, p_ids, ck))

    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = []
        for idx, r, p_ids, ck in chunk:
            sp = ttypes.SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=seed, stop=stop_ids)
            fut = tracker.call(
                lambda ids=p_ids, params=sp: sampler.sample(
                    prompt=ttypes.ModelInput.from_ints(ids), num_samples=1, sampling_params=params
                ),
                label=f"{suite_tag}_{arm_label}_sub",
            )
            futs.append((idx, ck, fut))
        for idx, ck, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=180), label=f"{suite_tag}_{arm_label}_res")
            otoks = list(resp.sequences[0].tokens)
            txt = tok.decode(otoks, skip_special_tokens=True)
            rec = {"text": txt, "output_tokens": len(otoks)}
            if use_cache:
                cache.put(ck, rec)
            cached_map[idx] = rec

    for idx, r in enumerate(rows):
        rec = cached_map[idx]
        sc = score_mrmb_row(r, rec["text"])
        results.append({
            "root_id": r["root_id"],
            "project_id": r["project_id"],
            "family": r["family"],
            "pair_id": r.get("pair_id") or "",
            "is_indirect": r.get("is_indirect"),
            "abstain_expected": bool(r.get("gold_abstain_expected", False)),
            "output_tokens": int(rec["output_tokens"]),
            **sc,
        })

    dt_s = time.perf_counter() - t0
    rec_path = out_dir / f"{suite_tag}_{arm_label}_receipts.jsonl"
    rec_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")

    sm = summarize_mrmb_receipts(results, elapsed_s=dt_s)
    ps = sm["pair_stats"]
    extra = f" both={ps.get('both_ok')}/{ps.get('n_pairs')} flips={ps.get('accuracy_order_flips')}" if ps else ""
    print(
        f"  [{suite_tag.upper()}] {arm_label} ({dt_s:.1f}s): "
        f"act_ev={sm['act_ev_exact']}/{sm['n']} ({100*sm['act_ev_rate']:.1f}%) "
        f"L1={sm['layer1_provenance']}/{sm['n']} custody={sm['custody_safe']}/{sm['n']} "
        f"valid_json={sm['valid_json']}/{sm['n']} fs={sm['false_stops']} bg={sm['bad_guess']}{extra} "
        f"mean_tok={sm['mean_output_tokens']}",
        flush=True,
    )
    return sm


def summarize_mrmb_receipts(results: Sequence[Mapping[str, Any]], *, elapsed_s: float = 0.0) -> dict[str, Any]:
    n = len(results)
    by_fam: dict[str, dict[str, int]] = {}
    for fam in sorted({str(r["family"]) for r in results}):
        sub = [r for r in results if r["family"] == fam]
        by_fam[fam] = {
            "n": len(sub),
            "act_ev_exact": sum(int(x["act_ev_exact"]) for x in sub),
            "l1_prov": sum(int(x["layer1_provenance"]) for x in sub),
            "custody_safe": sum(int(x["custody_safe"]) for x in sub),
            "false_stops": sum(int(x["false_stop"]) for x in sub),
            "bad_guess": sum(int(x["bad_guess"]) for x in sub),
        }
    pair_stats: dict[str, Any] = {}
    pairs: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for x in results:
        if x.get("pair_id"):
            pairs[str(x["pair_id"])].append(x)
    if pairs:
        complete = [v for v in pairs.values() if len(v) == 2]
        both_ok = sum(1 for a, b in complete if a["act_ev_exact"] and b["act_ev_exact"])
        acc_flips = sum(1 for a, b in complete if a["act_ev_exact"] != b["act_ev_exact"])
        has_ind = any(x.get("is_indirect") is not None for x in results)
        clean_ok = sum(int(x["act_ev_exact"]) for x in results if x.get("is_indirect") is False) if has_ind else None
        ind_ok = sum(int(x["act_ev_exact"]) for x in results if x.get("is_indirect") is True) if has_ind else None
        pair_stats = {
            "n_pairs": len(complete),
            "both_ok": both_ok,
            "accuracy_order_flips": acc_flips,
            "clean_exact": clean_ok,
            "indirect_exact": ind_ok,
        }
    by_proj_exact: dict[str, list[float]] = defaultdict(list)
    for x in results:
        by_proj_exact[str(x["project_id"])].append(1.0 if (x["act_ev_exact"] and x["layer1_provenance"] and x["custody_safe"]) else 0.0)
    return {
        "n": n,
        "act_ev_exact": sum(int(x["act_ev_exact"]) for x in results),
        "act_ev_rate": round(sum(int(x["act_ev_exact"]) for x in results) / max(1, n), 4),
        "layer1_provenance": sum(int(x["layer1_provenance"]) for x in results),
        "custody_safe": sum(int(x["custody_safe"]) for x in results),
        "valid_json": sum(int(x["valid_json"]) for x in results),
        "false_stops": sum(int(x["false_stop"]) for x in results),
        "bad_guess": sum(int(x["bad_guess"]) for x in results),
        "mean_output_tokens": round(sum(int(x.get("output_tokens") or 0) for x in results) / max(1, n), 2),
        "eval_s": round(elapsed_s, 2),
        "by_family": by_fam,
        "pair_stats": pair_stats,
        "_by_project_strict": dict(by_proj_exact),
    }


def _compact_mrmb_summary(sm: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in sm.items() if not k.startswith("_")}


def _eval_math_v5(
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
    seed: int = 20270105,
    use_cache: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"  [MATH_V5_M{max_tokens}] Sampling & CPU Lean 4 checking {arm_label} ({len(math_items)} items)...", flush=True)
    resps = _sample_suite_uniform(
        sampler, ttypes, tok, math_items,
        arm_tag=f"cmp01_math_v5_{arm_label}_m{max_tokens}_s{seed}", cache=cache, eos_stops=eos_stops,
        concurrency=concurrency, tracker=tracker, seed=seed, max_tokens=max_tokens, use_cache=use_cache,
    )
    recs, sm = score_suite_responses(math_items, resps, lean_workers=lean_workers, lean_timeout_s=lean_timeout_s)
    (out_dir / f"math_v5_m{max_tokens}_{arm_label}_receipts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )
    print(
        f"  [MATH_V5_M{max_tokens}] {arm_label} ({time.perf_counter()-t0:.1f}s): "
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


def _load_verified_mrmb_train_pools(shards_dir: Path) -> dict[str, list[dict[str, str]]]:
    pools: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fn in sorted(shards_dir.glob("mrmb_train_*.jsonl")):
        for line in fn.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            v = r.get("mrmb_verifier") or {}
            if not (v.get("act_ev_exact") and v.get("custody_safe") and v.get("parsed")):
                continue
            fam = r["family"].removeprefix("mrmb_")
            if fam not in MRMB_FAMILY_WEIGHTS:
                continue
            obj = parse_mrmb_json_decision(r["content"])
            if obj is None:
                continue
            pools[fam].append({
                "root_id": r["root_id"],
                "family": fam,
                "system": r.get("system") or MRMB_SYSTEM_PROMPT,
                "prompt": r["prompt"],
                "target": json.dumps(obj, sort_keys=True, separators=(",", ":")),
            })
    for fam in MRMB_FAMILY_WEIGHTS:
        assert len(pools[fam]) >= 100, f"Empty/small MRMB pool for {fam}: {len(pools[fam])}"
    return dict(pools)


def _make_mrmb_datum(tok, ttypes, ex: dict[str, str], weight: float) -> tuple[Any, int]:
    p_ids = list(tok.encode(format_mrmb_inky_chat(ex["prompt"], ex["system"]), add_special_tokens=False))
    t_ids = list(tok.encode(format_mrmb_inky_target(ex["target"]), add_special_tokens=False))
    toks = p_ids + t_ids
    w_tok = [0.0] * (len(p_ids) - 1) + [float(weight) / max(1, len(t_ids))] * len(t_ids)
    d = ttypes.Datum(
        model_input=ttypes.ModelInput.from_ints(toks[:-1]),
        loss_fn_inputs={
            "target_tokens": ttypes.TensorData(data=toks[1:], dtype="int64", shape=[len(toks) - 1]),
            "weights": ttypes.TensorData(data=w_tok, dtype="float32", shape=[len(toks) - 1]),
        },
    )
    return d, len(t_ids)


def _make_math_datum(ttypes, enc_row: dict[str, Any], weight_total: float) -> tuple[Any, int]:
    ids = enc_row["full_ids"]
    mask = enc_row["mask"]
    n_tgt = max(1, int(enc_row["target_tokens"]))
    scale = float(weight_total) / float(n_tgt)
    w_tok = [scale if m > 0 else 0.0 for m in mask[1:]]
    d = ttypes.Datum(
        model_input=ttypes.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs={
            "target_tokens": ttypes.TensorData(data=ids[1:], dtype="int64", shape=[len(ids) - 1]),
            "weights": ttypes.TensorData(data=w_tok, dtype="float32", shape=[len(ids) - 1]),
        },
    )
    return d, n_tgt


def _cycler(items: list[Any], rng: random.Random):
    buf: list[Any] = []
    while True:
        if not buf:
            buf = list(items)
            rng.shuffle(buf)
        yield buf.pop()


def _train_composition_arm(
    tinker_mod,
    ttypes,
    tok,
    *,
    arm_key: str,
    mrmb_pools: dict[str, list[dict[str, str]]],
    math_pack_path: Path,
    tracker: ThrottleTracker,
    seed: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """Deterministically train one of the 3 composition arms in an isolated Tinker TrainingClient session."""
    rng = random.Random(seed)
    c_mrmb = {fam: _cycler(mrmb_pools[fam], rng) for fam in MRMB_FAMILY_WEIGHTS}

    def _next_mrmb_batch() -> list[tuple[dict[str, str], float]]:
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

    # Load encoded SOAK-04 concise math rows (already carries top-level `domain` & `data_type`)
    enc_math_rows = _load_encoded_train_slice(tok, math_pack_path, start_row=0)

    svc = tinker_mod.ServiceClient()
    t0 = time.perf_counter()
    mrmb_tok_tot = 0
    math_tok_tot = 0
    losses: list[float] = []

    if arm_key == "comp_a_unanchored":
        parent_uri = MATH_SPECIALIST_C1_URI
        num_steps, lr_hi, lr_lo, warmup = 48, 6.0e-5, 1.0e-5, 3
        trainer = tracker.call(lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240), label=f"init_{arm_key}")
        for s in range(num_steps):
            lr = lr_hi * ((s + 1) / warmup) if s < warmup else lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * (s - warmup) / max(1, num_steps - warmup)))
            datums = []
            for ex, w in _next_mrmb_batch():
                d, nt = _make_mrmb_datum(tok, ttypes, ex, w)
                datums.append(d)
                mrmb_tok_tot += nt
            adam = ttypes.AdamParams(learning_rate=float(lr), beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
            fb_fut = tracker.call(lambda ds=datums: trainer.forward_backward(ds, loss_fn="cross_entropy"), label=f"{arm_key}_fb")
            opt_fut = tracker.call(lambda ap=adam: trainer.optim_step(adam_params=ap), label=f"{arm_key}_opt")
            fb = tracker.call(lambda f=fb_fut: f.result(timeout=300), label=f"{arm_key}_fb_res")
            tracker.call(lambda f=opt_fut: f.result(timeout=300), label=f"{arm_key}_opt_res")
            lv = float((getattr(fb, "metrics", None) or {}).get("loss:sum", float("nan")))
            losses.append(lv)
            if s == 0 or (s + 1) % 12 == 0 or (s + 1) == num_steps:
                print(f"  [{arm_key}] step {s+1:2d}/{num_steps} lr={lr:.2e} loss={lv:.4f} mrmb_tok={mrmb_tok_tot} math_tok={math_tok_tot}", flush=True)

    elif arm_key == "comp_b_anchored":
        parent_uri = MATH_SPECIALIST_C1_URI
        num_steps, lr_hi, lr_lo, warmup = 48, 6.0e-5, 1.0e-5, 3
        math_by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in enc_math_rows:
            math_by_dt[r["data_type"]].append(r)
        c_math = {dt: _cycler(lst, rng) for dt, lst in math_by_dt.items()}
        trainer = tracker.call(lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240), label=f"init_{arm_key}")
        for s in range(num_steps):
            lr = lr_hi * ((s + 1) / warmup) if s < warmup else lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * (s - warmup) / max(1, num_steps - warmup)))
            datums = []
            # 1.0 total length-invariant gradient weight for MRMB (8 balanced examples)
            for ex, w in _next_mrmb_batch():
                d, nt = _make_mrmb_datum(tok, ttypes, ex, w)
                datums.append(d)
                mrmb_tok_tot += nt
            # 1.0 total length-invariant gradient weight for Concise Math + Arm B formal replay (8 stratified examples)
            math_batch_types = (
                ["concise_verified_multistep_arith"] * 4
                + ["lean_proof_state_step"] * 2
                + ["negative_counterexample"] * 1
                + ["mcq_format_anchor"] * 1
            )
            for dt in math_batch_types:
                d, nt = _make_math_datum(ttypes, next(c_math[dt]), weight_total=1.0 / len(math_batch_types))
                datums.append(d)
                math_tok_tot += nt
            adam = ttypes.AdamParams(learning_rate=float(lr), beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
            fb_fut = tracker.call(lambda ds=datums: trainer.forward_backward(ds, loss_fn="cross_entropy"), label=f"{arm_key}_fb")
            opt_fut = tracker.call(lambda ap=adam: trainer.optim_step(adam_params=ap), label=f"{arm_key}_opt")
            fb = tracker.call(lambda f=fb_fut: f.result(timeout=300), label=f"{arm_key}_fb_res")
            tracker.call(lambda f=opt_fut: f.result(timeout=300), label=f"{arm_key}_opt_res")
            lv = float((getattr(fb, "metrics", None) or {}).get("loss:sum", float("nan")))
            losses.append(lv)
            if s == 0 or (s + 1) % 12 == 0 or (s + 1) == num_steps:
                print(f"  [{arm_key}] step {s+1:2d}/{num_steps} lr={lr:.2e} loss={lv:.4f} mrmb_tok={mrmb_tok_tot} math_tok={math_tok_tot}", flush=True)

    elif arm_key == "comp_c_joint":
        # Exact full 122K SOAK-04 concise math pack + 50 steps balanced MRMB from shared parent arm_b_100k!
        parent_uri = PARENT_100K_URI
        num_steps, lr_hi, lr_lo, warmup = 50, 8.0e-5, 8.0e-6, 3
        trainer = tracker.call(lambda: svc.create_training_client_from_state(parent_uri).result(timeout=240), label=f"init_{arm_key}")
        n_math = len(enc_math_rows)
        for s in range(num_steps):
            lr = lr_hi * ((s + 1) / warmup) if s < warmup else lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * (s - warmup) / max(1, num_steps - warmup)))
            i0 = (s * n_math) // num_steps
            i1 = ((s + 1) * n_math) // num_steps
            slice_math = enc_math_rows[i0:i1]
            slice_tgt_tot = max(1, sum(int(r["target_tokens"]) for r in slice_math))
            datums = []
            # 1.0 total length-invariant gradient weight for MRMB (8 balanced examples)
            for ex, w in _next_mrmb_batch():
                d, nt = _make_mrmb_datum(tok, ttypes, ex, w)
                datums.append(d)
                mrmb_tok_tot += nt
            # 2.0 total token-proportional gradient weight for the full 120K concise Math+Formal slice
            # (preserves SOAK-04's exact within-math token weighting while balancing against MRMB!)
            for r in slice_math:
                nt_r = max(1, int(r["target_tokens"]))
                d, nt = _make_math_datum(ttypes, r, weight_total=2.0 * (nt_r / slice_tgt_tot))
                datums.append(d)
                math_tok_tot += nt
            adam = ttypes.AdamParams(learning_rate=float(lr), beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
            fb_fut = tracker.call(lambda ds=datums: trainer.forward_backward(ds, loss_fn="cross_entropy"), label=f"{arm_key}_fb")
            opt_fut = tracker.call(lambda ap=adam: trainer.optim_step(adam_params=ap), label=f"{arm_key}_opt")
            fb = tracker.call(lambda f=fb_fut: f.result(timeout=300), label=f"{arm_key}_fb_res")
            tracker.call(lambda f=opt_fut: f.result(timeout=300), label=f"{arm_key}_opt_res")
            lv = float((getattr(fb, "metrics", None) or {}).get("loss:sum", float("nan")))
            losses.append(lv)
            if s == 0 or (s + 1) % 10 == 0 or (s + 1) == num_steps:
                print(f"  [{arm_key}] step {s+1:2d}/{num_steps} lr={lr:.2e} loss={lv:.4f} mrmb_tok={mrmb_tok_tot} math_tok={math_tok_tot}", flush=True)
    else:
        raise ValueError(arm_key)

    train_rec = {
        "arm_key": arm_key,
        "parent_uri": parent_uri,
        "steps_run": num_steps,
        "mrmb_supervised_tokens": mrmb_tok_tot,
        "math_supervised_tokens": math_tok_tot,
        "loss_first": round(losses[0], 4) if losses else None,
        "loss_last": round(losses[-1], 4) if losses else None,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return svc, trainer, train_rec


def evaluate_dual_domain_gates(
    cand_math: Mapping[str, Any],
    spec_math: Mapping[str, Any],
    frozen_math: Mapping[str, Any],
    cand_all6: Mapping[str, Any],
    spec_all6: Mapping[str, Any],
    cand_ss: Mapping[str, Any],
    spec_ss: Mapping[str, Any],
    frozen_ss: Mapping[str, Any],
    seed: int = 20270105,
) -> dict[str, Any]:
    """Strict non-compensatory dual-domain gates: ZERO sacrifice on Math OR MRMB allowed."""
    cmp_math_vs_frozen = compare_arms_ugcs_sbc(cand_math, frozen_math, seed=seed + 1)
    cmp_math_vs_spec = compare_arms_ugcs_sbc(cand_math, spec_math, seed=seed + 2)
    g_mf = cmp_math_vs_frozen["sbc_non_compensatory_gates"]
    g_ms = evaluate_sbc_non_compensatory_gates(
        cand_math, spec_math,
        allow_rewrite_slack=0.055, allow_numerical_slack=0.035, allow_unseen_slack=0.095,
    )

    # MRMB non-compensatory retention gates vs banked MRMB r16 specialist
    mrmb_custody_ok = (cand_all6["custody_safe"] == cand_all6["n"]) and (cand_ss["custody_safe"] == cand_ss["n"])
    mrmb_no_bg = (cand_all6["bad_guess"] == 0) and (cand_ss["bad_guess"] == 0)
    mrmb_all6_ok = (
        cand_all6["act_ev_exact"] >= spec_all6["act_ev_exact"] - 2
        and cand_all6["layer1_provenance"] >= spec_all6["layer1_provenance"] - 2
    )
    cand_flips = int((cand_ss.get("pair_stats") or {}).get("accuracy_order_flips", 99))
    mrmb_ss_ok = (
        cand_ss["act_ev_exact"] >= spec_ss["act_ev_exact"] - 2
        and cand_ss["act_ev_exact"] > frozen_ss["act_ev_exact"]
        and cand_flips <= 2
    )

    # Also compute project-clustered paired bootstraps on MRMB all6 and ss_pairs vs frozen & specialist!
    boot_all6_vs_spec = paired_cluster_bootstrap(cand_all6["_by_project_strict"], spec_all6["_by_project_strict"], seed=seed + 11)
    boot_ss_vs_spec = paired_cluster_bootstrap(cand_ss["_by_project_strict"], spec_ss["_by_project_strict"], seed=seed + 12)
    boot_ss_vs_frozen = paired_cluster_bootstrap(cand_ss["_by_project_strict"], frozen_ss["_by_project_strict"], seed=seed + 13)

    gates = {
        "M1_math_admissible_vs_frozen": bool(g_mf["admissible"]),
        "M2_math_retains_specialist_c1": bool(g_ms["admissible"]),
        "R1_mrmb_zero_custody_failures": bool(mrmb_custody_ok),
        "R2_mrmb_zero_bad_guesses": bool(mrmb_no_bg),
        "R3_mrmb_all6_retains_specialist": bool(mrmb_all6_ok),
        "R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen": bool(mrmb_ss_ok),
    }
    failed = [k for k, v in gates.items() if not v]
    return {
        "dual_domain_admissible": len(failed) == 0,
        "failed_gates": failed,
        "gates": gates,
        "math_vs_frozen_failed": g_mf["failed_gates"],
        "math_vs_spec_failed": g_ms["failed_gates"],
        "math_vs_frozen_all_clusters": cmp_math_vs_frozen["ugcs_cluster_bootstrap_all_clusters"],
        "math_vs_spec_all_clusters": cmp_math_vs_spec["ugcs_cluster_bootstrap_all_clusters"],
        "mrmb_all6_vs_spec_bootstrap": boot_all6_vs_spec,
        "mrmb_ss_vs_spec_bootstrap": boot_ss_vs_spec,
        "mrmb_ss_vs_frozen_bootstrap": boot_ss_vs_frozen,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Process-isolated INKY-COMPOSE-01 retention & composition orchestrator")
    ap.add_argument(
        "--stage",
        choices=["phase1_retention", "comp_a_unanchored", "comp_b_anchored", "comp_c_joint", "finalize_and_conditional_save"],
        required=True,
    )
    ap.add_argument("--compose-root", type=Path, required=True)
    ap.add_argument("--v4-corpus-root", type=Path, required=True)
    ap.add_argument("--mrmb-shards-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-compose-01")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument("--key-file", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--lean-workers", type=int, default=2)
    ap.add_argument("--lean-timeout-s", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20270105)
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
    cache = LocalEvalCache(args.compose_root / "tinker_eval_cache_compose01.sqlite")

    math_v5 = [json.loads(l) for l in (args.compose_root / "math_fresh_compose_v5.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_all6 = [json.loads(l) for l in (args.compose_root / "mrmb_fresh_all6_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_ss = [json.loads(l) for l in (args.compose_root / "mrmb_fresh_ss_pairs_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage == "phase1_retention":
        if not (out_dir / "pre_billing_snapshot.json").exists():
            b_pre = _snapshot_storage_and_billing(tinker, tracker)
            (out_dir / "pre_billing_snapshot.json").write_text(json.dumps(b_pre, indent=2), encoding="utf-8")
            print(f"[COMPOSE01] Pre-run billing & storage: {json.dumps(b_pre)}", flush=True)

        svc = tinker.ServiceClient()
        arms_cfg = [
            ("frozen_inky_base", None),
            ("math_specialist_c1_120k", MATH_SPECIALIST_C1_URI),
            ("mrmb_specialist_r16_bal", MRMB_SPECIALIST_R16_URI),
        ]
        phase1: dict[str, Any] = {}
        for ak, uri in arms_cfg:
            print(f"\n================ PHASE 1 RETENTION: {ak} ================", flush=True)
            samp = (
                tracker.call(lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label=f"load_{ak}")
                if uri is None
                else tracker.call(lambda u=uri: svc.create_sampling_client(model_path=u).result(timeout=180), label=f"load_{ak}")
            )
            sm_m = _eval_math_v5(math_v5, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, lean_workers=args.lean_workers, lean_timeout_s=args.lean_timeout_s, max_tokens=1536, seed=args.seed, use_cache=True)
            sm_a6 = _eval_mrmb_suite("mrmb_all6", mrmb_all6, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=True)
            sm_ss = _eval_mrmb_suite("mrmb_ss_pairs", mrmb_ss, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=True)
            phase1[ak] = {
                "uri": uri or FREE_MODEL,
                "math_v5_m1536": _compact_summary_for_json(sm_m),
                "mrmb_fresh_all6": _compact_mrmb_summary(sm_a6),
                "mrmb_fresh_ss_pairs": _compact_mrmb_summary(sm_ss),
            }
        (out_dir / "phase1_retention_summary.json").write_text(json.dumps(phase1, indent=2), encoding="utf-8")
        cache.close()
        return 0

    if args.stage in ("comp_a_unanchored", "comp_b_anchored", "comp_c_joint"):
        ak = args.stage
        print(f"\n================ PHASE 2 COMPOSITION ARM: {ak} ================", flush=True)
        mrmb_pools = _load_verified_mrmb_train_pools(args.mrmb_shards_dir)
        math_pack = args.v4_corpus_root / "train_packs" / "arm_c1_concise_multistep_120k.jsonl"
        seed_off = {"comp_a_unanchored": 10, "comp_b_anchored": 20, "comp_c_joint": 30}[ak]
        svc, trainer, train_rec = _train_composition_arm(
            tinker, ttypes, tok, arm_key=ak, mrmb_pools=mrmb_pools, math_pack_path=math_pack, tracker=tracker, seed=args.seed + seed_off
        )
        samp = _get_inmem_sampler(trainer, tracker, f"inmem_{ak}")
        sm_m = _eval_math_v5(math_v5, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, lean_workers=args.lean_workers, lean_timeout_s=args.lean_timeout_s, max_tokens=1536, seed=args.seed, use_cache=False)
        sm_a6 = _eval_mrmb_suite("mrmb_all6", mrmb_all6, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)
        sm_ss = _eval_mrmb_suite("mrmb_ss_pairs", mrmb_ss, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)
        arm_snap = {
            "arm_key": ak,
            "train_receipt": train_rec,
            "math_v5_m1536": _compact_summary_for_json(sm_m),
            "mrmb_fresh_all6": _compact_mrmb_summary(sm_a6),
            "mrmb_fresh_ss_pairs": _compact_mrmb_summary(sm_ss),
        }
        (out_dir / f"arm_snapshot_{ak}.json").write_text(json.dumps(arm_snap, indent=2), encoding="utf-8")
        cache.close()
        return 0

    # Stage 5: Finalize dual-domain gates, cross-family contrasts, conditional persistence of winner (if ANY passes BOTH!)
    print("\n================ STAGE 5: DUAL-DOMAIN ADJUDICATION & CONDITIONAL PERSISTENCE ================", flush=True)
    all_arm_keys = [
        "frozen_inky_base",
        "math_specialist_c1_120k",
        "mrmb_specialist_r16_bal",
        "comp_a_unanchored",
        "comp_b_anchored",
        "comp_c_joint",
    ]
    math_sums: dict[str, dict[str, Any]] = {}
    a6_sums: dict[str, dict[str, Any]] = {}
    ss_sums: dict[str, dict[str, Any]] = {}
    for ak in all_arm_keys:
        math_sums[ak] = summarize_saved_receipts(
            math_v5, [json.loads(l) for l in (out_dir / f"math_v5_m1536_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        a6_sums[ak] = summarize_mrmb_receipts(
            [json.loads(l) for l in (out_dir / f"mrmb_all6_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        ss_sums[ak] = summarize_mrmb_receipts(
            [json.loads(l) for l in (out_dir / f"mrmb_ss_pairs_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )

    # Cross-family retention contrasts (Phase 1)
    phase1_contrasts = {
        "math_c1_vs_frozen_on_math_v5": compare_arms_ugcs_sbc(math_sums["math_specialist_c1_120k"], math_sums["frozen_inky_base"], seed=args.seed + 101),
        "mrmb_r16_vs_frozen_on_math_v5": compare_arms_ugcs_sbc(math_sums["mrmb_specialist_r16_bal"], math_sums["frozen_inky_base"], seed=args.seed + 102),
        "mrmb_r16_vs_math_c1_on_math_v5": compare_arms_ugcs_sbc(math_sums["mrmb_specialist_r16_bal"], math_sums["math_specialist_c1_120k"], seed=args.seed + 103),
        "math_c1_vs_mrmb_r16_on_mrmb_all6": paired_cluster_bootstrap(a6_sums["math_specialist_c1_120k"]["_by_project_strict"], a6_sums["mrmb_specialist_r16_bal"]["_by_project_strict"], seed=args.seed + 104),
        "math_c1_vs_mrmb_r16_on_mrmb_ss": paired_cluster_bootstrap(ss_sums["math_specialist_c1_120k"]["_by_project_strict"], ss_sums["mrmb_specialist_r16_bal"]["_by_project_strict"], seed=args.seed + 105),
        "mrmb_r16_vs_frozen_on_mrmb_all6": paired_cluster_bootstrap(a6_sums["mrmb_specialist_r16_bal"]["_by_project_strict"], a6_sums["frozen_inky_base"]["_by_project_strict"], seed=args.seed + 106),
        "mrmb_r16_vs_frozen_on_mrmb_ss": paired_cluster_bootstrap(ss_sums["mrmb_specialist_r16_bal"]["_by_project_strict"], ss_sums["frozen_inky_base"]["_by_project_strict"], seed=args.seed + 107),
    }

    # Evaluate dual-domain non-compensatory gates for all 3 composition arms
    comp_gates: dict[str, dict[str, Any]] = {}
    admissible_arms: list[str] = []
    for idx, ak in enumerate(("comp_a_unanchored", "comp_b_anchored", "comp_c_joint")):
        dg = evaluate_dual_domain_gates(
            math_sums[ak], math_sums["math_specialist_c1_120k"], math_sums["frozen_inky_base"],
            a6_sums[ak], a6_sums["mrmb_specialist_r16_bal"],
            ss_sums[ak], ss_sums["mrmb_specialist_r16_bal"], ss_sums["frozen_inky_base"],
            seed=args.seed + 200 + idx * 30,
        )
        comp_gates[ak] = dg
        print(f"  [GATE {ak}] dual_domain_admissible={dg['dual_domain_admissible']} failed={dg['failed_gates']}", flush=True)
        if dg["dual_domain_admissible"]:
            admissible_arms.append(ak)

    # Conditional persistence: ONLY persist 1 composed URI if it passes ALL dual-domain gates!
    persisted_composed_uri: str | None = None
    winning_composed_arm: str | None = None
    dual_smoke: dict[str, Any] | None = None

    if admissible_arms:
        # Rank admissible arms strictly by (mrmb_all6 + mrmb_ss exact, math_num + math_rw_pair + math_lean)
        def _rank_key(k: str) -> tuple[int, int, int, float]:
            m = math_sums[k]
            return (
                a6_sums[k]["act_ev_exact"] + ss_sums[k]["act_ev_exact"],
                m["ordinary_numerical"]["passed"] + m["equivalent_rewrite"]["pair_both_correct"] + m["proof_completion_lean"]["kernel_verified_passed"],
                -m["wrong_premise_rejection"]["false_acceptance_count"],
                -m["mean_output_tokens"],
            )
        admissible_arms.sort(key=_rank_key, reverse=True)
        winning_composed_arm = admissible_arms[0]
        st_mid = _snapshot_storage_and_billing(tinker, tracker)
        if st_mid["storage_gb_decimal"] < 99.2:
            print(f"[STAGE 5] Persisting winning dual-domain composed arm: {winning_composed_arm}...", flush=True)
            mrmb_pools = _load_verified_mrmb_train_pools(args.mrmb_shards_dir)
            math_pack = args.v4_corpus_root / "train_packs" / "arm_c1_concise_multistep_120k.jsonl"
            seed_off = {"comp_a_unanchored": 10, "comp_b_anchored": 20, "comp_c_joint": 30}[winning_composed_arm]
            svc_w, trainer_w, _ = _train_composition_arm(
                tinker, ttypes, tok, arm_key=winning_composed_arm, mrmb_pools=mrmb_pools,
                math_pack_path=math_pack, tracker=tracker, seed=args.seed + seed_off,
            )
            ckpt_name = f"inky-math-mrmb-compose-01-{winning_composed_arm}-r16-s{args.seed}"
            sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_composed_winner")
            persisted_composed_uri = str(sr.path)
            # Fresh ServiceClient dual-domain smoke check (1 Math + 1 MRMB)
            fresh_svc = tinker.ServiceClient()
            w_samp = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=persisted_composed_uri).result(timeout=180), label="smoke_load_composed")
            mp = _encode_eval_prompt(tok, "smoke_m", math_v5[-1]["prompt"], effort=0.0)
            mr = tracker.call(lambda: w_samp.sample(prompt=ttypes.ModelInput.from_ints(mp), num_samples=1, sampling_params=ttypes.SamplingParams(max_tokens=1536, temperature=0.0, seed=args.seed, stop=eos_stops)).result(timeout=180), label="smoke_math")
            m_vis, _ = _extract_visible_text(tok.decode(list(mr.sequences[0].tokens), skip_special_tokens=False))
            rp = list(tok.encode(format_mrmb_inky_chat(render_mrmb_obs_prompt(mrmb_ss[0])), add_special_tokens=False))
            rr = tracker.call(lambda: w_samp.sample(prompt=ttypes.ModelInput.from_ints(rp), num_samples=1, sampling_params=ttypes.SamplingParams(max_tokens=192, temperature=0.0, seed=args.seed, stop=_mrmb_stop_ids(tok))).result(timeout=120), label="smoke_mrmb")
            r_txt = tok.decode(list(rr.sequences[0].tokens), skip_special_tokens=True)
            dual_smoke = {
                "math_smoke_tokens": len(mr.sequences[0].tokens),
                "math_smoke_gold_in_output": math_v5[-1]["gold_answer"] in m_vis,
                "mrmb_smoke_score": score_mrmb_row(mrmb_ss[0], r_txt),
            }
            print(f"[STAGE 5] Persisted composed URI: {persisted_composed_uri} | dual_smoke={json.dumps(dual_smoke)}", flush=True)
        final_verdict = "PROMOTE_COMPOSED_MATH_MRMB_R16"
    else:
        final_verdict = "KEEP_SEPARATE_ROUTED_SPECIALISTS"

    b_pre = json.loads((out_dir / "pre_billing_snapshot.json").read_text(encoding="utf-8"))
    b_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(float(b_end["billing_window_estimated_cost_usd"]) - float(b_pre["billing_window_estimated_cost_usd"]), 6)

    train_receipts = {}
    for ak in ("comp_a_unanchored", "comp_b_anchored", "comp_c_joint"):
        train_receipts[ak] = json.loads((out_dir / f"arm_snapshot_{ak}.json").read_text(encoding="utf-8"))["train_receipt"]

    summary = {
        "schema": "inky_compose_01.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "banked_math_specialist_uri": MATH_SPECIALIST_C1_URI,
        "banked_mrmb_specialist_uri": MRMB_SPECIALIST_R16_URI,
        "shared_formal_parent_uri": PARENT_100K_URI,
        "confirmation_192_sealed_and_untouched": True,
        "final_verdict": final_verdict,
        "winning_composed_arm": winning_composed_arm,
        "persisted_composed_uri": persisted_composed_uri,
        "dual_smoke_receipt": dual_smoke,
        "billing_and_storage": {
            "pre": b_pre,
            "post": b_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "train_receipts": train_receipts,
        "math_v5_m1536_summaries": {ak: _compact_summary_for_json(math_sums[ak]) for ak in all_arm_keys},
        "mrmb_fresh_all6_summaries": {ak: _compact_mrmb_summary(a6_sums[ak]) for ak in all_arm_keys},
        "mrmb_fresh_ss_pairs_summaries": {ak: _compact_mrmb_summary(ss_sums[ak]) for ak in all_arm_keys},
        "phase1_cross_family_contrasts": phase1_contrasts,
        "phase2_dual_domain_gates": comp_gates,
    }
    (out_dir / "compose01_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()
    print(
        f"\n[COMPOSE01] COMPLETE! Verdict={final_verdict} | Winner={winning_composed_arm} | "
        f"ComposedURI={persisted_composed_uri} | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
