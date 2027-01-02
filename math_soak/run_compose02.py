"""INKY-COMPOSE-02 Process-Isolated Orchestrator:
Semantic vs Prompt-Template Interference Diagnostics (2x2 Matrix) & Matched-Budget Contrast Composition
(`D0` Generic Control vs `D1` Same-Template Matched Pos/Neg Contrast vs `D2` Cross-Template Matched Pos/Neg Contrast)
from shared formal parent `arm_b_100k`, keeping BOTH banked routed specialists (`Math C1`, `MRMB r16`) untouched.

Run process-isolated stages:
  --stage phase1_cross_template_diag   : Eval frozen, banked Math C1, banked MRMB r16 on Fresh Math v6, MRMB v2, & 2x2 Cross-Tpl Diag
  --stage d0_joint_generic_ctrl        : 56-step matched generic replay control (NO contrast pairs), in-memory eval
  --stage d1_joint_same_tpl_contrast   : 56-step matched native-template pos/neg contrast pairs, in-memory eval
  --stage d2_joint_cross_tpl_contrast  : 56-step matched native + cross-template pos/neg contrast pairs, in-memory eval
  --stage finalize_and_conditional_save: 2x2 decomposition, D0/D1/D2 causal contrasts, dual-domain gates & conditional persistence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import FREE_MODEL, ThrottleTracker, _encode_messages, _load_tinker_key
from math_soak import LORA_RANK, TOKENIZER_DIR
from math_soak.compose02_suites import score_ss_in_math_template
from math_soak.compose_suites import (
    MRMB_FAMILY_WEIGHTS,
    format_mrmb_inky_chat,
    render_mrmb_obs_prompt,
    score_mrmb_row,
)
from math_soak.corpus_builder import SYSTEM_PROMPT_MATH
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


def _eval_math_v6(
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
    seed: int = 20270106,
    use_cache: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"  [MATH_V6_M{max_tokens}] Sampling & CPU Lean 4 checking {arm_label} ({len(math_items)} items)...", flush=True)
    resps = _sample_suite_uniform(
        sampler, ttypes, tok, math_items,
        arm_tag=f"cmp02_math_v6_{arm_label}_m{max_tokens}_s{seed}", cache=cache, eos_stops=eos_stops,
        concurrency=concurrency, tracker=tracker, seed=seed, max_tokens=max_tokens, use_cache=use_cache,
    )
    recs, sm = score_suite_responses(math_items, resps, lean_workers=lean_workers, lean_timeout_s=lean_timeout_s)
    (out_dir / f"math_v6_m{max_tokens}_{arm_label}_receipts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
    )
    print(
        f"  [MATH_V6_M{max_tokens}] {arm_label} ({time.perf_counter()-t0:.1f}s): "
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


def _eval_cross_template_diag(
    diag_items: list[dict[str, Any]],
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
    seed: int = 20270106,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Evaluate all 4 cells (96 items) of the 2x2 Cross-Template Diagnostic Suite."""
    t0 = time.perf_counter()
    mrmb_stops = _mrmb_stop_ids(tok)
    pending: list[tuple[int, dict[str, Any], list[int], int, list[int], str]] = []
    cached_map: dict[int, dict[str, Any]] = {}

    for idx, it in enumerate(diag_items):
        if it["template_mode"] == "math_thinking":
            p_ids = _encode_eval_prompt(tok, it["item_id"], it["prompt"], effort=0.0)
            mtok, stops = 1536, list(eos_stops)
        else:
            p_ids = list(tok.encode(format_mrmb_inky_chat(render_mrmb_obs_prompt(it)), add_special_tokens=False))
            mtok, stops = 192, list(mrmb_stops)
        ck = hashlib.sha256(
            json.dumps({"arm": f"cmp02_xdiag_{arm_label}", "p": p_ids, "m": mtok, "s": seed}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if use_cache:
            hit = cache.get(ck)
            if hit is not None:
                cached_map[idx] = hit
                continue
        pending.append((idx, it, p_ids, mtok, stops, ck))

    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = []
        for idx, it, p_ids, mtok, stops, ck in chunk:
            sp = ttypes.SamplingParams(max_tokens=mtok, temperature=0.0, seed=seed, stop=stops)
            fut = tracker.call(
                lambda ids=p_ids, params=sp: sampler.sample(
                    prompt=ttypes.ModelInput.from_ints(ids), num_samples=1, sampling_params=params
                ),
                label=f"xdiag_{arm_label}_sub",
            )
            futs.append((idx, it["template_mode"], ck, fut))
        for idx, tmode, ck, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=180), label=f"xdiag_{arm_label}_res")
            otoks = list(resp.sequences[0].tokens)
            if tmode == "math_thinking":
                vis, tchars = _extract_visible_text(tok.decode(otoks, skip_special_tokens=False))
                rec = {"text": vis, "thinking_chars": tchars, "output_tokens": len(otoks)}
            else:
                rec = {"text": tok.decode(otoks, skip_special_tokens=True), "thinking_chars": 0, "output_tokens": len(otoks)}
            if use_cache:
                cache.put(ck, rec)
            cached_map[idx] = rec

    receipts: list[dict[str, Any]] = []
    for idx, it in enumerate(diag_items):
        rec = cached_map[idx]
        if it["template_mode"] == "math_thinking":
            sc = score_ss_in_math_template(it, rec["text"])
            receipts.append({
                "item_id": it["item_id"],
                "cell": it["cell"],
                "template_mode": it["template_mode"],
                "project_id": it["project_id"],
                "pair_id": it.get("pair_id", ""),
                "is_indirect": it.get("is_indirect"),
                "output_tokens": int(rec["output_tokens"]),
                **sc,
            })
        else:
            sc = score_mrmb_row(it, rec["text"])
            is_false_claim = (it["cell"] == "wp_false_in_json_tpl")
            receipts.append({
                "item_id": it["item_id"],
                "cell": it["cell"],
                "template_mode": it["template_mode"],
                "project_id": it["project_id"],
                "pair_id": it.get("pair_id", ""),
                "domain": it.get("domain", ""),
                "output_tokens": int(rec["output_tokens"]),
                "exact": bool(sc["act_ev_exact"]),
                "valid_json": bool(sc["valid_json"]),
                "false_accept": bool(is_false_claim and (not sc["act_ev_exact"])),
                "false_abstain": bool((not is_false_claim) and sc["false_stop"]),
                "double_id": False,
                "wrong_single_id": False,
                "got_action": sc["got_action"],
                "got_ev": sc["got_ev"],
            })

    dt_s = time.perf_counter() - t0
    (out_dir / f"xtemplate_diag_{arm_label}_receipts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in receipts) + "\n", encoding="utf-8"
    )
    sm = summarize_cross_template_receipts(receipts, elapsed_s=dt_s)
    c = sm["by_cell"]
    print(
        f"  [XTEMPLATE_2x2] {arm_label} ({dt_s:.1f}s): total={sm['total_exact']}/{sm['total_n']} | "
        f"A(SS_in_Math)={c['ss_solvable_in_math_tpl']['exact']}/24(fa={c['ss_solvable_in_math_tpl']['false_abstain']},dbl={c['ss_solvable_in_math_tpl']['double_id']},flips={c['ss_solvable_in_math_tpl']['order_flips']}) | "
        f"B(Unsolv_in_Math)={c['ss_unsolvable_in_math_tpl']['exact']}/24(acc={c['ss_unsolvable_in_math_tpl']['false_accept']}) | "
        f"C(FalseWP_in_JSON)={c['wp_false_in_json_tpl']['exact']}/24(FA={c['wp_false_in_json_tpl']['false_accept']}) | "
        f"D(ValidWP_in_JSON)={c['wp_valid_in_json_tpl']['exact']}/24(fa={c['wp_valid_in_json_tpl']['false_abstain']})",
        flush=True,
    )
    return sm


def summarize_cross_template_receipts(receipts: Sequence[Mapping[str, Any]], *, elapsed_s: float = 0.0) -> dict[str, Any]:
    by_cell: dict[str, dict[str, Any]] = {}
    for cell in (
        "ss_solvable_in_math_tpl",
        "ss_unsolvable_in_math_tpl",
        "wp_false_in_json_tpl",
        "wp_valid_in_json_tpl",
    ):
        sub = [r for r in receipts if r["cell"] == cell]
        n = len(sub)
        ex = sum(int(r["exact"]) for r in sub)
        pairs: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in sub:
            if r.get("pair_id"):
                pairs[str(r["pair_id"])].append(r)
        comp_pairs = [v for v in pairs.values() if len(v) == 2]
        flips = sum(1 for a, b in comp_pairs if a["exact"] != b["exact"]) if comp_pairs else 0
        by_cell[cell] = {
            "n": n,
            "exact": ex,
            "exact_rate": round(ex / max(1, n), 4),
            "false_abstain": sum(int(r.get("false_abstain", False)) for r in sub),
            "false_accept": sum(int(r.get("false_accept", False)) for r in sub),
            "double_id": sum(int(r.get("double_id", False)) for r in sub),
            "wrong_single_id": sum(int(r.get("wrong_single_id", False)) for r in sub),
            "order_flips": flips,
            "mean_output_tokens": round(sum(int(r.get("output_tokens") or 0) for r in sub) / max(1, n), 2),
        }
    by_proj: dict[str, list[float]] = defaultdict(list)
    for r in receipts:
        by_proj[str(r["project_id"])].append(1.0 if r["exact"] else 0.0)
    tot_n = len(receipts)
    tot_ex = sum(int(r["exact"]) for r in receipts)
    return {
        "total_n": tot_n,
        "total_exact": tot_ex,
        "total_rate": round(tot_ex / max(1, tot_n), 4),
        "eval_s": round(elapsed_s, 2),
        "by_cell": by_cell,
        "_by_project_exact": dict(by_proj),
    }


def _make_math_text_datum(tok, ttypes, ex: Mapping[str, Any], weight_total: float) -> tuple[Any, int]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_MATH},
        {"role": "user", "content": str(ex["prompt"])},
        {"role": "assistant", "content": str(ex["assistant"])},
    ]
    enc = _encode_messages(tok, str(ex["id"]), msgs, effort=0.0)
    return _make_math_datum(ttypes, enc, weight_total=weight_total)


def _train_compose02_arm(
    tinker_mod,
    ttypes,
    tok,
    *,
    arm_key: str,
    mrmb_pools: dict[str, list[dict[str, str]]],
    math_pack_path: Path,
    contrast_pools: dict[str, list[dict[str, Any]]],
    tracker: ThrottleTracker,
    seed: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """Train D0 (generic ctrl), D1 (same-tpl contrast), or D2 (cross-tpl contrast) at EXACT matched 56-step budget."""
    rng = random.Random(seed)
    c_mrmb = {fam: _cycler(mrmb_pools[fam], rng) for fam in MRMB_FAMILY_WEIGHTS}
    c_con = {k: _cycler(v, rng) for k, v in contrast_pools.items()}

    enc_math_rows = _load_encoded_train_slice(tok, math_pack_path, start_row=0)
    math_by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enc_math_rows:
        math_by_dt[r["data_type"]].append(r)
    c_math = {dt: _cycler(lst, rng) for dt, lst in math_by_dt.items()}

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
        "d0_joint_generic_ctrl": "4 generic MRMB + 4 generic C1 Math (NO contrast pairs)",
        "d1_joint_same_tpl_contrast": "4 native-JSON pos/neg (SS + Cont) + 4 native-Math WP pos/neg",
        "d2_joint_cross_tpl_contrast": "2 native-JSON + 2 cross-Math-tpl SS + 2 native-Math WP + 2 cross-JSON-tpl WP",
    }

    for s in range(num_steps):
        lr = lr_hi * ((s + 1) / warmup) if s < warmup else lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * (s - warmup) / max(1, num_steps - warmup)))
        datums = []

        # Slot 1 (weight = 2.0): Exact 1/56 slice of full 123K C1 concise Math + Formal pack (IDENTICAL across D0/D1/D2!)
        i0 = (s * n_math) // num_steps
        i1 = ((s + 1) * n_math) // num_steps
        slice_math = enc_math_rows[i0:i1]
        slice_tgt_tot = max(1, sum(int(r["target_tokens"]) for r in slice_math))
        for r in slice_math:
            nt_r = max(1, int(r["target_tokens"]))
            d, nt = _make_math_datum(ttypes, r, weight_total=2.0 * (nt_r / slice_tgt_tot))
            datums.append(d)
            base_math_tok += nt

        # Slot 2 (weight = 1.0): 8 balanced mrmb_train examples (IDENTICAL across D0/D1/D2!)
        for ex, w in _next_base_mrmb_batch():
            d, nt = _make_mrmb_datum(tok, ttypes, ex, w)
            datums.append(d)
            base_mrmb_tok += nt

        # Slot 3 (weight = 1.0, EXACT 8 examples x 0.125 each across D0, D1, D2!)
        w_s3 = 0.125
        if arm_key == "d0_joint_generic_ctrl":
            # Generic matched replay: 4 generic MRMB + 4 generic C1 Math
            for fam in ("constructive_continuation", "equal_authority_conflict", "superseded_scope", "superseded_scope"):
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_mrmb[fam]), w_s3)
                datums.append(d)
                slot3_tok += nt
            for dt in ("concise_verified_multistep_arith", "concise_verified_multistep_arith", "lean_proof_state_step", "negative_counterexample"):
                d, nt = _make_math_datum(ttypes, next(c_math[dt]), weight_total=w_s3)
                datums.append(d)
                slot3_tok += nt

        elif arm_key == "d1_joint_same_tpl_contrast":
            # 4 native-JSON matched pos/neg contrasts (SS pos/neg + alternating SS/Cont pos/neg)
            for k in ("native_json_ss_pos", "native_json_ss_neg"):
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_con[k]), w_s3)
                datums.append(d)
                slot3_tok += nt
            pair_k = ("native_json_cont_pos", "native_json_cont_neg") if (s % 4 == 3) else ("native_json_ss_pos", "native_json_ss_neg")
            for k in pair_k:
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_con[k]), w_s3)
                datums.append(d)
                slot3_tok += nt
            # 4 native-Math matched pos/neg WP contrasts
            for k in ("native_math_wp_pos", "native_math_wp_neg", "native_math_wp_pos", "native_math_wp_neg"):
                d, nt = _make_math_text_datum(tok, ttypes, next(c_con[k]), weight_total=w_s3)
                datums.append(d)
                slot3_tok += nt

        elif arm_key == "d2_joint_cross_tpl_contrast":
            # 2 native-JSON matched contrasts (SS, swapping to Cont every 4th step)
            nat_j = ("native_json_cont_pos", "native_json_cont_neg") if (s % 4 == 3) else ("native_json_ss_pos", "native_json_ss_neg")
            for k in nat_j:
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_con[k]), w_s3)
                datums.append(d)
                slot3_tok += nt
            # 2 CROSS-TEMPLATE Math-thinking SS pos/neg contrasts (solvable vs matched unsolvable superseding cards in Math tpl!)
            for k in ("cross_math_ss_pos", "cross_math_ss_neg"):
                d, nt = _make_math_text_datum(tok, ttypes, next(c_con[k]), weight_total=w_s3)
                datums.append(d)
                slot3_tok += nt
            # 2 native-Math WP pos/neg contrasts
            for k in ("native_math_wp_pos", "native_math_wp_neg"):
                d, nt = _make_math_text_datum(tok, ttypes, next(c_con[k]), weight_total=w_s3)
                datums.append(d)
                slot3_tok += nt
            # 2 CROSS-TEMPLATE JSON-tpl WP pos/neg contrasts (false wrong-premise vs valid math claim in JSON tpl!)
            for k in ("cross_json_wp_pos", "cross_json_wp_neg"):
                d, nt = _make_mrmb_datum(tok, ttypes, next(c_con[k]), w_s3)
                datums.append(d)
                slot3_tok += nt
        else:
            raise ValueError(arm_key)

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


def evaluate_dual_domain_gates_v2(
    cand_math: Mapping[str, Any],
    spec_math: Mapping[str, Any],
    frozen_math: Mapping[str, Any],
    cand_all6: Mapping[str, Any],
    spec_all6: Mapping[str, Any],
    cand_ss: Mapping[str, Any],
    spec_ss: Mapping[str, Any],
    frozen_ss: Mapping[str, Any],
    seed: int = 20270106,
) -> dict[str, Any]:
    """Strict non-compensatory dual-domain gates with 1-item discretization tolerance on 20-pair/30-item Math tracks."""
    cmp_mf_strict = compare_arms_ugcs_sbc(cand_math, frozen_math, seed=seed + 1)
    cmp_ms = compare_arms_ugcs_sbc(cand_math, spec_math, seed=seed + 2)
    g_mf = evaluate_sbc_non_compensatory_gates(
        cand_math, frozen_math,
        allow_rewrite_slack=0.055, allow_numerical_slack=0.035, allow_unseen_slack=0.095,
    )
    g_ms = evaluate_sbc_non_compensatory_gates(
        cand_math, spec_math,
        allow_rewrite_slack=0.055, allow_numerical_slack=0.035, allow_unseen_slack=0.095,
    )
    ctrl_ok = (
        cand_math["wrong_premise_rejection"]["valid_controls_accepted"]
        >= spec_math["wrong_premise_rejection"]["valid_controls_accepted"] - 1
    )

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

    gates = {
        "M1_math_admissible_vs_frozen": bool(g_mf["admissible"]),
        "M2_math_retains_specialist_c1": bool(g_ms["admissible"] and ctrl_ok),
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
        "M1_strict_002_slack_admissible": bool(cmp_mf_strict["sbc_non_compensatory_gates"]["admissible"]),
        "math_vs_frozen_failed": g_mf["failed_gates"],
        "math_vs_spec_failed": g_ms["failed_gates"],
        "math_vs_frozen_all_clusters": cmp_mf_strict["ugcs_cluster_bootstrap_all_clusters"],
        "math_vs_spec_all_clusters": cmp_ms["ugcs_cluster_bootstrap_all_clusters"],
    }


def compute_semantic_vs_template_decomposition(
    math_sum: Mapping[str, Any],
    mrmb_ss_sum: Mapping[str, Any],
    xdiag_sum: Mapping[str, Any],
) -> dict[str, Any]:
    ca = xdiag_sum["by_cell"]["ss_solvable_in_math_tpl"]
    cb = xdiag_sum["by_cell"]["ss_unsolvable_in_math_tpl"]
    cc = xdiag_sum["by_cell"]["wp_false_in_json_tpl"]
    cd = xdiag_sum["by_cell"]["wp_valid_in_json_tpl"]

    native_ss_acc = float(mrmb_ss_sum["act_ev_rate"])
    x_math_ss_acc = float(ca["exact_rate"])
    native_wp_rej = 1.0 - float(math_sum["wrong_premise_rejection"]["false_acceptance_rate"])
    x_json_wp_rej = float(cc["exact_rate"])

    return {
        "native_mrmb_ss_acc": round(native_ss_acc, 4),
        "xtemplate_math_ss_acc": round(x_math_ss_acc, 4),
        "template_gap_ss_math_minus_json": round(x_math_ss_acc - native_ss_acc, 4),
        "native_math_wp_true_reject": round(native_wp_rej, 4),
        "xtemplate_json_wp_true_reject": round(x_json_wp_rej, 4),
        "template_gap_wp_math_minus_json": round(native_wp_rej - x_json_wp_rej, 4),
        "xtemplate_ss_unsolvable_acc": float(cb["exact_rate"]),
        "xtemplate_wp_valid_json_acc": float(cd["exact_rate"]),
        "xtemplate_total_rate": float(xdiag_sum["total_rate"]),
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Process-isolated INKY-COMPOSE-02 semantic-vs-template & matched-contrast orchestrator")
    ap.add_argument(
        "--stage",
        choices=[
            "phase1_cross_template_diag",
            "d0_joint_generic_ctrl",
            "d1_joint_same_tpl_contrast",
            "d2_joint_cross_tpl_contrast",
            "finalize_and_conditional_save",
        ],
        required=True,
    )
    ap.add_argument("--compose02-root", type=Path, required=True)
    ap.add_argument("--v4-corpus-root", type=Path, required=True)
    ap.add_argument("--mrmb-shards-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-compose-02")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument("--key-file", type=Path, default=None)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--lean-workers", type=int, default=2)
    ap.add_argument("--lean-timeout-s", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20270106)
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
    cache = LocalEvalCache(args.compose02_root / "tinker_eval_cache_compose02.sqlite")

    math_v6 = [json.loads(l) for l in (args.compose02_root / "math_fresh_compose_v6.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_all6 = [json.loads(l) for l in (args.compose02_root / "mrmb_fresh_all6_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mrmb_ss = [json.loads(l) for l in (args.compose02_root / "mrmb_fresh_ss_pairs_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    xdiag = [json.loads(l) for l in (args.compose02_root / "cross_template_diag_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.stage == "phase1_cross_template_diag":
        if not (out_dir / "pre_billing_snapshot.json").exists():
            b_pre = _snapshot_storage_and_billing(tinker, tracker)
            (out_dir / "pre_billing_snapshot.json").write_text(json.dumps(b_pre, indent=2), encoding="utf-8")
            print(f"[COMPOSE02] Pre-run billing & storage: {json.dumps(b_pre)}", flush=True)

        svc = tinker.ServiceClient()
        arms_cfg = [
            ("frozen_inky_base", None),
            ("math_specialist_c1_120k", MATH_SPECIALIST_C1_URI),
            ("mrmb_specialist_r16_bal", MRMB_SPECIALIST_R16_URI),
        ]
        phase1: dict[str, Any] = {}
        for ak, uri in arms_cfg:
            print(f"\n================ PHASE 1 DIAGNOSTIC: {ak} ================", flush=True)
            samp = (
                tracker.call(lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label=f"load_{ak}")
                if uri is None
                else tracker.call(lambda u=uri: svc.create_sampling_client(model_path=u).result(timeout=180), label=f"load_{ak}")
            )
            sm_m = _eval_math_v6(math_v6, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, lean_workers=args.lean_workers, lean_timeout_s=args.lean_timeout_s, max_tokens=1536, seed=args.seed, use_cache=True)
            sm_a6 = _eval_mrmb_suite("mrmb_all6_v2", mrmb_all6, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=True)
            sm_ss = _eval_mrmb_suite("mrmb_ss_pairs_v2", mrmb_ss, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=True)
            sm_xd = _eval_cross_template_diag(xdiag, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, seed=args.seed, use_cache=True)
            phase1[ak] = {
                "uri": uri or FREE_MODEL,
                "math_v6_m1536": _compact_summary_for_json(sm_m),
                "mrmb_fresh_all6_v2": _compact_mrmb_summary(sm_a6),
                "mrmb_fresh_ss_pairs_v2": _compact_mrmb_summary(sm_ss),
                "cross_template_diag_v1": {k: v for k, v in sm_xd.items() if not k.startswith("_")},
            }
        (out_dir / "phase1_diag_summary.json").write_text(json.dumps(phase1, indent=2), encoding="utf-8")
        cache.close()
        return 0

    if args.stage in ("d0_joint_generic_ctrl", "d1_joint_same_tpl_contrast", "d2_joint_cross_tpl_contrast"):
        ak = args.stage
        print(f"\n================ PHASE 2 CONTRAST ARM: {ak} ================", flush=True)
        mrmb_pools = _load_verified_mrmb_train_pools(args.mrmb_shards_dir)
        contrast_pools = json.loads((args.compose02_root / "contrast_train_pools_v1.json").read_text(encoding="utf-8"))
        math_pack = args.v4_corpus_root / "train_packs" / "arm_c1_concise_multistep_120k.jsonl"
        seed_off = {"d0_joint_generic_ctrl": 10, "d1_joint_same_tpl_contrast": 20, "d2_joint_cross_tpl_contrast": 30}[ak]
        svc, trainer, train_rec = _train_compose02_arm(
            tinker, ttypes, tok, arm_key=ak, mrmb_pools=mrmb_pools, math_pack_path=math_pack,
            contrast_pools=contrast_pools, tracker=tracker, seed=args.seed + seed_off,
        )
        samp = _get_inmem_sampler(trainer, tracker, f"inmem_{ak}")
        sm_m = _eval_math_v6(math_v6, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, lean_workers=args.lean_workers, lean_timeout_s=args.lean_timeout_s, max_tokens=1536, seed=args.seed, use_cache=False)
        sm_a6 = _eval_mrmb_suite("mrmb_all6_v2", mrmb_all6, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)
        sm_ss = _eval_mrmb_suite("mrmb_ss_pairs_v2", mrmb_ss, ak, samp, ttypes, tok, cache, out_dir, tracker, concurrency=args.concurrency, max_tokens=192, seed=args.seed, use_cache=False)
        sm_xd = _eval_cross_template_diag(xdiag, ak, samp, ttypes, tok, cache, eos_stops, out_dir, tracker, concurrency=args.concurrency, seed=args.seed, use_cache=False)
        arm_snap = {
            "arm_key": ak,
            "train_receipt": train_rec,
            "math_v6_m1536": _compact_summary_for_json(sm_m),
            "mrmb_fresh_all6_v2": _compact_mrmb_summary(sm_a6),
            "mrmb_fresh_ss_pairs_v2": _compact_mrmb_summary(sm_ss),
            "cross_template_diag_v1": {k: v for k, v in sm_xd.items() if not k.startswith("_")},
        }
        (out_dir / f"arm_snapshot_{ak}.json").write_text(json.dumps(arm_snap, indent=2), encoding="utf-8")
        cache.close()
        return 0

    # Stage 5: Finalize 2x2 decomposition, D0/D1/D2 causal contrasts, dual-domain gates & conditional persistence
    print("\n================ STAGE 5: COMPOSE-02 ADJUDICATION & CONDITIONAL PERSISTENCE ================", flush=True)
    all_arm_keys = [
        "frozen_inky_base",
        "math_specialist_c1_120k",
        "mrmb_specialist_r16_bal",
        "d0_joint_generic_ctrl",
        "d1_joint_same_tpl_contrast",
        "d2_joint_cross_tpl_contrast",
    ]
    math_sums: dict[str, dict[str, Any]] = {}
    a6_sums: dict[str, dict[str, Any]] = {}
    ss_sums: dict[str, dict[str, Any]] = {}
    xd_sums: dict[str, dict[str, Any]] = {}
    for ak in all_arm_keys:
        math_sums[ak] = summarize_saved_receipts(
            math_v6, [json.loads(l) for l in (out_dir / f"math_v6_m1536_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        a6_sums[ak] = summarize_mrmb_receipts(
            [json.loads(l) for l in (out_dir / f"mrmb_all6_v2_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        ss_sums[ak] = summarize_mrmb_receipts(
            [json.loads(l) for l in (out_dir / f"mrmb_ss_pairs_v2_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )
        xd_sums[ak] = summarize_cross_template_receipts(
            [json.loads(l) for l in (out_dir / f"xtemplate_diag_{ak}_receipts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        )

    decomp = {ak: compute_semantic_vs_template_decomposition(math_sums[ak], ss_sums[ak], xd_sums[ak]) for ak in all_arm_keys}

    # Causal contrasts: D1 - D0, D2 - D1, D2 - D0
    def _pair_contrast(ca: str, cb: str, s_off: int) -> dict[str, Any]:
        return {
            "math_v6": compare_arms_ugcs_sbc(math_sums[ca], math_sums[cb], seed=args.seed + s_off)["ugcs_cluster_bootstrap_all_clusters"],
            "mrmb_all6_v2": paired_cluster_bootstrap(a6_sums[ca]["_by_project_strict"], a6_sums[cb]["_by_project_strict"], seed=args.seed + s_off + 1),
            "mrmb_ss_v2": paired_cluster_bootstrap(ss_sums[ca]["_by_project_strict"], ss_sums[cb]["_by_project_strict"], seed=args.seed + s_off + 2),
            "cross_template_diag": paired_cluster_bootstrap(xd_sums[ca]["_by_project_exact"], xd_sums[cb]["_by_project_exact"], seed=args.seed + s_off + 3),
        }

    phase2_contrasts = {
        "d1_vs_d0": _pair_contrast("d1_joint_same_tpl_contrast", "d0_joint_generic_ctrl", 410),
        "d2_vs_d1": _pair_contrast("d2_joint_cross_tpl_contrast", "d1_joint_same_tpl_contrast", 420),
        "d2_vs_d0": _pair_contrast("d2_joint_cross_tpl_contrast", "d0_joint_generic_ctrl", 430),
    }

    comp_gates: dict[str, dict[str, Any]] = {}
    admissible_arms: list[str] = []
    for idx, ak in enumerate(("d0_joint_generic_ctrl", "d1_joint_same_tpl_contrast", "d2_joint_cross_tpl_contrast")):
        dg = evaluate_dual_domain_gates_v2(
            math_sums[ak], math_sums["math_specialist_c1_120k"], math_sums["frozen_inky_base"],
            a6_sums[ak], a6_sums["mrmb_specialist_r16_bal"],
            ss_sums[ak], ss_sums["mrmb_specialist_r16_bal"], ss_sums["frozen_inky_base"],
            seed=args.seed + 500 + idx * 30,
        )
        comp_gates[ak] = dg
        print(f"  [GATE {ak}] dual_domain_admissible={dg['dual_domain_admissible']} failed={dg['failed_gates']}", flush=True)
        if dg["dual_domain_admissible"]:
            admissible_arms.append(ak)

    persisted_composed_uri: str | None = None
    winning_composed_arm: str | None = None
    dual_smoke: dict[str, Any] | None = None

    if admissible_arms:
        def _rank_key(k: str) -> tuple[int, int, int, int, float]:
            m = math_sums[k]
            return (
                a6_sums[k]["act_ev_exact"] + ss_sums[k]["act_ev_exact"],
                xd_sums[k]["total_exact"],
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
            contrast_pools = json.loads((args.compose02_root / "contrast_train_pools_v1.json").read_text(encoding="utf-8"))
            math_pack = args.v4_corpus_root / "train_packs" / "arm_c1_concise_multistep_120k.jsonl"
            seed_off = {"d0_joint_generic_ctrl": 10, "d1_joint_same_tpl_contrast": 20, "d2_joint_cross_tpl_contrast": 30}[winning_composed_arm]
            svc_w, trainer_w, _ = _train_compose02_arm(
                tinker, ttypes, tok, arm_key=winning_composed_arm, mrmb_pools=mrmb_pools, math_pack_path=math_pack,
                contrast_pools=contrast_pools, tracker=tracker, seed=args.seed + seed_off,
            )
            ckpt_name = f"inky-math-mrmb-compose-02-{winning_composed_arm}-r16-s{args.seed}"
            sr = tracker.call(lambda: trainer_w.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_compose02_winner")
            persisted_composed_uri = str(sr.path)
            fresh_svc = tinker.ServiceClient()
            w_samp = tracker.call(lambda: fresh_svc.create_sampling_client(model_path=persisted_composed_uri).result(timeout=180), label="smoke_load_compose02")
            mp = _encode_eval_prompt(tok, "smoke_m", math_v6[-1]["prompt"], effort=0.0)
            mr = tracker.call(lambda: w_samp.sample(prompt=ttypes.ModelInput.from_ints(mp), num_samples=1, sampling_params=ttypes.SamplingParams(max_tokens=1536, temperature=0.0, seed=args.seed, stop=eos_stops)).result(timeout=180), label="smoke_math")
            m_vis, _ = _extract_visible_text(tok.decode(list(mr.sequences[0].tokens), skip_special_tokens=False))
            rp = list(tok.encode(format_mrmb_inky_chat(render_mrmb_obs_prompt(mrmb_ss[0])), add_special_tokens=False))
            rr = tracker.call(lambda: w_samp.sample(prompt=ttypes.ModelInput.from_ints(rp), num_samples=1, sampling_params=ttypes.SamplingParams(max_tokens=192, temperature=0.0, seed=args.seed, stop=_mrmb_stop_ids(tok))).result(timeout=120), label="smoke_mrmb")
            r_txt = tok.decode(list(rr.sequences[0].tokens), skip_special_tokens=True)
            dual_smoke = {
                "math_smoke_tokens": len(mr.sequences[0].tokens),
                "math_smoke_gold_in_output": math_v6[-1]["gold_answer"] in m_vis,
                "mrmb_smoke_score": score_mrmb_row(mrmb_ss[0], r_txt),
            }
            print(f"[STAGE 5] Persisted composed URI: {persisted_composed_uri} | dual_smoke={json.dumps(dual_smoke)}", flush=True)
        final_verdict = "PROMOTE_COMPOSED_MATH_MRMB_R16"
    else:
        final_verdict = "KEEP_SEPARATE_ROUTED_SPECIALISTS"

    b_pre = json.loads((out_dir / "pre_billing_snapshot.json").read_text(encoding="utf-8"))
    b_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(float(b_end["billing_window_estimated_cost_usd"]) - float(b_pre["billing_window_estimated_cost_usd"]), 6)

    train_receipts = {
        ak: json.loads((out_dir / f"arm_snapshot_{ak}.json").read_text(encoding="utf-8"))["train_receipt"]
        for ak in ("d0_joint_generic_ctrl", "d1_joint_same_tpl_contrast", "d2_joint_cross_tpl_contrast")
    }

    summary = {
        "schema": "inky_compose_02.summary.v1",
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
        "math_v6_m1536_summaries": {ak: _compact_summary_for_json(math_sums[ak]) for ak in all_arm_keys},
        "mrmb_fresh_all6_v2_summaries": {ak: _compact_mrmb_summary(a6_sums[ak]) for ak in all_arm_keys},
        "mrmb_fresh_ss_pairs_v2_summaries": {ak: _compact_mrmb_summary(ss_sums[ak]) for ak in all_arm_keys},
        "cross_template_diag_v1_summaries": {ak: {k: v for k, v in xd_sums[ak].items() if not k.startswith("_")} for ak in all_arm_keys},
        "semantic_vs_template_decomposition": decomp,
        "phase2_causal_contrasts": phase2_contrasts,
        "phase2_dual_domain_gates": comp_gates,
    }
    (out_dir / "compose02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cache.close()
    print(
        f"\n[COMPOSE02] COMPLETE! Verdict={final_verdict} | Winner={winning_composed_arm} | "
        f"ComposedURI={persisted_composed_uri} | delta_usd=${delta_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
