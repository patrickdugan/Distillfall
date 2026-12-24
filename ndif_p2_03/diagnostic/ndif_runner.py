"""Unrestricted NDIF-only diagnostic runner for NDIF-P2-03.

STRICT INTERFACE SEPARATION:
  This module belongs to `ndif_p2_03.diagnostic` (`CONTEST_INTERFACE_COMPLIANT = False`).
  It intentionally inspects all token positions and performs weight-free causal activation
  patching outside the contest's restricted single-position interface. It is NEVER packaged
  into any competition submission and adds ZERO learned probe weights (0 B external weights).

Executes strictly via authorized NDIF remote=True on `thinkingmachines/Inkling-2-Mini`
(pinned revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, $0.00 paid API, 0 local weights,
0 local GPU, 0 automatic leaderboard submissions).

Stages:
  - `stage0_pilot`: Behavioral pilot on 20 pairs (40 prompts across 10 candidate families) +
    1-pair live NDIF causal-hook verification (self-patch zero_hook diff == 0.0 and
    step1_operands counterfactual flip check). Applies the preregistered >= 75% (3/4)
    inclusion threshold to freeze `included_main_families` into `experiment_registration.json`
    BEFORE opening Stage 1.
  - `stage1_allpos_scan`: All-position x 16-visit weight-free scan (`logit_lens` +
    `ilb_core_orth01`) over all main pairs of `included_main_families`. Produces:
      (1) broadened single-position family-generalization table at `read_pos`;
      (2) full (token_position x visit) continuous margin / rank / top-10 heatmaps across
          every position 0..L-1 and every semantic role + system-token null control;
      (3) paired McNemar & bootstrap 95% CI comparisons of earlier roles vs `read_pos`.
  - `stage2_causal_patch`: Position-resolved causal activation patching (donor Q_B -> Q_A)
    with matched-family sham controls on behaviorally both-solved pairs across all included
    families: `patch_step1_operands` (causal ceiling), `patch_step1_end` (isolated delimiter),
    `patch_step1_end_sham`, `patch_turn_boundary`, `patch_turn_boundary_sham`, and
    `patch_read_pos_loops` (loop passes L6..17 at read_pos only), plus optional `--extra-role`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ndif_p2_02.scoring import (
    exact_mcnemar_p,
    norm_token,
    paired_comparison_on_pairs,
    score_counterbalanced_pairs,
    wilson_ci95,
)

from .. import (
    BANKED_P2_01_VISITS,
    BANKED_WEIGHT_FREE_VISITS,
    BASE_HF_REVISION,
    CAMPAIGN_ID,
    DIAGNOSTIC_VISITS,
    MODEL_ID,
    STARTER_VISITS,
)
from . import CONTEST_INTERFACE_COMPLIANT, DIAGNOSTIC_SCOPE
from .benchmark import (
    canonical_json,
    generate_diagnostic_splits,
    sha256_text,
    verify_and_align_splits,
    write_frozen_registration,
)
from .scoring import (
    bootstrap_mean_ci95,
    score_role_with_schedule,
    summarize_causal_patching,
    summarize_position_visit_matrix,
)

FIXED_ROLES: list[str] = [
    "system_control",
    "step1_last_operand",
    "step1_end",
    "step2_end",
    "prompt_end",
    "turn_end_msg",
    "turn_model_hdr",
    "read_pos",
]

INTER_VISITS_IN_GRID: list[int] = [v for v in DIAGNOSTIC_VISITS if 18 <= v <= 41]
CODA_VISITS_IN_GRID: list[int] = [v for v in DIAGNOSTIC_VISITS if 42 <= v <= 47]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_ndif_key(key_file: Path | None) -> str:
    env_k = os.environ.get("NDIF_API_KEY", "").strip()
    if env_k:
        return env_k
    if key_file is None:
        raise RuntimeError("Set NDIF_API_KEY in the environment or pass --key-file.")
    raw = key_file.read_text(encoding="utf-8-sig")
    m = re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", raw)
    if not m:
        raise RuntimeError("No valid UUID NDIF API key found in key file.")
    return m.group(0)


def _visit_address(cfg, visit: int) -> tuple[int, int]:
    start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
    looped = end - start
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def _retry_ndif(fn, label: str, max_attempts: int = 4):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                raise
            delay = 5.0 * (2 ** (attempt - 1))
            msg = str(exc)
            tail = msg[-600:] if len(msg) > 600 else msg
            print(
                f"[ndif retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {tail} (sleep {delay}s)",
                flush=True,
            )
            time.sleep(delay)
    raise last_exc


def ilb_core_orth01_allpos(h_seq: torch.Tensor, block_states_seq: torch.Tensor) -> torch.Tensor:
    """Vectorized weight-free `ilb_core_orth01` across all token positions simultaneously.

    Matches `ndif_p2_03/banked_submission/lenses.py::ilb_core_orth01` position-by-position.
    Args:
        h_seq: [L, D]
        block_states_seq: [L, m, D]
    Returns:
        mixed: [L, D] float32 pre-norm vector
    """
    m = int(block_states_seq.shape[1])
    h_f = h_seq.float()
    b_f = block_states_seq.to(device=h_seq.device, dtype=torch.float32)

    if m >= 2:
        core = torch.cat([b_f[:, 2:, :], h_f.unsqueeze(1)], dim=1)
    elif m == 1:
        core = torch.cat([b_f, h_f.unsqueeze(1)], dim=1)
    else:
        core = h_f.unsqueeze(1)

    core_rms = core * torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + 1e-6)
    mixed = core_rms.mean(dim=1)  # [L, D]

    if m > 0:
        # Exact 2-vector Gram-Schmidt per position against b_0, b_1 (matching lenses.py)
        k_max = min(2, m)
        qs: list[torch.Tensor] = []
        for k in range(k_max):
            u = b_f[:, k, :].clone()
            for q in qs:
                proj = (u * q).sum(dim=-1, keepdim=True)
                u = u - proj * q
            norm = u.norm(dim=-1, keepdim=True)
            valid = norm > 1e-6
            q = torch.where(valid, u / torch.clamp(norm, min=1e-6), torch.zeros_like(u))
            qs.append(q)
            mixed = mixed - (mixed * q).sum(dim=-1, keepdim=True) * q
    return mixed


def _surface_token_ids(tok, text: str) -> list[int]:
    """Return single-token IDs for bare `text` and (if 1 token) leading-space `' ' + text`."""
    bare = tok.encode(text, add_special_tokens=False)
    assert len(bare) == 1, f"Expected 1-token bare target for {text!r}, got {bare}"
    ids = [int(bare[0])]
    spaced = tok.encode(" " + text, add_special_tokens=False)
    if len(spaced) == 1 and int(spaced[0]) != ids[0]:
        ids.append(int(spaced[0]))
    return ids


def _role_index_map(pair: Mapping[str, Any]) -> dict[str, int]:
    r = pair["position_roles"]
    return {
        "system_control": int(r["system_control"][0]),
        "step1_last_operand": int(r["step1_operands"][-1]),
        "step1_end": int(r["step1_end"][0]),
        "step2_end": int(r["step2_end"][0]),
        "prompt_end": int(r["prompt_end"][0]),
        "turn_end_msg": int(r["turn_boundary"][0]),
        "turn_model_hdr": int(r["turn_boundary"][-1]),
        "read_pos": int(r["read_pos"][0]),
    }


def _step1_span_indices(pair: Mapping[str, Any]) -> list[int]:
    r = pair["position_roles"]
    lo = min(int(x) for x in r["step1_operands"])
    hi = int(r["step1_end"][0])
    return list(range(lo, hi + 1))


def _prep_tensor_dict(tok, text: str) -> tuple[dict[str, torch.Tensor], int]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return (
        {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)},
        len(ids) - 1,
    )


def run_stage0_pilot(out_dir: Path, key_file: Path | None, repo_root: Path) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel
    from transformers import AutoTokenizer

    api_key = load_ndif_key(key_file)
    CONFIG.set_default_api_key(api_key)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=BASE_HF_REVISION)
    splits = generate_diagnostic_splits(repo_root=repo_root)
    align_info = verify_and_align_splits(splits, tok)

    pilot_pairs = splits["pilot"]
    pilot_items = []
    for p in pilot_pairs:
        for side in ("item_a", "item_b"):
            it = dict(p[side])
            it["pair_id"] = p["pair_id"]
            it["family"] = p["family"]
            it["family_group"] = p["family_group"]
            it["domain"] = p["domain"]
            pilot_items.append(it)

    prepped = [_prep_tensor_dict(tok, it["model_input"]) for it in pilot_items]

    # Live causal-hook verification pair: P0-muladd-00
    sanity_pair = next(p for p in pilot_pairs if p["family"] == "arith_mul_add")
    qa_t, qa_read = _prep_tensor_dict(tok, sanity_pair["item_a"]["model_input"])
    qb_t, _ = _prep_tensor_dict(tok, sanity_pair["item_b"]["model_input"])
    sanity_span = _step1_span_indices(sanity_pair)
    sanity_s1_end = list(sanity_pair["position_roles"]["step1_end"])
    tid_f = tok.encode(sanity_pair["shared_final"], add_special_tokens=False)[0]
    tid_fcf = tok.encode(sanity_pair["cf_final_b_into_a"], add_special_tokens=False)[0]

    print(f"[Stage 0] Running NDIF pilot on {len(pilot_pairs)} pairs ({len(pilot_items)} prompts) + hook sanity check...", flush=True)
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    cfg = model.config.text_config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    loop_passes = int(cfg.loop_num_passes)
    num_layers = int(cfg.num_hidden_layers)

    t0 = time.monotonic()

    def _exec():
        with model.session(remote=True):
            llm = model.model.language_model

            # 1. Fast unhooked behavioral pilot across all 40 pilot prompts
            top10s = []
            for tensors, pos in prepped:
                with model.trace(tensors):
                    top10s.append(model.output.logits[0, pos].float().topk(10).indices.cpu())

            # 2. Causal-hook verification on sanity_pair (clean, self-patch zero_hook, step1_span patch)
            with model.trace(qa_t):
                clean_logits = model.output.logits[0, qa_read].float().detach().clone()

            # Capture Q_A's own step1_end activations across all 48 visits
            qa_cache = {}
            with model.trace(qa_t) as tracer:
                for l in range(loop_start):
                    qa_cache[(l, 0)] = llm.layers[l].output[0, sanity_s1_end].detach().clone()
                for r in range(loop_passes):
                    for l in range(loop_start, loop_end):
                        for _ in tracer.iter[r]:
                            qa_cache[(l, r)] = llm.layers[l].output[0, sanity_s1_end].detach().clone()
                for l in range(loop_end, num_layers):
                    qa_cache[(l, 0)] = llm.layers[l].output[0, sanity_s1_end].detach().clone()

            # Self-patch zero_hook: overwrite step1_end with Q_A's exact own states
            with model.trace(qa_t) as tracer:
                for l in range(loop_start):
                    out = llm.layers[l].output.clone()
                    out[0, sanity_s1_end] = qa_cache[(l, 0)].to(device=out.device, dtype=out.dtype)
                    llm.layers[l].output = out
                for r in range(loop_passes):
                    for l in range(loop_start, loop_end):
                        for _ in tracer.iter[r]:
                            out = llm.layers[l].output.clone()
                            out[0, sanity_s1_end] = qa_cache[(l, r)].to(device=out.device, dtype=out.dtype)
                            llm.layers[l].output = out
                for l in range(loop_end, num_layers):
                    out = llm.layers[l].output.clone()
                    out[0, sanity_s1_end] = qa_cache[(l, 0)].to(device=out.device, dtype=out.dtype)
                    llm.layers[l].output = out
                zero_hook_logits = model.output.logits[0, qa_read].float().detach().clone()

            zero_hook_max_diff = (clean_logits - zero_hook_logits.to(clean_logits.device)).abs().max().cpu()

            # Capture Q_B's full Step-1 span activations + embed_tokens
            qb_cache = {}
            with model.trace(qb_t) as tracer:
                qb_emb = llm.embed_tokens.output[0, sanity_span].detach().clone()
                for l in range(loop_start):
                    qb_cache[(l, 0)] = llm.layers[l].output[0, sanity_span].detach().clone()
                for r in range(loop_passes):
                    for l in range(loop_start, loop_end):
                        for _ in tracer.iter[r]:
                            qb_cache[(l, r)] = llm.layers[l].output[0, sanity_span].detach().clone()
                for l in range(loop_end, num_layers):
                    qb_cache[(l, 0)] = llm.layers[l].output[0, sanity_span].detach().clone()

            # Patch Q_B's Step-1 span onto Q_A
            with model.trace(qa_t) as tracer:
                e_out = llm.embed_tokens.output.clone()
                e_out[0, sanity_span] = qb_emb.to(device=e_out.device, dtype=e_out.dtype)
                llm.embed_tokens.output = e_out
                for l in range(loop_start):
                    out = llm.layers[l].output.clone()
                    out[0, sanity_span] = qb_cache[(l, 0)].to(device=out.device, dtype=out.dtype)
                    llm.layers[l].output = out
                for r in range(loop_passes):
                    for l in range(loop_start, loop_end):
                        for _ in tracer.iter[r]:
                            out = llm.layers[l].output.clone()
                            out[0, sanity_span] = qb_cache[(l, r)].to(device=out.device, dtype=out.dtype)
                            llm.layers[l].output = out
                for l in range(loop_end, num_layers):
                    out = llm.layers[l].output.clone()
                    out[0, sanity_span] = qb_cache[(l, 0)].to(device=out.device, dtype=out.dtype)
                    llm.layers[l].output = out
                span_logits = model.output.logits[0, qa_read].float().detach().clone()

            packed = {
                "pilot_top10": torch.stack(top10s, dim=0),
                "zero_hook_max_diff": zero_hook_max_diff,
                "clean_top5": clean_logits.topk(5).indices.cpu(),
                "span_top5": span_logits.topk(5).indices.cpu(),
                "clean_f_fcf": torch.stack([clean_logits[tid_f], clean_logits[tid_fcf]]).cpu(),
                "span_f_fcf": torch.stack([span_logits[tid_f], span_logits[tid_fcf]]).cpu(),
            }
            saved = packed.save()
        return saved

    res = _retry_ndif(_exec, "stage0_pilot")
    wall_s = round(time.monotonic() - t0, 2)

    # Evaluate per-family behavioral solve rates
    item_results = []
    by_family: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(pilot_items):
        toks = [tok.decode([int(tid)]) for tid in res["pilot_top10"][i].tolist()]
        solved = norm_token(toks[0]) == norm_token(it["final"])
        item_results.append({
            "id": it["id"],
            "family": it["family"],
            "final": it["final"],
            "intermediate": it["intermediate"],
            "pred_top1": toks[0],
            "pred_top5": toks[:5],
            "solved_top1": solved,
        })
        rec = by_family.setdefault(
            it["family"],
            {"family_group": it["family_group"], "domain": it["domain"], "solved": 0, "total": 0},
        )
        rec["solved"] += int(solved)
        rec["total"] += 1

    included_families = []
    excluded_families = []
    for fam, rec in by_family.items():
        acc = round(rec["solved"] / max(1, rec["total"]), 4)
        rec["top1_acc"] = acc
        rec["included_for_main"] = acc >= 0.75
        if rec["included_for_main"]:
            included_families.append(fam)
        else:
            excluded_families.append(fam)

    clean_f, clean_fcf = float(res["clean_f_fcf"][0]), float(res["clean_f_fcf"][1])
    span_f, span_fcf = float(res["span_f_fcf"][0]), float(res["span_f_fcf"][1])
    span_top5 = [tok.decode([int(t)]) for t in res["span_top5"].tolist()]
    clean_top5 = [tok.decode([int(t)]) for t in res["clean_top5"].tolist()]
    zero_diff = round(float(res["zero_hook_max_diff"].item()), 6)
    sanity_report = {
        "pair_id": sanity_pair["pair_id"],
        "prompt_a": sanity_pair["item_a"]["prompt"],
        "prompt_b": sanity_pair["item_b"]["prompt"],
        "shared_final": sanity_pair["shared_final"],
        "cf_final_b_into_a": sanity_pair["cf_final_b_into_a"],
        "zero_hook_max_abs_logit_diff": zero_diff,
        "zero_hook_passed": zero_diff < 1e-3,
        "clean_top5": clean_top5,
        "patch_step1_span_top5": span_top5,
        "patch_step1_span_flipped_to_cf_top1": norm_token(span_top5[0]) == norm_token(sanity_pair["cf_final_b_into_a"]),
        "delta_cf_minus_f_logit_nats": round((span_fcf - span_f) - (clean_fcf - clean_f), 4),
    }

    # Freeze experiment registration WITH included_main_families locked before Stage 1
    reg = write_frozen_registration(out_dir, splits, included_main_families=included_families)

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03.stage0_pilot_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "contest_interface_compliant": CONTEST_INTERFACE_COMPLIANT,
        "diagnostic_scope": DIAGNOSTIC_SCOPE,
        "captured_utc": _utc_now(),
        "cost": {
            "wall_s": wall_s,
            "ndif_requests": 1,
            "n_traces": len(prepped) + 5,
            "extra_weights_bytes": 0,
            "paid_api_usd": 0.0,
        },
        "alignment_verified": {
            "n_bad_opts": align_info["n_bad_opts"],
            "n_bad_align": align_info["n_bad_align"],
            "family_seq_lens": {k: len(v) for k, v in align_info["family_skeletons"].items()},
        },
        "inclusion_threshold": 0.75,
        "included_main_families": included_families,
        "excluded_main_families": excluded_families,
        "by_family": by_family,
        "causal_hook_sanity": sanity_report,
        "registration_manifest_sha256": reg["manifest_sha256"],
        "items": item_results,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0_pilot_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Stage 0] Done in {wall_s}s | included ({len(included_families)}/10): {included_families} | "
        f"excluded: {excluded_families}",
        flush=True,
    )
    print(f"[Stage 0] Causal hook sanity: {sanity_report}", flush=True)
    return receipt


def _run_allpos_chunk(
    model,
    tok,
    chunk_pairs: Sequence[Mapping[str, Any]],
    visits: Sequence[int],
    label: str,
) -> dict[str, Any]:
    cfg = model.config.text_config
    addresses = [_visit_address(cfg, v) for v in visits]

    items = []
    for p in chunk_pairs:
        rmap = _role_index_map(p)
        for side in ("item_a", "item_b"):
            it = dict(p[side])
            it["pair_id"] = p["pair_id"]
            it["family"] = p["family"]
            it["role_idx"] = rmap
            items.append(it)

    prepped = []
    for it in items:
        tensors, read_pos = _prep_tensor_dict(tok, it["model_input"])
        tg = _surface_token_ids(tok, it["intermediate"])
        tc = _surface_token_ids(tok, it["contrast_intermediate"])
        tf = _surface_token_ids(tok, it["final"])
        role_indices = [it["role_idx"][r] for r in FIXED_ROLES]
        prepped.append((tensors, read_pos, tg, tc, tf, role_indices))

    t0 = time.monotonic()

    def _exec():
        with model.session(remote=True):
            llm = model.model.language_model

            def _ilb_allpos(h_seq, b_seq):
                m = int(b_seq.shape[1])
                h_f = h_seq.float()
                b_f = b_seq.to(device=h_seq.device, dtype=torch.float32)
                if m >= 2:
                    core = torch.cat([b_f[:, 2:, :], h_f.unsqueeze(1)], dim=1)
                elif m == 1:
                    core = torch.cat([b_f, h_f.unsqueeze(1)], dim=1)
                else:
                    core = h_f.unsqueeze(1)
                core_rms = core * torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + 1e-6)
                mixed = core_rms.mean(dim=1)
                if m > 0:
                    k_max = min(2, m)
                    qs = []
                    for k in range(k_max):
                        u = b_f[:, k, :].clone()
                        for q in qs:
                            u = u - (u * q).sum(dim=-1, keepdim=True) * q
                        norm = u.norm(dim=-1, keepdim=True)
                        valid = norm > 1e-6
                        q = torch.where(valid, u / torch.clamp(norm, min=1e-6), torch.zeros_like(u))
                        qs.append(q)
                        mixed = mixed - (mixed * q).sum(dim=-1, keepdim=True) * q
                return mixed

            final_top10_all = []
            raw_role_top10_all = []
            ilb_role_top10_all = []
            raw_best_earl_top10_all = []
            ilb_best_earl_top10_all = []
            raw_best_earl_pos_all = []
            ilb_best_earl_pos_all = []
            raw_seq_stats_all = []
            ilb_seq_stats_all = []

            for tensors, read_pos, tg_ids, tc_ids, tf_ids, role_indices in prepped:
                with model.trace(tensors) as tracer:
                    per_v = []
                    for layer_idx, run_idx in addresses:
                        for _ in tracer.iter[run_idx]:
                            given = llm.layers[layer_idx].inputs[0]
                            per_v.append((given[0][0].detach().clone(), given[1][0].detach().clone()))
                    yf = llm.norm.inputs[0][0][0, read_pos].detach().clone()
                    ft10 = model.output.logits[0, read_pos].float().topk(10).indices.cpu()

                final_top10_all.append(ft10)
                head_dev = yf.device
                tg_t = torch.tensor(tg_ids, device=head_dev, dtype=torch.long)
                tc_t = torch.tensor(tc_ids, device=head_dev, dtype=torch.long)
                tf_t = torch.tensor(tf_ids, device=head_dev, dtype=torch.long)
                role_t = torch.tensor(role_indices, device=head_dev, dtype=torch.long)

                raw_r_t10_v, ilb_r_t10_v = [], []
                raw_be_t10_v, ilb_be_t10_v = [], []
                raw_be_pos_v, ilb_be_pos_v = [], []
                raw_mgc_v, raw_mgf_v, raw_rank_v = [], [], []
                ilb_mgc_v, ilb_mgf_v, ilb_rank_v = [], [], []

                for h_seq, b_seq in per_v:
                    h_d = h_seq.to(head_dev)
                    b_d = b_seq.to(head_dev)
                    ilb_d = _ilb_allpos(h_d, b_d)

                    for is_ilb, vec_seq in ((False, h_d), (True, ilb_d)):
                        logits = model.lm_head(llm.norm(vec_seq.to(torch.bfloat16))).float()  # [L, V_vocab]
                        lg = logits[:, tg_t].max(dim=-1).values
                        lc = logits[:, tc_t].max(dim=-1).values
                        lf = logits[:, tf_t].max(dim=-1).values
                        mgc = lg - lc
                        mgf = lg - lf
                        ranks = (logits > lg.unsqueeze(-1)).sum(dim=-1)  # [L] 0-based rank

                        role_t10 = logits[role_t].topk(10, dim=-1).indices.cpu()  # [8, 10]
                        # Best earlier position strictly inside user prompt + turn boundary: t in [12 .. read_pos - 1]
                        earl_ranks = ranks[12:read_pos]
                        best_rel = int(earl_ranks.argmin().item())
                        best_pos = 12 + best_rel
                        best_t10 = logits[best_pos].topk(10, dim=-1).indices.cpu()

                        if not is_ilb:
                            raw_r_t10_v.append(role_t10)
                            raw_be_t10_v.append(best_t10)
                            raw_be_pos_v.append(best_pos)
                            raw_mgc_v.append(mgc.cpu())
                            raw_mgf_v.append(mgf.cpu())
                            raw_rank_v.append(ranks.int().cpu())
                        else:
                            ilb_r_t10_v.append(role_t10)
                            ilb_be_t10_v.append(best_t10)
                            ilb_be_pos_v.append(best_pos)
                            ilb_mgc_v.append(mgc.cpu())
                            ilb_mgf_v.append(mgf.cpu())
                            ilb_rank_v.append(ranks.int().cpu())

                raw_role_top10_all.append(torch.stack(raw_r_t10_v, dim=0))         # [V, 8, 10]
                ilb_role_top10_all.append(torch.stack(ilb_r_t10_v, dim=0))
                raw_best_earl_top10_all.append(torch.stack(raw_be_t10_v, dim=0))   # [V, 10]
                ilb_best_earl_top10_all.append(torch.stack(ilb_be_t10_v, dim=0))
                raw_best_earl_pos_all.append(torch.tensor(raw_be_pos_v, dtype=torch.int32))
                ilb_best_earl_pos_all.append(torch.tensor(ilb_be_pos_v, dtype=torch.int32))
                raw_seq_stats_all.append({
                    "mgc": torch.stack(raw_mgc_v, dim=0),
                    "mgf": torch.stack(raw_mgf_v, dim=0),
                    "rank": torch.stack(raw_rank_v, dim=0),
                })
                ilb_seq_stats_all.append({
                    "mgc": torch.stack(ilb_mgc_v, dim=0),
                    "mgf": torch.stack(ilb_mgf_v, dim=0),
                    "rank": torch.stack(ilb_rank_v, dim=0),
                })

            packed = {
                "final_top10": torch.stack(final_top10_all, dim=0),
                "raw_role_top10": torch.stack(raw_role_top10_all, dim=0),
                "ilb_role_top10": torch.stack(ilb_role_top10_all, dim=0),
                "raw_best_earl_top10": torch.stack(raw_best_earl_top10_all, dim=0),
                "ilb_best_earl_top10": torch.stack(ilb_best_earl_top10_all, dim=0),
                "raw_best_earl_pos": torch.stack(raw_best_earl_pos_all, dim=0),
                "ilb_best_earl_pos": torch.stack(ilb_best_earl_pos_all, dim=0),
                "raw_seq_stats": raw_seq_stats_all,
                "ilb_seq_stats": ilb_seq_stats_all,
            }
            saved = packed.save()
        return saved

    res = _retry_ndif(_exec, label)
    wall_s = round(time.monotonic() - t0, 2)

    # Decode into JSON-serializable per-item structures
    decoded_items: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(items):
        iid = it["id"]
        ftoks = [tok.decode([int(t)]) for t in res["final_top10"][i].tolist()]
        solved_top1 = norm_token(ftoks[0]) == norm_token(it["final"])
        item_rec: dict[str, Any] = {
            "id": iid,
            "pair_id": it["pair_id"],
            "family": it["family"],
            "intermediate": it["intermediate"],
            "contrast_intermediate": it["contrast_intermediate"],
            "final": it["final"],
            "final_top10": ftoks,
            "solved_top1": solved_top1,
            "role_idx": it["role_idx"],
            "lenses": {},
        }
        for lname, r_t10, be_t10, be_pos, seq_st in (
            (
                "logit_lens",
                res["raw_role_top10"][i],
                res["raw_best_earl_top10"][i],
                res["raw_best_earl_pos"][i],
                res["raw_seq_stats"][i],
            ),
            (
                "ilb_core_orth01",
                res["ilb_role_top10"][i],
                res["ilb_best_earl_top10"][i],
                res["ilb_best_earl_pos"][i],
                res["ilb_seq_stats"][i],
            ),
        ):
            mgc_m = seq_st["mgc"]   # [V, L]
            mgf_m = seq_st["mgf"]
            rnk_m = seq_st["rank"]
            roles_out: dict[str, dict[str, Any]] = {r: {} for r in FIXED_ROLES}
            roles_out["best_earlier_pos_oracle"] = {}

            for vi, v in enumerate(visits):
                vk = str(v)
                for ri, rname in enumerate(FIXED_ROLES):
                    pidx = it["role_idx"][rname]
                    tlist = [tok.decode([int(t)]) for t in r_t10[vi, ri].tolist()]
                    rnk = int(rnk_m[vi, pidx].item())
                    hit = any(norm_token(x) == norm_token(it["intermediate"]) for x in tlist) or (rnk < 10)
                    roles_out[rname][vk] = {
                        "pos": pidx,
                        "margin_g_minus_c": round(float(mgc_m[vi, pidx].item()), 4),
                        "margin_g_minus_f": round(float(mgf_m[vi, pidx].item()), 4),
                        "gold_rank": rnk,
                        "top10_hit": bool(hit),
                        "tokens": tlist,
                    }
                bp = int(be_pos[vi].item())
                btlist = [tok.decode([int(t)]) for t in be_t10[vi].tolist()]
                brnk = int(rnk_m[vi, bp].item())
                bhit = any(norm_token(x) == norm_token(it["intermediate"]) for x in btlist) or (brnk < 10)
                roles_out["best_earlier_pos_oracle"][vk] = {
                    "pos": bp,
                    "margin_g_minus_c": round(float(mgc_m[vi, bp].item()), 4),
                    "margin_g_minus_f": round(float(mgf_m[vi, bp].item()), 4),
                    "gold_rank": brnk,
                    "top10_hit": bool(bhit),
                    "tokens": btlist,
                }

            item_rec["lenses"][lname] = {
                "roles": roles_out,
                # Compact full-sequence [V, L] arrays for complete token-position profiles
                "seq_margin_gc": [[round(float(x), 3) for x in row] for row in mgc_m.tolist()],
                "seq_gold_rank": [[int(x) for x in row] for row in rnk_m.tolist()],
            }
        decoded_items[iid] = item_rec

    return {
        "wall_s": wall_s,
        "ndif_requests": 1,
        "n_traces": len(items),
        "items": decoded_items,
    }


def _summarize_full_sequence_profiles(
    pairs: Sequence[Mapping[str, Any]],
    decoded_items: Mapping[str, Mapping[str, Any]],
    skeletons: Mapping[str, Sequence[tuple[int, str]]],
    visits: Sequence[int],
    lens_name: str,
) -> dict[str, Any]:
    """Compute per-family, per-token-index (0..L-1) profiles at inter(18..41) avg, v44, and v47."""
    v_to_i = {v: i for i, v in enumerate(visits)}
    inter_is = [v_to_i[v] for v in visits if 18 <= v <= 41]
    v44_i = v_to_i[44]
    v47_i = v_to_i[47]

    out: dict[str, Any] = {}
    for fam in sorted({p["family"] for p in pairs}):
        fpairs = [p for p in pairs if p["family"] == fam]
        sk = skeletons[fam]
        L = len(sk)
        rows = []
        for pos in range(L):
            inter_m, inter_both, inter_ranks = [], [], []
            v44_m, v44_both, v44_ranks = [], [], []
            v47_m, v47_both = [], []
            for p in fpairs:
                la = decoded_items[p["item_a"]["id"]]["lenses"][lens_name]
                lb = decoded_items[p["item_b"]["id"]]["lenses"][lens_name]
                # Average across inter visits
                pm_inter = sum(
                    0.5 * (la["seq_margin_gc"][vi][pos] + lb["seq_margin_gc"][vi][pos]) for vi in inter_is
                ) / len(inter_is)
                inter_m.append(pm_inter)
                any_both_inter = any(
                    la["seq_gold_rank"][vi][pos] < 10 and lb["seq_gold_rank"][vi][pos] < 10 for vi in inter_is
                )
                inter_both.append(int(any_both_inter))
                inter_ranks.append(min(la["seq_gold_rank"][vi][pos] for vi in inter_is))
                inter_ranks.append(min(lb["seq_gold_rank"][vi][pos] for vi in inter_is))

                v44_m.append(0.5 * (la["seq_margin_gc"][v44_i][pos] + lb["seq_margin_gc"][v44_i][pos]))
                v44_both.append(int(la["seq_gold_rank"][v44_i][pos] < 10 and lb["seq_gold_rank"][v44_i][pos] < 10))
                v44_ranks.extend([la["seq_gold_rank"][v44_i][pos], lb["seq_gold_rank"][v44_i][pos]])

                v47_m.append(0.5 * (la["seq_margin_gc"][v47_i][pos] + lb["seq_margin_gc"][v47_i][pos]))
                v47_both.append(int(la["seq_gold_rank"][v47_i][pos] < 10 and lb["seq_gold_rank"][v47_i][pos] < 10))

            inter_ranks.sort()
            v44_ranks.sort()
            rows.append({
                "pos": pos,
                "token": sk[pos][1],
                "inter_mean_pair_margin": round(sum(inter_m) / len(inter_m), 3),
                "inter_any_both_top10_rate": round(sum(inter_both) / len(inter_both), 4),
                "inter_median_best_rank": int(inter_ranks[len(inter_ranks) // 2]),
                "v44_mean_pair_margin": round(sum(v44_m) / len(v44_m), 3),
                "v44_both_top10_rate": round(sum(v44_both) / len(v44_both), 4),
                "v44_median_rank": int(v44_ranks[len(v44_ranks) // 2]),
                "v47_mean_pair_margin": round(sum(v47_m) / len(v47_m), 3),
                "v47_both_top10_rate": round(sum(v47_both) / len(v47_both), 4),
            })
        out[fam] = rows
    return out


def run_stage1_allpos_scan(
    out_dir: Path,
    key_file: Path | None,
    repo_root: Path,
    chunk_pairs: int = 16,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel
    from transformers import AutoTokenizer

    pilot_path = out_dir / "stage0_pilot_receipt.json"
    if not pilot_path.exists():
        raise RuntimeError("Missing stage0_pilot_receipt.json! Must run Stage 0 pilot first.")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    included_families = list(pilot["included_main_families"])

    api_key = load_ndif_key(key_file)
    CONFIG.set_default_api_key(api_key)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=BASE_HF_REVISION)
    splits = generate_diagnostic_splits(repo_root=repo_root)
    align_info = verify_and_align_splits(splits, tok)

    main_pairs = [p for p in splits["main"] if p["family"] in included_families]
    print(
        f"[Stage 1] Running all-position x {len(DIAGNOSTIC_VISITS)}-visit weight-free scan on "
        f"{len(main_pairs)} main pairs ({2 * len(main_pairs)} prompts) across {len(included_families)} families...",
        flush=True,
    )

    chunks_dir = out_dir / "stage1_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    model = TransformersModel(MODEL_ID, task="image-text-to-text")

    all_decoded: dict[str, dict[str, Any]] = {}
    total_wall = 0.0
    total_reqs = 0
    total_traces = 0

    for ci in range(0, len(main_pairs), chunk_pairs):
        sub = main_pairs[ci : ci + chunk_pairs]
        c_idx = ci // chunk_pairs
        c_path = chunks_dir / f"chunk_{c_idx:02d}.json"
        if c_path.exists():
            cres = json.loads(c_path.read_text(encoding="utf-8"))
            print(f"[Stage 1] Loaded cached chunk {c_idx} ({len(sub)} pairs)", flush=True)
        else:
            print(f"[Stage 1] Running NDIF chunk {c_idx} ({len(sub)} pairs = {2 * len(sub)} prompts)...", flush=True)
            cres = _run_allpos_chunk(model, tok, sub, DIAGNOSTIC_VISITS, label=f"stage1_chunk_{c_idx:02d}")
            c_path.write_text(json.dumps(cres), encoding="utf-8")
            print(f"[Stage 1] Chunk {c_idx} done in {cres['wall_s']}s", flush=True)
        total_wall += float(cres["wall_s"])
        total_reqs += int(cres["ndif_requests"])
        total_traces += int(cres["n_traces"])
        all_decoded.update(cres["items"])

    # Behavioral solve summary
    solved_by_id = {iid: bool(rec["solved_top1"]) for iid, rec in all_decoded.items()}
    beh_by_fam = {}
    for fam in included_families:
        fp = [p for p in main_pairs if p["family"] == fam]
        n_items = 2 * len(fp)
        s_items = sum(int(solved_by_id[p["item_a"]["id"]]) + int(solved_by_id[p["item_b"]["id"]]) for p in fp)
        both_p = sum(int(solved_by_id[p["item_a"]["id"]] and solved_by_id[p["item_b"]["id"]]) for p in fp)
        beh_by_fam[fam] = {
            "n_pairs": len(fp),
            "top1_solved_items": s_items,
            "total_items": n_items,
            "top1_acc": round(s_items / max(1, n_items), 4),
            "both_solved_pairs": both_p,
        }

    all_roles = FIXED_ROLES + ["best_earlier_pos_oracle"]

    # Build pos_metrics_by_id per lens
    pos_metrics: dict[str, dict[str, Any]] = {}
    for lname in ("logit_lens", "ilb_core_orth01"):
        pos_metrics[lname] = {iid: rec["lenses"][lname]["roles"] for iid, rec in all_decoded.items()}

    # Final-pass output oracle readout at read_pos
    oracle_ro = {
        iid: [{"layer": v, "tokens": rec["final_top10"]} for v in DIAGNOSTIC_VISITS]
        for iid, rec in all_decoded.items()
    }

    # Q1: Single-position family generalization at read_pos
    q1_read_pos: dict[str, Any] = {}
    for arm_label, lname, sched in (
        ("ilb_core_orth01_banked_wf", "ilb_core_orth01", BANKED_WEIGHT_FREE_VISITS),
        ("ilb_core_orth01_p2_01_sched", "ilb_core_orth01", BANKED_P2_01_VISITS),
        ("ilb_core_orth01_diag16", "ilb_core_orth01", DIAGNOSTIC_VISITS),
        ("ilb_core_orth01_v44_only", "ilb_core_orth01", [44]),
        ("ilb_core_orth01_inter_only", "ilb_core_orth01", INTER_VISITS_IN_GRID),
        ("logit_lens_banked_wf", "logit_lens", BANKED_WEIGHT_FREE_VISITS),
        ("logit_lens_v44_only", "logit_lens", [44]),
        ("logit_lens_inter_only", "logit_lens", INTER_VISITS_IN_GRID),
    ):
        sc = score_role_with_schedule(
            main_pairs,
            pos_metrics[lname],
            role="read_pos",
            visits=sched,
            behavioral_solved_by_id=solved_by_id,
        )
        q1_read_pos[arm_label] = {k: v for k, v in sc.items() if k != "pairs"}
        # Also break down by family_group
        by_grp = {}
        for grp in sorted({p["family_group"] for p in main_pairs}):
            g_rows = [r for r in sc["pairs"] if next(p for p in main_pairs if p["pair_id"] == r["pair_id"])["family_group"] == grp]
            n_g = len(g_rows)
            pc = sum(int(r["pair_correct"]) for r in g_rows)
            ipc = sum(int(r["inter_18_41_pair_correct"]) for r in g_rows)
            by_grp[grp] = {
                "n_pairs": n_g,
                "pair_correct_count": pc,
                "pair_correct_rate": round(pc / max(1, n_g), 4),
                "pair_correct_ci95": wilson_ci95(pc, n_g),
                "inter_18_41_pair_correct_count": ipc,
                "inter_18_41_pair_correct_rate": round(ipc / max(1, n_g), 4),
            }
        q1_read_pos[arm_label]["by_family_group"] = by_grp

    sc_oracle = score_counterbalanced_pairs(
        main_pairs, oracle_ro, allowed_visits=BANKED_WEIGHT_FREE_VISITS, behavioral_solved_by_id=solved_by_id
    )
    q1_read_pos["final_pass_output_oracle"] = {k: v for k, v in sc_oracle.items() if k != "pairs"}

    # Q2: All-position x all-visit summaries + paired role vs read_pos comparisons
    q2_by_lens: dict[str, Any] = {}
    for lname in ("ilb_core_orth01", "logit_lens"):
        mat = summarize_position_visit_matrix(
            main_pairs, pos_metrics[lname], roles=all_roles, visits=DIAGNOSTIC_VISITS
        )
        role_scores_wf = {}
        role_scores_inter = {}
        role_pair_rows_wf = {}
        role_pair_rows_inter = {}
        for rname in all_roles:
            s_wf = score_role_with_schedule(
                main_pairs, pos_metrics[lname], role=rname, visits=BANKED_WEIGHT_FREE_VISITS, behavioral_solved_by_id=solved_by_id
            )
            s_in = score_role_with_schedule(
                main_pairs, pos_metrics[lname], role=rname, visits=INTER_VISITS_IN_GRID, behavioral_solved_by_id=solved_by_id
            )
            role_scores_wf[rname] = {k: v for k, v in s_wf.items() if k != "pairs"}
            role_scores_inter[rname] = {k: v for k, v in s_in.items() if k != "pairs"}
            role_pair_rows_wf[rname] = s_wf["pairs"]
            role_pair_rows_inter[rname] = s_in["pairs"]

        vs_read_pos_wf = {
            rname: paired_comparison_on_pairs(role_pair_rows_wf[rname], role_pair_rows_wf["read_pos"])
            for rname in all_roles
            if rname != "read_pos"
        }
        vs_read_pos_inter = {
            rname: paired_comparison_on_pairs(role_pair_rows_inter[rname], role_pair_rows_inter["read_pos"])
            for rname in all_roles
            if rname != "read_pos"
        }
        seq_profiles = _summarize_full_sequence_profiles(
            main_pairs, all_decoded, align_info["family_skeletons"], DIAGNOSTIC_VISITS, lname
        )
        q2_by_lens[lname] = {
            "position_visit_matrix": mat,
            "role_paired_correctness_banked_wf": role_scores_wf,
            "role_paired_correctness_inter_18_41": role_scores_inter,
            "paired_vs_read_pos_banked_wf": vs_read_pos_wf,
            "paired_vs_read_pos_inter_18_41": vs_read_pos_inter,
            "full_sequence_profiles": seq_profiles,
        }

    # Both-solved pair IDs per family for Stage 2 selection
    both_solved_pair_ids_by_family = {
        fam: [
            p["pair_id"]
            for p in main_pairs
            if p["family"] == fam and solved_by_id[p["item_a"]["id"]] and solved_by_id[p["item_b"]["id"]]
        ]
        for fam in included_families
    }

    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03.stage1_allpos_scan_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "contest_interface_compliant": CONTEST_INTERFACE_COMPLIANT,
        "diagnostic_scope": DIAGNOSTIC_SCOPE,
        "captured_utc": _utc_now(),
        "cost": {
            "wall_s": round(total_wall, 2),
            "ndif_requests": total_reqs,
            "n_traces": total_traces,
            "extra_weights_bytes": 0,
            "paid_api_usd": 0.0,
        },
        "included_main_families": included_families,
        "n_main_pairs": len(main_pairs),
        "n_main_prompts": 2 * len(main_pairs),
        "diagnostic_visits": DIAGNOSTIC_VISITS,
        "behavioral": {
            "overall_top1_acc": round(sum(solved_by_id.values()) / max(1, len(solved_by_id)), 4),
            "overall_both_solved_pairs": sum(len(v) for v in both_solved_pair_ids_by_family.values()),
            "by_family": beh_by_fam,
            "both_solved_pair_ids_by_family": both_solved_pair_ids_by_family,
        },
        "q1_read_pos_family_generalization": q1_read_pos,
        "q2_all_position_scan": q2_by_lens,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    (out_dir / "stage1_allpos_scan_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    ilb_wf = q1_read_pos["ilb_core_orth01_banked_wf"]
    print(
        f"[Stage 1] Done ({round(total_wall, 1)}s across {total_reqs} NDIF reqs) | "
        f"behavioral top-1={receipt['behavioral']['overall_top1_acc']} "
        f"({receipt['behavioral']['overall_both_solved_pairs']}/{len(main_pairs)} pairs both solved)",
        flush=True,
    )
    print(
        f"[Stage 1] Q1 read_pos ilb_core_orth01 (banked_wf): "
        f"pair_correct={ilb_wf['pair_correct']}/{ilb_wf['n_pairs']} ({ilb_wf['pair_correct_rate']}) | "
        f"inter_18_41={ilb_wf['inter_18_41_pair_correct']}/{ilb_wf['n_pairs']}",
        flush=True,
    )
    for fam, frec in ilb_wf["by_family"].items():
        print(
            f"   fam={fam:26s}: pair={frec['pair_correct']}/{frec['n_pairs']} "
            f"inter={frec['inter_18_41_pair_correct']}/{frec['n_pairs']} "
            f"(beh both={beh_by_fam[fam]['both_solved_pairs']}/{beh_by_fam[fam]['n_pairs']})",
            flush=True,
        )
    print("[Stage 1] Q2 role comparison (ilb_core_orth01, banked_wf vs inter_18_41):", flush=True)
    for rname in all_roles:
        rwf = q2_by_lens["ilb_core_orth01"]["role_paired_correctness_banked_wf"][rname]
        rin = q2_by_lens["ilb_core_orth01"]["role_paired_correctness_inter_18_41"][rname]
        print(
            f"   role={rname:24s}: wf={rwf['pair_correct']}/{rwf['n_pairs']} ({rwf['pair_correct_rate']}) "
            f"| inter={rin['pair_correct']}/{rin['n_pairs']} ({rin['pair_correct_rate']})",
            flush=True,
        )
    return receipt


def _run_causal_family_session(
    model,
    tok,
    fam_pairs: Sequence[Mapping[str, Any]],
    extra_role: str | None,
    label: str,
) -> dict[str, Any]:
    cfg = model.config.text_config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    loop_passes = int(cfg.loop_num_passes)
    num_layers = int(cfg.num_hidden_layers)
    v44_layer, v44_run = _visit_address(cfg, 44)
    assert (v44_layer, v44_run) == (20, 0), f"Unexpected Visit 44 address: {(v44_layer, v44_run)}"

    n = len(fam_pairs)
    # Build per-pair inputs + matched-family sham donor (next pair's item_b, cyclically)
    pair_specs = []
    for i, p in enumerate(fam_pairs):
        sham_p = fam_pairs[(i + 1) % n] if n > 1 else p
        qa_t, read_pos = _prep_tensor_dict(tok, p["item_a"]["model_input"])
        qb_t, _ = _prep_tensor_dict(tok, p["item_b"]["model_input"])
        qs_t, _ = _prep_tensor_dict(tok, sham_p["item_b"]["model_input"])
        rmap = _role_index_map(p)
        span_idx = _step1_span_indices(p)
        s1_end_idx = [rmap["step1_end"]]
        tb_idx = list(p["position_roles"]["turn_boundary"])
        rp_idx = [read_pos]
        # Exploratory Stage-1 follow-up on arithmetic: pos 20 (' ' right after op2, strictly before c!)
        pre_c_idx = [20] if p["domain"] == "arithmetic" else None
        extra_idx = [rmap[extra_role]] if extra_role is not None else None

        tid_f = tok.encode(p["shared_final"], add_special_tokens=False)[0]
        tid_fcf = tok.encode(p["cf_final_b_into_a"], add_special_tokens=False)[0] if p["cf_final_b_into_a"] else -1
        tid_ma = tok.encode(p["item_a"]["intermediate"], add_special_tokens=False)[0]
        tid_mb = tok.encode(p["item_b"]["intermediate"], add_special_tokens=False)[0]
        tid_fsham = tok.encode(sham_p["shared_final"], add_special_tokens=False)[0]

        pair_specs.append({
            "pair": p,
            "sham_pair_id": sham_p["pair_id"],
            "sham_final": sham_p["shared_final"],
            "qa_t": qa_t,
            "qb_t": qb_t,
            "qs_t": qs_t,
            "read_pos": read_pos,
            "span_idx": span_idx,
            "s1_end_idx": s1_end_idx,
            "tb_idx": tb_idx,
            "rp_idx": rp_idx,
            "pre_c_idx": pre_c_idx,
            "extra_idx": extra_idx,
            "tid_f": tid_f,
            "tid_fcf": tid_fcf,
            "tid_ma": tid_ma,
            "tid_mb": tid_mb,
            "tid_fsham": tid_fsham,
        })

    t0 = time.monotonic()

    def _exec():
        with model.session(remote=True):
            llm = model.model.language_model

            def _ilb_single(h_vec, b_mat):
                m = int(b_mat.shape[0])
                h_f = h_vec.float()
                b_f = b_mat.to(device=h_vec.device, dtype=torch.float32)
                if m >= 2:
                    core = torch.cat([b_f[2:], h_f.unsqueeze(0)], dim=0)
                elif m == 1:
                    core = torch.cat([b_f, h_f.unsqueeze(0)], dim=0)
                else:
                    core = h_f.unsqueeze(0)
                core_rms = core * torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + 1e-6)
                mixed = core_rms.mean(dim=0)
                if m > 0:
                    qs = []
                    for k in range(min(2, m)):
                        u = b_f[k].clone()
                        for q in qs:
                            u = u - (u @ q) * q
                        n = u.norm()
                        if n > 1e-6:
                            q = u / n
                            qs.append(q)
                            mixed = mixed - (mixed @ q) * q
                return mixed

            def _capture_donor(tensors, pos_union: list[int], need_embed: bool):
                emb = None
                cache = {}
                with model.trace(tensors) as tracer:
                    if need_embed:
                        emb = llm.embed_tokens.output[0, pos_union].detach().clone()
                    for l in range(loop_start):
                        cache[(l, 0)] = llm.layers[l].output[0, pos_union].detach().clone()
                    for r in range(loop_passes):
                        for l in range(loop_start, loop_end):
                            for _ in tracer.iter[r]:
                                cache[(l, r)] = llm.layers[l].output[0, pos_union].detach().clone()
                    for l in range(loop_end, num_layers):
                        cache[(l, 0)] = llm.layers[l].output[0, pos_union].detach().clone()
                return emb, cache

            def _run_arm(
                qa_t,
                read_pos: int,
                *,
                donor_emb,
                donor_cache,
                pos_union_map: Mapping[int, int],
                patch_positions: Sequence[int] | None,
                patch_embed: bool,
                loops_only: bool,
                tid_f: int,
                tid_fcf: int,
                tid_ma: int,
                tid_mb: int,
            ):
                if patch_positions is not None:
                    p_list = list(patch_positions)
                    u_cols = [pos_union_map[p] for p in p_list]
                else:
                    p_list = []
                    u_cols = []

                with model.trace(qa_t) as tracer:
                    if patch_positions is not None and patch_embed and donor_emb is not None:
                        e_out = llm.embed_tokens.output.clone()
                        e_out[0, p_list] = donor_emb[u_cols].to(device=e_out.device, dtype=e_out.dtype)
                        llm.embed_tokens.output = e_out

                    if patch_positions is not None and not loops_only:
                        for l in range(loop_start):
                            out = llm.layers[l].output.clone()
                            out[0, p_list] = donor_cache[(l, 0)][u_cols].to(device=out.device, dtype=out.dtype)
                            llm.layers[l].output = out

                    if patch_positions is not None:
                        for r in range(loop_passes):
                            for l in range(loop_start, loop_end):
                                for _ in tracer.iter[r]:
                                    out = llm.layers[l].output.clone()
                                    out[0, p_list] = donor_cache[(l, r)][u_cols].to(device=out.device, dtype=out.dtype)
                                    llm.layers[l].output = out

                    for l in range(loop_end, num_layers):
                        if l == v44_layer:
                            given = llm.layers[l].inputs[0]
                            v44_h = given[0][0, read_pos].detach().clone()
                            v44_B = given[1][0, read_pos].detach().clone()
                        if patch_positions is not None and not loops_only:
                            out = llm.layers[l].output.clone()
                            out[0, p_list] = donor_cache[(l, 0)][u_cols].to(device=out.device, dtype=out.dtype)
                            llm.layers[l].output = out

                    yf = llm.norm.inputs[0][0][0, read_pos].detach().clone()
                    f_logits = model.output.logits[0, read_pos].float().detach().clone()

                # Compute Visit-44 raw & ilb_core_orth01 logits on NDIF GPU
                head_dev = yf.device
                v44_h_d = v44_h.to(head_dev)
                v44_B_d = v44_B.to(head_dev)
                v44_ilb_d = _ilb_single(v44_h_d, v44_B_d)
                v44_raw_logits = model.lm_head(llm.norm(v44_h_d.to(torch.bfloat16))).float()
                v44_ilb_logits = model.lm_head(llm.norm(v44_ilb_d.to(torch.bfloat16))).float()

                lf = f_logits[tid_f]
                lfcf = f_logits[tid_fcf] if tid_fcf >= 0 else torch.tensor(0.0, device=f_logits.device)
                return {
                    "f_top5": f_logits.topk(5).indices.cpu(),
                    "f_logit": lf.cpu(),
                    "fcf_logit": lfcf.cpu(),
                    "v44_raw_mb_ma": (v44_raw_logits[tid_mb] - v44_raw_logits[tid_ma]).cpu(),
                    "v44_ilb_mb_ma": (v44_ilb_logits[tid_mb] - v44_ilb_logits[tid_ma]).cpu(),
                    "v44_ilb_top10": v44_ilb_logits.topk(10).indices.cpu(),
                    "v44_raw_top10": v44_raw_logits.topk(10).indices.cpu(),
                }

            all_pair_out = []
            for sp in pair_specs:
                # Union of all patched token indices for donor Q_B (single trace!)
                union_b = sorted(
                    set(sp["span_idx"])
                    | set(sp["s1_end_idx"])
                    | set(sp["tb_idx"])
                    | set(sp["rp_idx"])
                    | (set(sp["pre_c_idx"]) if sp["pre_c_idx"] else set())
                    | (set(sp["extra_idx"]) if sp["extra_idx"] else set())
                )
                map_b = {p: idx for idx, p in enumerate(union_b)}
                b_emb, b_cache = _capture_donor(sp["qb_t"], union_b, need_embed=True)

                union_s = sorted(
                    set(sp["s1_end_idx"])
                    | set(sp["tb_idx"])
                    | set(sp["rp_idx"])
                    | (set(sp["pre_c_idx"]) if sp["pre_c_idx"] else set())
                    | (set(sp["extra_idx"]) if sp["extra_idx"] else set())
                )
                map_s = {p: idx for idx, p in enumerate(union_s)}
                _, s_cache = _capture_donor(sp["qs_t"], union_s, need_embed=False)

                common = dict(
                    qa_t=sp["qa_t"],
                    read_pos=sp["read_pos"],
                    tid_f=sp["tid_f"],
                    tid_fcf=sp["tid_fcf"],
                    tid_ma=sp["tid_ma"],
                    tid_mb=sp["tid_mb"],
                )
                arms_out = {}
                arms_out["clean"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=None,
                    pos_union_map={},
                    patch_positions=None,
                    patch_embed=False,
                    loops_only=False,
                )
                arms_out["patch_step1_operands"] = _run_arm(
                    **common,
                    donor_emb=b_emb,
                    donor_cache=b_cache,
                    pos_union_map=map_b,
                    patch_positions=sp["span_idx"],
                    patch_embed=True,
                    loops_only=False,
                )
                arms_out["patch_step1_end"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=b_cache,
                    pos_union_map=map_b,
                    patch_positions=sp["s1_end_idx"],
                    patch_embed=False,
                    loops_only=False,
                )
                arms_out["patch_step1_end_sham"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=s_cache,
                    pos_union_map=map_s,
                    patch_positions=sp["s1_end_idx"],
                    patch_embed=False,
                    loops_only=False,
                )
                arms_out["patch_turn_boundary"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=b_cache,
                    pos_union_map=map_b,
                    patch_positions=sp["tb_idx"],
                    patch_embed=False,
                    loops_only=False,
                )
                arms_out["patch_turn_boundary_sham"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=s_cache,
                    pos_union_map=map_s,
                    patch_positions=sp["tb_idx"],
                    patch_embed=False,
                    loops_only=False,
                )
                arms_out["patch_read_pos_loops"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=b_cache,
                    pos_union_map=map_b,
                    patch_positions=sp["rp_idx"],
                    patch_embed=False,
                    loops_only=True,
                )
                arms_out["patch_read_pos_loops_sham"] = _run_arm(
                    **common,
                    donor_emb=None,
                    donor_cache=s_cache,
                    pos_union_map=map_s,
                    patch_positions=sp["rp_idx"],
                    patch_embed=False,
                    loops_only=True,
                )
                if sp["pre_c_idx"] is not None:
                    arms_out["patch_pre_c_space"] = _run_arm(
                        **common,
                        donor_emb=None,
                        donor_cache=b_cache,
                        pos_union_map=map_b,
                        patch_positions=sp["pre_c_idx"],
                        patch_embed=False,
                        loops_only=False,
                    )
                    arms_out["patch_pre_c_space_sham"] = _run_arm(
                        **common,
                        donor_emb=None,
                        donor_cache=s_cache,
                        pos_union_map=map_s,
                        patch_positions=sp["pre_c_idx"],
                        patch_embed=False,
                        loops_only=False,
                    )
                if sp["extra_idx"] is not None:
                    arms_out[f"patch_{extra_role}"] = _run_arm(
                        **common,
                        donor_emb=None,
                        donor_cache=b_cache,
                        pos_union_map=map_b,
                        patch_positions=sp["extra_idx"],
                        patch_embed=False,
                        loops_only=False,
                    )
                    arms_out[f"patch_{extra_role}_sham"] = _run_arm(
                        **common,
                        donor_emb=None,
                        donor_cache=s_cache,
                        pos_union_map=map_s,
                        patch_positions=sp["extra_idx"],
                        patch_embed=False,
                        loops_only=False,
                    )
                all_pair_out.append(arms_out)

            saved = all_pair_out.save()
        return saved

    res_list = _retry_ndif(_exec, label)
    wall_s = round(time.monotonic() - t0, 2)
    has_pre_c = any(sp["pre_c_idx"] is not None for sp in pair_specs)
    traces_per_pair = 10 + (2 if has_pre_c else 0) + (2 if extra_role is not None else 0)

    records = []
    for sp, arms_raw in zip(pair_specs, res_list):
        p = sp["pair"]
        cf = p["cf_final_b_into_a"]
        ma_str = p["item_a"]["intermediate"]
        mb_str = p["item_b"]["intermediate"]
        clean = arms_raw["clean"]
        clean_cf_minus_f = float(clean["fcf_logit"]) - float(clean["f_logit"])
        clean_v44_ilb = float(clean["v44_ilb_mb_ma"])
        clean_v44_raw = float(clean["v44_raw_mb_ma"])
        clean_top5 = [tok.decode([int(t)]) for t in clean["f_top5"].tolist()]
        clean_v44_top10 = [tok.decode([int(t)]) for t in clean["v44_ilb_top10"].tolist()]

        arms_dec = {}
        for aname, a in arms_raw.items():
            if aname == "clean":
                continue
            ft5 = [tok.decode([int(t)]) for t in a["f_top5"].tolist()]
            v44_t10 = [tok.decode([int(t)]) for t in a["v44_ilb_top10"].tolist()]
            v44_raw_t10 = [tok.decode([int(t)]) for t in a["v44_raw_top10"].tolist()]
            cf_minus_f = float(a["fcf_logit"]) - float(a["f_logit"])
            arms_dec[aname] = {
                "f_top5": ft5,
                "delta_cf_minus_f_logit": round(cf_minus_f - clean_cf_minus_f, 4) if cf is not None else None,
                "flipped_to_cf_top1": (norm_token(ft5[0]) == norm_token(cf)) if cf is not None else None,
                "cf_in_top5": any(norm_token(x) == norm_token(cf) for x in ft5) if cf is not None else None,
                "preserved_shared_f_top1": norm_token(ft5[0]) == norm_token(p["shared_final"]),
                "flipped_to_sham_f_top1": norm_token(ft5[0]) == norm_token(sp["sham_final"]),
                "delta_v44_ilb_B_minus_A": round(float(a["v44_ilb_mb_ma"]) - clean_v44_ilb, 4),
                "delta_v44_raw_B_minus_A": round(float(a["v44_raw_mb_ma"]) - clean_v44_raw, 4),
                "v44_ilb_top10": v44_t10,
                "v44_raw_top10": v44_raw_t10,
                "v44_ilb_has_A": any(norm_token(x) == norm_token(ma_str) for x in v44_t10),
                "v44_ilb_has_B": any(norm_token(x) == norm_token(mb_str) for x in v44_t10),
            }

        records.append({
            "pair_id": p["pair_id"],
            "family": p["family"],
            "family_group": p["family_group"],
            "sham_pair_id": sp["sham_pair_id"],
            "shared_final": p["shared_final"],
            "cf_final": cf,
            "inter_a": ma_str,
            "inter_b": mb_str,
            "clean": {
                "f_top5": clean_top5,
                "solved_f_top1": norm_token(clean_top5[0]) == norm_token(p["shared_final"]),
                "clean_cf_minus_f_logit": round(clean_cf_minus_f, 4) if cf is not None else None,
                "clean_v44_ilb_B_minus_A": round(clean_v44_ilb, 4),
                "clean_v44_raw_B_minus_A": round(clean_v44_raw, 4),
                "clean_v44_ilb_top10": clean_v44_top10,
                "clean_v44_ilb_has_A": any(norm_token(x) == norm_token(ma_str) for x in clean_v44_top10),
            },
            "arms": arms_dec,
        })

    return {
        "wall_s": wall_s,
        "ndif_requests": 1,
        "n_traces": len(fam_pairs) * traces_per_pair,
        "records": records,
    }


def run_stage2_causal_patch(
    out_dir: Path,
    key_file: Path | None,
    repo_root: Path,
    max_pairs_per_family: int = 4,
    extra_role: str | None = None,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel
    from transformers import AutoTokenizer

    s1_path = out_dir / "stage1_allpos_scan_receipt.json"
    if not s1_path.exists():
        raise RuntimeError("Missing stage1_allpos_scan_receipt.json! Must run Stage 1 first.")
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    included_families = list(s1["included_main_families"])
    both_solved_by_fam = s1["behavioral"]["both_solved_pair_ids_by_family"]

    api_key = load_ndif_key(key_file)
    CONFIG.set_default_api_key(api_key)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=BASE_HF_REVISION)
    splits = generate_diagnostic_splits(repo_root=repo_root)
    verify_and_align_splits(splits, tok)
    pairs_by_id = {p["pair_id"]: p for p in splits["main"]}

    selected_by_fam: dict[str, list[dict[str, Any]]] = {}
    for fam in included_families:
        pids = list(both_solved_by_fam.get(fam, []))[:max_pairs_per_family]
        if len(pids) >= 2:
            selected_by_fam[fam] = [pairs_by_id[pid] for pid in pids]

    total_sel = sum(len(v) for v in selected_by_fam.values())
    print(
        f"[Stage 2] Running position-resolved causal activation patching on {total_sel} both-solved pairs "
        f"across {len(selected_by_fam)} families (extra_role={extra_role})...",
        flush=True,
    )

    s2_dir = out_dir / "stage2_families"
    s2_dir.mkdir(parents=True, exist_ok=True)
    model = TransformersModel(MODEL_ID, task="image-text-to-text")

    all_records = []
    total_wall = 0.0
    total_reqs = 0
    total_traces = 0

    for fam, fpairs in selected_by_fam.items():
        fpath = s2_dir / f"{fam}_{extra_role or 'base'}.json"
        if fpath.exists():
            fres = json.loads(fpath.read_text(encoding="utf-8"))
            print(f"[Stage 2] Loaded cached family {fam} ({len(fpairs)} pairs)", flush=True)
        else:
            print(f"[Stage 2] Running NDIF causal patching for {fam} ({len(fpairs)} pairs)...", flush=True)
            fres = _run_causal_family_session(model, tok, fpairs, extra_role=extra_role, label=f"stage2_{fam}")
            fpath.write_text(json.dumps(fres, indent=2), encoding="utf-8")
            print(f"[Stage 2] Family {fam} done in {fres['wall_s']}s", flush=True)
        total_wall += float(fres["wall_s"])
        total_reqs += int(fres["ndif_requests"])
        total_traces += int(fres["n_traces"])
        all_records.extend(fres["records"])

    summary = summarize_causal_patching(all_records)
    receipt: dict[str, Any] = {
        "schema": "distillfall.ndif_p2_03.stage2_causal_patch_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "contest_interface_compliant": CONTEST_INTERFACE_COMPLIANT,
        "diagnostic_scope": DIAGNOSTIC_SCOPE,
        "captured_utc": _utc_now(),
        "cost": {
            "wall_s": round(total_wall, 2),
            "ndif_requests": total_reqs,
            "n_traces": total_traces,
            "extra_weights_bytes": 0,
            "paid_api_usd": 0.0,
        },
        "max_pairs_per_family": max_pairs_per_family,
        "extra_role": extra_role,
        "n_pairs": len(all_records),
        "families": sorted(selected_by_fam.keys()),
        "summary": summary,
        "records": all_records,
    }
    receipt["receipt_sha256"] = sha256_text(canonical_json(receipt))
    (out_dir / "stage2_causal_patch_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    ov = summary["overall"]
    print(f"[Stage 2] Done ({round(total_wall, 1)}s, {total_reqs} NDIF reqs, {total_traces} traces)", flush=True)
    for arm, a in ov["by_arm"].items():
        print(
            f"   arm={arm:26s}: dCF={a['mean_delta_cf_minus_f_logit']} (CRF={a['causal_recovery_fraction']}, "
            f"flip={a['flip_to_cf_top1_count']}/{a['n_behavioral']}) | "
            f"dV44_ilb={a['mean_delta_v44_ilb_B_minus_A']} (hasB={a['v44_ilb_has_B_count']}/{ov['n_pairs']})",
            flush=True,
        )
    print(f"[Stage 2] target_minus_sham: {ov['target_minus_sham']}", flush=True)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NDIF-P2-03 unrestricted diagnostic runner.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("stage0_pilot", "stage1_allpos_scan", "stage2_causal_patch"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/ndif-p2-03"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--key-file", type=Path, default=None)
    parser.add_argument("--chunk-pairs", type=int, default=16)
    parser.add_argument("--max-pairs-per-family", type=int, default=4)
    parser.add_argument("--extra-role", type=str, default=None)
    args = parser.parse_args(argv)

    if args.stage == "stage0_pilot":
        run_stage0_pilot(args.out_dir, args.key_file, args.repo_root)
    elif args.stage == "stage1_allpos_scan":
        run_stage1_allpos_scan(args.out_dir, args.key_file, args.repo_root, chunk_pairs=args.chunk_pairs)
    elif args.stage == "stage2_causal_patch":
        run_stage2_causal_patch(
            args.out_dir,
            args.key_file,
            args.repo_root,
            max_pairs_per_family=args.max_pairs_per_family,
            extra_role=args.extra_role,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
