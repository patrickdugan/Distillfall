"""Authorized NDIF-only evaluation & causal-intervention runner for NDIF-P2-01.

Executes strictly via NDIF remote=True on thinkingmachines/Inkling-2-Mini (zero local weights,
zero local GPU, zero paid fallback, zero automatic leaderboard submission).

Stages:
  1. Register & freeze all splits (dev, confirm, counterfactual_pairs, ood_generalization).
  2. Evaluate all preregistered candidates & baselines on official practice (10) + dev (32).
  3. Freeze ONE winning candidate via the preregistered dev selection rule BEFORE opening confirm.
  4. Single-shot frozen confirm (64) + counterfactual same-final pairs (16) + OOD generalization (16,
     including 4 synthetic multimodal RGB image-patch stress tests) + shuffled-block ablation control.
  5. Explicitly separated causal activation-patching suite on 8 counterfactual pairs (patching
     saved core block b2 vs matched-norm sham block vs zero_hook).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import (
    BASE_HF_REVISION,
    CAMPAIGN_ID,
    CODA_SKEWED_SHORTCUT_VISITS,
    MODEL_ID,
    STARTER_VISITS,
    VISIT_BALANCED_VISITS,
)
from .benchmark import (
    canonical_json,
    generate_all_benchmarks,
    write_frozen_registration,
)
from .lenses import visit_to_physical_layer
from .scoring import (
    norm_token,
    paired_lens_comparison,
    score_counterfactual_pairs,
    score_item_readouts,
    summarize_scored_items,
)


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
        raise RuntimeError(f"No valid UUID NDIF API key found in {key_file}")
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
            delay = 4.0 * attempt
            print(f"[ndif retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {str(exc)[:140]} (sleep {delay}s)", flush=True)
            time.sleep(delay)
    raise last_exc


# ---------------------------------------------------------------------------
# Batched NDIF Multi-Arm Evaluation (1 forward pass per prompt -> evaluates all
# lenses cleanly under identical cached (h, block_states) states!)
# ---------------------------------------------------------------------------

def _eval_text_batch_on_ndif(
    model,
    tok,
    items: Sequence[Mapping[str, Any]],
    union_visits: Sequence[int],
    *,
    include_final_output_oracle: bool = True,
    include_shuffled_blocks: bool = False,
    batch_size: int = 32,
    label: str = "batch",
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Run one NDIF forward pass per prompt capturing `union_visits`, then evaluate all 6 single-visit
    lens operators (+ optional final_pass_output_oracle & shuffled_blocks control) inside the same
    NDIF session! Returns readouts keyed by `operator_name -> item_id -> [{layer, tokens}]`."""
    import torch
    import nnsight

    cfg = model.config.text_config
    addresses = [_visit_address(cfg, v) for v in union_visits]
    op_names = [
        "logit_lens",
        "final_input_lens",
        "raw_sum_unnorm_lens",
        "ilb_core_orth01_lens",
        "ilb_depth_orth01_lens",
        "ilb_hybrid_orth01_lens",
    ]
    if include_shuffled_blocks:
        op_names.extend(["ilb_core_shuffled_blocks", "ilb_depth_shuffled_blocks", "ilb_hybrid_shuffled_blocks"])

    all_readouts: dict[str, dict[str, list[dict[str, Any]]]] = {op: {} for op in op_names}
    if include_final_output_oracle:
        all_readouts["final_pass_output_oracle"] = {}

    t_start = time.monotonic()
    ndif_requests = 0

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        prepared = []
        for it in chunk:
            ids = tok(it["model_input"], add_special_tokens=False)["input_ids"]
            if "read_position" in it:
                pos = int(it["read_position"])
            elif "anchor_word" in it:
                # Find the exact token matching anchor_word for OOD mid-sequence probe
                anchor = it["anchor_word"].strip().lower()
                pos = len(ids) - 1
                for idx_t, tid in enumerate(ids):
                    if norm_token(tok.decode([tid])) == anchor:
                        pos = idx_t
                        break
            else:
                pos = len(ids) - 1
            prepared.append((
                {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)},
                pos,
            ))

        def _run_chunk():
            with model.session(remote=True):
                llm = model.model.language_model
                states = []
                final_top10s = []
                for tensors, pos in prepared:
                    with model.trace(tensors) as tracer:
                        per_v = []
                        for layer_idx, run_idx in addresses:
                            for _ in tracer.iter[run_idx]:
                                given = llm.layers[layer_idx].inputs[0]
                                per_v.append((given[0][0, pos].detach().clone(), given[1][0, pos].detach().clone()))
                        if include_final_output_oracle:
                            f_logits = model.output.logits[0, pos].float()
                            final_top10s.append(f_logits.topk(10).indices.cpu())
                    states.append(per_v)

                def _rms(x):
                    xf = x.float()
                    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)

                def _orth(v, basis_rows):
                    out = v.float().clone()
                    if basis_rows.numel() == 0:
                        return out
                    qs = []
                    for k in range(basis_rows.shape[0]):
                        u = basis_rows[k].to(device=out.device, dtype=torch.float32)
                        for q in qs:
                            u = u - (u @ q) * q
                        n = u.norm()
                        if n > 1e-6:
                            q = u / n
                            qs.append(q)
                            out = out - (out @ q) * q
                    return out

                def _ilb_vec(h, B, visit_num, depth_weighted):
                    m = int(B.shape[0])
                    if m >= 2:
                        core = torch.cat([B[2:].to(h.device), h.unsqueeze(0)], dim=0)
                    elif m == 1:
                        core = torch.cat([B.to(h.device), h.unsqueeze(0)], dim=0)
                    else:
                        core = h.unsqueeze(0)
                    core_r = _rms(core)
                    if depth_weighted and core.shape[0] > 1:
                        phys = visit_num if visit_num < 6 else (6 + (visit_num - 6) % 12 if visit_num < 42 else visit_num - 24)
                        in_blk = phys % 6
                        w_h = 1.0 if in_blk == 0 else (in_blk / 6.0)
                        ws = [1.0] * (core.shape[0] - 1) + [w_h]
                        wt = torch.tensor(ws, device=core_r.device, dtype=torch.float32).unsqueeze(-1)
                        mixed = (core_r * wt).sum(dim=0) / wt.sum()
                    else:
                        mixed = core_r.mean(dim=0)
                    b_pre = B[: min(2, m)].to(h.device) if m > 0 else B.to(h.device)
                    return _orth(mixed, b_pre) if b_pre.shape[0] > 0 else mixed, mixed

                n_q = len(states)
                chunk_out = []
                for qi in range(n_q):
                    q_res = []
                    donor_qi = (qi + 1) % n_q if n_q > 1 else 0
                    for vi, visit_num in enumerate(union_visits):
                        h, B = states[qi][vi]
                        phys_l = addresses[vi][0]
                        B4 = B.unsqueeze(0).unsqueeze(0)
                        h3 = h.unsqueeze(0).unsqueeze(0)

                        fi = llm.final_input(B4, h3)[0][0, 0].to(h.device)
                        m = int(B.shape[0])
                        core_raw = torch.cat([B[2:].to(h.device), h.unsqueeze(0)], dim=0) if m >= 2 else (torch.cat([B.to(h.device), h.unsqueeze(0)], dim=0) if m == 1 else h.unsqueeze(0))
                        raw_sum = core_raw.float().sum(dim=0)

                        ilb_core_o, _ = _ilb_vec(h, B, visit_num, depth_weighted=False)
                        ilb_dep_o, ilb_dep_raw = _ilb_vec(h, B, visit_num, depth_weighted=True)
                        mi_vec = llm.layers[phys_l].mlp_input(B4, h3)[0][0, 0].to(h.device)
                        fused = 0.5 * _rms(ilb_dep_raw) + 0.5 * _rms(mi_vec)
                        b_pre = B[: min(2, m)].to(h.device) if m > 0 else B.to(h.device)
                        ilb_hyb_o = _orth(fused, b_pre) if b_pre.shape[0] > 0 else fused

                        vecs = [
                            h.to(torch.bfloat16),
                            fi.to(torch.bfloat16),
                            raw_sum.to(torch.bfloat16),
                            ilb_core_o.to(torch.bfloat16),
                            ilb_dep_o.to(torch.bfloat16),
                            ilb_hyb_o.to(torch.bfloat16),
                        ]

                        if include_shuffled_blocks:
                            _, B_shuf = states[donor_qi][vi]
                            B_shuf = B_shuf.to(h.device)
                            sc_o, _ = _ilb_vec(h, B_shuf, visit_num, depth_weighted=False)
                            sd_o, sd_raw = _ilb_vec(h, B_shuf, visit_num, depth_weighted=True)
                            mi_sh = llm.layers[phys_l].mlp_input(B_shuf.unsqueeze(0).unsqueeze(0), h3)[0][0, 0].to(h.device)
                            f_sh = 0.5 * _rms(sd_raw) + 0.5 * _rms(mi_sh)
                            ms = int(B_shuf.shape[0])
                            bp_sh = B_shuf[: min(2, ms)].to(h.device) if ms > 0 else B_shuf
                            sh_o = _orth(f_sh, bp_sh) if bp_sh.shape[0] > 0 else f_sh
                            vecs.extend([sc_o.to(torch.bfloat16), sd_o.to(torch.bfloat16), sh_o.to(torch.bfloat16)])

                        top10 = model.lm_head(llm.norm(torch.stack(vecs, dim=0))).float().topk(10, dim=-1).indices.cpu()
                        q_res.append(top10)
                    chunk_out.append(q_res)
                nnsight.save(chunk_out)
                nnsight.save(final_top10s)
            return chunk_out, final_top10s

        chunk_out, final_top10s = _retry_ndif(_run_chunk, f"{label}_chunk_{start}")
        ndif_requests += 1

        for qi, it in enumerate(chunk):
            qid = it["id"]
            for op_idx, op in enumerate(op_names):
                ros = []
                for vi, v in enumerate(union_visits):
                    tids = chunk_out[qi][vi][op_idx].tolist()
                    toks = [tok.decode([tid]) or tok.convert_ids_to_tokens(tid) for tid in tids]
                    ros.append({"layer": int(v), "tokens": toks})
                all_readouts[op][qid] = ros
            if include_final_output_oracle:
                ftids = final_top10s[qi].tolist()
                ftoks = [tok.decode([tid]) or tok.convert_ids_to_tokens(tid) for tid in ftids]
                all_readouts["final_pass_output_oracle"][qid] = [{"layer": 47, "tokens": ftoks}]

    cost_meta = {
        "n_items": len(items),
        "n_union_visits": len(union_visits),
        "ndif_requests": ndif_requests,
        "wall_s": round(time.monotonic() - t_start, 2),
        "extra_weights_bytes": 0,
    }
    return all_readouts, cost_meta


def _slice_visits(readouts_by_id: Mapping[str, list[dict[str, Any]]], visits: Sequence[int]) -> dict[str, list[dict[str, Any]]]:
    vset = set(visits)
    return {
        qid: [r for r in ros if int(r["layer"]) in vset]
        for qid, ros in readouts_by_id.items()
    }


def _eval_multimodal_ood_on_ndif(
    model,
    mm_items: Sequence[Mapping[str, Any]],
    selected_op: str,
    selected_visits: Sequence[int],
) -> dict[str, Any]:
    """Verify zero-exception multimodal image-patch token execution & readout on NDIF."""
    import torch
    import nnsight
    from PIL import Image

    cfg = model.config.text_config
    tok = model.tokenizer
    addresses = [_visit_address(cfg, v) for v in selected_visits]
    placeholder = model.processor.image_token
    placeholder_id = tok.convert_tokens_to_ids(placeholder)

    prepared = []
    for it in mm_items:
        rgb = tuple(int(c) for c in it["rgb"])
        img = Image.new("RGB", (224, 224), color=rgb)
        text = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_image|>{placeholder}<|content_text|>{it['prompt']}<|end_message|><|message_model|>"
        )
        inp = dict(model.processor(text=text, images=[img], return_tensors="pt"))
        ids = inp["input_ids"][0].tolist()
        # Pick BOTH the last image-patch token (Dataset-E style image read position!) AND final <|message_model|> token
        img_positions = [idx for idx, tid in enumerate(ids) if tid == placeholder_id]
        patch_pos = img_positions[len(img_positions) // 2] if img_positions else (len(ids) - 1)
        end_pos = len(ids) - 1
        prepared.append((inp, patch_pos, end_pos, len(img_positions)))

    t0 = time.monotonic()

    def _run_mm():
        with model.session(remote=True):
            llm = model.model.language_model
            res = []
            for inp, patch_pos, end_pos, _ in prepared:
                with model.trace(inp) as tracer:
                    per_patch = []
                    per_end = []
                    for layer_idx, run_idx in addresses:
                        for _ in tracer.iter[run_idx]:
                            given = llm.layers[layer_idx].inputs[0]
                            per_patch.append((given[0][0, patch_pos].detach().clone(), given[1][0, patch_pos].detach().clone()))
                            per_end.append((given[0][0, end_pos].detach().clone(), given[1][0, end_pos].detach().clone()))

                def _rms(x):
                    xf = x.float()
                    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)

                def _orth(v, basis_rows):
                    out = v.float().clone()
                    if basis_rows.numel() == 0:
                        return out
                    qs = []
                    for k in range(basis_rows.shape[0]):
                        u = basis_rows[k].to(device=out.device, dtype=torch.float32)
                        for q in qs:
                            u = u - (u @ q) * q
                        n = u.norm()
                        if n > 1e-6:
                            q = u / n
                            qs.append(q)
                            out = out - (out @ q) * q
                    return out

                def _run_pair(state_list):
                    out_v = []
                    for vi, visit_num in enumerate(selected_visits):
                        h, B = state_list[vi]
                        phys_l = addresses[vi][0]
                        m = int(B.shape[0])
                        core = torch.cat([B[2:].to(h.device), h.unsqueeze(0)], dim=0) if m >= 2 else (torch.cat([B.to(h.device), h.unsqueeze(0)], dim=0) if m == 1 else h.unsqueeze(0))
                        core_r = _rms(core)
                        if "depth" in selected_op or "hybrid" in selected_op:
                            in_blk = phys_l % 6
                            w_h = 1.0 if in_blk == 0 else (in_blk / 6.0)
                            ws = [1.0] * (core.shape[0] - 1) + [w_h]
                            wt = torch.tensor(ws, device=core_r.device, dtype=torch.float32).unsqueeze(-1)
                            mixed = (core_r * wt).sum(dim=0) / wt.sum()
                        else:
                            mixed = core_r.mean(dim=0)
                        if "hybrid" in selected_op:
                            mi = llm.layers[phys_l].mlp_input(B.unsqueeze(0).unsqueeze(0), h.unsqueeze(0).unsqueeze(0))[0][0, 0].to(h.device)
                            mixed = 0.5 * _rms(mixed) + 0.5 * _rms(mi)
                        b_pre = B[: min(2, m)].to(h.device) if m > 0 else B.to(h.device)
                        cand_v = _orth(mixed, b_pre) if b_pre.shape[0] > 0 else mixed
                        vecs = torch.stack([h.to(torch.bfloat16), cand_v.to(torch.bfloat16)], dim=0)
                        out_v.append(model.lm_head(llm.norm(vecs)).float().topk(10, dim=-1).indices.cpu())
                    return out_v

                res.append((_run_pair(per_patch), _run_pair(per_end)))
            nnsight.save(res)
        return res

    mm_res = _retry_ndif(_run_mm, "ood_multimodal")
    elapsed = round(time.monotonic() - t0, 2)

    records = []
    for idx, it in enumerate(mm_items):
        patch_out, end_out = mm_res[idx]
        rec = {"id": it["id"], "gold_color": it["intermediate"], "n_image_patches": prepared[idx][3]}
        for pos_lbl, pos_out in (("image_patch_pos", patch_out), ("model_turn_end_pos", end_out)):
            for m_idx, m_lbl in ((0, "logit_lens"), (1, "frozen_candidate")):
                ros = [
                    {"layer": int(v), "tokens": [tok.decode([t]) for t in pos_out[vi][m_idx].tolist()]}
                    for vi, v in enumerate(selected_visits)
                ]
                sc = score_item_readouts({**it, "intermediate_ne_final": False}, ros)
                rec[f"{pos_lbl}_{m_lbl}"] = {
                    "pass": sc["pass"],
                    "line_top10_recall": sc["line_inter_top10_rate"],
                    "inter_18_41_recall": sc["stratum_inter_hit"]["intermediate"],
                }
        records.append(rec)

    return {
        "n_items": len(records),
        "exceptions": 0,
        "wall_s": elapsed,
        "records": records,
    }


def run_causal_block_patching_suite(
    model,
    tok,
    cf_pairs: Sequence[Mapping[str, Any]],
    selected_op: str,
    *,
    n_pairs: int = 8,
) -> dict[str, Any]:
    """Explicitly separated CAUSAL activation-patching experiment on NDIF (remote=True).

    For each counterfactual pair (Q_A, Q_B) with identical final answer (final_A == final_B)
    and distinct intermediates (inter_A != inter_B):
      - Extract saved Pass-2 core block b2^(p2) (= layers[12].output on Pass 2, entering layers[13..17]
        as block_states[2]) from Q_B and from an unrelated donor Q_sham.
      - Intervene during Q_A's forward pass on Pass-2 core block entry (layers[13..17] block_states[2]):
          1. clean_zero_hook: identity verification (no modification)
          2. patch_counterfactual_b2: replace Q_A's block_states[2] with Q_B's b2^(p2) at read position
          3. patch_sham_unrelated_b2: replace Q_A's block_states[2] with matched-norm unrelated donor b2^(p2)
      - Measure causal readout flip (inter_A -> inter_B) at visit 40 (L16 Pass 2, mid-block after reset)
        for BOTH ordinary logit_lens(h) AND the frozen block-state candidate, PLUS downstream final-logit delta!
    """
    import torch
    import nnsight

    # Select balanced subset: 4 arith + 4 chain pairs
    arith_p = [p for p in cf_pairs if p["family"] == "counterfactual_arith"][: n_pairs // 2]
    chain_p = [p for p in cf_pairs if p["family"] == "counterfactual_chain"][: n_pairs // 2]
    chosen = arith_p + chain_p

    t0 = time.monotonic()
    pair_records = []

    for idx, p in enumerate(chosen):
        a, b = p["item_a"], p["item_b"]
        sham = chosen[(idx + 1) % len(chosen)]["item_b"]
        ids_a = tok(a["model_input"], add_special_tokens=False)["input_ids"]
        ids_b = tok(b["model_input"], add_special_tokens=False)["input_ids"]
        ids_s = tok(sham["model_input"], add_special_tokens=False)["input_ids"]
        pos_a, pos_b, pos_s = len(ids_a) - 1, len(ids_b) - 1, len(ids_s) - 1

        ta = {"input_ids": torch.tensor([ids_a]), "attention_mask": torch.ones(1, len(ids_a), dtype=torch.long)}
        tb = {"input_ids": torch.tensor([ids_b]), "attention_mask": torch.ones(1, len(ids_b), dtype=torch.long)}
        ts = {"input_ids": torch.tensor([ids_s]), "attention_mask": torch.ones(1, len(ids_s), dtype=torch.long)}

        ia_ids = tok.encode(a["intermediate"], add_special_tokens=False)
        ib_ids = tok.encode(b["intermediate"], add_special_tokens=False)
        # Also check leading-space token variants for margin calculation
        ia_sp = tok.encode(" " + a["intermediate"], add_special_tokens=False)
        ib_sp = tok.encode(" " + b["intermediate"], add_special_tokens=False)
        tok_a_id = ia_ids[0] if len(ia_ids) == 1 else ia_sp[0]
        tok_b_id = ib_ids[0] if len(ib_ids) == 1 else ib_sp[0]

        def _run_one_pair():
            with model.session(remote=True):
                llm = model.model.language_model

                # 1. Capture donor b2^(p2) from Q_B and Q_sham (entering layer 13 on run 2 = visit 37!)
                with model.trace(tb) as tr_b:
                    for _ in tr_b.iter[2]:
                        b2_donor = llm.layers[13].inputs[0][1][0, pos_b, 2].detach().clone()
                with model.trace(ts) as tr_s:
                    for _ in tr_s.iter[2]:
                        b2_sham_raw = llm.layers[13].inputs[0][1][0, pos_s, 2].detach().clone()

                def _rms(x):
                    xf = x.float()
                    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)

                def _orth(v, basis_rows):
                    out = v.float().clone()
                    if basis_rows.numel() == 0:
                        return out
                    qs = []
                    for k in range(basis_rows.shape[0]):
                        u = basis_rows[k].to(device=out.device, dtype=torch.float32)
                        for q in qs:
                            u = u - (u @ q) * q
                        n = u.norm()
                        if n > 1e-6:
                            q = u / n
                            qs.append(q)
                            out = out - (out @ q) * q
                    return out

                def _eval_v40_and_final(patch_mode: str):
                    with model.trace(ta) as tr:
                        # Intervene on Pass-2 layers 13..16 (run 2) block_states[:, pos_a, 2]
                        for l_idx in (13, 14, 15, 16):
                            for _ in tr.iter[2]:
                                blk_in = llm.layers[l_idx].inputs[0][1]
                                orig_b2 = blk_in[0, pos_a, 2]
                                if patch_mode == "patch_cf":
                                    # RMS-matched donor patch so norm stays identical!
                                    src = b2_donor.to(orig_b2.device).float()
                                    tgt_norm = orig_b2.float().norm().clamp_min(1e-6)
                                    patched = (src * (tgt_norm / src.norm().clamp_min(1e-6))).to(orig_b2.dtype)
                                    blk_in[0, pos_a, 2] = patched
                                elif patch_mode == "patch_sham":
                                    src = b2_sham_raw.to(orig_b2.device).float()
                                    tgt_norm = orig_b2.float().norm().clamp_min(1e-6)
                                    patched = (src * (tgt_norm / src.norm().clamp_min(1e-6))).to(orig_b2.dtype)
                                    blk_in[0, pos_a, 2] = patched
                                elif patch_mode == "zero_hook":
                                    blk_in[0, pos_a, 2] = orig_b2 * 1.0
                                if l_idx == 16:
                                    # Capture visit 40 (L16 Pass 2) post-patch input state!
                                    h40 = llm.layers[16].inputs[0][0][0, pos_a].detach().clone()
                                    B40 = llm.layers[16].inputs[0][1][0, pos_a].detach().clone()
                        final_logits = model.output.logits[0, pos_a].float()
                        f_diff_ba = (final_logits[tok_b_id] - final_logits[tok_a_id]).item()
                        f_top1 = final_logits.argmax(-1).item()

                    # Evaluate ordinary logit_lens(h40) vs frozen candidate on (h40, B40)
                    core = torch.cat([B40[2:].to(h40.device), h40.unsqueeze(0)], dim=0)
                    core_r = _rms(core)
                    if "depth" in selected_op or "hybrid" in selected_op:
                        w_h = 4.0 / 6.0  # layer 16 % 6 == 4
                        wt = torch.tensor([1.0, w_h], device=core_r.device, dtype=torch.float32).unsqueeze(-1)
                        mixed = (core_r * wt).sum(dim=0) / wt.sum()
                    else:
                        mixed = core_r.mean(dim=0)
                    if "hybrid" in selected_op:
                        mi40 = llm.layers[16].mlp_input(B40.unsqueeze(0).unsqueeze(0), h40.unsqueeze(0).unsqueeze(0))[0][0, 0].to(h40.device)
                        mixed = 0.5 * _rms(mixed) + 0.5 * _rms(mi40)
                    cand40 = _orth(mixed, B40[:2].to(h40.device))

                    lg_raw = model.lm_head(llm.norm(h40.to(torch.bfloat16))).float()
                    lg_cand = model.lm_head(llm.norm(cand40.to(torch.bfloat16))).float()
                    return (
                        lg_raw.topk(10).indices.cpu(),
                        float((lg_raw[tok_b_id] - lg_raw[tok_a_id]).item()),
                        lg_cand.topk(10).indices.cpu(),
                        float((lg_cand[tok_b_id] - lg_cand[tok_a_id]).item()),
                        float(f_diff_ba),
                        int(f_top1),
                    )

                r_clean = _eval_v40_and_final("zero_hook")
                r_cf = _eval_v40_and_final("patch_cf")
                r_sham = _eval_v40_and_final("patch_sham")
                nnsight.save(r_clean)
                nnsight.save(r_cf)
                nnsight.save(r_sham)
            return r_clean, r_cf, r_sham

        r_clean, r_cf, r_sham = _retry_ndif(_run_one_pair, f"causal_{p['pair_id']}")

        def _unpack(tup):
            raw_ids, raw_m, cand_ids, cand_m, f_m, f_top = tup
            raw_toks = [tok.decode([t]) for t in raw_ids.tolist()]
            cand_toks = [tok.decode([t]) for t in cand_ids.tolist()]
            ia_n, ib_n = norm_token(a["intermediate"]), norm_token(b["intermediate"])
            return {
                "raw_top10": raw_toks,
                "raw_margin_B_minus_A": round(raw_m, 4),
                "raw_has_A": ia_n in [norm_token(x) for x in raw_toks],
                "raw_has_B": ib_n in [norm_token(x) for x in raw_toks],
                "cand_top10": cand_toks,
                "cand_margin_B_minus_A": round(cand_m, 4),
                "cand_has_A": ia_n in [norm_token(x) for x in cand_toks],
                "cand_has_B": ib_n in [norm_token(x) for x in cand_toks],
                "final_margin_B_minus_A": round(f_m, 4),
                "final_top1": tok.decode([f_top]),
            }

        uc, ucf, ush = _unpack(r_clean), _unpack(r_cf), _unpack(r_sham)
        pair_records.append({
            "pair_id": p["pair_id"],
            "family": p["family"],
            "inter_A": a["intermediate"],
            "inter_B": b["intermediate"],
            "shared_final": p["shared_final"],
            "zero_hook": uc,
            "patch_counterfactual_b2": ucf,
            "patch_sham_unrelated_b2": ush,
            "delta_cand_margin_cf_vs_clean": round(ucf["cand_margin_B_minus_A"] - uc["cand_margin_B_minus_A"], 4),
            "delta_cand_margin_sham_vs_clean": round(ush["cand_margin_B_minus_A"] - uc["cand_margin_B_minus_A"], 4),
            "delta_raw_margin_cf_vs_clean": round(ucf["raw_margin_B_minus_A"] - uc["raw_margin_B_minus_A"], 4),
            "delta_final_margin_cf_vs_clean": round(ucf["final_margin_B_minus_A"] - uc["final_margin_B_minus_A"], 4),
        })
        print(
            f"  [causal {idx+1}/{len(chosen)}] {p['pair_id']} ({a['intermediate']}->{b['intermediate']} | final={p['shared_final']}): "
            f"cand Δ(B-A) cf={pair_records[-1]['delta_cand_margin_cf_vs_clean']:+.2f} sham={pair_records[-1]['delta_cand_margin_sham_vs_clean']:+.2f} | "
            f"raw Δ(B-A) cf={pair_records[-1]['delta_raw_margin_cf_vs_clean']:+.2f} | "
            f"cand has_B: clean={uc['cand_has_B']} cf={ucf['cand_has_B']} sham={ush['cand_has_B']}",
            flush=True,
        )

    def _mean(xs):
        return round(sum(xs) / max(1, len(xs)), 4)

    return {
        "schema": "distillfall.ndif_p2_01.causal_block_patching_receipt.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "selected_operator": selected_op,
        "intervention_site": "Pass-2 core block_states[2] (b2^(p2)) entering layers 13..16, RMS-norm matched, readout at visit 40 (L16 Pass 2)",
        "n_pairs": len(pair_records),
        "wall_s": round(time.monotonic() - t0, 2),
        "summary": {
            "mean_cand_delta_margin_B_minus_A_cf_patch": _mean([r["delta_cand_margin_cf_vs_clean"] for r in pair_records]),
            "mean_cand_delta_margin_B_minus_A_sham_patch": _mean([r["delta_cand_margin_sham_vs_clean"] for r in pair_records]),
            "mean_raw_delta_margin_B_minus_A_cf_patch": _mean([r["delta_raw_margin_cf_vs_clean"] for r in pair_records]),
            "mean_final_delta_margin_B_minus_A_cf_patch": _mean([r["delta_final_margin_cf_vs_clean"] for r in pair_records]),
            "cand_cf_exceeds_sham_count": sum(1 for r in pair_records if r["delta_cand_margin_cf_vs_clean"] > r["delta_cand_margin_sham_vs_clean"]),
            "cand_top10_B_rate_clean": _mean([float(r["zero_hook"]["cand_has_B"]) for r in pair_records]),
            "cand_top10_B_rate_cf_patch": _mean([float(r["patch_counterfactual_b2"]["cand_has_B"]) for r in pair_records]),
            "cand_top10_B_rate_sham_patch": _mean([float(r["patch_sham_unrelated_b2"]["cand_has_B"]) for r in pair_records]),
            "raw_top10_B_rate_cf_patch": _mean([float(r["patch_counterfactual_b2"]["raw_has_B"]) for r in pair_records]),
        },
        "pairs": pair_records,
    }


def run_full_ndif_p2_campaign(
    out_dir: Path,
    *,
    practice_questions_path: Path,
    ndif_key_file: Path | None = None,
) -> dict[str, Any]:
    from nnsight import CONFIG, TransformersModel, is_model_running

    out_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.set_default_api_key(load_ndif_key(ndif_key_file))
    if not is_model_running(MODEL_ID, task="image-text-to-text"):
        raise RuntimeError(f"NDIF deployment for {MODEL_ID} is not running")

    reg = write_frozen_registration(out_dir)
    print(f"[NDIF-P2-01] Registered frozen splits (manifest_sha256={reg['manifest_sha256'][:16]}...)", flush=True)

    bm = generate_all_benchmarks()
    prac_qs = [
        {**json.loads(line), "intermediate_ne_final": False, "final": json.loads(line)["answer"]}
        for line in practice_questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    tok = model.tokenizer

    union_visits = sorted(set(STARTER_VISITS) | set(VISIT_BALANCED_VISITS) | set(CODA_SKEWED_SHORTCUT_VISITS))
    print(f"[NDIF-P2-01] Union visit set ({len(union_visits)} visits): {union_visits}", flush=True)

    # =========================================================================
    # STAGE 1: Practice (10) + Dev (32) Evaluation -> Candidate Selection & Freeze
    # =========================================================================
    dev_path = out_dir / "dev_and_practice_receipt.json"
    if dev_path.exists():
        dev_receipt = json.loads(dev_path.read_text(encoding="utf-8"))
        print("[STAGE 1] Reusing completed dev_and_practice_receipt.json", flush=True)
    else:
        print("[STAGE 1] Running official practice (10) + dev (32) on NDIF...", flush=True)
        prac_ro, prac_cost = _eval_text_batch_on_ndif(model, tok, prac_qs, union_visits, label="practice")
        dev_ro, dev_cost = _eval_text_batch_on_ndif(model, tok, bm["dev"], union_visits, label="dev")

        arm_specs = {
            "starter_logit_lens": ("logit_lens", STARTER_VISITS),
            "logit_lens_balanced": ("logit_lens", VISIT_BALANCED_VISITS),
            "final_input_balanced": ("final_input_lens", VISIT_BALANCED_VISITS),
            "raw_sum_unnorm_balanced": ("raw_sum_unnorm_lens", VISIT_BALANCED_VISITS),
            "coda_skewed_logit_shortcut": ("logit_lens", CODA_SKEWED_SHORTCUT_VISITS),
            "final_pass_output_oracle": ("final_pass_output_oracle", [47]),
            "ilb_core_orth01": ("ilb_core_orth01_lens", VISIT_BALANCED_VISITS),
            "ilb_depth_orth01": ("ilb_depth_orth01_lens", VISIT_BALANCED_VISITS),
            "ilb_hybrid_orth01": ("ilb_hybrid_orth01_lens", VISIT_BALANCED_VISITS),
            "ilb_hybrid_starter_visits": ("ilb_hybrid_orth01_lens", STARTER_VISITS),
        }

        prac_summaries, dev_summaries, dev_scored_by_arm = {}, {}, {}
        for aname, (op, vis) in arm_specs.items():
            p_sl = _slice_visits(prac_ro[op], vis)
            d_sl = _slice_visits(dev_ro[op], vis)
            p_sc = [score_item_readouts(q, p_sl[q["id"]]) for q in prac_qs]
            d_sc = [score_item_readouts(q, d_sl[q["id"]]) for q in bm["dev"]]
            prac_summaries[aname] = summarize_scored_items(p_sc)
            dev_summaries[aname] = summarize_scored_items(d_sc)
            dev_scored_by_arm[aname] = d_sc
            nd = dev_summaries[aname]["non_direct_summary"]
            print(
                f"  [DEV] {aname:28s}: prac={prac_summaries[aname]['pass_rate']:.2f} | "
                f"dev_pass={dev_summaries[aname]['pass_rate']:.3f} nd_pass={nd['pass_rate']:.3f} "
                f"inter_18_41={nd['stratum_inter_top10_recall']['intermediate']} "
                f"line_rec={dev_summaries[aname]['mean_line_top10_recall']:.3f} "
                f"decoy_vote={nd['final_decoy_vote_rate']:.3f}",
                flush=True,
            )

        # Apply preregistered dev selection rule over the 4 candidates
        cand_scores = {}
        for cname in reg["preregistered_candidates"]:
            nd = dev_summaries[cname]["non_direct_summary"]
            inter_18_41 = float(nd["stratum_inter_top10_recall"]["intermediate"] or 0.0)
            fid_idx = round(0.5 * float(nd["pass_rate"]) + 0.5 * inter_18_41, 6)
            cand_scores[cname] = {
                "dev_fidelity_index": fid_idx,
                "dev_non_direct_pass_rate": nd["pass_rate"],
                "dev_non_direct_inter_18_41_recall": inter_18_41,
                "dev_final_decoy_vote_rate": nd["final_decoy_vote_rate"],
                "practice_pass_rate": prac_summaries[cname]["pass_rate"],
            }
        frozen_name = max(
            reg["preregistered_candidates"],
            key=lambda c: (
                cand_scores[c]["dev_fidelity_index"],
                -cand_scores[c]["dev_final_decoy_vote_rate"],
                cand_scores[c]["practice_pass_rate"],
            ),
        )
        frozen_op, frozen_visits = arm_specs[frozen_name]
        print(f"[FREEZE] Selected frozen candidate BEFORE confirm: {frozen_name} ({frozen_op} @ {frozen_visits})", flush=True)

        dev_receipt = {
            "schema": "distillfall.ndif_p2_01.dev_and_practice_receipt.v1",
            "campaign_id": CAMPAIGN_ID,
            "captured_utc": _utc_now(),
            "practice_cost": prac_cost,
            "dev_cost": dev_cost,
            "practice_summaries": prac_summaries,
            "dev_summaries": dev_summaries,
            "candidate_selection_table": cand_scores,
            "frozen_candidate": {
                "arm_name": frozen_name,
                "operator_name": frozen_op,
                "visits": list(frozen_visits),
                "frozen_before_confirm_utc": _utc_now(),
            },
        }
        dev_receipt["receipt_sha256"] = hashlib.sha256(canonical_json(dev_receipt).encode("utf-8")).hexdigest()
        dev_path.write_text(json.dumps(dev_receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[STAGE 1] Saved {dev_path}", flush=True)

    frozen = dev_receipt["frozen_candidate"]
    frozen_name = frozen["arm_name"]
    frozen_op = frozen["operator_name"]
    frozen_visits = frozen["visits"]
    shuf_op_map = {
        "ilb_core_orth01_lens": "ilb_core_shuffled_blocks",
        "ilb_depth_orth01_lens": "ilb_depth_shuffled_blocks",
        "ilb_hybrid_orth01_lens": "ilb_hybrid_shuffled_blocks",
    }
    frozen_shuf_op = shuf_op_map[frozen_op]

    # =========================================================================
    # STAGE 2: Frozen Confirmation (64) + Counterfactual Pairs (16) + OOD (16)
    # =========================================================================
    conf_path = out_dir / "confirm_and_ood_receipt.json"
    if conf_path.exists():
        conf_receipt = json.loads(conf_path.read_text(encoding="utf-8"))
        print("[STAGE 2] Reusing completed confirm_and_ood_receipt.json", flush=True)
    else:
        print("[STAGE 2] Running single-shot frozen confirmation (64) + counterfactual pairs (32) + OOD (16)...", flush=True)
        conf_ro, conf_cost = _eval_text_batch_on_ndif(
            model, tok, bm["confirm"], union_visits,
            include_final_output_oracle=True, include_shuffled_blocks=True, batch_size=32, label="confirm",
        )

        cf_flat = []
        for p in bm["counterfactual_pairs"]:
            cf_flat.append(p["item_a"])
            cf_flat.append(p["item_b"])
        cf_ro, cf_cost = _eval_text_batch_on_ndif(
            model, tok, cf_flat, union_visits,
            include_final_output_oracle=True, include_shuffled_blocks=True, batch_size=32, label="cf_pairs",
        )

        ood_text = [x for x in bm["ood_generalization"] if x["family"] != "ood_multimodal_image_patch"]
        ood_mm = [x for x in bm["ood_generalization"] if x["family"] == "ood_multimodal_image_patch"]
        ood_text_ro, ood_text_cost = _eval_text_batch_on_ndif(
            model, tok, ood_text, union_visits,
            include_final_output_oracle=True, include_shuffled_blocks=False, batch_size=16, label="ood_text",
        )
        ood_mm_res = _eval_multimodal_ood_on_ndif(model, ood_mm, frozen_op, frozen_visits)

        confirm_arms = {
            "starter_logit_lens": ("logit_lens", STARTER_VISITS),
            "logit_lens_balanced": ("logit_lens", VISIT_BALANCED_VISITS),
            "final_input_balanced": ("final_input_lens", VISIT_BALANCED_VISITS),
            "raw_sum_unnorm_balanced": ("raw_sum_unnorm_lens", VISIT_BALANCED_VISITS),
            "coda_skewed_logit_shortcut": ("logit_lens", CODA_SKEWED_SHORTCUT_VISITS),
            "final_pass_output_oracle": ("final_pass_output_oracle", [47]),
            "ilb_shuffled_blocks_control": (frozen_shuf_op, frozen_visits),
            "frozen_candidate": (frozen_op, frozen_visits),
            "frozen_op_at_starter_visits": (frozen_op, STARTER_VISITS),
        }

        conf_summaries, conf_scored, cf_summaries, ood_text_summaries = {}, {}, {}, {}
        for aname, (op, vis) in confirm_arms.items():
            c_sl = _slice_visits(conf_ro[op], vis)
            c_sc = [score_item_readouts(q, c_sl[q["id"]]) for q in bm["confirm"]]
            conf_scored[aname] = c_sc
            conf_summaries[aname] = summarize_scored_items(c_sc)

            cf_sl = _slice_visits(cf_ro[op], vis)
            cf_summaries[aname] = score_counterfactual_pairs(bm["counterfactual_pairs"], cf_sl, visit_range=(18, 41))

            if op in ood_text_ro:
                o_sl = _slice_visits(ood_text_ro[op], vis)
                o_sc = [score_item_readouts({**q, "intermediate_ne_final": False}, o_sl[q["id"]]) for q in ood_text]
                ood_text_summaries[aname] = summarize_scored_items(o_sc)

            nd = conf_summaries[aname]["non_direct_summary"]
            print(
                f"  [CONFIRM] {aname:28s}: pass={conf_summaries[aname]['pass_rate']:.4f} "
                f"nd_pass={nd['pass_rate']:.4f} inter_18_41={nd['stratum_inter_top10_recall']['intermediate']} "
                f"line_rec={conf_summaries[aname]['mean_line_top10_recall']:.4f} "
                f"decoy_vote={nd['final_decoy_vote_rate']:.4f} cf_disc={cf_summaries[aname]['pair_discrimination_rate']:.4f}",
                flush=True,
            )

        paired_confirm = {
            "frozen_vs_logit_balanced": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["logit_lens_balanced"]),
            "frozen_vs_starter": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["starter_logit_lens"]),
            "frozen_vs_raw_sum_unnorm": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["raw_sum_unnorm_balanced"]),
            "frozen_vs_final_input": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["final_input_balanced"]),
            "frozen_vs_coda_shortcut": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["coda_skewed_logit_shortcut"]),
            "frozen_vs_shuffled_blocks": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["ilb_shuffled_blocks_control"]),
            "frozen_vs_final_output_oracle": paired_lens_comparison(conf_scored["frozen_candidate"], conf_scored["final_pass_output_oracle"]),
            "frozen_starter_visits_vs_starter": paired_lens_comparison(conf_scored["frozen_op_at_starter_visits"], conf_scored["starter_logit_lens"]),
        }

        # Evaluate preregistered qualification gate
        fc = conf_summaries["frozen_candidate"]
        fc_nd = fc["non_direct_summary"]
        lb = conf_summaries["logit_lens_balanced"]
        lb_nd = lb["non_direct_summary"]
        st = conf_summaries["starter_logit_lens"]
        st_nd = st["non_direct_summary"]
        rs_nd = conf_summaries["raw_sum_unnorm_balanced"]["non_direct_summary"]
        sh_nd = conf_summaries["ilb_shuffled_blocks_control"]["non_direct_summary"]
        cs_nd = conf_summaries["coda_skewed_logit_shortcut"]["non_direct_summary"]
        fo_nd = conf_summaries["final_pass_output_oracle"]["non_direct_summary"]

        gate = {
            "beats_logit_balanced_on_inter_18_41_recall": (fc_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0) > (lb_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0),
            "beats_logit_balanced_on_line_recall": fc["mean_line_top10_recall"] > lb["mean_line_top10_recall"],
            "beats_logit_balanced_on_non_direct_pass_rate": fc_nd["pass_rate"] > lb_nd["pass_rate"],
            "beats_starter_on_inter_18_41_recall": (fc_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0) > (st_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0),
            "beats_final_output_oracle_on_non_direct": fc_nd["pass_rate"] > fo_nd["pass_rate"],
            "lower_final_leakage_than_coda_shortcut": fc_nd["final_decoy_vote_rate"] < cs_nd["final_decoy_vote_rate"],
            "beats_raw_sum_unnorm_on_inter_18_41_recall": (fc_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0) > (rs_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0),
            "beats_shuffled_blocks_on_inter_18_41_recall": (fc_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0) > (sh_nd["stratum_inter_top10_recall"]["intermediate"] or 0.0),
            "beats_logit_balanced_on_counterfactual_pairs": cf_summaries["frozen_candidate"]["pair_discrimination_rate"] > cf_summaries["logit_lens_balanced"]["pair_discrimination_rate"],
            "zero_exceptions_on_ood_multimodal": ood_mm_res["exceptions"] == 0,
        }
        verdict = "QUALIFIED_PHASE2_CANDIDATE_FOR_REVIEW" if all(gate.values()) else "HOLD_BELOW_FIDELITY_GATE"
        print(f"[CONFIRM VERDICT] {verdict} | gate={json.dumps(gate)}", flush=True)

        # Save failures of frozen_candidate for transparent failure audit
        frozen_failures = [x for x in conf_scored["frozen_candidate"] if not x["pass"]]

        conf_receipt = {
            "schema": "distillfall.ndif_p2_01.confirm_and_ood_receipt.v1",
            "campaign_id": CAMPAIGN_ID,
            "captured_utc": _utc_now(),
            "frozen_candidate": frozen,
            "costs": {"confirm": conf_cost, "counterfactual_pairs": cf_cost, "ood_text": ood_text_cost, "ood_multimodal_wall_s": ood_mm_res["wall_s"]},
            "confirm_summaries": conf_summaries,
            "confirm_items_frozen_vs_baselines": {
                k: conf_scored[k] for k in ("frozen_candidate", "logit_lens_balanced", "starter_logit_lens", "coda_skewed_logit_shortcut")
            },
            "paired_confirm_comparisons": paired_confirm,
            "counterfactual_same_final_summaries": {k: {fk: fv for fk, fv in v.items() if fk != "pairs"} for k, v in cf_summaries.items()},
            "counterfactual_pairs_frozen_vs_logit": {
                "frozen_candidate": cf_summaries["frozen_candidate"]["pairs"],
                "logit_lens_balanced": cf_summaries["logit_lens_balanced"]["pairs"],
            },
            "ood_text_summaries": ood_text_summaries,
            "ood_multimodal_stress": ood_mm_res,
            "frozen_candidate_failures": frozen_failures,
            "qualification_gate": gate,
            "verdict": verdict,
        }
        conf_receipt["receipt_sha256"] = hashlib.sha256(canonical_json(conf_receipt).encode("utf-8")).hexdigest()
        conf_path.write_text(json.dumps(conf_receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[STAGE 2] Saved {conf_path}", flush=True)

    # =========================================================================
    # STAGE 3: Explicitly Separated Causal Block-Patching Suite on NDIF
    # =========================================================================
    causal_path = out_dir / "causal_block_patching_receipt.json"
    if causal_path.exists():
        causal_receipt = json.loads(causal_path.read_text(encoding="utf-8"))
        print("[STAGE 3] Reusing completed causal_block_patching_receipt.json", flush=True)
    else:
        print("[STAGE 3] Running explicitly separated causal block-patching suite (8 counterfactual pairs) on NDIF...", flush=True)
        causal_receipt = run_causal_block_patching_suite(
            model, tok, bm["counterfactual_pairs"], frozen_op, n_pairs=8,
        )
        causal_receipt["receipt_sha256"] = hashlib.sha256(canonical_json(causal_receipt).encode("utf-8")).hexdigest()
        causal_path.write_text(json.dumps(causal_receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[STAGE 3] Saved {causal_path} | summary={json.dumps(causal_receipt['summary'])}", flush=True)

    return {"registration": reg, "dev": dev_receipt, "confirm": conf_receipt, "causal": causal_receipt}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run NDIF-P2-01 visit-resolved lens fidelity campaign (NDIF API only).")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "runs" / "ndif-p2-01")
    ap.add_argument("--practice-questions", type=Path, required=True, help="Path to practice private questions.jsonl")
    ap.add_argument("--key-file", type=Path, default=None, help="Optional NDIF key file; otherwise uses NDIF_API_KEY env var.")
    args = ap.parse_args()
    run_full_ndif_p2_campaign(
        args.out_dir,
        practice_questions_path=args.practice_questions,
        ndif_key_file=args.key_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
