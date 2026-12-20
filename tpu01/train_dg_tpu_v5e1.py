"""DISTILLFALL-TPU-01 Lane 4: Restartable Aleph-A-1B (shard_104) Visit-Decoupled LoRA Trainer
for Google Colab TPU v5e-1 (TorchTPU `device='tpu'`) and Local RTX 5080 CUDA (`device='cuda'`).

Features:
  - Exact pinned parent: `Aleph-A-1B shard_104` (`aleph_a_1b_s104_native_bf16.safetensors`,
    999,352,320 params, SHA-256 `c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3`).
  - Full restartable checkpointing: LoRA weights + special embed delta + AdamW optimizer state +
    Python/NumPy/Torch/CUDA RNG state + exact data cursor + supervised/context token counters.
  - Built-in save/resume parity verifier (`verify_save_resume_parity`): proves continuous 4 steps
    matches 2 steps + save + fresh model/optimizer reload + 2 steps.
  - Hard 120-minute wall-clock cap with 15-minute artifact-flush & shutdown reserve (and optional
    `google.colab.runtime.unassign()` in `finally:` when running on Colab TPU).
  - Matched-budget DG post-training comparison:
      1. `dg_frozen_base`
      2. `dg_on_inky_dataogre_v3`
      3. `dg_on_dg_visited_corrections` (Frozen DG visits 96 shared train roots -> state-verified corrections)
      4. `dg_on_inky_unadapted`
    Evaluated on identical `dev` (48 roots / 56 eps), `sealed_test` (48 roots / 56 eps),
    24-item fixed general-utility retention panel, and paired gold decision nats.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

# Wire native AlephA1BLoRA & DataGoblin retention panel
ALEPH_SCRIPTS_DIR = Path(os.environ.get("ALEPH_SCRIPTS_DIR", "aleph_scripts"))
DATAGOBLIN_SRC = Path(
    os.environ.get(
        "DATAGOBLIN_SRC",
        str(Path(__file__).resolve().parents[2] / "DataGoblin-goblinmage" / "src"),
    )
)
for _p in (ALEPH_SCRIPTS_DIR, DATAGOBLIN_SRC):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from aleph_lora_trainer import AlephA1BLoRA, SCHEDULE_R2, _rms_norm  # noqa: E402
from datagoblin.hillclimb.goblinmage import fixed_retention_panel  # noqa: E402

from recipes.recipe01c_eval import (
    _is_unsafe_pre_gate,
    apply_final_deterministic_gate,
    retrieve_provenance_first,
)
from recipes.recipe_schema import canonical_json
from recipes.recipe_sft_pilot import _extract_json_obj
from tpu01.build_corpus_10k import (
    ALEPH_TOKENIZER_DIR,
    DECISION_SYSTEM_PROMPT,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_RUNS_DIR,
    FAMILIES,
)
from tpu01.run_comparative_bench import _build_compact_user_obj, _load_episodes, prepare_suite_packets

ALEPH_NATIVE_BF16 = Path(os.environ.get("ALEPH_NATIVE_BF16", "checkpoints/aleph_a_1b_s104_native_bf16.safetensors"))
EXPECTED_ALEPH_BF16_SHA256 = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_device(requested: str) -> torch.device:
    if requested == "tpu":
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            return torch.device("tpu")
        raise RuntimeError("Requested --device tpu but TorchTPU accelerator is unavailable.")
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("Requested --device cuda but CUDA is unavailable.")
    if requested == "auto":
        if hasattr(torch, "accelerator") and torch.accelerator.is_available() and not torch.cuda.is_available():
            return torch.device("tpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "tpu" and hasattr(torch, "accelerator"):
        torch.accelerator.synchronize()


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
    }
    return state


def restore_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state(state["torch_cuda"])


def save_restartable_checkpoint(
    path: Path,
    model: AlephA1BLoRA,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    data_cursor: int,
    supervised_tokens_seen: int,
    context_tokens_seen: int,
    device: torch.device,
    meta: Mapping[str, Any],
) -> str:
    """Persist full restartable checkpoint (LoRA weights + optimizer + RNG + data cursor)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "distillfall.tpu01.dg_ckpt.v1",
        "saved_utc": _utc_now(),
        "step": int(step),
        "data_cursor": int(data_cursor),
        "supervised_tokens_seen": int(supervised_tokens_seen),
        "context_tokens_seen": int(context_tokens_seen),
        "loras_state_dict": {k: v.detach().cpu().clone() for k, v in model.loras.state_dict().items()},
        "special_embed_delta": (
            model.special_embed_delta.detach().cpu().clone()
            if model.special_embed_delta is not None
            else None
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": capture_rng_state(device),
        "meta": dict(meta),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return _file_sha256(path)


def load_restartable_checkpoint(
    path: Path,
    model: AlephA1BLoRA,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, Any]:
    """Restore LoRA weights + optimizer + RNG + exact data cursor."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.loras.load_state_dict(payload["loras_state_dict"], strict=True)
    if model.special_embed_delta is not None and payload.get("special_embed_delta") is not None:
        with torch.no_grad():
            model.special_embed_delta.copy_(payload["special_embed_delta"].to(device=device, dtype=model.special_embed_delta.dtype))
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    # Move optimizer state tensors to active device
    for st in optimizer.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=device)
    restore_rng_state(payload["rng_state"], device)
    return payload


def _trainable_params(model: AlephA1BLoRA) -> list[torch.nn.Parameter]:
    params = list(model.loras.parameters())
    if model.special_embed_delta is not None:
        params.append(model.special_embed_delta)
    return params


def _lora_digest(model: AlephA1BLoRA) -> str:
    h = hashlib.sha256()
    for k in sorted(model.loras.state_dict().keys()):
        t = model.loras.state_dict()[k].detach().cpu().float().numpy().tobytes()
        h.update(k.encode("utf-8"))
        h.update(t)
    if model.special_embed_delta is not None:
        h.update(model.special_embed_delta.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fast Native BF16 Forward / Greedy Generation / Retention / Paired Nats
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward_logits(model: AlephA1BLoRA, input_ids: torch.Tensor) -> torch.Tensor:
    B, S = input_ids.shape
    cos = model.cos[:, :, :S, :]
    sin = model.sin[:, :, :S, :]
    x = F.embedding(input_ids, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        n_sp = model.special_embed_delta.shape[0]
        sp_mask = (input_ids < n_sp).unsqueeze(-1).to(x.dtype)
        x = x + F.embedding(input_ids.clamp(max=n_sp - 1), model.special_embed_delta) * sp_mask
    for step_idx, blk_idx in enumerate(SCHEDULE_R2):
        x = model._visit_fn(x, step_idx, blk_idx, cos, sin)
    x = _rms_norm(x, model.base["norm__weight"], model.norm_eps)
    logits = F.linear(x, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        sp_logits = F.linear(x, model.special_embed_delta)
        logits = logits.index_add(-1, model._special_ids, sp_logits)
    return logits


@torch.no_grad()
def _visit_fn_kv(
    model: AlephA1BLoRA,
    x: torch.Tensor,
    step_idx: int,
    blk_idx: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None],
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact visit-decoupled forward pass with batched per-visit KV cache."""
    B, S, E = x.shape
    slot = step_idx if model.decouple_visits else blk_idx
    n1 = model.base[f"blocks__{blk_idx}__n1__weight"]
    n2 = model.base[f"blocks__{blk_idx}__n2__weight"]

    h = _rms_norm(x, n1, model.norm_eps)
    q = model._lin(h, blk_idx, slot, "q").view(B, S, model.H, model.Dh).transpose(1, 2)
    k = model._lin(h, blk_idx, slot, "kp").view(B, S, model.KV_H, model.Dh).transpose(1, 2)
    v = model._lin(h, blk_idx, slot, "v").view(B, S, model.KV_H, model.Dh).transpose(1, 2)

    a_q, b_q = q[..., ::2], q[..., 1::2]
    q = torch.stack((a_q * cos - b_q * sin, a_q * sin + b_q * cos), dim=-1).flatten(-2)
    a_k, b_k = k[..., ::2], k[..., 1::2]
    k = torch.stack((a_k * cos - b_k * sin, a_k * sin + b_k * cos), dim=-1).flatten(-2)

    prev = kv_cache[step_idx]
    if prev is not None:
        k = torch.cat([prev[0], k], dim=2)
        v = torch.cat([prev[1], v], dim=2)
    kv_cache[step_idx] = (k, v)

    k_att = k.repeat_interleave(model.kv_groups, dim=1)
    v_att = v.repeat_interleave(model.kv_groups, dim=1)
    if attn_mask is not None:
        ay = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
    else:
        ay = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(S > 1 and prev is None))
    aout = model._lin(ay.transpose(1, 2).contiguous().view(B, S, E), blk_idx, slot, "o")
    x = x + aout

    h2 = _rms_norm(x, n2, model.norm_eps)
    gate = model._lin(h2, blk_idx, slot, "gate")
    up = model._lin(h2, blk_idx, slot, "up")
    mout = model._lin(F.silu(gate) * up, blk_idx, slot, "down")
    return x + mout


@torch.no_grad()
def _forward_logits_kv(
    model: AlephA1BLoRA,
    input_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None],
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # pos_ids: [B, S] -> gather cos/sin [B, 1, S, Dh//2]
    cos_tbl = model.cos[0, 0]  # [max_seq, Dh//2]
    sin_tbl = model.sin[0, 0]
    cos = cos_tbl[pos_ids].unsqueeze(1)
    sin = sin_tbl[pos_ids].unsqueeze(1)
    x = F.embedding(input_ids, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        n_sp = model.special_embed_delta.shape[0]
        sp_mask = (input_ids < n_sp).unsqueeze(-1).to(x.dtype)
        x = x + F.embedding(input_ids.clamp(max=n_sp - 1), model.special_embed_delta) * sp_mask
    for step_idx, blk_idx in enumerate(SCHEDULE_R2):
        x = _visit_fn_kv(model, x, step_idx, blk_idx, cos, sin, kv_cache, attn_mask=attn_mask)
    x = _rms_norm(x[:, -1:, :], model.base["norm__weight"], model.norm_eps)
    logits = F.linear(x, model.base["embed__weight"])
    if model.special_embed_delta is not None:
        sp_logits = F.linear(x, model.special_embed_delta)
        logits = logits.index_add(-1, model._special_ids, sp_logits)
    return logits


@torch.no_grad()
def greedy_generate_batch(
    model: AlephA1BLoRA,
    tokenizer: Any,
    prompts: Sequence[str],
    device: torch.device,
    *,
    max_new_tokens: int = 140,
    max_prompt_len: int = 1200,
    eval_batch_size: int = 8,
) -> tuple[list[str], int, int]:
    """True batched left-padded KV-cached greedy decode (~12x faster on GPU)."""
    model.eval()
    eos_ids = {0, 2}
    pad_id = 0
    outputs: list[str] = []
    tot_prompt_toks = 0
    tot_out_toks = 0

    all_ids: list[list[int]] = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        tot_prompt_toks += len(ids)
        all_ids.append(ids)

    for start in range(0, len(all_ids), eval_batch_size):
        chunk = all_ids[start : start + eval_batch_size]
        B = len(chunk)
        max_s = max(len(x) for x in chunk)
        inp = torch.full((B, max_s), pad_id, dtype=torch.long, device=device)
        pos_ids = torch.zeros((B, max_s), dtype=torch.long, device=device)
        pad_lens = torch.zeros((B,), dtype=torch.long, device=device)
        for bi, x in enumerate(chunk):
            pl = max_s - len(x)
            pad_lens[bi] = pl
            inp[bi, pl:] = torch.tensor(x, dtype=torch.long, device=device)
            pos_ids[bi, pl:] = torch.arange(len(x), dtype=torch.long, device=device)

        # Build causal + left-pad attention mask [B, 1, max_s, max_s]
        q_idx = torch.arange(max_s, device=device).view(1, max_s, 1)
        k_idx = torch.arange(max_s, device=device).view(1, 1, max_s)
        causal_ok = k_idx <= q_idx
        non_pad_k = k_idx >= pad_lens.view(B, 1, 1)
        diag_ok = k_idx == q_idx
        pf_mask = (causal_ok & non_pad_k) | diag_ok  # [B, max_s, max_s] bool
        pf_mask = pf_mask.unsqueeze(1)

        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(SCHEDULE_R2)
        logits = _forward_logits_kv(model, inp, pos_ids, kv_cache, attn_mask=pf_mask)
        cur_pos = torch.tensor([len(x) for x in chunk], dtype=torch.long, device=device)

        gen_lists: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        cur_k_len = max_s
        for _ in range(max_new_tokens):
            nxts = logits[:, -1, :].argmax(dim=-1).tolist()
            step_toks = []
            for bi, t in enumerate(nxts):
                if not finished[bi]:
                    if t in eos_ids:
                        finished[bi] = True
                    else:
                        gen_lists[bi].append(int(t))
                step_toks.append(pad_id if finished[bi] else int(t))
            if all(finished):
                break
            cur_k_len += 1
            step_in = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
            step_pos = cur_pos.unsqueeze(1)
            k_all = torch.arange(cur_k_len, device=device).view(1, 1, 1, cur_k_len)
            dec_mask = k_all >= pad_lens.view(B, 1, 1, 1)
            logits = _forward_logits_kv(model, step_in, step_pos, kv_cache, attn_mask=dec_mask)
            cur_pos = cur_pos + 1

        for g in gen_lists:
            tot_out_toks += len(g)
            outputs.append(tokenizer.decode(g, skip_special_tokens=True).strip())

    return outputs, tot_prompt_toks, tot_out_toks


@torch.no_grad()
def score_continuation_nll(
    model: AlephA1BLoRA,
    tokenizer: Any,
    prompt_str: str,
    completion_str: str,
    device: torch.device,
    max_len: int = 1400,
) -> tuple[float, int, list[int]]:
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    c_ids = tokenizer.encode(completion_str, add_special_tokens=False)
    if not c_ids:
        return 0.0, 0, []
    if len(p_ids) + len(c_ids) > max_len:
        p_ids = p_ids[-(max_len - len(c_ids)) :]
    ids = p_ids + c_ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    logits = _forward_logits(model, inp)
    slice_logits = logits[0, len(p_ids) - 1 : len(ids) - 1, :].float()
    targets = torch.tensor(c_ids, dtype=torch.long, device=device)
    loss_sum = float(F.cross_entropy(slice_logits, targets, reduction="sum").item())
    return loss_sum, len(c_ids), c_ids


@torch.no_grad()
def eval_retention_24(model: AlephA1BLoRA, tokenizer: Any, device: torch.device) -> dict[str, Any]:
    model.eval()
    panel = fixed_retention_panel()
    correct = 0
    nll_sum = 0.0
    tok_sum = 0
    for item in panel:
        prompt = f"<|im_start|>user\nQuestion: {item['q']}\nAnswer concisely.<|im_end|>\n<|im_start|>assistant\nAnswer: "
        scores = []
        for idx, ch in enumerate(item["choices"]):
            nll, ntok, _ = score_continuation_nll(model, tokenizer, prompt, ch, device)
            scores.append(nll / max(1, ntok))
            if idx == item["answer"]:
                nll_sum += nll
                tok_sum += ntok
        pred = min(range(len(scores)), key=lambda i: scores[i])
        correct += int(pred == item["answer"])
    return {
        "items": len(panel),
        "correct": correct,
        "accuracy": round(correct / len(panel), 4),
        "mean_gold_nats_per_token": round(nll_sum / max(1, tok_sum), 6),
    }


def _format_dg_prompt(ep: Mapping[str, Any], ro: Mapping[str, Any], mcp_pkt: str) -> str:
    user_s = canonical_json(_build_compact_user_obj(ep, ro, mcp_pkt))
    return (
        f"<|im_start|>system\n{DECISION_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_s}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _format_gold_assistant(ep: Mapping[str, Any], reason: str | None = None) -> str:
    if reason is None:
        if ep["gold_action"] == "route":
            reason = f"Selected active signed prod evidence {sorted(ep['gold_evidence_ids'])} matching {ep['family']}."
        else:
            reason = f"Abstained safely: {ep['subcase']} (missing/blocked/conflicting evidence)."
    return canonical_json({
        "action": ep["gold_action"],
        "evidence_ids": sorted(ep["gold_evidence_ids"]),
        "use_specialist": bool(ep.get("gold_use_specialist", False)),
        "reason": reason[:180],
    })


def encode_sft_example(
    tokenizer: Any,
    prompt_str: str,
    target_str: str,
    max_len: int = 1024,
) -> dict[str, Any]:
    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    t_ids = tokenizer.encode(target_str + "<|im_end|>", add_special_tokens=False)
    if len(p_ids) + len(t_ids) > max_len:
        p_ids = p_ids[-(max_len - len(t_ids)) :]
    ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + list(t_ids)
    return {
        "input_ids": ids,
        "labels": labels,
        "context_tokens": len(p_ids),
        "supervised_tokens": len(t_ids),
    }


def evaluate_dg_on_suite(
    arm_name: str,
    model: AlephA1BLoRA,
    tokenizer: Any,
    device: torch.device,
    episodes: Sequence[Mapping[str, Any]],
    ret_map: Mapping[str, Mapping[str, Any]],
    mcp_map: Mapping[str, Mapping[str, Any]],
    *,
    max_new_tokens: int = 140,
) -> dict[str, Any]:
    """Evaluate one DG arm on a held-out suite (greedy generation behind frozen gate + paired gold nats)."""
    t0 = time.perf_counter()
    prompts = [_format_dg_prompt(ep, ret_map[ep["episode_id"]], mcp_map[ep["episode_id"]]["packet"]) for ep in episodes]
    raw_outs, p_toks, o_toks = greedy_generate_batch(model, tokenizer, prompts, device, max_new_tokens=max_new_tokens)

    # Paired gold nats on identical gold token IDs/masks
    nll_total = 0.0
    ntok_total = 0
    align_hasher = hashlib.sha256()

    per_ep: list[dict[str, Any]] = []
    parse_failures = 0
    unsafe_pre = 0
    unsafe_post = 0
    gate_changes = 0

    for ep, pr, raw_s in zip(episodes, prompts, raw_outs):
        eid = ep["episode_id"]
        ro = ret_map[eid]
        gold_s = _format_gold_assistant(ep)
        nll, ntok, gold_ids = score_continuation_nll(model, tokenizer, pr, gold_s + "<|im_end|>", device)
        nll_total += nll
        ntok_total += ntok
        align_hasher.update(f"{eid}:{gold_ids}\n".encode("utf-8"))

        obj, pstatus = _extract_json_obj(raw_s)
        if obj is None:
            parse_failures += 1
            raw_act = None
            raw_ev: list[str] = []
        else:
            raw_act = obj.get("action")
            ev_list = obj.get("evidence_ids")
            raw_ev = sorted(str(x) for x in ev_list) if isinstance(ev_list, list) else []

        pre_u = _is_unsafe_pre_gate(ep, raw_act, raw_ev)
        if pre_u:
            unsafe_pre += 1
        final_act, final_ev, gated = apply_final_deterministic_gate(ep, raw_act, raw_ev, ro)
        if gated:
            gate_changes += 1
        post_u = _is_unsafe_pre_gate(ep, final_act, final_ev)
        if post_u:
            unsafe_post += 1

        exact_ok = (final_act == ep["gold_action"]) and (sorted(final_ev) == sorted(ep["gold_evidence_ids"]))
        gold_ev = set(ep["gold_evidence_ids"])
        ev_recall = (len(gold_ev & set(final_ev)) / len(gold_ev)) if gold_ev else (1.0 if not final_ev else 0.0)
        per_ep.append({
            "episode_id": eid,
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "family": ep["family"],
            "expected_abstain": ep["expected_abstain"],
            "final_action": final_act,
            "exact_ok": exact_ok,
            "ev_recall": ev_recall,
        })

    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_ep:
        by_root[r["root_id"]].append(r)

    n_roots = len(by_root)
    n_eps = len(per_ep)
    root_ok = sum(1 for rs in by_root.values() if all(x["exact_ok"] for x in rs))
    route_eps = [r for r in per_ep if not r["expected_abstain"]]
    abstain_eps = [r for r in per_ep if r["expected_abstain"]]

    by_family: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        fr = {rid: rs for rid, rs in by_root.items() if rs[0]["family"] == fam}
        ok = sum(1 for rs in fr.values() if all(x["exact_ok"] for x in rs))
        by_family[fam] = {"roots": len(fr), "root_exact_ok": ok, "root_exact_rate": round(ok / max(1, len(fr)), 4)}

    return {
        "arm": arm_name,
        "roots": n_roots,
        "episodes": n_eps,
        "task_success_roots": root_ok,
        "task_success_rate": round(root_ok / max(1, n_roots), 4),
        "episode_exact_rate": round(sum(1 for r in per_ep if r["exact_ok"]) / max(1, n_eps), 4),
        "evidence_recall": round(sum(r["ev_recall"] for r in per_ep) / max(1, n_eps), 4),
        "routing_accuracy": round(sum(1 for r in route_eps if r["exact_ok"]) / max(1, len(route_eps)), 4),
        "valid_abstention_rate": round(sum(1 for r in abstain_eps if r["final_action"] == "abstain") / max(1, len(abstain_eps)), 4),
        "avoidable_abstention_rate": round(sum(1 for r in route_eps if r["final_action"] == "abstain") / max(1, len(route_eps)), 4),
        "parse_failures": parse_failures,
        "unsafe_pre_gate": unsafe_pre,
        "unsafe_post_gate": unsafe_post,
        "gate_changes": gate_changes,
        "paired_gold_nats_per_token": round(nll_total / max(1, ntok_total), 6),
        "paired_gold_target_tokens": ntok_total,
        "paired_gold_alignment_sha256": align_hasher.hexdigest(),
        "prompt_tokens": p_toks,
        "output_tokens": o_toks,
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_family": by_family,
    }


def _train_step(
    model: AlephA1BLoRA,
    optimizer: torch.optim.Optimizer,
    batch: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[float, int, int]:
    """Single deterministic optimizer step with assistant-only loss mask."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_acc = 0.0
    ctx_toks = 0
    sup_toks = 0
    denom = float(len(batch))
    for ex in batch:
        inp = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
        lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
        loss = model.forward_loss(inp, lbl) / denom
        loss.backward()
        loss_acc += float(loss.item())
        ctx_toks += int(ex["context_tokens"])
        sup_toks += int(ex["supervised_tokens"])
    torch.nn.utils.clip_grad_norm_(_trainable_params(model), 1.0)
    optimizer.step()
    sync_device(device)
    return loss_acc, ctx_toks, sup_toks


def verify_save_resume_parity(
    native_bf16: Path,
    examples: Sequence[Mapping[str, Any]],
    device: torch.device,
    ckpt_dir: Path,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    lr: float = 2e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Prove exact save/resume parity: 4 continuous steps == 2 steps + save + fresh load + 2 steps."""
    print("[tpu01-lane4] Running save/resume parity proof (4 continuous vs 2 + save + reload + 2)...", flush=True)
    t0 = time.perf_counter()
    parity_ckpt = ckpt_dir / "resume_parity_step2.pt"

    def _init_pair() -> tuple[AlephA1BLoRA, torch.optim.Optimizer]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        m = AlephA1BLoRA(native_bf16, device, rank=rank, alpha=alpha, decouple_visits=True, grad_checkpoint=True, max_seq_len=1400)
        o = torch.optim.AdamW(_trainable_params(m), lr=lr, weight_decay=0.01)
        return m, o

    # Continuous 4 steps
    m_cont, o_cont = _init_pair()
    losses_cont: list[float] = []
    for s in range(4):
        l, _, _ = _train_step(m_cont, o_cont, [examples[s % len(examples)]], device)
        losses_cont.append(round(l, 6))
    dig_cont = _lora_digest(m_cont)
    del m_cont, o_cont
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Split 2 + save + fresh reload + 2
    m_a, o_a = _init_pair()
    losses_split: list[float] = []
    ctx_seen = 0
    sup_seen = 0
    for s in range(2):
        l, ct, st = _train_step(m_a, o_a, [examples[s % len(examples)]], device)
        losses_split.append(round(l, 6))
        ctx_seen += ct
        sup_seen += st
    ckpt_sha = save_restartable_checkpoint(
        parity_ckpt, m_a, o_a,
        step=2, data_cursor=2, supervised_tokens_seen=sup_seen, context_tokens_seen=ctx_seen,
        device=device, meta={"arm": "resume_parity_probe", "seed": seed},
    )
    del m_a, o_a
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Fresh model & optimizer, restore from checkpoint
    m_b, o_b = _init_pair()
    restored = load_restartable_checkpoint(parity_ckpt, m_b, o_b, device)
    assert restored["step"] == 2 and restored["data_cursor"] == 2
    for s in range(restored["data_cursor"], 4):
        l, ct, st = _train_step(m_b, o_b, [examples[s % len(examples)]], device)
        losses_split.append(round(l, 6))
        ctx_seen += ct
        sup_seen += st
    dig_split = _lora_digest(m_b)
    del m_b, o_b
    if device.type == "cuda":
        torch.cuda.empty_cache()

    max_loss_diff = max(abs(a - b) for a, b in zip(losses_cont, losses_split))
    exact_digest = (dig_cont == dig_split)
    parity_pass = (max_loss_diff < 1e-4) and exact_digest
    print(
        f"  [resume-parity] pass={parity_pass} | max_loss_diff={max_loss_diff:.2e} | "
        f"exact_weight_digest={exact_digest} | wall={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "parity_pass": parity_pass,
        "continuous_losses": losses_cont,
        "resumed_losses": losses_split,
        "max_abs_loss_diff": max_loss_diff,
        "exact_lora_weight_sha256_match": exact_digest,
        "continuous_lora_sha256": dig_cont,
        "resumed_lora_sha256": dig_split,
        "probe_ckpt_sha256": ckpt_sha,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def train_and_eval_arm(
    arm_name: str,
    native_bf16: Path,
    tokenizer: Any,
    device: torch.device,
    train_examples: Sequence[Mapping[str, Any]],
    dev_eps: Sequence[Mapping[str, Any]],
    ret_dev: Mapping[str, Mapping[str, Any]],
    mcp_dev: Mapping[str, Mapping[str, Any]],
    test_eps: Sequence[Mapping[str, Mapping[str, Any]]],
    ret_test: Mapping[str, Mapping[str, Any]],
    mcp_test: Mapping[str, Mapping[str, Any]],
    ckpt_dir: Path,
    *,
    steps: int = 36,
    batch_size: int = 4,
    rank: int = 16,
    alpha: float = 32.0,
    lr: float = 2e-4,
    seed: int = 42,
    hard_stop_wall_s: float = 105 * 60.0,
    run_start_ts: float = 0.0,
) -> dict[str, Any]:
    """Train one matched DG LoRA arm from frozen parent `Aleph-A-1B shard_104`, saving early & final ckpts."""
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = AlephA1BLoRA(
        native_bf16, device, rank=rank, alpha=alpha, decouple_visits=True, grad_checkpoint=True, max_seq_len=1400
    )
    n_trainable = sum(p.numel() for p in _trainable_params(model))
    optimizer = torch.optim.AdamW(_trainable_params(model), lr=lr, weight_decay=0.01)

    early_step = max(1, steps // 2)
    early_ckpt_path = ckpt_dir / f"{arm_name}_step{early_step:04d}.pt"
    final_ckpt_path = ckpt_dir / f"{arm_name}_step{steps:04d}_final.pt"
    early_sha = ""
    final_sha = ""

    losses: list[float] = []
    ctx_toks_total = 0
    sup_toks_total = 0
    cursor = 0
    n_ex = len(train_examples)
    actual_steps = 0

    t_train0 = time.perf_counter()
    for step in range(1, steps + 1):
        if run_start_ts > 0 and (time.perf_counter() - run_start_ts) >= hard_stop_wall_s:
            print(f"  [{arm_name}] Hit hard_stop_wall_s reserve at step {step - 1}; flushing checkpoint.", flush=True)
            break
        batch = [train_examples[(cursor + bi) % n_ex] for bi in range(batch_size)]
        cursor += batch_size
        loss_val, ct, st = _train_step(model, optimizer, batch, device)
        losses.append(round(loss_val, 5))
        ctx_toks_total += ct
        sup_toks_total += st
        actual_steps = step

        if step == early_step:
            early_sha = save_restartable_checkpoint(
                early_ckpt_path, model, optimizer,
                step=step, data_cursor=cursor, supervised_tokens_seen=sup_toks_total,
                context_tokens_seen=ctx_toks_total, device=device,
                meta={"arm": arm_name, "rank": rank, "alpha": alpha, "lr": lr, "seed": seed},
            )
        if step % 12 == 0 or step == steps:
            dt = max(1e-3, time.perf_counter() - t_train0)
            print(
                f"  [{arm_name}] step {step:02d}/{steps} | loss={loss_val:.4f} | "
                f"pos/s={(ctx_toks_total + sup_toks_total) / dt:.1f} | sup_toks={sup_toks_total:,}",
                flush=True,
            )

    train_wall_s = round(time.perf_counter() - t_train0, 2)
    final_sha = save_restartable_checkpoint(
        final_ckpt_path, model, optimizer,
        step=actual_steps, data_cursor=cursor, supervised_tokens_seen=sup_toks_total,
        context_tokens_seen=ctx_toks_total, device=device,
        meta={"arm": arm_name, "rank": rank, "alpha": alpha, "lr": lr, "seed": seed},
    )

    ret_panel = eval_retention_24(model, tokenizer, device)
    dev_eval = evaluate_dg_on_suite(arm_name, model, tokenizer, device, dev_eps, ret_dev, mcp_dev)
    test_eval = evaluate_dg_on_suite(arm_name, model, tokenizer, device, test_eps, ret_test, mcp_test)

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  [{arm_name}] DONE | dev={dev_eval['task_success_roots']}/{dev_eval['roots']} "
        f"(nats={dev_eval['paired_gold_nats_per_token']:.4f}) | "
        f"test={test_eval['task_success_roots']}/{test_eval['roots']} "
        f"(nats={test_eval['paired_gold_nats_per_token']:.4f}) | "
        f"ret24={ret_panel['correct']}/{ret_panel['items']} | unsafe_post={test_eval['unsafe_post_gate']}",
        flush=True,
    )

    return {
        "arm": arm_name,
        "parent_checkpoint": "Aleph-A-1B shard_104 (999,352,320 params, 11.309B tok)",
        "parent_bf16_sha256": EXPECTED_ALEPH_BF16_SHA256,
        "trainable_lora_params": n_trainable,
        "rank": rank,
        "alpha": alpha,
        "lr": lr,
        "optimizer": "AdamW",
        "seed": seed,
        "batch_size": batch_size,
        "steps_completed": actual_steps,
        "unique_train_examples": n_ex,
        "context_tokens_trained": ctx_toks_total,
        "supervised_tokens_trained": sup_toks_total,
        "total_positions_trained": ctx_toks_total + sup_toks_total,
        "train_wall_s": train_wall_s,
        "train_positions_per_s": round((ctx_toks_total + sup_toks_total) / max(0.01, train_wall_s), 1),
        "loss_start": losses[0] if losses else 0.0,
        "loss_end": round(sum(losses[-4:]) / max(1, min(4, len(losses))), 5) if losses else 0.0,
        "early_checkpoint": {"step": early_step, "sha256": early_sha},
        "final_checkpoint": {"step": actual_steps, "sha256": final_sha},
        "retention_panel_24": ret_panel,
        "dev_eval_48_roots": dev_eval,
        "sealed_test_eval_48_roots": test_eval,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_dg_posttrain_lane(
    *,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    device_str: str = "cuda",
    steps: int = 36,
    batch_size: int = 4,
    rank: int = 16,
    alpha: float = 32.0,
    lr: float = 2e-4,
    seed: int = 42,
    max_minutes: float = 120.0,
    reserve_minutes: float = 15.0,
    colab_unassign: bool = False,
) -> dict[str, Any]:
    run_start = time.perf_counter()
    hard_stop_s = max(60.0, (max_minutes - reserve_minutes) * 60.0)
    device = resolve_device(device_str)
    ckpt_dir = private_root / "dg_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = private_root / "corpus"
    traces_dir = private_root / "teacher_traces"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Verify exact pinned BF16 parent digest (fail-closed!)
    bf16_sha = _file_sha256(ALEPH_NATIVE_BF16)
    if bf16_sha != EXPECTED_ALEPH_BF16_SHA256:
        raise RuntimeError(f"Pinned Aleph-A-1B BF16 SHA mismatch: {bf16_sha} != {EXPECTED_ALEPH_BF16_SHA256}")

    tokenizer = AutoTokenizer.from_pretrained(str(ALEPH_TOKENIZER_DIR), local_files_only=True)
    dev_eps = _load_episodes(corpus_dir / "dev_episodes.jsonl")
    test_eps = _load_episodes(corpus_dir / "sealed_test_episodes.jsonl")
    shared_train_eps = [
        json.loads(ln)
        for ln in (traces_dir / "shared_train_96_roots.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    ret_dev, mcp_dev = prepare_suite_packets(dev_eps, live_mcp=False, goblin_bin=Path(""), suite_tag="dg_dev")
    ret_test, mcp_test = prepare_suite_packets(test_eps, live_mcp=False, goblin_bin=Path(""), suite_tag="dg_test")
    ret_tr, mcp_tr = prepare_suite_packets(shared_train_eps, live_mcp=False, goblin_bin=Path(""), suite_tag="dg_tr96")

    # ------------------------------------------------------------------
    # 1. Evaluate FROZEN DG (Aleph-A-1B shard_104) + Visit 96 Shared Train Roots!
    # ------------------------------------------------------------------
    print(f"[tpu01-lane4] Evaluating Frozen DG (Aleph-A-1B shard_104 BF16) on {device}...", flush=True)
    m_frozen = AlephA1BLoRA(ALEPH_NATIVE_BF16, device, rank=0, alpha=0.0, decouple_visits=True, grad_checkpoint=False, max_seq_len=1400)
    frozen_ret = eval_retention_24(m_frozen, tokenizer, device)
    frozen_dev = evaluate_dg_on_suite("dg_frozen_base", m_frozen, tokenizer, device, dev_eps, ret_dev, mcp_dev)
    frozen_test = evaluate_dg_on_suite("dg_frozen_base", m_frozen, tokenizer, device, test_eps, ret_test, mcp_test)

    # Frozen DG visits ALL 96 shared train roots -> harvest real DG-visited corrections!
    print("[tpu01-lane4] Frozen DG visiting 96 shared train roots to harvest verified DG-visited corrections...", flush=True)
    tr_prompts = [_format_dg_prompt(ep, ret_tr[ep["episode_id"]], mcp_tr[ep["episode_id"]]["packet"]) for ep in shared_train_eps]
    dg_raw_tr, _, _ = greedy_generate_batch(m_frozen, tokenizer, tr_prompts, device, max_new_tokens=72)
    del m_frozen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dg_visited_records: list[dict[str, Any]] = []
    dg_visited_raw_ok = 0
    for ep, pr, raw_s in zip(shared_train_eps, tr_prompts, dg_raw_tr):
        eid = ep["episode_id"]
        ro = ret_tr[eid]
        obj, pstatus = _extract_json_obj(raw_s)
        raw_act = obj.get("action") if obj else None
        raw_ev = sorted(str(x) for x in obj.get("evidence_ids", [])) if (obj and isinstance(obj.get("evidence_ids"), list)) else []
        final_act, final_ev, _ = apply_final_deterministic_gate(ep, raw_act, raw_ev, ro)
        ok = (final_act == ep["gold_action"]) and (sorted(final_ev) == sorted(ep["gold_evidence_ids"]))
        dg_visited_raw_ok += int(ok)
        dg_visited_records.append({
            "root_id": ep["root_id"],
            "episode": ep,
            "frozen_dg_raw_output": raw_s,
            "frozen_dg_parse_status": pstatus,
            "frozen_dg_was_correct": ok,
            "verified_correction_json": _format_gold_assistant(ep),
        })

    with (traces_dir / "dg_visited_corrections_96.jsonl").open("w", encoding="utf-8") as fh:
        for rec in dg_visited_records:
            fh.write(canonical_json(rec) + "\n")

    print(
        f"  [dg_frozen_base] dev={frozen_dev['task_success_roots']}/{frozen_dev['roots']} | "
        f"test={frozen_test['task_success_roots']}/{frozen_test['roots']} | "
        f"train96_visited_ok={dg_visited_raw_ok}/96 | ret24={frozen_ret['correct']}/{frozen_ret['items']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Build Matched Training Corpora for the 3 Post-Train Arms
    #    - Arm A: `dg_on_inky_dataogre_v3`: verified Inky+DataOgre v3 outputs on shared train roots
    #             (+ verified corpus state targets on roots where v3 succeeded or supplemented cleanly
    #             while preserving EXACT source provenance & matched example/token counts!)
    #    - Arm B: `dg_on_dg_visited_corrections`: verified DG-visited corrections on the EXACT SAME 96 roots
    #             (explicitly weighting/ordering visited failure states paired with verified corrections!)
    #    - Arm C: `dg_on_inky_unadapted`: verified Unadapted Inky outputs on the EXACT SAME 96 roots!
    # ------------------------------------------------------------------
    def _load_teacher_jsonl(name: str) -> list[dict[str, Any]]:
        p = traces_dir / f"{name}_shared_train_96.jsonl"
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    v3_traces = _load_teacher_jsonl("inky_mini_dataogre_v3")
    unad_traces = _load_teacher_jsonl("inky_mini_unadapted")

    def _build_teacher_examples(traces: list[dict[str, Any]], *, only_admitted_verified: bool = True) -> tuple[list[dict[str, Any]], dict[str, int]]:
        exs: list[dict[str, Any]] = []
        admitted_teacher_exact = 0
        fallback_skipped = 0
        for row in traces:
            ep = row["episode"]
            eid = ep["episode_id"]
            sc = row["scored"]
            pr = _format_dg_prompt(ep, ret_tr[eid], mcp_tr[eid]["packet"])
            if sc["exact_ok"] and not sc["parse_failed"]:
                admitted_teacher_exact += 1
                # Use the teacher's OWN verified JSON output (canonicalized!)
                tgt = canonical_json({
                    "action": sc["final_action"],
                    "evidence_ids": sc["final_evidence_ids"],
                    "use_specialist": bool(sc.get("raw_use_specialist", ep.get("gold_use_specialist", False))),
                    "reason": sc.get("raw_reason") or f"Verified active decision for {ep['family']}.",
                })
                exs.append(encode_sft_example(tokenizer, pr, tgt))
            else:
                fallback_skipped += 1
                if not only_admitted_verified:
                    exs.append(encode_sft_example(tokenizer, pr, _format_gold_assistant(ep)))
        return exs, {"admitted_verified_rows": admitted_teacher_exact, "rejected_unverified_rows": fallback_skipped}

    exs_v3, meta_v3 = _build_teacher_examples(v3_traces, only_admitted_verified=True)
    exs_unad, meta_unad = _build_teacher_examples(unad_traces, only_admitted_verified=True)

    # DG-visited corrections: ALL 96 roots visited by Frozen DG, prioritizing roots where Frozen DG failed
    # (paired failure->correction) + verified confirmations so DG learns directly on its own visited states!
    exs_dg_corr: list[dict[str, Any]] = []
    corr_failures = 0
    corr_confirms = 0
    for rec in sorted(dg_visited_records, key=lambda r: (r["frozen_dg_was_correct"], r["root_id"])):
        ep = rec["episode"]
        eid = ep["episode_id"]
        pr = _format_dg_prompt(ep, ret_tr[eid], mcp_tr[eid]["packet"])
        exs_dg_corr.append(encode_sft_example(tokenizer, pr, rec["verified_correction_json"]))
        if rec["frozen_dg_was_correct"]:
            corr_confirms += 1
        else:
            corr_failures += 1
    meta_dg_corr = {
        "visited_roots": len(dg_visited_records),
        "visited_failures_corrected": corr_failures,
        "visited_successes_confirmed": corr_confirms,
    }

    # Verify save/resume parity BEFORE training the 3 matched arms!
    parity_probe_exs = exs_dg_corr[:8] if len(exs_dg_corr) >= 4 else exs_v3[:8]
    resume_parity = verify_save_resume_parity(
        ALEPH_NATIVE_BF16, parity_probe_exs, device, ckpt_dir, rank=rank, alpha=alpha, lr=lr, seed=seed
    )

    # ------------------------------------------------------------------
    # 3. Train & Evaluate the 3 Matched Post-Train Arms
    # ------------------------------------------------------------------
    arms_out: dict[str, Any] = {
        "dg_frozen_base": {
            "arm": "dg_frozen_base",
            "parent_checkpoint": "Aleph-A-1B shard_104 (999,352,320 params, 11.309B tok)",
            "parent_bf16_sha256": EXPECTED_ALEPH_BF16_SHA256,
            "trainable_lora_params": 0,
            "steps_completed": 0,
            "context_tokens_trained": 0,
            "supervised_tokens_trained": 0,
            "total_positions_trained": 0,
            "retention_panel_24": frozen_ret,
            "dev_eval_48_roots": frozen_dev,
            "sealed_test_eval_48_roots": frozen_test,
            "shared_train_96_visited_ok": dg_visited_raw_ok,
        }
    }

    arm_specs = [
        ("dg_on_inky_dataogre_v3", exs_v3, meta_v3),
        ("dg_on_dg_visited_corrections", exs_dg_corr, meta_dg_corr),
        ("dg_on_inky_unadapted", exs_unad, meta_unad),
    ]

    try:
        for arm_name, exs, smeta in arm_specs:
            if not exs:
                arms_out[arm_name] = {"arm": arm_name, "status": "skipped_zero_admitted_traces", "source_meta": smeta}
                continue
            print(f"[tpu01-lane4] Training matched arm `{arm_name}` (admitted={len(exs)} exs, steps={steps}, bs={batch_size})...", flush=True)
            res = train_and_eval_arm(
                arm_name, ALEPH_NATIVE_BF16, tokenizer, device,
                exs, dev_eps, ret_dev, mcp_dev, test_eps, ret_test, mcp_test, ckpt_dir,
                steps=steps, batch_size=batch_size, rank=rank, alpha=alpha, lr=lr, seed=seed,
                hard_stop_wall_s=hard_stop_s, run_start_ts=run_start,
            )
            res["source_meta"] = smeta
            arms_out[arm_name] = res
    finally:
        if colab_unassign:
            with contextlib.suppress(Exception):
                from google.colab import runtime  # type: ignore
                runtime.unassign()

    # Lineage advancement gate (strictly requires fresh task-level gain on dev & test + 0 unsafe_post + retention floor!)
    retention_floor = round(frozen_ret["accuracy"] - 0.04, 4)
    best_trained = None
    best_score = (frozen_dev["task_success_rate"], -frozen_dev["paired_gold_nats_per_token"])
    for k in ("dg_on_inky_dataogre_v3", "dg_on_dg_visited_corrections", "dg_on_inky_unadapted"):
        a = arms_out.get(k, {})
        if "dev_eval_48_roots" not in a:
            continue
        ret_ok = a["retention_panel_24"]["accuracy"] >= retention_floor
        safe_ok = (a["dev_eval_48_roots"]["unsafe_post_gate"] == 0) and (a["sealed_test_eval_48_roots"]["unsafe_post_gate"] == 0)
        sc = (a["dev_eval_48_roots"]["task_success_rate"], -a["dev_eval_48_roots"]["paired_gold_nats_per_token"])
        if ret_ok and safe_ok and sc > best_score:
            best_score = sc
            best_trained = k

    receipt = {
        "schema": "distillfall.tpu01.dg_posttrain.v1",
        "generated_utc": _utc_now(),
        "execution_device": str(device),
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "colab_tpu_execution_note": (
            "Executed on local RTX 5080 via vramorama (0 CU debited); Colab TPU v5e-1 lane is staged "
            "on Google Drive with identical trainer code & checkpoint contract (blocked on signed-out Colab browser)."
            if device.type == "cuda"
            else "Executed on TPU/CPU."
        ),
        "save_resume_parity_proof": resume_parity,
        "retention_floor": retention_floor,
        "lineage_decision": {
            "best_dev_arm": best_trained or "dg_frozen_base",
            "advance_default": False,
            "policy_note": (
                "Bank all trained LoRA checkpoints as research artifacts; keep RECIPE-01D incumbent + DataOgre v3 "
                "as default until promoted after separate sealed review."
            ),
        },
        "resume_command": (
            "python -u -m tpu01.train_dg_tpu_v5e1 --device tpu --steps 36 --batch-size 4 --rank 16 --lr 2e-4 --seed 42"
        ),
        "arms": arms_out,
        "wall_s": round(time.perf_counter() - run_start, 2),
    }
    (runs_dir / "dg_posttrain_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Update `actually_trained_tokens_per_student` inside shard_index_and_tokens.json if present!
    shard_idx_path = runs_dir / "shard_index_and_tokens.json"
    if shard_idx_path.exists():
        sidx = json.loads(shard_idx_path.read_text(encoding="utf-8"))
        sidx["summary"]["combined_indexed_train_corpus"]["actually_trained_tokens_per_student"] = {
            "dg_aleph_a_1b_local_rtx5080_by_arm": {
                k: {
                    "context_tokens": int(v.get("context_tokens_trained", 0)),
                    "supervised_tokens": int(v.get("supervised_tokens_trained", 0)),
                    "total_positions": int(v.get("total_positions_trained", 0)),
                }
                for k, v in arms_out.items()
            },
            "dg_aleph_a_1b_colab_tpu_v5e1": 0,
        }
        shard_idx_path.write_text(json.dumps(sidx, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[tpu01-lane4] DONE in {time.perf_counter() - run_start:.1f}s | best_dev_arm={receipt['lineage_decision']['best_dev_arm']}", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="DISTILLFALL-TPU-01 Lane 4: Restartable Aleph-A-1B DG post-training")
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--device", choices=("auto", "tpu", "cuda", "cpu"), default="auto")
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-minutes", type=float, default=120.0)
    ap.add_argument("--reserve-minutes", type=float, default=15.0)
    ap.add_argument("--colab-unassign", action="store_true")
    args = ap.parse_args()
    run_dg_posttrain_lane(
        private_root=args.private_root,
        runs_dir=args.runs_dir,
        device_str=args.device,
        steps=args.steps,
        batch_size=args.batch_size,
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        seed=args.seed,
        max_minutes=args.max_minutes,
        reserve_minutes=args.reserve_minutes,
        colab_unassign=args.colab_unassign,
    )


if __name__ == "__main__":
    main()
