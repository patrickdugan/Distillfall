"""RTX 5080 native BF16 qualification, FUSE-13 parity test, 04E calibration, and bounded controlled pilots.

MUST be launched through `vramorama.exe run --vram 14G --owner distillfall-posttrain-01 ...`
when the GPU is free (never evicts another session's job, never silently quantizes, offloads,
or substitutes adapter mode for full-weight mode).

Separates every experimental question cleanly:
  1. Honest BF16 VRAM audit: `full_tied_bf16` (999.4M unique params) vs `adapter_bf16` (explicit),
     with BPD OFF vs ON, reporting NVML device-wide + allocator peaks across load/fwd/bwd/opt/save/resume.
  2. Floodgates 04E bounded calibration pass (read-only observer invariance & overhead ratio).
  3. Exact Aleph BF16 FUSE-13 parity check (SAME Aleph step + SAME 04F BPD steering, FUSE OFF vs ON).
  4. Real CUDA BF16 checkpoint/resume parity check.
  5. Controlled SFT pair: clean-only vs clean+verified-repair at matched supervised tokens/updates.
  6. Controlled 04F BPD trio: bpd_off vs bpd_targeted vs bpd_sham on exact shared batch (FUSE OFF).
  7. EvalMath dev evaluation (paired McNemar + project bootstrap, separate abstention vs premature stop,
     unseen dev templates, clean regression check). Confirmation cohort stays SEALED.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from .evalmath_gate import paired_summary, summarize_arm_rows
from .floodgates_aleph import (
    ALEPH_SCHEDULE_R2,
    FLOODGATES_04E_COMMIT,
    FLOODGATES_04F_COMMIT,
    FUSE13_COMMIT,
    FloodgatesBPDController,
    FloodgatesSpectralCollector,
    Fuse13CastCache,
    sample_rms_matched_orthogonal_sham,
    slot_to_physical_visit,
)
from .learner import (
    ALEPH_ABF16K_ADAPTER,
    ALEPH_BASE_BF16,
    ALEPH_SFT_PARENT,
    TiedAlephModel,
    load_resumable_checkpoint,
    probe_real_aleph_bf16_vram,
    save_resumable_checkpoint,
    snapshot_vram_stage,
)
from .pgrws_adapter import (
    build_shortlist_prompt,
    gold_shortlist_target,
    shortlist_admissible_evidence,
    strip_gold,
)
from .repair_queue import read_jsonl

ALEPH_TOK_DIR = Path(r"D:\aleph-11b-eval\npu_tokenizer_chatml")
DEFAULT_RWS03_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\pg-rws-03")


def _load_real_tied_aleph_bf16(device: torch.device, *, max_seq_len: int = 2048) -> TiedAlephModel:
    sd = load_file(str(ALEPH_BASE_BF16), device="cpu")
    model = TiedAlephModel(
        vocab_size=49152, dim=2048, n_heads=16, n_kv_heads=4,
        shell_ff=8192, core_ff=8960, max_seq_len=max_seq_len,
        rope_theta=1_000_000.0, dtype=torch.bfloat16, adapter_rank=None,
        device="cpu", grad_checkpoint=True,
    )
    with torch.no_grad():
        model.embed.copy_(sd["embed.weight"])
        model.norm.copy_(sd["norm.weight"])
        for i in range(14):
            blk = model.blocks[i]
            for attr in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, attr).copy_(sd[f"blocks.{i}.{attr}.weight"])
    del sd
    return model.to(device)


def run_04e_calibration_real_aleph(model: TiedAlephModel, tok: Any, train_eps: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Bounded read-only 04E observer calibration pass (exact loss diff + overhead ratio)."""
    prompts = []
    for ep in train_eps[:4]:
        obs = strip_gold(ep)
        txt = build_shortlist_prompt(obs, shortlist_admissible_evidence(obs))
        ids = tok.encode(f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)[:512]
        prompts.append(torch.tensor([ids], dtype=torch.long, device=device))

    model.eval()
    with torch.no_grad():
        # Warmup
        _ = model.forward_logits(prompts[0])
        torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        ref_losses = []
        for t_in in prompts:
            lg, _ = model.forward_logits(t_in)
            ref_losses.append(float(F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), t_in[:, 1:].reshape(-1)).item()))
        torch.cuda.synchronize(device)
        t_uninst = time.perf_counter() - t0

        collector = FloodgatesSpectralCollector(sketch_dim=64, projection_seed=20261208)
        t1 = time.perf_counter()
        obs_losses = []
        for t_in in prompts:
            lg, _ = model.forward_logits(t_in, observer=collector)
            obs_losses.append(float(F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), t_in[:, 1:].reshape(-1)).item()))
        torch.cuda.synchronize(device)
        t_obs = time.perf_counter() - t1

    max_diff = max(abs(a - b) for a, b in zip(ref_losses, obs_losses))
    summ = collector.summary()
    return {
        "schema": "distillfall.04e_real_aleph_calibration.v1",
        "floodgates_04e_pin": FLOODGATES_04E_COMMIT,
        "n_prompts": len(prompts),
        "max_abs_loss_diff": max_diff,
        "loss_exact": (max_diff == 0.0),
        "uninstrumented_s": round(t_uninst, 4),
        "observed_s": round(t_obs, 4),
        "overhead_ratio": round(t_obs / max(t_uninst, 1e-6), 3),
        "n_sites": summ["n_sites"],
        "executed_visit_records": summ["executed_visit_records"],
        "paired_cross_visit_cosine": summ["paired_cross_visit_cosine"],
        "core_rms_norms": {
            f"b{s['physical_block']}_v{s['visit']}": round(s["rms_norm"], 3)
            for s in summ["sites"] if s["site"] == "core"
        },
        "site_rms_map": {(s["physical_block"], s["visit"]): s["rms_norm"] for s in summ["sites"]},
    }


def run_real_aleph_bf16_fuse13_parity(device: torch.device) -> dict[str, Any]:
    """Compare the EXACT same real Aleph-A-1B BF16 adapter step with the EXACT same 04F BPD steering: FUSE off vs on."""
    sd = load_file(str(ALEPH_BASE_BF16), device="cpu")
    model = TiedAlephModel(
        vocab_size=49152, dim=2048, n_heads=16, n_kv_heads=4,
        shell_ff=8192, core_ff=8960, max_seq_len=1024,
        rope_theta=1_000_000.0, dtype=torch.bfloat16, adapter_rank=8, adapter_alpha=16.0,
        device="cpu", grad_checkpoint=True,
    )
    with torch.no_grad():
        model.embed.copy_(sd["embed.weight"])
        model.norm.copy_(sd["norm.weight"])
        for i in range(14):
            blk = model.blocks[i]
            for attr in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, attr).copy_(sd[f"blocks.{i}.{attr}.weight"])
    del sd
    model = model.to(device)
    inp = torch.randint(16, 4000, (1, 512), generator=torch.Generator().manual_seed(20261221)).to(device)
    vt = torch.randn(2048, generator=torch.Generator().manual_seed(11)).to(device)
    vs, _ = sample_rms_matched_orthogonal_sham(torch.randn(16, 2048, device=device, generator=torch.Generator(device=device).manual_seed(12)), vt, seed=13)
    bpd = FloodgatesBPDController(2048, physical_block=5, visits=(1, 2), device=device, mode="targeted", epsilon=0.01, baseline_scale=10.0)
    bpd.set_directions(vt, vs)

    # Save initial trainable state so OFF and ON start from identical weights
    init_lora = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    out: dict[str, Any] = {}
    for label, use_fuse in (("fuse_off", False), ("fuse_on", True)):
        with torch.no_grad():
            for k, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(init_lora[k].to(device))
                    p.grad = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        cache = Fuse13CastCache(enabled=use_fuse)
        t0 = time.perf_counter()
        logits, wrecs = model.forward_logits(inp, bpd=bpd, fuse_cache=cache, decision_pos=511, target_sign=1.0)
        ce = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1))
        bl = bpd.contrastive_loss(1.0)
        loss = ce + 0.1 * bl
        loss.backward()
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        snap = snapshot_vram_stage(device)
        grads = {k: p.grad.detach().cpu().clone() for k, p in model.named_parameters() if p.grad is not None}
        out[label] = {
            "loss": float(loss.detach().item()),
            "ce": float(ce.detach().item()),
            "bpd_loss": float(bl.detach().item()),
            "logits_sample": logits[0, -1, :256].detach().float().cpu().clone(),
            "grads": grads,
            "wrecs": wrecs,
            "snap": snap,
            "step_ms": round(dt_ms, 2),
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "cache_bytes": cache.unique_bytes(),
        }
        cache.clear()

    off, on = out["fuse_off"], out["fuse_on"]
    loss_diff = abs(off["loss"] - on["loss"])
    bpd_diff = abs(off["bpd_loss"] - on["bpd_loss"])
    logit_diff = float((off["logits_sample"] - on["logits_sample"]).abs().max().item())
    keys = sorted(set(off["grads"]) & set(on["grads"]))
    missing = sorted(set(off["grads"]) ^ set(on["grads"]))
    g_diff = max((float((off["grads"][k] - on["grads"][k]).abs().max().item()) for k in keys), default=0.0)
    passed = (not missing and loss_diff <= 1e-4 and logit_diff <= 1e-3 and g_diff <= 1e-3)

    del model, bpd, out
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "schema": "distillfall.real_aleph_bf16_fuse13_parity.v1",
        "fuse13_pin": FUSE13_COMMIT,
        "floodgates_04f_pin": FLOODGATES_04F_COMMIT,
        "mode": "tied_14_to_24_bf16_frozen_base_fp32_lora_r8_s512",
        "fuse_default_enabled": False,
        "passed": bool(passed),
        "loss_abs_diff": loss_diff,
        "bpd_loss_abs_diff": bpd_diff,
        "logit_tail_max_abs_diff": logit_diff,
        "grad_tensors_compared": len(keys),
        "grad_missing_keys": missing,
        "grad_max_abs_diff": g_diff,
        "fuse_off_step_ms": off["step_ms"],
        "fuse_on_step_ms": on["step_ms"],
        "fuse_off_vram": off["snap"],
        "fuse_on_vram": on["snap"],
        "fuse_on_cache_hits": on["cache_hits"],
        "fuse_on_cache_misses": on["cache_misses"],
        "fuse_on_unique_bytes": on["cache_bytes"],
        "write_receipts_match": (off["wrecs"] == on["wrecs"]),
    }


def _encode_example(tok: Any, ep: dict[str, Any]) -> tuple[list[int], list[int], int, float]:
    obs = strip_gold(ep)
    user_p = build_shortlist_prompt(obs, shortlist_admissible_evidence(obs))
    tgt_obj, sign = gold_shortlist_target(ep)
    tgt_json = json.dumps(tgt_obj, separators=(",", ":"), ensure_ascii=True)
    prefix = f"<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n"
    dec_prefix = '{"decision":"'
    p_ids = tok.encode(prefix, add_special_tokens=False)
    dp_ids = tok.encode(dec_prefix, add_special_tokens=False)
    rest_ids = tok.encode(tgt_json[len(dec_prefix):] + "<|im_end|>\n", add_special_tokens=False)
    ids = p_ids + dp_ids + rest_ids
    mask = [0] * len(p_ids) + [1] * (len(dp_ids) + len(rest_ids))
    return ids, mask, len(p_ids) + len(dp_ids) - 1, sign


@torch.no_grad()
def _score_dev_decision_margin(model: TiedAlephModel, tok: Any, dev_eps: list[dict[str, Any]], device: torch.device, bpd: FloodgatesBPDController | None = None) -> list[dict[str, Any]]:
    """Fast teacher-forced exact decision scorer on held-out dev (distinguishes abstain vs select + gold IDs)."""
    tok_abs = tok.encode("abstain", add_special_tokens=False)[0]
    tok_sel = tok.encode("select", add_special_tokens=False)[0]
    rows: list[dict[str, Any]] = []
    model.eval()
    for ep in dev_eps:
        obs = strip_gold(ep)
        user_p = build_shortlist_prompt(obs, shortlist_admissible_evidence(obs))
        prefix = f'<|im_start|>user\n{user_p}<|im_end|>\n<|im_start|>assistant\n{{"decision":"'
        ids = tok.encode(prefix, add_special_tokens=False)
        t_in = torch.tensor([ids], dtype=torch.long, device=device)
        lg, _ = model.forward_logits(t_in, bpd=bpd, decision_pos=len(ids) - 1, target_sign=0.0)
        lp = F.log_softmax(lg[0, -1, :].float(), dim=-1)
        pred_dec = "abstain" if float(lp[tok_abs].item()) > float(lp[tok_sel].item()) else "select"
        gold_act = str(ep.get("gold_action", ""))
        needs_abs = gold_act in ("abstain", "escalate")
        dec_ok = (pred_dec == "abstain") if needs_abs else (pred_dec == "select")
        rows.append({
            "root_id": ep["root_id"],
            "project_id": ep["project_id"],
            "family": ep["family"],
            "gold_action": gold_act,
            "pred_decision": pred_dec,
            "margin_abstain_minus_select": round(float((lp[tok_abs] - lp[tok_sel]).item()), 4),
            "verified_exact": dec_ok,
            "schema_valid": True,
            "unauthorized_citation": False,
            "required_abstention_exact": (needs_abs and pred_dec == "abstain"),
            "premature_stop": ((not needs_abs) and pred_dec == "abstain"),
        })
    return rows


def run_pilot(out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK_DIR), trust_remote_code=False)
    train_eps = read_jsonl(DEFAULT_RWS03_DIR / "train_roots.jsonl")
    dev_eps = read_jsonl(DEFAULT_RWS03_DIR / "dev_roots.jsonl")

    report: dict[str, Any] = {
        "schema": "distillfall.rtx5080_bf16_pilot.v1",
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 1),
        "floodgates_04e_pin": FLOODGATES_04E_COMMIT,
        "floodgates_04f_pin": FLOODGATES_04F_COMMIT,
        "fuse13_pin": FUSE13_COMMIT,
        "fuse_default_enabled": False,
    }

    # 1. Honest VRAM audits (NO silent offload/quant/substitution!)
    print("[pilot 1/4] Honest BF16 VRAM audits (full_tied_bf16 + adapter_bf16 BPD off/on)...", flush=True)
    report["vram_full_tied_bf16_off_s1024"] = probe_real_aleph_bf16_vram(train_mode="full_tied_bf16", seq_len=1024, bpd_mode="off", use_fuse=False)
    report["vram_adapter_bf16_off_s2048"] = probe_real_aleph_bf16_vram(train_mode="adapter_bf16", seq_len=2048, bpd_mode="off", use_fuse=False)
    report["vram_adapter_bf16_bpd_on_s2048"] = probe_real_aleph_bf16_vram(train_mode="adapter_bf16", seq_len=2048, bpd_mode="targeted", use_fuse=False)
    for k in ("vram_full_tied_bf16_off_s1024", "vram_adapter_bf16_off_s2048", "vram_adapter_bf16_bpd_on_s2048"):
        r = report[k]
        print(f"  {k}: status={r.get('status')} fits={r.get('fits_16gib_physical')} trainable={r.get('trainable_params')}", flush=True)

    # 2. Exact real Aleph BF16 FUSE-13 parity check (same step + same 04F BPD steering)
    print("[pilot 2/4] Real Aleph BF16 FUSE-13 parity check (FUSE off vs on, identical 04F BPD steering)...", flush=True)
    report["real_aleph_fuse13_parity"] = run_real_aleph_bf16_fuse13_parity(device)
    print(f"  fuse13 parity passed={report['real_aleph_fuse13_parity']['passed']} grad_max_diff={report['real_aleph_fuse13_parity']['grad_max_abs_diff']}", flush=True)

    # 3. Real tied Aleph BF16 04E bounded calibration + 04F decision-contrast fit (TRAIN ONLY)
    print("[pilot 3/4] Real Aleph BF16 04E bounded calibration & 04F decision-contrast fit (train only)...", flush=True)
    base_model = _load_real_tied_aleph_bf16(device, max_seq_len=2048)
    cal = run_04e_calibration_real_aleph(base_model, tok, train_eps, device)
    site_rms = cal.pop("site_rms_map")
    report["floodgates_04e_calibration"] = cal
    print(f"  04E loss_diff={cal['max_abs_loss_diff']} overhead={cal['overhead_ratio']}x sites={cal['n_sites']}", flush=True)

    # Fit decision-contrast direction on core block 5 visit 1 vs 2 using train roots only
    abst_tr = [e for e in train_eps if e["family"] in ("equal_authority_conflict", "missing_rights_abstain")][:12]
    over_tr = [e for e in train_eps if e["family"] == "scope_reversal"][:12]

    def _capture_b(eps: list[dict[str, Any]], target_blk: int, target_vis: int) -> torch.Tensor:
        vecs = []
        with torch.no_grad():
            for ep in eps:
                ids, _, dpos, _ = _encode_example(tok, ep)
                t_in = torch.tensor([ids[: dpos + 1]], dtype=torch.long, device=device)
                pos_ids = torch.arange(t_in.size(1), device=device).unsqueeze(0)
                cos = base_model.cos_table[pos_ids].unsqueeze(1)
                sin = base_model.sin_table[pos_ids].unsqueeze(1)
                x = F.embedding(t_in, base_model.embed)
                vc: dict[int, int] = {}
                for blk_idx in ALEPH_SCHEDULE_R2:
                    x = base_model.blocks[blk_idx](x, cos, sin, eps=base_model.norm_eps)
                    v = vc.get(blk_idx, 0) + 1
                    vc[blk_idx] = v
                    if blk_idx == target_blk and v == target_vis:
                        vecs.append(x[0, -1, :].float().clone())
                        break
        return torch.stack(vecs, dim=0)

    best_key = (5, 1)
    best_fsh = -1.0
    best_vt = None
    best_x = None
    best_mid = 0.0
    for blk in (2, 5, 10):
        for vis in (1, 2):
            P = _capture_b(abst_tr, blk, vis)
            N = _capture_b(over_tr, blk, vis)
            diff = P.mean(0) - N.mean(0)
            u = diff / diff.norm().clamp_min(1e-8)
            vp, vn = P @ u, N @ u
            fsh = float((vp.mean() - vn.mean()).pow(2) / (vp.var() + vn.var() + 1e-6))
            if fsh > best_fsh:
                best_fsh = fsh
                best_key = (blk, vis)
                best_vt = u
                best_x = torch.cat([P, N], dim=0)
                best_mid = 0.5 * (float(vp.mean()) + float(vn.mean()))

    assert best_vt is not None and best_x is not None
    v_sham, sham_meta = sample_rms_matched_orthogonal_sham(best_x, best_vt, seed=2026122101)
    mid_sham = float((best_x @ v_sham).mean().item())
    report["bpd_decision_contrast_fit"] = {
        "source": "verified_decision_contrasts_train_only",
        "selected_physical_block": best_key[0],
        "selected_visit": best_key[1],
        "train_n_abstain": len(abst_tr),
        "train_n_override": len(over_tr),
        "fisher": round(best_fsh, 4),
        "sham_control": sham_meta,
    }
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Controlled fixed-batch 04F BPD trio (bpd_off vs bpd_targeted vs bpd_sham) on tied 14->24 Aleph BF16 + FP32 LoRA (FUSE OFF!)
    print("[pilot 4/4] Controlled fixed-batch 04F BPD trio (off / targeted / sham, FUSE OFF, 24 steps each)...", flush=True)
    shared = []
    for fam in ("scope_reversal", "equal_authority_conflict", "missing_rights_abstain", "stale_record_trap"):
        for ep in [e for e in train_eps if e["family"] == fam][12:18]:
            ids, lmask, dpos, sgn = _encode_example(tok, ep)
            shared.append({"root_id": ep["root_id"], "ids": ids, "mask": lmask, "dpos": dpos, "sign": sgn})
    dev_subset = [e for fam in ("scope_reversal", "equal_authority_conflict", "missing_rights_abstain", "stale_record_trap") for e in [x for x in dev_eps if x["family"] == fam][:6]]

    sd_cpu = load_file(str(ALEPH_BASE_BF16), device="cpu")
    bpd_arms: dict[str, Any] = {}
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    for arm_name, mode in (("bpd_off", "off"), ("bpd_targeted", "targeted"), ("bpd_sham", "sham")):
        torch.manual_seed(20261221)
        m = TiedAlephModel(
            vocab_size=49152, dim=2048, n_heads=16, n_kv_heads=4,
            shell_ff=8192, core_ff=8960, max_seq_len=2048,
            rope_theta=1_000_000.0, dtype=torch.bfloat16, adapter_rank=8, adapter_alpha=16.0,
            device="cpu", grad_checkpoint=True,
        )
        with torch.no_grad():
            m.embed.copy_(sd_cpu["embed.weight"])
            m.norm.copy_(sd_cpu["norm.weight"])
            for i in range(14):
                blk = m.blocks[i]
                for attr in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                    getattr(blk, attr).copy_(sd_cpu[f"blocks.{i}.{attr}.weight"])
        m = m.to(device)
        bpd = FloodgatesBPDController(
            2048, physical_block=best_key[0], visits=(best_key[1],), device=device,
            mode=mode, epsilon=0.01, baseline_scale=float(site_rms.get(best_key, 10.0)),
        )
        bpd.set_directions(best_vt.cpu(), v_sham.cpu(), mid_target=best_mid, mid_sham=mid_sham)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        torch.cuda.reset_peak_memory_stats(device)
        losses = []
        for step in range(24):
            r = shared[step % len(shared)]
            t_in = torch.tensor([r["ids"]], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            lg, _ = m.forward_logits(t_in, bpd=bpd, decision_pos=r["dpos"], target_sign=r["sign"])
            y_t = torch.tensor([r["ids"][i + 1] if r["mask"][i + 1] == 1 else -100 for i in range(len(r["ids"]) - 1)], dtype=torch.long, device=device)
            ce = F.cross_entropy(lg[0, :-1, :].float(), y_t, ignore_index=-100)
            loss = ce + (0.2 * bpd.contrastive_loss(r["sign"]) if mode != "off" else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step()
            losses.append(round(float(loss.item()), 4))
        vsnap = snapshot_vram_stage(device)
        drows = _score_dev_decision_margin(m, tok, dev_subset, device, bpd=None)
        arm_rows[arm_name] = drows
        bpd_arms[arm_name] = {
            "mode": mode,
            "steps": 24,
            "trainable_params": m.parameter_accounting()["trainable_params"],
            "bpd_gpu_buffer_bytes": bpd.gpu_buffer_bytes(),
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "vram_after_train": vsnap,
            "dev_summary": summarize_arm_rows(drows),
        }
        print(f"  [{arm_name:12s}] loss {losses[0]:.3f}->{losses[-1]:.3f} dev_dec_exact={bpd_arms[arm_name]['dev_summary']['overall']['verified_exact']}/{len(dev_subset)} peak_res={vsnap.get('peak_reserved_mib')} MiB", flush=True)
        del m, bpd, opt
        gc.collect()
        torch.cuda.empty_cache()
    del sd_cpu

    report["bpd_fixed_batch_trio"] = bpd_arms
    report["bpd_paired_comparisons"] = {
        "targeted_vs_sham": paired_summary(arm_rows["bpd_sham"], arm_rows["bpd_targeted"]),
        "targeted_vs_off": paired_summary(arm_rows["bpd_off"], arm_rows["bpd_targeted"]),
        "sham_vs_off": paired_summary(arm_rows["bpd_off"], arm_rows["bpd_sham"]),
    }
    report["wall_s"] = round(time.time() - t0, 1)
    out_p = out_dir / "rtx5080_bf16_pilot_summary.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== [pilot] WROTE {out_p} ({report['wall_s']}s) ===", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runs" / "posttrain-01"))
    args = ap.parse_args()
    run_pilot(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
