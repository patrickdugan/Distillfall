"""Separate native BPD (04F) and RLT visit-local auxiliary switches on tied 14->24 Aleph BF16.

Design guarantees:
  - Native tied schedule `make_aleph_schedule(r)` (`r=2` -> 24 visits, `r=3` -> 34 visits,
    `r=4` -> 44 visits) with ZERO parameter duplication.
  - Strict prompt-only `eligibility_mask` (`pos <= dpos`, `max_unaffected_l2 == 0.0` logged on every write).
  - Exact `04F` visit-write controls: `no_write`, `targeted_v1`, `sham_v1` (orthogonal RMS-matched),
    and `late_visit_v2` (same direction and physical L2 norm at visit 2 of the same physical block).
  - Separate `RLTAuxHead` (`RMSNorm + Linear` in FP32) attached at `(rlt_block, visit=1)` on
    prompt token `dpos`, discarded completely at evaluation. Teacher-only targets never enter inference.
  - Resumable atomic checkpointing capturing model, optimizer, scheduler, RNG, cursor, supervised tokens,
    optional `bpd_controller`, and optional `rlt_head` with exact zero-diff CPU resume parity.
  - Pure native BF16 VRAM receipt across `load / forward / backward / opt_step / save / resume`
    reporting incremental MiB for BPD and RLT separately and together (NO silent offload/quant/LoRA).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .floodgates_aleph import (
    ALEPH_SCHEDULE_R2,
    FloodgatesBPDController,
    Fuse13CastCache,
    VisitWrite,
    apply_04f_visit_write,
    sample_rms_matched_orthogonal_sham,
)
from .learner import (
    ALEPH_BASE_BF16,
    TiedAlephModel,
    _rms_norm,
    snapshot_vram_stage,
)


def make_aleph_schedule(recurrence_r: int = 2) -> tuple[int, ...]:
    """Native tied Aleph schedule(r, s=1): block 0, core 1..10 repeated r times, answer/output 11..13."""
    if recurrence_r < 1 or recurrence_r > 8:
        raise ValueError(f"recurrence_r out of range 1..8: {recurrence_r}")
    sched = (0,) + tuple(range(1, 11)) * int(recurrence_r) + (11, 12, 13)
    if recurrence_r == 2:
        assert sched == ALEPH_SCHEDULE_R2
    return sched


def make_prompt_only_mask(seq_len: int, decision_pos: int, *, batch_size: int = 1, device: torch.device | str = "cpu") -> torch.Tensor:
    """Boolean `(B, T)` mask strictly True ONLY for prompt tokens `0..decision_pos` (inclusive)."""
    if decision_pos < 0 or decision_pos >= seq_len:
        raise ValueError(f"decision_pos {decision_pos} out of range [0, {seq_len - 1}]")
    m = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
    m[:, : decision_pos + 1] = True
    return m


class RLTAuxHead(nn.Module):
    """Detachable FP32 visit-local auxiliary classifier for checkable intermediate task-state labels.

    Attached strictly during training at `(physical_block, visit)` on the prompt-only decision token.
    Never invoked or fed labels at evaluation/inference.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        *,
        physical_block: int = 10,
        visit: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.physical_block = int(physical_block)
        self.visit = int(visit)
        self.norm_weight = nn.Parameter(torch.ones(hidden_dim, dtype=torch.float32, device=device))
        self.proj = nn.Linear(hidden_dim, num_classes, bias=True, device=device, dtype=torch.float32)

    def forward(self, h_token: torch.Tensor) -> torch.Tensor:
        hn = _rms_norm(h_token.float(), self.norm_weight, eps=1e-6)
        return self.proj(hn)

    def gpu_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters()) + sum(b.numel() * b.element_size() for b in self.buffers())

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def forward_tied_schedule(
    model: TiedAlephModel,
    input_ids: torch.Tensor,
    *,
    recurrence_r: int = 2,
    bpd: FloodgatesBPDController | None = None,
    rlt_head: RLTAuxHead | None = None,
    fuse_cache: Fuse13CastCache | None = None,
    decision_pos: int | None = None,
    target_sign: float = 0.0,
    eligibility_mask: torch.Tensor | None = None,
    capture_sites: Sequence[tuple[int, int]] | None = None,
    direct_write: VisitWrite | None = None,
    stop_after_sites: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Run native tied Aleph under `schedule(recurrence_r, 1)` with independent 04F BPD & RLT hooks.

    Supports:
      - `direct_write`: exact inference-time 04F write (used for `no_write`, `targeted_v1`,
        `sham_v1`, `late_visit_v2` two-pass frozen-model interventions).
      - `bpd`: training-time `FloodgatesBPDController` (separate switch).
      - `rlt_head`: training-time detachable visit-local auxiliary head (separate switch; returns
        `rlt_logits` in `info`, never feeds labels into the forward pass).
      - `capture_sites`: read-only capture of `h[0, decision_pos, :]` FP32 vectors at `(blk, vis)`.
    """
    sched = make_aleph_schedule(recurrence_r)
    b, s = input_ids.shape
    pos_ids = torch.arange(s, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
    cos = model.cos_table[pos_ids].unsqueeze(1)
    sin = model.sin_table[pos_ids].unsqueeze(1)
    x = F.embedding(input_ids, model.embed)

    want_sites = set(capture_sites or ())
    captured: dict[tuple[int, int], torch.Tensor] = {}
    write_receipts: list[dict[str, Any]] = []
    rlt_logits: torch.Tensor | None = None
    visit_counts: dict[int, int] = {}
    max_site_idx = -1
    if stop_after_sites and want_sites and bpd is None and direct_write is None and rlt_head is None:
        tmp_vc: dict[int, int] = {}
        remaining = set(want_sites)
        for slot, blk_idx in enumerate(sched):
            v = tmp_vc.get(blk_idx, 0) + 1
            tmp_vc[blk_idx] = v
            if (blk_idx, v) in remaining:
                remaining.discard((blk_idx, v))
                max_site_idx = slot
        if remaining:
            raise ValueError(f"requested capture_sites missing from r={recurrence_r} schedule: {sorted(remaining)}")

    for slot, blk_idx in enumerate(sched):
        blk = model.blocks[blk_idx]
        sl = model._slot_loras(slot)
        if model.grad_checkpoint and x.requires_grad:
            x = torch.utils.checkpoint.checkpoint(
                lambda inp, _blk=blk, _sl=sl: _blk(inp, cos, sin, fuse_cache=fuse_cache, slot_loras=_sl, eps=model.norm_eps),
                x,
                use_reentrant=False,
            )
        else:
            x = blk(x, cos, sin, fuse_cache=fuse_cache, slot_loras=sl, eps=model.norm_eps)
        vis = visit_counts.get(blk_idx, 0) + 1
        visit_counts[blk_idx] = vis

        if (blk_idx, vis) in want_sites and decision_pos is not None:
            captured[(blk_idx, vis)] = x[:, int(decision_pos), :].detach().float().clone()

        if rlt_head is not None and blk_idx == rlt_head.physical_block and vis == rlt_head.visit:
            if decision_pos is None:
                raise ValueError("decision_pos required when rlt_head is attached")
            rlt_logits = rlt_head(x[:, int(decision_pos), :])

        if direct_write is not None and blk_idx == direct_write.physical_block and vis == direct_write.visit:
            x, wrec = apply_04f_visit_write(x, direct_write, eligibility_mask)
            wrec["prompt_only_mask_enforced"] = (eligibility_mask is not None)
            write_receipts.append(wrec)
        elif bpd is not None:
            x, wrec = bpd.apply_at_visit(
                x, blk_idx, vis,
                decision_pos=decision_pos,
                target_sign=target_sign,
                eligibility_mask=eligibility_mask,
            )
            if wrec.get("applied"):
                wrec["prompt_only_mask_enforced"] = (eligibility_mask is not None)
                write_receipts.append(wrec)

        if max_site_idx >= 0 and slot == max_site_idx:
            return None, {
                "executed_visits": slot + 1,
                "recurrence_r": recurrence_r,
                "captured": captured,
                "write_receipts": write_receipts,
                "rlt_logits": rlt_logits,
            }

    h = _rms_norm(x, model.norm, model.norm_eps)
    logits = fuse_cache.linear(h, model.embed) if fuse_cache is not None else F.linear(h, model.embed)
    return logits, {
        "executed_visits": len(sched),
        "recurrence_r": recurrence_r,
        "captured": captured,
        "write_receipts": write_receipts,
        "rlt_logits": rlt_logits,
    }


def score_constrained_candidates_loss(
    model: TiedAlephModel,
    tok: Any,
    prompt_ids: Sequence[int],
    candidates: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    recurrence_r: int = 2,
    direct_write: VisitWrite | None = None,
    eligibility_mask: torch.Tensor | None = None,
    gold_idx: int | None = None,
) -> dict[str, Any]:
    """Score exact constrained JSON schema candidates under identical KV-free forward passes.

    Computes exact sum log-prob of every legal schema completion string (plus exact token length
    normalization diagnostic) — guarantees 100% identical schema validity across every arm.
    """
    dpos = len(prompt_ids) - 1
    p_len = len(prompt_ids)
    end_suffix = "<|im_end|>"
    scores: list[float] = []
    mean_scores: list[float] = []
    write_receipts: list[dict[str, Any]] = []

    with torch.no_grad():
        for i, cand in enumerate(candidates):
            c_str = json.dumps(cand, separators=(",", ":"), ensure_ascii=True) + end_suffix
            c_ids = tok.encode(c_str, add_special_tokens=False)
            full_ids = list(prompt_ids) + c_ids
            t_in = torch.tensor([full_ids], dtype=torch.long, device=device)
            em = eligibility_mask
            if em is None and direct_write is not None:
                em = make_prompt_only_mask(len(full_ids), dpos, batch_size=1, device=device)
            elif em is not None and em.shape[1] != len(full_ids):
                em = make_prompt_only_mask(len(full_ids), dpos, batch_size=1, device=device)
            logits, info = forward_tied_schedule(
                model,
                t_in,
                recurrence_r=recurrence_r,
                direct_write=direct_write,
                decision_pos=dpos,
                eligibility_mask=em,
            )
            assert logits is not None
            if i == 0:
                write_receipts = info["write_receipts"]
            # Score strictly the completion tokens starting at predicting full_ids[p_len] from logits[p_len - 1]
            pred_logits = logits[0, p_len - 1 : len(full_ids) - 1, :].float()
            targets = t_in[0, p_len:]
            log_probs = F.log_softmax(pred_logits, dim=-1)
            tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            s_lp = float(tok_lp.sum().item())
            scores.append(s_lp)
            mean_scores.append(s_lp / float(max(len(c_ids), 1)))

    pred_idx = int(max(range(len(scores)), key=lambda j: scores[j]))
    out: dict[str, Any] = {
        "pred_idx": pred_idx,
        "pred_obj": candidates[pred_idx],
        "sum_log_probs": [round(x, 5) for x in scores],
        "mean_log_probs": [round(x, 5) for x in mean_scores],
        "write_receipts": write_receipts,
        "schema_valid": True,
        "executed_visits": len(make_aleph_schedule(recurrence_r)),
    }
    if gold_idx is not None:
        best_other = max((scores[j] for j in range(len(scores)) if j != gold_idx), default=scores[gold_idx])
        out["gold_idx"] = int(gold_idx)
        out["gold_log_prob"] = round(scores[gold_idx], 5)
        out["gold_margin"] = round(scores[gold_idx] - best_other, 5)
        out["exact"] = (pred_idx == int(gold_idx))
    return out


def compute_weight_movement(ref_state: dict[str, torch.Tensor], model: nn.Module) -> dict[str, Any]:
    """Measure genuine BF16 parameter movement (catches AdamW BF16 rounding stalls)."""
    changed = 0
    total = 0
    sq_delta = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad or name not in ref_state:
            continue
        r = ref_state[name].to(device=p.device, dtype=torch.float32)
        d = p.detach().float() - r
        changed += int((d != 0).sum().item())
        total += int(d.numel())
        sq_delta += float(d.square().sum().item())
    return {
        "changed_params": changed,
        "total_trainable_params": total,
        "frac_params_changed": round(changed / float(max(total, 1)), 6),
        "param_l2_delta": round(math.sqrt(sq_delta), 6),
    }


def _sha256_streaming(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def save_bpd_rlt_checkpoint(
    ckpt_dir: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    global_step: int,
    supervised_tokens: int,
    data_cursor: int,
    config_sha256: str,
    bpd_controller: FloodgatesBPDController | None = None,
    rlt_head: RLTAuxHead | None = None,
    include_optimizer: bool = True,
) -> str:
    """Atomic checkpoint storing weights, optional optimizer, scheduler, RNG, cursor, BPD, and RLT state."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "schema": "distillfall.bpd_rlt_checkpoint.v1",
        "global_step": int(global_step),
        "supervised_tokens": int(supervised_tokens),
        "data_cursor": int(data_cursor),
        "config_sha256": config_sha256,
        "include_optimizer": bool(include_optimizer),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict() if include_optimizer else None,
        "scheduler_state": scheduler.state_dict() if (include_optimizer and scheduler is not None) else None,
        "bpd_state": {k: v.detach().cpu() for k, v in bpd_controller.state_dict().items()} if bpd_controller is not None else None,
        "rlt_state": {k: v.detach().cpu() for k, v in rlt_head.state_dict().items()} if rlt_head is not None else None,
        "rng_python": random.getstate(),
        "rng_torch_cpu": torch.random.get_rng_state(),
        "rng_torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    target = ckpt_dir / f"step_{global_step:06d}.pt"
    pending = ckpt_dir / f"step_{global_step:06d}.pt.pending"
    try:
        with pending.open("wb") as fh:
            torch.save(state, fh)
            fh.flush()
        for attempt in range(10):
            try:
                os.replace(pending, target)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.3)
    except Exception:
        if pending.exists():
            try:
                pending.unlink()
            except OSError:
                pass
        raise
    del state
    h = _sha256_streaming(target)
    (ckpt_dir / "latest.json").write_text(json.dumps({
        "latest_file": target.name,
        "sha256": h,
        "global_step": int(global_step),
        "supervised_tokens": int(supervised_tokens),
        "data_cursor": int(data_cursor),
        "config_sha256": config_sha256,
        "include_optimizer": bool(include_optimizer),
    }, indent=2) + "\n", encoding="utf-8")
    return h


def load_bpd_rlt_checkpoint(
    ckpt_path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    bpd_controller: FloodgatesBPDController | None = None,
    rlt_head: RLTAuxHead | None = None,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if expected_config_sha256 is not None and state.get("config_sha256") != expected_config_sha256:
        raise ValueError(f"checkpoint config_sha256 mismatch: {state.get('config_sha256')} != {expected_config_sha256}")
    model.load_state_dict(state["model_state"])
    if optimizer is not None and state.get("optimizer_state") is not None:
        optimizer.load_state_dict(state["optimizer_state"])
    if scheduler is not None and state.get("scheduler_state") is not None:
        scheduler.load_state_dict(state["scheduler_state"])
    if bpd_controller is not None and state.get("bpd_state") is not None:
        bpd_controller.load_state_dict(state["bpd_state"])
    if rlt_head is not None and state.get("rlt_state") is not None:
        rlt_head.load_state_dict(state["rlt_state"])
    random.setstate(state["rng_python"])
    torch.random.set_rng_state(state["rng_torch_cpu"])
    if torch.cuda.is_available() and state.get("rng_torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["rng_torch_cuda"])
    return {
        "global_step": int(state["global_step"]),
        "supervised_tokens": int(state["supervised_tokens"]),
        "data_cursor": int(state["data_cursor"]),
        "config_sha256": state["config_sha256"],
    }


def load_real_aleph_tied_bf16(device: torch.device, *, max_seq_len: int = 2048, ckpt_path: Path = ALEPH_BASE_BF16) -> TiedAlephModel:
    """Load native 14->24 tied Aleph-A-1B BF16 weights directly (999.4M trainable params, no LoRA)."""
    from safetensors.torch import load_file

    sd = load_file(str(ckpt_path), device="cpu")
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


def probe_bpd_rlt_vram(
    *,
    seq_len: int = 1024,
    bpd_mode: str = "off",
    rlt_enabled: bool = False,
) -> dict[str, Any]:
    """Measure peak VRAM across load / fwd / bwd / opt_step / save / resume for `full_tied_bf16`."""
    if not torch.cuda.is_available():
        return {"status": "skipped_no_cuda", "bpd_mode": bpd_mode, "rlt_enabled": rlt_enabled}
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    stages: dict[str, Any] = {}
    try:
        model = load_real_aleph_tied_bf16(dev, max_seq_len=max(seq_len, 2048))
        bpd = FloodgatesBPDController(2048, physical_block=5, visits=(1,), device=dev, mode=bpd_mode, epsilon=0.05, baseline_scale=100.0)
        vt = torch.randn(2048, device=dev)
        vs, _ = sample_rms_matched_orthogonal_sham(torch.randn(16, 2048, device=dev), vt, seed=20261221)
        bpd.set_directions(vt, vs)
        rlt = RLTAuxHead(2048, 5, physical_block=10, visit=1, device=dev) if rlt_enabled else None

        params = [p for p in model.parameters() if p.requires_grad]
        if rlt is not None:
            params.extend(list(rlt.parameters()))
        opt = torch.optim.AdamW(params, lr=1e-4)
        stages["after_load"] = snapshot_vram_stage(dev)

        dpos = seq_len - 16
        toks = torch.randint(16, 1000, (1, seq_len), device=dev)
        em = make_prompt_only_mask(seq_len, dpos, batch_size=1, device=dev)
        logits, info = forward_tied_schedule(
            model, toks, recurrence_r=2, bpd=bpd, rlt_head=rlt,
            decision_pos=dpos, target_sign=1.0, eligibility_mask=em,
        )
        assert logits is not None
        ce = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), toks[:, 1:].reshape(-1))
        loss = ce
        if bpd_mode != "off":
            loss = loss + 0.1 * bpd.contrastive_loss(1.0)
        if rlt is not None and info["rlt_logits"] is not None:
            y_rlt = torch.tensor([1], dtype=torch.long, device=dev)
            loss = loss + 0.5 * F.cross_entropy(info["rlt_logits"], y_rlt)
        stages["after_forward"] = snapshot_vram_stage(dev)
        loss.backward()
        stages["after_backward"] = snapshot_vram_stage(dev)
        opt.step()
        stages["after_optimizer_step"] = snapshot_vram_stage(dev)

        ckpt_save_mode = "full_with_optimizer"
        free_gib = shutil.disk_usage(tempfile.gettempdir()).free / (1024.0 ** 3)
        inc_opt = free_gib >= 8.0
        if not inc_opt:
            ckpt_save_mode = f"model_weights_only_disk_roundtrip (low_disk_free_gib={free_gib:.2f}<8.0)"
        with tempfile.TemporaryDirectory(prefix="df-bpdrlt-vram-") as td:
            ckpt_dir = Path(td)
            save_bpd_rlt_checkpoint(
                ckpt_dir, model=model, optimizer=opt, scheduler=None,
                global_step=1, supervised_tokens=seq_len - 1, data_cursor=1,
                config_sha256="vram-receipt", bpd_controller=bpd, rlt_head=rlt,
                include_optimizer=inc_opt,
            )
            stages["after_save"] = snapshot_vram_stage(dev)
            load_bpd_rlt_checkpoint(
                ckpt_dir / "step_000001.pt", model=model, optimizer=(opt if inc_opt else None),
                bpd_controller=bpd, rlt_head=rlt, expected_config_sha256="vram-receipt",
            )
            stages["after_resume"] = snapshot_vram_stage(dev)

        peak_res = max(v.get("peak_reserved_mib", 0.0) for v in stages.values())
        peak_alloc = max(v.get("peak_alloc_mib", 0.0) for v in stages.values())
        peak_nvml = max(v.get("nvml_used_mib", 0.0) for v in stages.values())
        return {
            "status": "ok",
            "train_mode": "full_tied_bf16",
            "optimizer_state_dtype": "bfloat16",
            "master_weights": "none",
            "quantization": "NONE",
            "cpu_offload": "NONE",
            "adapter_substitution": "NONE",
            "fuse_enabled": False,
            "checkpoint_save_mode": ckpt_save_mode,
            "temp_free_gib_before_save": round(free_gib, 2),
            "seq_len": seq_len,
            "bpd_mode": bpd_mode,
            "rlt_enabled": rlt_enabled,
            "trainable_params": sum(p.numel() for p in params),
            "bpd_gpu_buffer_bytes": bpd.gpu_buffer_bytes(),
            "rlt_gpu_bytes": rlt.gpu_bytes() if rlt is not None else 0,
            "rlt_fp32_params": rlt.param_count() if rlt is not None else 0,
            "peak_alloc_mib": peak_alloc,
            "peak_reserved_mib": peak_res,
            "peak_nvml_mib": peak_nvml,
            "fits_16gib_physical": (peak_res < 15500.0 and peak_nvml < 15800.0),
            "stages": stages,
        }
    except Exception as exc:
        return {
            "status": "oom_or_error",
            "bpd_mode": bpd_mode,
            "rlt_enabled": rlt_enabled,
            "error_type": type(exc).__name__,
            "error": str(exc)[:400],
            "at_error": snapshot_vram_stage(dev),
            "no_silent_substitution": True,
        }
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_bpd_rlt_resume_parity_cpu(*, total_steps: int = 6, split_step: int = 3, seed: int = 20261221) -> dict[str, Any]:
    """Exact zero-diff CPU checkpoint/resume parity WITH both BPD controller and RLT aux head active."""
    def _exec(resume_from: Path | None, stop_at: int | None) -> tuple[TiedAlephModel, RLTAuxHead, list[float], int, int]:
        torch.manual_seed(seed)
        random.seed(seed)
        model = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32)
        bpd = FloodgatesBPDController(32, physical_block=5, visits=(1,), device=torch.device("cpu"), mode="targeted", epsilon=0.05)
        bpd.set_directions(torch.ones(32), torch.linspace(-1, 1, 32))
        rlt = RLTAuxHead(32, 5, physical_block=10, visit=1, device="cpu")
        opt = torch.optim.AdamW(list(model.parameters()) + list(rlt.parameters()), lr=2e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.9)
        data = [
            (torch.randint(0, 64, (1, 14), generator=torch.Generator().manual_seed(seed + i)), 1.0 if i % 2 == 0 else -1.0, i % 5)
            for i in range(total_steps)
        ]
        start_step = cursor = sup = 0
        if resume_from is not None:
            meta = load_bpd_rlt_checkpoint(
                resume_from, model=model, optimizer=opt, scheduler=sched,
                bpd_controller=bpd, rlt_head=rlt, expected_config_sha256="bpd-rlt-parity",
            )
            start_step, cursor, sup = meta["global_step"], meta["data_cursor"], meta["supervised_tokens"]
        losses: list[float] = []
        for _ in range(start_step, total_steps if stop_at is None else stop_at):
            toks, sgn, y_r = data[cursor % len(data)]
            cursor += 1
            em = make_prompt_only_mask(toks.size(1), 9, batch_size=1)
            opt.zero_grad(set_to_none=True)
            lg, info = forward_tied_schedule(
                model, toks, recurrence_r=2, bpd=bpd, rlt_head=rlt,
                decision_pos=9, target_sign=sgn, eligibility_mask=em,
            )
            assert lg is not None and info["rlt_logits"] is not None
            ce = F.cross_entropy(lg[:, :-1, :].reshape(-1, 64), toks[:, 1:].reshape(-1))
            bl = bpd.contrastive_loss(sgn)
            rl = F.cross_entropy(info["rlt_logits"], torch.tensor([y_r], dtype=torch.long))
            loss = ce + 0.1 * bl + 0.5 * rl
            loss.backward()
            opt.step()
            sched.step()
            sup += toks.size(1) - 1
            losses.append(float(loss.item()))
        return model, rlt, losses, cursor, sup

    ref_m, ref_r, ref_l, ref_c, ref_t = _exec(None, None)
    with tempfile.TemporaryDirectory(prefix="df-bpdrlt-parity-") as td:
        cd = Path(td)
        torch.manual_seed(seed)
        random.seed(seed)
        m1 = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32)
        b1 = FloodgatesBPDController(32, physical_block=5, visits=(1,), device=torch.device("cpu"), mode="targeted", epsilon=0.05)
        b1.set_directions(torch.ones(32), torch.linspace(-1, 1, 32))
        r1 = RLTAuxHead(32, 5, physical_block=10, visit=1, device="cpu")
        o1 = torch.optim.AdamW(list(m1.parameters()) + list(r1.parameters()), lr=2e-3)
        s1 = torch.optim.lr_scheduler.StepLR(o1, step_size=2, gamma=0.9)
        data = [
            (torch.randint(0, 64, (1, 14), generator=torch.Generator().manual_seed(seed + i)), 1.0 if i % 2 == 0 else -1.0, i % 5)
            for i in range(total_steps)
        ]
        l1: list[float] = []
        sup1 = 0
        for step in range(split_step):
            toks, sgn, y_r = data[step]
            em = make_prompt_only_mask(toks.size(1), 9, batch_size=1)
            o1.zero_grad(set_to_none=True)
            lg, info = forward_tied_schedule(
                m1, toks, recurrence_r=2, bpd=b1, rlt_head=r1,
                decision_pos=9, target_sign=sgn, eligibility_mask=em,
            )
            assert lg is not None and info["rlt_logits"] is not None
            loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, 64), toks[:, 1:].reshape(-1)) + 0.1 * b1.contrastive_loss(sgn) + 0.5 * F.cross_entropy(info["rlt_logits"], torch.tensor([y_r], dtype=torch.long))
            loss.backward()
            o1.step()
            s1.step()
            sup1 += toks.size(1) - 1
            l1.append(float(loss.item()))
        sha = save_bpd_rlt_checkpoint(
            cd, model=m1, optimizer=o1, scheduler=s1,
            global_step=split_step, supervised_tokens=sup1, data_cursor=split_step,
            config_sha256="bpd-rlt-parity", bpd_controller=b1, rlt_head=r1,
        )
        res_m, res_r, l2, res_c, res_t = _exec(cd / f"step_{split_step:06d}.pt", None)

    res_l = l1 + l2
    max_loss_diff = max(abs(a - b) for a, b in zip(ref_l, res_l))
    max_param_diff = max(float((a.detach() - b.detach()).abs().max().item()) for a, b in zip(ref_m.parameters(), res_m.parameters()))
    max_rlt_diff = max(float((a.detach() - b.detach()).abs().max().item()) for a, b in zip(ref_r.parameters(), res_r.parameters()))
    passed = (max_loss_diff == 0.0 and max_param_diff == 0.0 and max_rlt_diff == 0.0 and ref_c == res_c and ref_t == res_t)
    return {
        "schema": "distillfall.bpd_rlt_resume_parity.v1",
        "checkpoint_sha256": sha,
        "max_loss_abs_diff": max_loss_diff,
        "max_param_abs_diff": max_param_diff,
        "max_rlt_param_abs_diff": max_rlt_diff,
        "cursor_match": (ref_c == res_c),
        "supervised_tokens_match": (ref_t == res_t),
        "passed": bool(passed),
    }


def evaluate_bpd_gate(
    *,
    sa_targeted_repairs: int,
    sa_targeted_corruptions: int,
    sa_sham_repairs: int,
    sa_sham_corruptions: int,
    sa_late_repairs: int,
    sa_late_corruptions: int,
    unrelated_clean_delta_pp: float,
    min_net_repairs: int = 2,
    max_clean_regression_pp: float = 2.5,
) -> dict[str, Any]:
    """Gate `G_BPD`: require real repairs beyond BOTH sham and late-visit control (never margins!)."""
    t_net = sa_targeted_repairs - sa_targeted_corruptions
    s_net = sa_sham_repairs - sa_sham_corruptions
    l_net = sa_late_repairs - sa_late_corruptions
    reasons: list[str] = []
    if t_net < min_net_repairs:
        reasons.append(f"targeted_net_repairs={t_net}<{min_net_repairs}")
    if t_net <= s_net:
        reasons.append(f"targeted_net_does_not_beat_sham:{t_net}<={s_net}")
    if t_net <= l_net:
        reasons.append(f"targeted_net_does_not_beat_late_visit:{t_net}<={l_net}")
    if unrelated_clean_delta_pp < -abs(max_clean_regression_pp):
        reasons.append(f"unrelated_clean_regression={unrelated_clean_delta_pp:.2f}pp<-{max_clean_regression_pp:.2f}pp")
    return {
        "passed": (not reasons),
        "targeted_net": t_net,
        "sham_net": s_net,
        "late_visit_net": l_net,
        "unrelated_clean_delta_pp": round(unrelated_clean_delta_pp, 2),
        "reasons": reasons if reasons else ["all_g_bpd_checks_passed"],
    }


def evaluate_rlt_gate(
    *,
    verified_vs_off: dict[str, Any],
    verified_vs_shuffled: dict[str, Any],
    fresh240_delta_pp: float,
    r3_delta_pp: float,
    min_gain_pp: float = 3.0,
    min_net_wins: int = 2,
    max_retention_regression_pp: float = 2.5,
) -> dict[str, Any]:
    """Gate `G_RLT`: require verified visit-local feedback to beat terminal-only AND family+visit shuffled."""
    d_off = float(verified_vs_off.get("delta_pp", 0.0))
    nw_off = int(verified_vs_off.get("net_wins", 0))
    d_sh = float(verified_vs_shuffled.get("delta_pp", 0.0))
    nw_sh = int(verified_vs_shuffled.get("net_wins", 0))
    reasons: list[str] = []
    if d_off < min_gain_pp or nw_off < min_net_wins:
        reasons.append(f"vs_off_failed:delta={d_off:.2f}pp,net_wins={nw_off}")
    if d_sh <= 0.0 or nw_sh < min_net_wins:
        reasons.append(f"vs_shuffled_failed:delta={d_sh:.2f}pp,net_wins={nw_sh}")
    if fresh240_delta_pp < -abs(max_retention_regression_pp):
        reasons.append(f"fresh240_retention_regression={fresh240_delta_pp:.2f}pp")
    if r3_delta_pp < -abs(max_retention_regression_pp):
        reasons.append(f"r3_retention_regression={r3_delta_pp:.2f}pp")
    return {
        "passed": (not reasons),
        "delta_vs_off_pp": round(d_off, 2),
        "net_wins_vs_off": nw_off,
        "delta_vs_shuffled_pp": round(d_sh, 2),
        "net_wins_vs_shuffled": nw_sh,
        "fresh240_delta_pp": round(fresh240_delta_pp, 2),
        "r3_delta_pp": round(r3_delta_pp, 2),
        "reasons": reasons if reasons else ["all_g_rlt_checks_passed"],
    }
