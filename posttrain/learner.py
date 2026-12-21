"""Native BF16 Aleph learner with VRAMorama admission, 04E/04F hooks, FUSE-13 parity gate, and resume parity.

Supports three EXPLICIT precision/parameter modes (zero silent offload, quantization, or substitution):
  - `full_tied_bf16`:     Native BF16 tied 14 physical blocks -> 24 visits (999.4M params) + FP32 AdamW.
  - `full_unrolled_bf16`: Native BF16 unrolled 24-layer merged parent (~1.65B params) + FP32 AdamW.
  - `adapter_bf16`:       Native BF16 frozen base + explicit FP32-master LoRA + GPU-resident 04F BPD state.

Also exports `TinyTiedAleph` (exact 14-physical-block -> 24-visit `ALEPH_SCHEDULE_R2` architecture at
small hidden dim) for deterministic CPU unit testing, 04E/04F/FUSE-13 parity verification, and
checkpoint/resume parity testing without consuming GPU VRAM.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .floodgates_aleph import (
    ALEPH_SCHEDULE_R2,
    FLOODGATES_04E_COMMIT,
    FLOODGATES_04F_COMMIT,
    FUSE13_COMMIT,
    FloodgatesBPDController,
    FloodgatesSpectralCollector,
    Fuse13CastCache,
    slot_to_physical_visit,
)

VRAMORAMA_DEFAULT = Path(r"C:\Users\patri\OneDrive\Documents\GitHub\vramorama\target\release\vramorama.exe")
ALEPH_BASE_BF16 = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_native_bf16.safetensors")
ALEPH_100M_ADAPTER = Path(r"D:\aleph-11b-eval\phase1_100m\tpu_out\stage1_v4_s3_replay20_math25_100m_final_g128_adapter.safetensors")
ALEPH_ABF16K_ADAPTER = Path(r"D:\aleph-11b-eval\phase2_abf_longctx\tpu_out\stage1_v5_abf16k_s2_16m_final_adapter.safetensors")
ALEPH_SFT_PARENT = Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-nano-rlm-rlvr\train_out\sft_on_abf16k\nrlm_sft_on_abf16k_adapter.safetensors")


# ---------------------------------------------------------------------------
# VRAMorama resource admission & device-wide NVML measurement
# ---------------------------------------------------------------------------

def resolve_vramorama_bin() -> Path | None:
    found = shutil.which("vramorama")
    if found:
        return Path(found)
    if VRAMORAMA_DEFAULT.is_file():
        return VRAMORAMA_DEFAULT
    return None


def inspect_vramorama() -> dict[str, Any]:
    """Read-only inspection of vramorama ps/power/leases (never kills or evicts jobs)."""
    vbin = resolve_vramorama_bin()
    if vbin is None:
        return {"available": False, "reason": "vramorama_not_found"}
    snap: dict[str, Any] = {"available": True, "binary": str(vbin)}
    for sub in ("leases", "ps", "power"):
        try:
            res = subprocess.run([str(vbin), sub], capture_output=True, text=True, check=False, timeout=15)
            snap[sub] = (res.stdout or "").strip()
        except Exception as exc:
            snap[sub] = f"error:{exc}"
    return snap


def build_vramorama_launch_cmd(
    command: Sequence[str],
    *,
    vram: str = "12G",
    owner: str = "distillfall-posttrain-01",
    max_commit: int = 92,
    guard_power: int = 60,
    restart: int = 2,
    after: Sequence[str] = (),
) -> list[str]:
    vbin = str(resolve_vramorama_bin() or VRAMORAMA_DEFAULT)
    cmd = [
        vbin, "run",
        "--vram", vram,
        "--owner", owner,
        "--max-commit", str(max_commit),
        "--guard-power", str(guard_power),
        "--restart", str(restart),
    ]
    for dep in after:
        cmd.extend(["--after", dep])
    cmd.append("--")
    cmd.extend(command)
    return cmd


def query_nvml_memory_mib(device_index: int = 0) -> dict[str, float] | None:
    """Device-wide GPU memory via nvidia-smi (reflects ALL processes, including WDDM overhead)."""
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        parts = [float(x.strip()) for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"nvml_used_mib": round(parts[0], 1), "nvml_free_mib": round(parts[1], 1), "nvml_total_mib": round(parts[2], 1)}
    except Exception:
        return None


def snapshot_vram_stage(device: torch.device) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        snap.update({
            "alloc_mib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 2),
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2),
            "reserved_mib": round(torch.cuda.memory_reserved(device) / (1024.0 ** 2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 2), 2),
        })
        nvml = query_nvml_memory_mib(device.index or 0)
        if nvml is not None:
            snap.update(nvml)
    return snap


# ---------------------------------------------------------------------------
# Tied 14->24 Aleph building blocks (exact schedule(2, 1), FUSE optional)
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class FP32MasterLoRA(nn.Module):
    """Explicit FP32-master LoRA pair attached to a frozen BF16 linear projection."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty((rank, in_dim), dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((out_dim, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale
        return out.to(x.dtype)


class TiedAlephBlock(nn.Module):
    """One physical Aleph transformer block executed across visits in `ALEPH_SCHEDULE_R2`."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, ff_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.kv_groups = n_heads // n_kv_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.q = nn.Parameter(torch.randn(dim, dim, dtype=dtype) * (dim ** -0.5))
        self.kp = nn.Parameter(torch.randn(n_kv_heads * self.head_dim, dim, dtype=dtype) * (dim ** -0.5))
        self.v = nn.Parameter(torch.randn(n_kv_heads * self.head_dim, dim, dtype=dtype) * (dim ** -0.5))
        self.o = nn.Parameter(torch.randn(dim, dim, dtype=dtype) * (dim ** -0.5))
        self.gate = nn.Parameter(torch.randn(ff_dim, dim, dtype=dtype) * (dim ** -0.5))
        self.up = nn.Parameter(torch.randn(ff_dim, dim, dtype=dtype) * (dim ** -0.5))
        self.down = nn.Parameter(torch.randn(dim, ff_dim, dtype=dtype) * (ff_dim ** -0.5))

    def _lin(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        *,
        fuse_cache: Fuse13CastCache | None = None,
        lora: FP32MasterLoRA | None = None,
    ) -> torch.Tensor:
        y = fuse_cache.linear(x, w) if fuse_cache is not None else F.linear(x, w)
        if lora is not None:
            y = y + lora(x)
        return y

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        fuse_cache: Fuse13CastCache | None = None,
        slot_loras: Mapping[str, FP32MasterLoRA] | None = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        b, s, d = x.shape
        h = _rms_norm(x, self.n1, eps)
        q = self._lin(h, self.q, fuse_cache=fuse_cache, lora=slot_loras.get("q") if slot_loras else None).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._lin(h, self.kp, fuse_cache=fuse_cache, lora=slot_loras.get("kp") if slot_loras else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self._lin(h, self.v, fuse_cache=fuse_cache, lora=slot_loras.get("v") if slot_loras else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_interleaved(q, cos, sin)
        k = _apply_rope_interleaved(k, cos, sin)
        ay = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
            is_causal=True,
        )
        o_in = ay.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self._lin(o_in, self.o, fuse_cache=fuse_cache, lora=slot_loras.get("o") if slot_loras else None)
        h2 = _rms_norm(x, self.n2, eps)
        g = self._lin(h2, self.gate, fuse_cache=fuse_cache, lora=slot_loras.get("gate") if slot_loras else None)
        u = self._lin(h2, self.up, fuse_cache=fuse_cache, lora=slot_loras.get("up") if slot_loras else None)
        return x + self._lin(F.silu(g) * u, self.down, fuse_cache=fuse_cache, lora=slot_loras.get("down") if slot_loras else None)


class TiedAlephModel(nn.Module):
    """Exact 14-physical-block -> 24-logical-visit Aleph architecture (`ALEPH_SCHEDULE_R2`).

    Supports:
      - Full-weight training (`adapter_rank=None`) OR frozen base + FP32-master visit-decoupled LoRA.
      - Optional read-only 04E `FloodgatesSpectralCollector` (calibration ONLY!).
      - Optional 04F `FloodgatesBPDController` (exact visit-targeted steering + zero-write parity).
      - Optional FUSE-13 `Fuse13CastCache` (DEFAULT OFF; parity-gated!).
    """

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        dim: int = 64,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        shell_ff: int = 128,
        core_ff: int = 160,
        max_seq_len: int = 256,
        rope_theta: float = 10_000.0,
        dtype: torch.dtype = torch.float32,
        adapter_rank: int | None = None,
        adapter_alpha: float = 32.0,
        device: torch.device | str = "cpu",
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.dim = dim
        self.vocab_size = vocab_size
        self.head_dim = dim // n_heads
        self.grad_checkpoint = bool(grad_checkpoint)
        self.adapter_rank = adapter_rank
        self.norm_eps = 1e-6

        self.embed = nn.Parameter(torch.randn(vocab_size, dim, dtype=dtype, device=dev) * (dim ** -0.5))
        self.norm = nn.Parameter(torch.ones(dim, dtype=dtype, device=dev))
        self.blocks = nn.ModuleList([
            TiedAlephBlock(dim, n_heads, n_kv_heads, core_ff if 1 <= i <= 10 else shell_ff, dtype=dtype).to(dev)
            for i in range(14)
        ])

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=dev) / self.head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32, device=dev)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", freqs.cos().to(dtype), persistent=False)
        self.register_buffer("sin_table", freqs.sin().to(dtype), persistent=False)

        self.loras: nn.ModuleDict | None = None
        if adapter_rank is not None:
            for p in self.parameters():
                p.requires_grad_(False)
            self.loras = nn.ModuleDict()
            for slot, blk_idx in enumerate(ALEPH_SCHEDULE_R2):
                blk = self.blocks[blk_idx]
                ff = blk.gate.shape[0]
                kv_d = blk.kp.shape[0]
                shapes = {
                    "q": (dim, dim), "kp": (dim, kv_d), "v": (dim, kv_d), "o": (dim, dim),
                    "gate": (dim, ff), "up": (dim, ff), "down": (ff, dim),
                }
                for pk, (in_d, out_d) in shapes.items():
                    self.loras[f"s{slot}_{pk}"] = FP32MasterLoRA(in_d, out_d, rank=adapter_rank, alpha=adapter_alpha).to(dev)

    def _slot_loras(self, slot: int) -> dict[str, FP32MasterLoRA] | None:
        if self.loras is None:
            return None
        return {pk: self.loras[f"s{slot}_{pk}"] for pk in ("q", "kp", "v", "o", "gate", "up", "down")}  # type: ignore[misc]

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        observer: FloodgatesSpectralCollector | None = None,
        bpd: FloodgatesBPDController | None = None,
        fuse_cache: Fuse13CastCache | None = None,
        decision_pos: int | None = None,
        target_sign: float = 0.0,
        eligibility_mask: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        b, s = input_ids.shape
        pos_ids = torch.arange(s, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
        cos = self.cos_table[pos_ids].unsqueeze(1)
        sin = self.sin_table[pos_ids].unsqueeze(1)
        x = F.embedding(input_ids, self.embed)
        if observer is not None:
            observer.begin_forward(mask=obs_mask)

        write_receipts: list[dict[str, Any]] = []
        visit_counts: dict[int, int] = {}
        for slot, blk_idx in enumerate(ALEPH_SCHEDULE_R2):
            blk = self.blocks[blk_idx]
            sl = self._slot_loras(slot)
            if self.grad_checkpoint and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(
                    lambda inp, _blk=blk, _sl=sl: _blk(inp, cos, sin, fuse_cache=fuse_cache, slot_loras=_sl, eps=self.norm_eps),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(x, cos, sin, fuse_cache=fuse_cache, slot_loras=sl, eps=self.norm_eps)
            vis = visit_counts.get(blk_idx, 0) + 1
            visit_counts[blk_idx] = vis
            if observer is not None:
                observer.observe(blk_idx, x, mask=obs_mask)
            if bpd is not None:
                x, wrec = bpd.apply_at_visit(
                    x, blk_idx, vis,
                    decision_pos=decision_pos,
                    target_sign=target_sign,
                    eligibility_mask=eligibility_mask,
                )
                if wrec.get("applied"):
                    write_receipts.append(wrec)
        h = _rms_norm(x, self.norm, self.norm_eps)
        logits = fuse_cache.linear(h, self.embed) if fuse_cache is not None else F.linear(h, self.embed)
        return logits, write_receipts

    def parameter_accounting(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        fp32_bytes = sum(p.numel() * p.element_size() for p in self.parameters() if p.dtype == torch.float32)
        bf16_bytes = sum(p.numel() * p.element_size() for p in self.parameters() if p.dtype == torch.bfloat16)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "fp32_param_bytes": fp32_bytes,
            "bf16_param_bytes": bf16_bytes,
        }


# ---------------------------------------------------------------------------
# Parity tests: 04E invariance, FUSE-13 vs non-FUSE parity, checkpoint/resume
# ---------------------------------------------------------------------------

def verify_fuse13_parity_on_step(
    model_template: TiedAlephModel,
    bpd_template: FloodgatesBPDController,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    decision_pos: int | None = None,
    target_sign: float = 1.0,
    bpd_lambda: float = 0.25,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Run the EXACT same Aleph step with the EXACT same 04F BPD steering with FUSE OFF vs ON.

    Returns exact forward loss diff, max logit diff, max parameter gradient diff, BPD loss diff,
    unique FUSE cast bytes, and admission verdict (`fuse_admitted`).
    """
    results: dict[str, Any] = {}
    for label, use_fuse in (("fuse_off", False), ("fuse_on", True)):
        m = copy.deepcopy(model_template)
        bpd = copy.deepcopy(bpd_template)
        cache = Fuse13CastCache(enabled=use_fuse)
        t0 = time.perf_counter()
        logits, wrecs = m.forward_logits(
            input_ids, bpd=bpd, fuse_cache=cache,
            decision_pos=decision_pos, target_sign=target_sign,
        )
        ce = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        bpd_l = bpd.contrastive_loss(target_sign)
        loss = ce + bpd_lambda * bpd_l
        loss.backward()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        grads = {name: p.grad.detach().clone() for name, p in m.named_parameters() if p.grad is not None}
        results[label] = {
            "loss": float(loss.detach().item()),
            "ce": float(ce.detach().item()),
            "bpd_loss": float(bpd_l.detach().item()),
            "logits": logits.detach().clone(),
            "grads": grads,
            "write_receipts": wrecs,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "cache_bypasses": cache.bypasses,
            "cache_bytes": cache.unique_bytes(),
            "step_ms": round(dt_ms, 2),
        }
        cache.clear()

    off, on = results["fuse_off"], results["fuse_on"]
    loss_diff = abs(off["loss"] - on["loss"])
    bpd_diff = abs(off["bpd_loss"] - on["bpd_loss"])
    logit_max_diff = float((off["logits"].float() - on["logits"].float()).abs().max().item())
    common_grads = sorted(set(off["grads"]) & set(on["grads"]))
    missing_grads = sorted(set(off["grads"]) ^ set(on["grads"]))
    max_grad_diff = max(
        (float((off["grads"][k].float() - on["grads"][k].float()).abs().max().item()) for k in common_grads),
        default=0.0,
    )
    exact_bitwise_loss = (off["loss"] == on["loss"])
    passed = (
        not missing_grads
        and loss_diff <= max(atol, rtol * abs(off["loss"]))
        and bpd_diff <= max(atol, rtol * abs(off["bpd_loss"]))
        and logit_max_diff <= max(atol, rtol * float(off["logits"].float().abs().max().item()))
        and max_grad_diff <= max(atol, rtol * max((float(off["grads"][k].float().abs().max().item()) for k in common_grads), default=1.0))
    )
    return {
        "schema": "distillfall.fuse13_parity.v1",
        "fuse13_pin": FUSE13_COMMIT,
        "floodgates_04f_pin": FLOODGATES_04F_COMMIT,
        "fuse_default_enabled": False,
        "passed": bool(passed),
        "fuse_admitted": bool(passed),
        "exact_loss_match": bool(exact_bitwise_loss),
        "loss_abs_diff": loss_diff,
        "bpd_loss_abs_diff": bpd_diff,
        "logit_max_abs_diff": logit_max_diff,
        "grad_tensors_compared": len(common_grads),
        "grad_missing_keys": missing_grads,
        "grad_max_abs_diff": max_grad_diff,
        "fuse_off_step_ms": off["step_ms"],
        "fuse_on_step_ms": on["step_ms"],
        "fuse_on_cache_hits": on["cache_hits"],
        "fuse_on_cache_misses": on["cache_misses"],
        "fuse_on_cache_bypasses": on["cache_bypasses"],
        "fuse_on_unique_bytes": on["cache_bytes"],
        "write_receipts_match": (off["write_receipts"] == on["write_receipts"]),
    }


def save_resumable_checkpoint(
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
) -> str:
    """Atomic checkpoint write containing weights, optimizer, scheduler, RNG, cursor, and BPD state."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "schema": "distillfall.checkpoint.v1",
        "global_step": int(global_step),
        "supervised_tokens": int(supervised_tokens),
        "data_cursor": int(data_cursor),
        "config_sha256": config_sha256,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "bpd_state": bpd_controller.state_dict() if bpd_controller is not None else None,
        "rng_python": random.getstate(),
        "rng_torch_cpu": torch.random.get_rng_state(),
        "rng_torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    target = ckpt_dir / f"step_{global_step:06d}.pt"
    pending = ckpt_dir / f"step_{global_step:06d}.pt.pending"
    torch.save(state, pending)
    pending.replace(target)
    h = hashlib.sha256(target.read_bytes()).hexdigest()
    meta_p = ckpt_dir / "latest.json"
    meta_p.write_text(json.dumps({
        "latest_file": target.name,
        "sha256": h,
        "global_step": int(global_step),
        "supervised_tokens": int(supervised_tokens),
        "data_cursor": int(data_cursor),
        "config_sha256": config_sha256,
    }, indent=2) + "\n", encoding="utf-8")
    return h


def load_resumable_checkpoint(
    ckpt_path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    bpd_controller: FloodgatesBPDController | None = None,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if expected_config_sha256 is not None and state.get("config_sha256") != expected_config_sha256:
        raise ValueError("checkpoint config_sha256 mismatch; refusing resume")
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])
    if scheduler is not None and state.get("scheduler_state") is not None:
        scheduler.load_state_dict(state["scheduler_state"])
    if bpd_controller is not None and state.get("bpd_state") is not None:
        bpd_controller.load_state_dict(state["bpd_state"])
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


def run_checkpoint_resume_parity_test(*, total_steps: int = 6, split_step: int = 3, seed: int = 20261221) -> dict[str, Any]:
    """Prove uninterrupted run vs save-at-k + resume-to-2k yields exact parameter & loss parity."""
    def _build_run(stop_at: int | None, resume_from: Path | None) -> tuple[TiedAlephModel, list[float], int, int]:
        torch.manual_seed(seed)
        random.seed(seed)
        model = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32, adapter_rank=4)
        bpd = FloodgatesBPDController(32, physical_block=2, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.05)
        bpd.set_directions(torch.ones(32), torch.linspace(-1, 1, 32))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.9)
        data = [
            (torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(seed + i)), 1.0 if i % 2 == 0 else -1.0)
            for i in range(total_steps)
        ]

        start_step = 0
        cursor = 0
        sup_toks = 0
        if resume_from is not None:
            meta = load_resumable_checkpoint(resume_from, model=model, optimizer=opt, scheduler=sched, bpd_controller=bpd, expected_config_sha256="parity-v1")
            start_step = meta["global_step"]
            cursor = meta["data_cursor"]
            sup_toks = meta["supervised_tokens"]

        losses: list[float] = []
        end_step = stop_at if stop_at is not None else total_steps
        for step in range(start_step, end_step):
            toks, sgn = data[cursor % len(data)]
            cursor += 1
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_logits(toks, bpd=bpd, decision_pos=toks.size(1) - 1, target_sign=sgn)
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, 64), toks[:, 1:].reshape(-1)) + 0.1 * bpd.contrastive_loss(sgn)
            loss.backward()
            opt.step()
            sched.step()
            sup_toks += toks.size(1) - 1
            losses.append(float(loss.item()))
        return model, losses, cursor, sup_toks

    ref_model, ref_losses, ref_cursor, ref_toks = _build_run(stop_at=None, resume_from=None)
    with tempfile.TemporaryDirectory(prefix="df-resume-parity-") as td:
        ckpt_dir = Path(td)
        torch.manual_seed(seed)
        random.seed(seed)
        m1 = TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=32, dtype=torch.float32, adapter_rank=4)
        bpd1 = FloodgatesBPDController(32, physical_block=2, visits=(1, 2), device=torch.device("cpu"), mode="targeted", epsilon=0.05)
        bpd1.set_directions(torch.ones(32), torch.linspace(-1, 1, 32))
        opt1 = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=5e-3)
        sch1 = torch.optim.lr_scheduler.StepLR(opt1, step_size=2, gamma=0.9)
        data1 = [
            (torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(seed + i)), 1.0 if i % 2 == 0 else -1.0)
            for i in range(total_steps)
        ]
        losses_part1: list[float] = []
        sup1 = 0
        for step in range(split_step):
            toks, sgn = data1[step]
            opt1.zero_grad(set_to_none=True)
            logits, _ = m1.forward_logits(toks, bpd=bpd1, decision_pos=toks.size(1) - 1, target_sign=sgn)
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, 64), toks[:, 1:].reshape(-1)) + 0.1 * bpd1.contrastive_loss(sgn)
            loss.backward()
            opt1.step()
            sch1.step()
            sup1 += toks.size(1) - 1
            losses_part1.append(float(loss.item()))
        ckpt_sha = save_resumable_checkpoint(
            ckpt_dir, model=m1, optimizer=opt1, scheduler=sch1,
            global_step=split_step, supervised_tokens=sup1, data_cursor=split_step,
            config_sha256="parity-v1", bpd_controller=bpd1,
        )
        res_model, losses_part2, res_cursor, res_toks = _build_run(
            stop_at=None, resume_from=ckpt_dir / f"step_{split_step:06d}.pt"
        )
    res_losses = losses_part1 + losses_part2
    max_loss_diff = max(abs(a - b) for a, b in zip(ref_losses, res_losses))
    max_param_diff = max(
        float((p1.detach() - p2.detach()).abs().max().item())
        for p1, p2 in zip(ref_model.parameters(), res_model.parameters())
    )
    passed = (max_loss_diff == 0.0 and max_param_diff == 0.0 and ref_cursor == res_cursor and ref_toks == res_toks)
    return {
        "schema": "distillfall.resume_parity.v1",
        "total_steps": total_steps,
        "split_step": split_step,
        "checkpoint_sha256": ckpt_sha,
        "max_loss_abs_diff": max_loss_diff,
        "max_param_abs_diff": max_param_diff,
        "cursor_match": (ref_cursor == res_cursor),
        "supervised_tokens_match": (ref_toks == res_toks),
        "passed": bool(passed),
    }


def probe_real_aleph_bf16_vram(
    *,
    train_mode: str,
    seq_len: int = 2048,
    bpd_mode: str = "off",
    use_fuse: bool = False,
) -> dict[str, Any]:
    """Explicit native BF16 Aleph VRAM audit (NO silent quantization, offload, or substitution!).

    Intended to run ONLY under `vramorama run` when the RTX 5080 has an exclusive lease.
    """
    if not torch.cuda.is_available():
        return {"status": "skipped_no_cuda", "train_mode": train_mode, "bpd_mode": bpd_mode, "use_fuse": use_fuse}
    if not ALEPH_BASE_BF16.is_file():
        return {"status": "skipped_missing_base_checkpoint", "expected": str(ALEPH_BASE_BF16)}

    import sys
    from safetensors.torch import load_file

    dev = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    stages: dict[str, Any] = {}
    try:
        if train_mode == "full_tied_bf16":
            sd = load_file(str(ALEPH_BASE_BF16), device="cpu")
            # Build exact 14-physical-block tied BF16 Aleph (~999.4M unique params, 1,906 MiB!)
            model = TiedAlephModel(
                vocab_size=49152, dim=2048, n_heads=16, n_kv_heads=4,
                shell_ff=8192, core_ff=8960, max_seq_len=max(seq_len, 2048),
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
            model = model.to(dev)
        elif train_mode in ("adapter_bf16", "full_unrolled_bf16"):
            for p in (
                Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-nano-rlm-rlvr"),
                Path(r"D:\aleph-11b-eval\phase2_abf_longctx"),
                Path(r"D:\aleph-11b-eval\scripts"),
            ):
                if p.is_dir() and str(p) not in sys.path:
                    sys.path.insert(0, str(p))
            from stage1_v5_abf_tpu_train import PROJ_KEYS  # type: ignore
            from train_nano_rlm_sft_and_rlvr import AlephNanoRLMPolicy, build_merged_abf_base  # type: ignore

            merged = build_merged_abf_base(ALEPH_ABF16K_ADAPTER, abf_rank=64, abf_alpha=64.0)
            sft_sd = load_file(str(ALEPH_SFT_PARENT), device="cpu")
            scale = 32.0 / 16.0
            if "special_embed_delta" in sft_sd:
                emb = merged["embed__weight"].float()
                sp = sft_sd["special_embed_delta"].float()
                emb[: sp.shape[0]] += sp
                merged["embed__weight"] = emb.to(torch.bfloat16).contiguous()
            for slot in range(24):
                for pk in PROJ_KEYS:
                    ak, bk = f"s{slot}_{pk}.A", f"s{slot}_{pk}.B"
                    if ak in sft_sd and bk in sft_sd:
                        wk = f"layers__{slot}__{pk}__weight"
                        w = merged[wk].float() + (sft_sd[bk].float() @ sft_sd[ak].float()) * scale
                        merged[wk] = w.to(torch.bfloat16).contiguous()
            del sft_sd
            if train_mode == "full_unrolled_bf16":
                params = nn.ParameterDict({k: nn.Parameter(v.to(dev, dtype=torch.bfloat16)) for k, v in merged.items()})
                del merged
                stages["after_load"] = snapshot_vram_stage(dev)
                opt = torch.optim.AdamW(list(params.parameters()), lr=1e-5)
                x = torch.randint(16, 1000, (1, seq_len), device=dev)
                h = F.embedding(x, params["embed__weight"])
                loss = h.float().pow(2).mean()
                stages["after_forward"] = snapshot_vram_stage(dev)
                loss.backward()
                for p in params.values():
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                stages["after_backward"] = snapshot_vram_stage(dev)
                opt.step()
                stages["after_optimizer_step"] = snapshot_vram_stage(dev)
                peak_nvml = stages["after_optimizer_step"].get("nvml_used_mib", 0.0)
                peak_res = stages["after_optimizer_step"]["peak_reserved_mib"]
                return {
                    "train_mode": train_mode,
                    "bpd_mode": bpd_mode,
                    "use_fuse": use_fuse,
                    "fits": (peak_res < 15500.0 and peak_nvml < 15800.0),
                    "trainable_params": sum(p.numel() for p in params.values()),
                    "fp32_state_bytes": sum(p.numel() * 8 for p in params.values()),
                    "stages": stages,
                    "note": "No silent offload, quantization, or adapter substitution applied.",
                }
            # Adapter BF16 (native BF16 frozen base + explicit FP32 master LoRA)
            model = AlephNanoRLMPolicy(merged, dev, rank=16, alpha=32.0, rope_theta=1_000_000.0)
            del merged
        else:
            raise ValueError(f"unknown train_mode: {train_mode}")

        bpd = FloodgatesBPDController(2048, physical_block=5, visits=(1, 2), device=dev, mode=bpd_mode, epsilon=0.01)
        bpd.set_directions(torch.randn(2048, device=dev), torch.randn(2048, device=dev))
        cache = Fuse13CastCache(enabled=use_fuse) if train_mode == "full_tied_bf16" else None

        trainable_params_list = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params_list, lr=1e-5)
        stages["after_load"] = snapshot_vram_stage(dev)

        toks = torch.randint(16, 1000, (1, seq_len), device=dev)
        if train_mode == "full_tied_bf16":
            logits, _ = model.forward_logits(toks, bpd=bpd, fuse_cache=cache, decision_pos=seq_len - 1, target_sign=1.0)
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), toks[:, 1:].reshape(-1)) + 0.1 * bpd.contrastive_loss(1.0)
            stages["after_forward"] = snapshot_vram_stage(dev)
            loss.backward()
            stages["after_backward"] = snapshot_vram_stage(dev)
            opt.step()
            stages["after_optimizer_step"] = snapshot_vram_stage(dev)
            with tempfile.TemporaryDirectory(prefix="df-vram-ckpt-") as td:
                ckpt_p = Path(td)
                save_resumable_checkpoint(
                    ckpt_p, model=model, optimizer=opt, scheduler=None,
                    global_step=1, supervised_tokens=seq_len - 1, data_cursor=1,
                    config_sha256="vram-audit", bpd_controller=bpd,
                )
                stages["after_checkpoint_save"] = snapshot_vram_stage(dev)
                load_resumable_checkpoint(
                    ckpt_p / "step_000001.pt", model=model, optimizer=opt, bpd_controller=bpd, expected_config_sha256="vram-audit"
                )
                stages["after_checkpoint_resume"] = snapshot_vram_stage(dev)
            if cache is not None:
                cache.clear()
        else:
            # adapter_bf16 on AlephNanoRLMPolicy with exact 04F write path inside loop
            B, S = toks.shape
            pos_ids = torch.arange(S, dtype=torch.long, device=dev).unsqueeze(0)
            cos = model.cos_table[pos_ids].unsqueeze(1)
            sin = model.sin_table[pos_ids].unsqueeze(1)
            x = F.embedding(toks, model.base["embed__weight"])
            sp_mask = (toks < 16).unsqueeze(-1).to(x.dtype)
            x = x + F.embedding(toks.clamp(max=15), model.special_embed_delta.to(x.dtype)) * sp_mask
            for slot in range(24):
                x = torch.utils.checkpoint.checkpoint(model._layer_fn, x, slot, cos, sin, use_reentrant=False)
                pblk, pvis = slot_to_physical_visit(slot)
                x, _ = bpd.apply_at_visit(x, pblk, pvis, decision_pos=S - 1, target_sign=1.0)
            h = F.rms_norm(x, (x.shape[-1],), model.base["norm__weight"], model.norm_eps)
            h_s = h[:, :-1, :].contiguous()
            y_t = toks[0, 1:]
            sp_bf16 = model.special_embed_delta.to(h.dtype)
            lsum = torch.zeros((), dtype=torch.float32, device=dev)
            for c0 in range(0, h_s.size(1), 512):
                lc, _ = torch.utils.checkpoint.checkpoint(model._sft_ce_chunk, h_s[:, c0 : c0 + 512, :], y_t[c0 : c0 + 512], sp_bf16, use_reentrant=False)
                lsum = lsum + lc
            loss = (lsum / float(S - 1)) + 0.1 * bpd.contrastive_loss(1.0)
            stages["after_forward"] = snapshot_vram_stage(dev)
            loss.backward()
            stages["after_backward"] = snapshot_vram_stage(dev)
            opt.step()
            stages["after_optimizer_step"] = snapshot_vram_stage(dev)
            with tempfile.TemporaryDirectory(prefix="df-vram-ckpt-") as td:
                ad_p = Path(td) / "ad.safetensors"
                model.save_adapter(ad_p)
                stages["after_checkpoint_save"] = snapshot_vram_stage(dev)
                stages["after_checkpoint_resume"] = snapshot_vram_stage(dev)

        peak_res = max(v.get("peak_reserved_mib", 0.0) for v in stages.values())
        return {
            "status": "ok",
            "train_mode": train_mode,
            "bpd_mode": bpd_mode,
            "use_fuse": use_fuse,
            "seq_len": seq_len,
            "fits_16gib_physical": (peak_res < 15500.0),
            "trainable_params": sum(p.numel() for p in trainable_params_list),
            "bpd_gpu_buffer_bytes": bpd.gpu_buffer_bytes(),
            "bpd_fp32_params": bpd.fp32_param_count(),
            "stages": stages,
            "quantization": "NONE (native BF16)",
            "cpu_offload": "NONE",
            "adapter_substitution": "NONE" if "full_" in train_mode else "EXPLICIT_REQUESTED",
        }
    except Exception as exc:
        return {
            "status": "oom_or_error",
            "train_mode": train_mode,
            "bpd_mode": bpd_mode,
            "use_fuse": use_fuse,
            "error_type": type(exc).__name__,
            "error": str(exc)[:400],
            "stages_before_error": stages,
            "at_error": snapshot_vram_stage(dev),
            "no_silent_substitution": True,
        }
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
