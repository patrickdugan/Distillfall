"""Ported Floodgates 04E observer, 04F causal steering write path, RLT allocation, and optional FUSE-13 gate.

Upstream sources pinned (NOT rebuilt under a new name):
  - DG-CUDA-04E observer: MoralityLabAI/DataGoblin @ 35dbee7866d937a3fba14cb97337da4fb4bcc8ce
    (`training/aleph_next/muon01/floodgates_hooks.py`, `phase_e_extraction.py`)
    Read-only, exact 0.00e+00 loss invariance, ~3.68-3.91x overhead -> bounded calibration passes ONLY.
  - DG-CUDA-04F steering path: MoralityLabAI/DataGoblin @ afdf03c1de49e8535688e561f95d2a8ae0671612
    (`training/aleph_next/muon01/causal_steering_gym.py`)
    Zero-write parity, (physical_block, visit) targeting, eligibility mask, matched cumulative L2 budget.
    Directions are fit strictly from VERIFIED DECISION CONTRASTS on `train` roots (NOT old NLL quartiles).
  - BPD RMS-matched orthogonal sham control: MoralityLabAI/BPD `mechinterp/bpd/nulls.py`
    (`sample_rms_matched_read_rotations`).
  - DORY-RLT-GPU-04 recipient-conditioned allocation: MoralityLabAI/BPD @ a258ffab752daf667b44ec1e2f223a21ffae5242
    (`alpha = 0.05 + 0.90 * sigmoid(linear(z, target))` over one matched cumulative budget).
  - FUSE-13 optional residual/cast cache: MoralityLabAI/BPD @ 7a0872632e345501bce81733db30800b2d7079ea (PR #187)
    DEFAULT OFF (`use_fuse=False`) until exact Aleph output + gradient parity passes with identical BPD steering!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

FLOODGATES_04E_COMMIT = "35dbee7866d937a3fba14cb97337da4fb4bcc8ce"
FLOODGATES_04F_COMMIT = "afdf03c1de49e8535688e561f95d2a8ae0671612"
FUSE13_COMMIT = "7a0872632e345501bce81733db30800b2d7079ea"
DORY_RLT_GPU04_COMMIT = "a258ffab752daf667b44ec1e2f223a21ffae5242"

# Aleph-A-1B schedule(r=2, s=1): 14 unique physical blocks executed across 24 logical visits.
ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
FIXED_DEPTH_BLOCKS = frozenset({0, 11, 12, 13})
RECURRENT_CORE_BLOCKS = frozenset(range(1, 11))


def slot_to_physical_visit(slot: int, schedule: tuple[int, ...] = ALEPH_SCHEDULE_R2) -> tuple[int, int]:
    """Map logical depth slot 0..23 -> exact `(physical_block, visit)` tuple."""
    if not 0 <= slot < len(schedule):
        raise ValueError(f"slot {slot} out of range 0..{len(schedule) - 1}")
    blk = schedule[slot]
    visit = sum(1 for s in range(slot + 1) if schedule[s] == blk)
    return blk, visit


# ---------------------------------------------------------------------------
# Ported from DG-CUDA-04E: floodgates_hooks.py (read-only observer)
# ---------------------------------------------------------------------------

def block_site(physical_block: int) -> str:
    if physical_block == 0:
        return "input_shell"
    if 1 <= physical_block <= 10:
        return "core"
    if physical_block in (11, 12):
        return "answer"
    if physical_block == 13:
        return "output_shell"
    raise ValueError(f"physical_block out of pinned 0..13 range: {physical_block}")


def site_family(site: str) -> str:
    return "recurrent_bpd" if site == "core" else "fixed_depth_vpd"


def seeded_projection_matrix(in_dim: int, sketch_dim: int, *, seed: int = 20261208) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((in_dim, sketch_dim), generator=gen, dtype=torch.float32) / math.sqrt(sketch_dim)


@dataclass
class StreamingSiteStats:
    """Bounded-memory streaming centered covariance via seeded Gaussian sketch (DG-CUDA-04E)."""

    physical_block: int
    visit: int
    site: str
    family: str
    sketch_dim: int
    token_count: int = 0
    masked_count: int = 0
    sum_sq_norm: float = 0.0
    max_norm: float = 0.0
    gram: torch.Tensor | None = field(default=None, repr=False)
    sum_proj: torch.Tensor | None = field(default=None, repr=False)

    def update(self, valid_proj: torch.Tensor, valid_norms: torch.Tensor, masked_count: int) -> None:
        n = int(valid_proj.shape[0])
        self.masked_count += int(masked_count)
        if n == 0:
            return
        self.token_count += n
        self.sum_sq_norm += float(valid_norms.square().sum().item())
        self.max_norm = max(self.max_norm, float(valid_norms.max().item()))
        k = valid_proj.shape[-1]
        if self.gram is None:
            self.gram = torch.zeros((k, k), dtype=torch.float32)
            self.sum_proj = torch.zeros(k, dtype=torch.float32)
        self.gram.add_(valid_proj.T @ valid_proj)
        self.sum_proj.add_(valid_proj.sum(dim=0))

    def summary(self) -> dict[str, Any]:
        if self.token_count == 0 or self.gram is None or self.sum_proj is None:
            return {
                "physical_block": self.physical_block,
                "visit": self.visit,
                "site": self.site,
                "family": self.family,
                "token_count": 0,
                "masked_count": self.masked_count,
                "rms_norm": 0.0,
                "max_norm": 0.0,
                "centered_effective_spectral_rank": 0.0,
                "centered_top_singular_value": 0.0,
            }
        mean = self.sum_proj / float(self.token_count)
        cov = (self.gram / float(self.token_count)) - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        total = float(eigvals.sum().item())
        if total > 0.0:
            probs = (eigvals / total).clamp(min=1e-12)
            eff_rank = math.exp(float(-(probs * probs.log()).sum().item()))
            top_sv = math.sqrt(float(eigvals[-1].item()))
        else:
            eff_rank = 0.0
            top_sv = 0.0
        return {
            "physical_block": self.physical_block,
            "visit": self.visit,
            "site": self.site,
            "family": self.family,
            "token_count": self.token_count,
            "masked_count": self.masked_count,
            "rms_norm": math.sqrt(self.sum_sq_norm / self.token_count),
            "max_norm": self.max_norm,
            "centered_effective_spectral_rank": eff_rank,
            "centered_top_singular_value": top_sv,
        }


class FloodgatesSpectralCollector:
    """Strictly read-only observer keyed by `(physical_block, visit)` with paired cross-visit cosine.

    Intended strictly for bounded calibration passes (04E measured 3.68-3.91x overhead and exact
    0.00e+00 loss invariance); do NOT enable on every training step.
    """

    def __init__(self, *, sketch_dim: int = 64, projection_seed: int = 20261208) -> None:
        if not 1 <= sketch_dim <= 256:
            raise ValueError("sketch_dim must be in [1, 256]")
        self.sketch_dim = int(sketch_dim)
        self.projection_seed = int(projection_seed)
        self.stats: dict[tuple[int, int], StreamingSiteStats] = {}
        self.executed_visits: list[tuple[int, int]] = []
        self._visit_counter: dict[int, int] = {}
        self._active_mask: torch.Tensor | None = None
        self._proj_cache: dict[int, torch.Tensor] = {}
        self._v1_unit_cache: dict[int, torch.Tensor] = {}
        self._paired_cos_sum: dict[int, float] = {}
        self._paired_cos_cnt: dict[int, int] = {}

    def _proj_for(self, in_dim: int) -> torch.Tensor:
        if in_dim not in self._proj_cache:
            self._proj_cache[in_dim] = seeded_projection_matrix(in_dim, self.sketch_dim, seed=self.projection_seed)
        return self._proj_cache[in_dim]

    def begin_forward(self, mask: torch.Tensor | None = None) -> None:
        self._visit_counter.clear()
        self._v1_unit_cache.clear()
        self._active_mask = mask

    def observe(self, physical_block: int, hidden: torch.Tensor, *, mask: torch.Tensor | None = None) -> None:
        """Read-only observation — never mutates `hidden`, autograd graph, or KV semantics."""
        site = block_site(physical_block)
        visit = self._visit_counter.get(physical_block, 0) + 1
        self._visit_counter[physical_block] = visit
        self.executed_visits.append((physical_block, visit))
        key = (physical_block, visit)
        if key not in self.stats:
            self.stats[key] = StreamingSiteStats(
                physical_block=physical_block,
                visit=visit,
                site=site,
                family=site_family(site),
                sketch_dim=self.sketch_dim,
            )
        use_mask = mask if mask is not None else self._active_mask
        with torch.no_grad():
            x = hidden.detach().to(device="cpu", dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            b, t, d = x.shape
            if use_mask is not None:
                m = use_mask.detach().to(device="cpu", dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0)
                if m.shape != (b, t):
                    raise ValueError(f"mask shape {tuple(m.shape)} != hidden (B, T) {(b, t)}")
                valid = x[m]
                masked_cnt = int((~m).sum().item())
            else:
                valid = x.reshape(-1, d)
                masked_cnt = 0
            norms = torch.linalg.vector_norm(valid, dim=-1) if valid.shape[0] > 0 else torch.empty(0)
            proj = valid @ self._proj_for(d) if valid.shape[0] > 0 else torch.empty((0, self.sketch_dim))
            self.stats[key].update(proj, norms, masked_cnt)

            if site == "core" and valid.shape[0] > 0:
                unit = valid / valid.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                if visit == 1:
                    self._v1_unit_cache[physical_block] = unit
                elif visit == 2 and physical_block in self._v1_unit_cache:
                    prev = self._v1_unit_cache[physical_block]
                    if prev.shape == unit.shape:
                        cos_vals = (prev * unit).sum(dim=-1)
                        self._paired_cos_sum[physical_block] = self._paired_cos_sum.get(physical_block, 0.0) + float(cos_vals.sum().item())
                        self._paired_cos_cnt[physical_block] = self._paired_cos_cnt.get(physical_block, 0) + int(cos_vals.numel())

    def summary(self) -> dict[str, Any]:
        sites = [self.stats[k].summary() for k in sorted(self.stats)]
        cross_visit_cos = {
            f"b{blk}": round(self._paired_cos_sum[blk] / self._paired_cos_cnt[blk], 6)
            for blk in sorted(self._paired_cos_cnt)
            if self._paired_cos_cnt[blk] > 0
        }
        return {
            "source_pin": FLOODGATES_04E_COMMIT,
            "sketch_dim": self.sketch_dim,
            "n_sites": len(sites),
            "executed_visit_records": len(self.executed_visits),
            "sites": sites,
            "paired_cross_visit_cosine": cross_visit_cos,
        }


# ---------------------------------------------------------------------------
# Ported from DG-CUDA-04F: causal_steering_gym.py (exact write path)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VisitWrite:
    physical_block: int
    visit: int
    amplitude: float
    direction: torch.Tensor


@dataclass(frozen=True)
class InterventionPlan:
    name: str
    basis_key: str
    sign: int
    epsilon: float
    total_physical_budget: float
    writes: tuple[VisitWrite, ...]

    def writes_by_key(self) -> dict[tuple[int, int], VisitWrite]:
        return {(w.physical_block, w.visit): w for w in self.writes}


def build_intervention_plan(
    *,
    name: str,
    basis_key: str,
    physical_block: int,
    visits: tuple[int, ...],
    direction: torch.Tensor,
    epsilon: float,
    sign: int,
    baseline_scale: float,
) -> InterventionPlan:
    """Build single-visit or shared two-visit rank-one write plan with exact cumulative L2 budget (04F)."""
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or +1, got {sign}")
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError(f"invalid epsilon: {epsilon}")
    if not math.isfinite(baseline_scale) or baseline_scale <= 0.0:
        raise ValueError(f"invalid baseline_scale: {baseline_scale}")
    if not visits or len(set(visits)) != len(visits):
        raise ValueError(f"invalid or duplicate visits: {visits}")
    for v in visits:
        if physical_block in FIXED_DEPTH_BLOCKS and v != 1:
            raise ValueError(f"fixed-depth block {physical_block} only has visit 1, got visit {v}")
        if physical_block in RECURRENT_CORE_BLOCKS and v not in (1, 2):
            raise ValueError(f"core block {physical_block} only has visits 1 or 2, got visit {v}")
        if physical_block not in FIXED_DEPTH_BLOCKS and physical_block not in RECURRENT_CORE_BLOCKS:
            raise ValueError(f"physical_block {physical_block} out of range 0..13")

    d = direction.detach().to(device="cpu", dtype=torch.float32)
    if d.ndim != 1:
        raise ValueError(f"direction must be 1D, got shape {tuple(d.shape)}")
    n = float(d.norm().item())
    if not math.isfinite(n) or n <= 1e-8:
        raise ValueError("zero-norm or nonfinite direction vector rejected")
    u = d / n
    total_budget = float(epsilon * baseline_scale)
    per_visit_mag = total_budget / float(len(visits))
    writes = tuple(
        VisitWrite(
            physical_block=physical_block,
            visit=v,
            amplitude=float(sign) * per_visit_mag,
            direction=u,
        )
        for v in visits
    )
    return InterventionPlan(
        name=name,
        basis_key=basis_key,
        sign=sign,
        epsilon=epsilon,
        total_physical_budget=total_budget,
        writes=writes,
    )


def sample_rms_matched_orthogonal_sham(
    x_pass: torch.Tensor,
    v_vec: torch.Tensor,
    *,
    seed: int = 2026122101,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build exact orthogonal norm- and RMS-matched sham (mirrors BPD/mechinterp/bpd/nulls.py)."""
    xf = x_pass.detach().float().reshape(-1, x_pass.shape[-1])
    vf = v_vec.detach().float().reshape(-1)
    d_in = vf.numel()
    gen = torch.Generator(device=xf.device).manual_seed(int(seed))
    raw = torch.randn((d_in,), generator=gen, device=xf.device, dtype=torch.float32)
    v_unit = vf / vf.norm().clamp_min(eps)
    if d_in > 2:
        raw = raw - v_unit * torch.dot(v_unit, raw)
    sham_unit = raw / raw.norm().clamp_min(eps)
    target_rms = float((xf @ v_unit).pow(2).mean().add(eps).sqrt().item())
    sham_rms = float((xf @ sham_unit).pow(2).mean().add(eps).sqrt().item())
    return sham_unit, {
        "cos_target_sham": round(float(torch.dot(v_unit, sham_unit).item()), 8),
        "norm_target": round(float(v_unit.norm().item()), 6),
        "norm_sham": round(float(sham_unit.norm().item()), 6),
        "rms_target": round(target_rms, 5),
        "rms_sham_unit": round(sham_rms, 5),
        "rms_ratio": round(sham_rms / max(target_rms, eps), 5),
    }


def apply_04f_visit_write(
    h: torch.Tensor,
    write: VisitWrite | None,
    eligibility_mask: torch.Tensor | None = None,
    *,
    amplitude_override: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply exact 04F post-block rank-one write (differentiable-safe, zero-write exact identity)."""
    if write is None:
        return h, {"applied": False, "realized_mean_l2": 0.0, "max_unaffected_l2": 0.0}
    amp = write.amplitude if amplitude_override is None else amplitude_override
    if isinstance(amp, (int, float)) and amp == 0.0:
        return h, {"applied": False, "realized_mean_l2": 0.0, "max_unaffected_l2": 0.0}

    if write.direction.shape[0] != h.shape[-1]:
        raise ValueError(f"direction dim {write.direction.shape[0]} != hidden dim {h.shape[-1]}")

    b, t, _ = h.shape
    if eligibility_mask is None:
        em = torch.ones((b, t), device=h.device, dtype=torch.bool)
    else:
        em = eligibility_mask.to(device=h.device, dtype=torch.bool)
        if em.ndim == 1:
            em = em.unsqueeze(0)
        if em.shape != (b, t):
            raise ValueError(f"eligibility_mask shape {tuple(em.shape)} != (B, T) {(b, t)}")

    u_dev = write.direction.to(device=h.device, dtype=h.dtype)
    if isinstance(amp, torch.Tensor):
        amp_t = amp.to(device=h.device, dtype=h.dtype).view(b, 1, 1)
    else:
        amp_t = h.new_tensor(float(amp)).view(1, 1, 1)
    delta = (amp_t * u_dev.view(1, 1, -1)) * em.unsqueeze(-1).to(h.dtype)
    h_out = h + delta

    with torch.no_grad():
        diff_norms = (h_out.detach() - h.detach()).float().norm(dim=-1)
        elig_cnt = int(em.sum().item())
        mean_realized = float(diff_norms[em].mean().item()) if elig_cnt > 0 else 0.0
        unaff_max = float(diff_norms[~em].max().item()) if elig_cnt < (b * t) else 0.0
    return h_out, {
        "applied": True,
        "physical_block": write.physical_block,
        "visit": write.visit,
        "eligible_tokens": elig_cnt,
        "realized_mean_l2": mean_realized,
        "max_unaffected_l2": unaff_max,
    }


class FloodgatesBPDController(nn.Module):
    """GPU-resident 04F steering buffers + contrastive loss + optional DORY-RLT-GPU-04 allocator.

    Tracks exact GPU-resident buffer bytes for separate VRAM reporting alongside the base model
    and optimizer states. `mode` in {"off", "targeted", "sham", "rlt_targeted"}.
    """

    def __init__(
        self,
        hidden_dim: int,
        physical_block: int,
        visits: tuple[int, ...],
        device: torch.device,
        *,
        mode: str = "off",
        epsilon: float = 0.01,
        baseline_scale: float = 1.0,
        rlt_rank: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.physical_block = int(physical_block)
        self.visits = tuple(int(v) for v in visits)
        self.mode = mode
        self.epsilon = float(epsilon)
        self.baseline_scale = float(baseline_scale)

        self.register_buffer("v_target", torch.zeros(hidden_dim, dtype=torch.float32, device=device))
        self.register_buffer("v_sham", torch.zeros(hidden_dim, dtype=torch.float32, device=device))
        self.register_buffer("mid_target", torch.zeros((), dtype=torch.float32, device=device))
        self.register_buffer("mid_sham", torch.zeros((), dtype=torch.float32, device=device))

        # Recipient-conditioned RLT allocator (DORY-RLT-GPU-04: alpha = 0.05 + 0.90*sigmoid(linear(z, target)))
        # Only allocated when mode == "rlt_targeted" so fixed arms pay zero extra params!
        self.rlt_proj: nn.Linear | None = None
        self.rlt_head: nn.Linear | None = None
        if mode == "rlt_targeted":
            self.rlt_proj = nn.Linear(hidden_dim, rlt_rank, bias=False, device=device, dtype=torch.float32)
            self.rlt_head = nn.Linear(rlt_rank + 1, 1, bias=True, device=device, dtype=torch.float32)
            nn.init.zeros_(self.rlt_head.weight)
            nn.init.zeros_(self.rlt_head.bias)

        self.last_captured: torch.Tensor | None = None
        self.last_alpha: torch.Tensor | None = None

    def set_directions(
        self,
        v_target: torch.Tensor,
        v_sham: torch.Tensor,
        *,
        mid_target: float = 0.0,
        mid_sham: float = 0.0,
    ) -> None:
        vt = v_target.detach().float()
        vs = v_sham.detach().float()
        self.v_target.copy_((vt / vt.norm().clamp_min(1e-8)).to(self.v_target.device))
        self.v_sham.copy_((vs / vs.norm().clamp_min(1e-8)).to(self.v_sham.device))
        self.mid_target.fill_(float(mid_target))
        self.mid_sham.fill_(float(mid_sham))

    def active_vector(self) -> torch.Tensor:
        return self.v_sham if self.mode == "sham" else self.v_target

    def active_midpoint(self) -> torch.Tensor:
        return self.mid_sham if self.mode == "sham" else self.mid_target

    def gpu_buffer_bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers())

    def fp32_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def apply_at_visit(
        self,
        h: torch.Tensor,
        physical_block: int,
        visit: int,
        *,
        decision_pos: int | None = None,
        target_sign: float = 0.0,
        eligibility_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.mode == "off" or physical_block != self.physical_block or visit not in self.visits:
            return h, {"applied": False, "realized_mean_l2": 0.0, "max_unaffected_l2": 0.0}

        if decision_pos is not None:
            self.last_captured = h[0, int(decision_pos), :].float()

        total_budget = self.epsilon * self.baseline_scale
        if self.mode == "rlt_targeted" and len(self.visits) == 2 and self.rlt_proj is not None and self.rlt_head is not None:
            if visit == self.visits[0]:
                idx = int(decision_pos) if decision_pos is not None else -1
                z = self.rlt_proj(h[:, idx, :].float())  # [B, r]
                t_feat = h.new_full((h.shape[0], 1), float(target_sign), dtype=torch.float32)
                alpha = 0.05 + 0.90 * torch.sigmoid(self.rlt_head(torch.cat([z, t_feat], dim=-1)).squeeze(-1))
                self.last_alpha = alpha
            alpha_use = self.last_alpha if self.last_alpha is not None else h.new_full((h.shape[0],), 0.5, dtype=torch.float32)
            amp = (alpha_use if visit == self.visits[0] else (1.0 - alpha_use)) * total_budget
            write = VisitWrite(physical_block, visit, 1.0, self.active_vector())
            return apply_04f_visit_write(h, write, eligibility_mask, amplitude_override=amp)

        per_visit_amp = total_budget / float(len(self.visits))
        write = VisitWrite(physical_block, visit, per_visit_amp, self.active_vector())
        return apply_04f_visit_write(h, write, eligibility_mask)

    def contrastive_loss(self, target_sign: float, *, margin: float = 1.5) -> torch.Tensor:
        if self.mode == "off" or target_sign == 0.0 or self.last_captured is None:
            return self.v_target.new_zeros(())
        proj = torch.dot(self.last_captured, self.active_vector()) - self.active_midpoint()
        return F.softplus(float(margin) - float(target_sign) * proj)


# ---------------------------------------------------------------------------
# Optional FUSE-13 Residual/Cast Sharing (DEFAULT OFF; Parity-Gated!)
# ---------------------------------------------------------------------------

class _FusedSharedCastLinear(torch.autograd.Function):
    """FUSE-13-style compute-dtype shared primal (adapted from BPD @ 7a087263 `adjoint_cache.py`).

    Caches the single cast of frozen BF16 base weight inside a step instead of per-visit casts.
    Default OFF; enabled ONLY inside `verify_fuse_parity()` or after passing exact output +
    gradient parity on the exact same Aleph step with identical BPD steering.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_cast: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w_cast)
        return F.linear(x, w_cast)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        x, w_cast = ctx.saved_tensors
        gx = grad_out @ w_cast if ctx.needs_input_grad[0] else None
        return gx, None


class Fuse13CastCache:
    """Step-local opt-in cache mirroring FUSE-13 (`allow_cuda_residual_cache=False` by default).

    Strictly limited to FROZEN base weights (`not w_frozen.requires_grad`), matching FUSE-13/FUSE-14
    admission rules where trainable projection cast sharing is excluded. Trainable weights bypass
    the cache cleanly and are counted in `bypasses`.
    """

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self.hits = 0
        self.misses = 0
        self.bypasses = 0

    def linear(self, x: torch.Tensor, w_frozen: torch.Tensor) -> torch.Tensor:
        if not self.enabled or w_frozen.requires_grad:
            if self.enabled and w_frozen.requires_grad:
                self.bypasses += 1
            return F.linear(x, w_frozen)
        target_dtype = x.dtype
        key = (w_frozen.data_ptr(), target_dtype)
        wc = self._cache.get(key)
        if wc is None:
            wc = w_frozen if w_frozen.dtype == target_dtype else w_frozen.to(target_dtype)
            self._cache[key] = wc
            self.misses += 1
        else:
            self.hits += 1
        return _FusedSharedCastLinear.apply(x, wc)

    def unique_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for t in self._cache.values():
            ptr = t.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += t.numel() * t.element_size()
        return total

    def clear(self) -> None:
        self._cache.clear()
