"""Permitted single-visit lens operators for Inkling-2-Mini (NDIF Phase 2 contract).

Every lens obeys the strict Phase 2 interface:
    lens(model, h, block_states, layer) -> torch.Tensor  (int64 token ids, shape [10], best first)

All operators are strictly single-visit (no prompt access, no cross-visit state, no downstream
layer rollouts), zero-extra-parameter (0 B external weights), and multi-GPU device-safe on NDIF.
"""

from __future__ import annotations

import torch


def visit_to_physical_layer(visit: int) -> int:
    """Map Inkling-2-Mini logical visit index (0..47) to physical layer index (0..23)."""
    if visit < 6:
        return visit
    if visit < 42:
        return 6 + (visit - 6) % 12
    return visit - 24


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _orthogonalize_against_rows(vec: torch.Tensor, basis_rows: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthogonalize 1D float32 vector against rows of basis_rows [K, D]."""
    out = vec.float().clone()
    if basis_rows.numel() == 0:
        return out
    qs: list[torch.Tensor] = []
    for k in range(basis_rows.shape[0]):
        u = basis_rows[k].to(device=out.device, dtype=torch.float32)
        for q in qs:
            u = u - (u @ q) * q
        norm = u.norm()
        if norm > 1e-6:
            q = u / norm
            qs.append(q)
            out = out - (out @ q) * q
    return out


def _core_block_stack(h: torch.Tensor, block_states: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return active post-prelude core block stack [K, D] (fallback to available blocks at early visits)."""
    m = int(block_states.shape[0])
    if m >= 2:
        core = torch.cat([block_states[2:].to(h.device), h.unsqueeze(0)], dim=0)
    elif m == 1:
        core = torch.cat([block_states.to(h.device), h.unsqueeze(0)], dim=0)
    else:
        core = h.unsqueeze(0)
    return core, m


def _unembed_top10(model, vec: torch.Tensor) -> torch.Tensor:
    llm = model.model.language_model
    scores = model.lm_head(llm.norm(vec.to(torch.bfloat16)))
    return scores.float().topk(10).indices


def compute_ilb_state(
    h: torch.Tensor,
    block_states: torch.Tensor,
    layer: int,
    *,
    depth_weighted: bool = True,
    orth_preloop: bool = True,
    zero_d2027: bool = False,
) -> torch.Tensor:
    """Pure geometric Intrinsic Loop-Innovation Block-Sphere (ILB) state vector in float32 [D].

    Properties (connecting to BPD GAUGE-02):
      1. Radial block-gauge invariance: invariant to arbitrary positive per-block rescaling
         b_k -> gamma_k * b_k, h -> gamma_h * h (gamma > 0) via unweighted RMS-sphere projection.
      2. Pre-loop nuisance invariance: Gram-Schmidt projection P_{span(b0, b1)^perp} removes
         read-token embedding (b0) and frozen pre-loop Prelude (b1) interference.
      3. Block-depth weighting (when depth_weighted=True): weights running partial block h by
         its intra-block layer progress ((phys_layer % 6) / 6; 1.0 at block boundaries) relative
         to completed 6-layer core blocks (weight 1.0).
    """
    core, m = _core_block_stack(h, block_states)
    b_pre = block_states[: min(2, m)].to(h.device) if m > 0 else block_states.to(h.device)

    if zero_d2027:
        core = core.clone()
        core[:, 2027] = 0
        if b_pre.shape[0] > 0:
            b_pre = b_pre.clone()
            b_pre[:, 2027] = 0

    core_rms = _unweighted_rms_norm(core)
    if depth_weighted and core.shape[0] > 1:
        phys_l = visit_to_physical_layer(int(layer))
        in_blk = phys_l % 6
        w_h = 1.0 if in_blk == 0 else (in_blk / 6.0)
        weights = [1.0] * (core.shape[0] - 1) + [w_h]
        wt = torch.tensor(weights, device=core_rms.device, dtype=torch.float32).unsqueeze(-1)
        mixed = (core_rms * wt).sum(dim=0) / wt.sum()
    else:
        mixed = core_rms.mean(dim=0)

    if orth_preloop and b_pre.shape[0] > 0:
        mixed = _orthogonalize_against_rows(mixed, b_pre)
    return mixed


# ---------------------------------------------------------------------------
# Strict Phase 2 Single-Visit Lens Functions: lens(model, h, block_states, layer)
# ---------------------------------------------------------------------------

def logit_lens(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """Official starter ordinary logit lens: norm(h) -> lm_head (ignores block_states)."""
    return _unembed_top10(model, h)


def final_input_lens(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """Model's own AttnRes final_input(block_states, h) -> norm -> lm_head."""
    llm = model.model.language_model
    fi = llm.final_input(block_states.unsqueeze(0).unsqueeze(0), h.unsqueeze(0).unsqueeze(0))[0][0, 0]
    return _unembed_top10(model, fi)


def raw_sum_unnorm_lens(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """GAUGE-02 FC-4 ablation: unnormalized Euclidean sum of core blocks + h (no RMS normalization)."""
    core, _ = _core_block_stack(h, block_states)
    vec = core.float().sum(dim=0)
    return _unembed_top10(model, vec)


def ilb_core_orth01_lens(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """Candidate 1: Uniform RMS-sphere core block average orthogonalized against span(b0, b1)."""
    vec = compute_ilb_state(h, block_states, layer, depth_weighted=False, orth_preloop=True)
    return _unembed_top10(model, vec)


def ilb_depth_orth01_lens(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """Candidate 2: Block-depth-weighted RMS-sphere core readout orthogonalized against span(b0, b1)."""
    vec = compute_ilb_state(h, block_states, layer, depth_weighted=True, orth_preloop=True)
    return _unembed_top10(model, vec)


def ilb_hybrid_orth01_lens(model, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """Candidate 3: Hybrid depth-weighted Core RMS-sphere + visit-local AttnRes mlp_input(B, h),
    both RMS-equalized and orthogonalized against pre-loop span(b0, b1)."""
    llm = model.model.language_model
    phys_l = visit_to_physical_layer(int(layer))
    core_d = compute_ilb_state(h, block_states, layer, depth_weighted=True, orth_preloop=False)
    mi_vec = llm.layers[phys_l].mlp_input(
        block_states.unsqueeze(0).unsqueeze(0),
        h.unsqueeze(0).unsqueeze(0),
    )[0][0, 0].to(h.device)
    fused = 0.5 * _unweighted_rms_norm(core_d) + 0.5 * _unweighted_rms_norm(mi_vec)
    m = int(block_states.shape[0])
    if m > 0:
        b_pre = block_states[: min(2, m)].to(h.device)
        fused = _orthogonalize_against_rows(fused, b_pre)
    return _unembed_top10(model, fused)


LENS_REGISTRY = {
    "logit_lens": logit_lens,
    "final_input_lens": final_input_lens,
    "raw_sum_unnorm_lens": raw_sum_unnorm_lens,
    "ilb_core_orth01_lens": ilb_core_orth01_lens,
    "ilb_depth_orth01_lens": ilb_depth_orth01_lens,
    "ilb_hybrid_orth01_lens": ilb_hybrid_orth01_lens,
}
