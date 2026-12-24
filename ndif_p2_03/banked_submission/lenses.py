"""NDIF Phase 2 banked weight-free single-visit lens: Intrinsic Loop-Innovation Block-Sphere Lens.

Banked after NDIF-P2-01 (review/ndif-p2-01 @ ee581ca) and NDIF-P2-02 (review/ndif-p2-02 @ 8f27f43),
where learned low-sample maps underperformed this 0 B zero-weight baseline and recovered 0/28 unseen
values at intermediate visits.

Zero external weights (0 B on Hugging Face Hub), strictly single-visit, multi-GPU safe,
and invariant to positive per-block radial rescaling and pre-loop span(b0, b1) leakage.

Interface contract (strictly Phase 2 compliant):
    ilb_core_orth01(model, h, block_states, layer) -> torch.Tensor[10] (int64 token ids, best first)
"""

from __future__ import annotations

import torch
from nnsight import TransformersModel


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _orthogonalize_against_rows(vec: torch.Tensor, basis_rows: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthogonalization of 1D float32 vector against rows of basis_rows [K, D]."""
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


def ilb_core_orth01(
    model: TransformersModel,
    h: torch.Tensor,
    block_states: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    """Intrinsic Loop-Innovation Block-Sphere readout over active post-prelude blocks.

    1. Forms active core block stack C_v = [b_2, ..., b_{m-1}, h] (falling back to available
       blocks when m < 2 in Prelude/early Pass 0), preventing block-boundary amnesia after
       every 6-layer AttnRes reset.
    2. Projects each block onto the unweighted RMS-sphere (matching Inkling2LoopBlockAttentionResidual
       radial gauge) before averaging, eliminating Euclidean scale-mismatch distortion.
    3. Projects onto the orthogonal complement of pre-loop span(b_0, b_1) (read-token embedding
       and frozen Prelude state), isolating loop innovation from surface-format interference.
    4. Unembeds with model.model.language_model.norm and model.lm_head.
    """
    _ = layer
    m = int(block_states.shape[0])
    if m >= 2:
        core = torch.cat([block_states[2:].to(h.device), h.unsqueeze(0)], dim=0)
    elif m == 1:
        core = torch.cat([block_states.to(h.device), h.unsqueeze(0)], dim=0)
    else:
        core = h.unsqueeze(0)

    mixed = _unweighted_rms_norm(core).mean(dim=0)
    if m > 0:
        b_pre = block_states[: min(2, m)].to(h.device)
        mixed = _orthogonalize_against_rows(mixed, b_pre)

    llm = model.model.language_model
    scores = model.lm_head(llm.norm(mixed.to(torch.bfloat16)))
    return scores.float().topk(10).indices
