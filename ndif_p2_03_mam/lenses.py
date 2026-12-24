"""Permitted Phase-2 single-visit single-position lens operators & contract validator.

Every contest-lane operator obeys the official Looped Lens Challenge Phase 2 contract
(ndif-team/looped-lens-challenge@59aa1a30):
  - Input: (model, h, block_states, layer) at a single read_position, single layer visit.
  - Output: 10 integer vocabulary token IDs, best first.
  - No prompt access, no cross-visit state, no cross-position state, no reading raw weights
    (only calling model's own modules: llm.norm, llm.final_input, model.lm_head).
  - Static special/control/empty-whitespace token masking is explicitly permitted by the
    official Phase 2 rules (zero prompt dependence, zero content-token filtering).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


def visit_to_physical_layer(visit: int) -> int:
    """Map Inkling-2-Mini logical visit index (0..47) to physical layer index (0..23)."""
    if visit < 6:
        return visit
    if visit < 42:
        return 6 + (visit - 6) % 12
    return visit - 24


def build_static_control_mask_ids(tokenizer) -> list[int]:
    """Build static list of special / control / whitespace-only token IDs to suppress.

    Strictly static (depends ONLY on tokenizer metadata, NEVER on prompt or task options).
    """
    bad: set[int] = set(int(i) for i in getattr(tokenizer, "all_special_ids", []))
    vocab = tokenizer.get_vocab()
    for tok_str, tid in vocab.items():
        s = str(tok_str)
        # Special delimiter tokens or pure control/whitespace tokens
        if (s.startswith("<|") and s.endswith("|>")) or s.strip() == "":
            bad.add(int(tid))
            continue
        decoded = tokenizer.decode([int(tid)])
        if decoded.strip() == "":
            bad.add(int(tid))
    return sorted(bad)


def validate_phase2_schedule(visits: Sequence[int]) -> dict[str, Any]:
    """Validate Phase 2 schedule contract: 1..10 strictly ascending unique ints in 0..47."""
    vs = list(visits)
    reasons: list[str] = []
    if not (1 <= len(vs) <= 10):
        reasons.append(f"visit_count_out_of_range:{len(vs)}")
    if any(type(v) is not int or not (0 <= v <= 47) for v in vs):
        reasons.append("visit_index_out_of_range_0_47")
    if len(set(vs)) != len(vs):
        reasons.append("duplicate_visits")
    if vs != sorted(vs):
        reasons.append("visits_not_strictly_ascending")
    return {"valid": len(reasons) == 0, "visits": vs, "n_visits": len(vs), "reasons": reasons}


def validate_readout_tokens(token_ids: Sequence[int], vocab_size: int) -> tuple[bool, str | None]:
    """Check a single readout's returned token IDs against Phase 2 validity rules."""
    if not isinstance(token_ids, (list, tuple)) or len(token_ids) == 0:
        return False, "empty_or_non_sequence"
    if len(token_ids) < 10:
        return False, f"too_few_tokens:{len(token_ids)}"
    for tid in token_ids[:10]:
        if type(tid) is not int or not (0 <= tid < vocab_size):
            return False, f"invalid_token_id:{tid}"
    return True, None


def unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def orthogonalize_against_rows(vec: torch.Tensor, basis_rows: torch.Tensor) -> torch.Tensor:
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


def core_block_stack(h: torch.Tensor, block_states: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return active post-prelude core block stack [K, D] (fallback at early visits)."""
    m = int(block_states.shape[0])
    if m >= 2:
        core = torch.cat([block_states[2:].to(h.device), h.unsqueeze(0)], dim=0)
    elif m == 1:
        core = torch.cat([block_states.to(h.device), h.unsqueeze(0)], dim=0)
    else:
        core = h.unsqueeze(0)
    return core, m


def compute_ilb_state(
    h: torch.Tensor,
    block_states: torch.Tensor,
    layer: int,
    *,
    depth_weighted: bool = False,
    orth_preloop: bool = True,
) -> torch.Tensor:
    """Zero-weight radial-gauge-invariant Core RMS-sphere state orthogonalized vs span(b0, b1).

    Invariance property (GAUGE-03 alignment): exact invariance to arbitrary positive per-block
    rescaling b_k -> gamma_k * b_k, h -> gamma_h * h (gamma > 0) for k >= 2, and exact
    annihilation of any component in span(b_0, b_1).
    """
    core, m = core_block_stack(h, block_states)
    b_pre = block_states[: min(2, m)].to(h.device) if m > 0 else block_states.to(h.device)
    core_rms = unweighted_rms_norm(core)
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
        mixed = orthogonalize_against_rows(mixed, b_pre)
    return mixed


def build_deterministic_orth_sham(d_model: int, seed: int = 20261224, device: str | torch.device = "cpu") -> torch.Tensor:
    """Construct a fixed random orthogonal rotation Q in O(d) for physically norm-matched sham control."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    g = torch.randn((d_model, d_model), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(g)
    sign = torch.sign(torch.diag(r))
    sign[sign == 0] = 1.0
    q = q * sign.unsqueeze(0)
    return q.to(device)


# Contest-lane candidate catalog (all strictly Phase-2 legal, 0 B external weights)
CONTEST_LANE_CANDIDATES: list[dict[str, Any]] = [
    {
        "candidate_id": "logit_starter",
        "role": "simplest_frozen_baseline",
        "operator": "logit_raw",
        "visits": [12, 24, 34, 35, 36, 43, 44, 45, 46, 47],
        "weights_bytes": 0,
        "description": "Official Phase 2 starter ordinary logit lens at official starter visits.",
    },
    {
        "candidate_id": "logit_clean_starter",
        "role": "hygiene_ablation",
        "operator": "logit_clean",
        "visits": [12, 24, 34, 35, 36, 43, 44, 45, 46, 47],
        "weights_bytes": 0,
        "description": "Ordinary logit lens + static control/special-token cleaning at starter visits.",
    },
    {
        "candidate_id": "logit_early_coda",
        "role": "schedule_ablation",
        "operator": "logit_raw",
        "visits": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
        "weights_bytes": 0,
        "description": "Ordinary logit lens stopping at early Coda v44 (NDIF-P2-02 matched schedule).",
    },
    {
        "candidate_id": "logit_clean_early_coda",
        "role": "candidate",
        "operator": "logit_clean",
        "visits": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
        "weights_bytes": 0,
        "description": "Ordinary logit lens + static control cleaning at early-Coda schedule [20..44].",
    },
    {
        "candidate_id": "ilb_banked_p2_01",
        "role": "banked_baseline",
        "operator": "ilb_core_raw",
        "visits": [12, 16, 24, 29, 35, 36, 39, 41, 43, 45],
        "weights_bytes": 0,
        "description": "Preserved banked NDIF-P2-01 candidate (ilb_core_orth01 @ [12..45]).",
    },
    {
        "candidate_id": "ilb_early_coda",
        "role": "banked_p2_02_best_zero_weight",
        "operator": "ilb_core_raw",
        "visits": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
        "weights_bytes": 0,
        "description": "NDIF-P2-02 best zero-weight operator (ilb_core_orth01 @ [20..44]).",
    },
    {
        "candidate_id": "ilb_clean_early_coda",
        "role": "candidate",
        "operator": "ilb_core_clean",
        "visits": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
        "weights_bytes": 0,
        "description": "ILB core orth01 + static control cleaning at early-Coda [20..44].",
    },
    {
        "candidate_id": "ilb_clean_coda_bridge",
        "role": "pareto_bridge_candidate",
        "operator": "ilb_core_clean",
        "visits": [24, 29, 32, 35, 36, 39, 41, 43, 44, 46],
        "weights_bytes": 0,
        "description": "ILB core orth01 + static control cleaning bridging early Coda (43,44) and late Coda (46).",
    },
    {
        "candidate_id": "ilb_clean_coda_dual",
        "role": "pareto_bridge_candidate",
        "operator": "ilb_core_clean",
        "visits": [24, 29, 35, 36, 39, 41, 43, 44, 46, 47],
        "weights_bytes": 0,
        "description": "ILB core orth01 + static control cleaning bridging early Coda (43,44) and late Coda (46,47).",
    },
    {
        "candidate_id": "ilb_clean_coda5",
        "role": "compact_coda_candidate",
        "operator": "ilb_core_clean",
        "visits": [43, 44, 45, 46, 47],
        "weights_bytes": 0,
        "description": "Compact 5-visit Coda schedule [43..47] testing low-cost high-final tradeoff.",
    },
    {
        "candidate_id": "ilb_clean_compact4_early",
        "role": "compact_early_candidate",
        "operator": "ilb_core_clean",
        "visits": [36, 41, 43, 44],
        "weights_bytes": 0,
        "description": "Compact 4-visit Pass-2/early-Coda schedule [36,41,43,44] (half visit budget).",
    },
    {
        "candidate_id": "final_input_clean_early_coda",
        "role": "attnres_candidate",
        "operator": "final_input_clean",
        "visits": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
        "weights_bytes": 0,
        "description": "Model's own AttnRes final_input(block_states, h) + control cleaning at [20..44].",
    },
    {
        "candidate_id": "final_input_clean_coda_bridge",
        "role": "attnres_candidate",
        "operator": "final_input_clean",
        "visits": [24, 29, 32, 35, 36, 39, 41, 43, 44, 46],
        "weights_bytes": 0,
        "description": "Model's own AttnRes final_input(block_states, h) + control cleaning at [24..44,46].",
    },
    {
        "candidate_id": "visit_adaptive_clean_bridge",
        "role": "visit_adaptive_candidate",
        "operator": "visit_adaptive_clean",
        "visits": [24, 29, 32, 35, 36, 39, 41, 43, 44, 46],
        "weights_bytes": 0,
        "description": "Permitted visit-adaptive operator: ilb_core_clean for visits <=44, final_input_clean at v46.",
    },
    {
        "candidate_id": "visit_adaptive_clean_dual",
        "role": "visit_adaptive_candidate",
        "operator": "visit_adaptive_clean",
        "visits": [24, 29, 35, 36, 39, 41, 43, 44, 46, 47],
        "weights_bytes": 0,
        "description": "Permitted visit-adaptive operator: ilb_core_clean for visits <=44, final_input_clean at v46,47.",
    },
    {
        "candidate_id": "ilb_clean_inter_only",
        "role": "pre_coda_only_ablation",
        "operator": "ilb_core_clean",
        "visits": [16, 20, 24, 29, 32, 34, 35, 36, 39, 41],
        "weights_bytes": 0,
        "description": "Strictly pre-Coda (<=41) schedule testing whether intermediate fidelity survives without Coda.",
    },
]

NEGATIVE_CONTROL_CANDIDATES: list[dict[str, Any]] = [
    {
        "candidate_id": "orth_sham_control",
        "role": "matched_norm_sham_control",
        "operator": "orth_sham",
        "visits": [20, 24, 29, 32, 35, 36, 39, 41, 43, 44],
        "weights_bytes": 0,
        "description": "Norm-preserving random orthogonal rotation Q in O(d) sham control.",
    },
    {
        "candidate_id": "final_pass_output_oracle",
        "role": "final_shortcut_control",
        "operator": "final_pass_output_oracle",
        "visits": [12, 24, 34, 35, 36, 43, 44, 45, 46, 47],
        "weights_bytes": 0,
        "description": "Final-pass output shortcut control (repeats model top-10 logits at every visit).",
    },
]
