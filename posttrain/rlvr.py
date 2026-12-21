"""RLVR objective primitives (Dr.GRPO + IcePop + Exact Score Centering) with strict separation guards.

Ported from `aleph-nano-rlm-rlvr/rlvr_drgrpo_icepop.py` (DataGoblin @ f466694b receipts).
Two hard scientific invariants enforced here:
  1. Teacher repairs (`source_lane == "verified_repair_companion"` or `is_on_policy_rlvr == False`)
     are REFUSED from entering on-policy RLVR groups.
  2. All-fail groups (`0/G` solved) are ALWAYS filtered out and logged as `missing_reward_signal` —
     NEVER rewarded merely for avoiding a `-1.0` format penalty!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RLVRConfig:
    icepop_lo: float = 0.2
    icepop_hi: float = 5.0
    max_pass_rate: float = 0.85
    len_target_tokens: int = 1024
    len_max_tokens: int = 4096
    len_penalty_max: float = 0.35
    format_violation_reward: float = -1.0
    top_p: float = 0.99
    top_k: int = 512
    kl_beta: float = 0.0


def assert_on_policy_rlvr_group(samples: Sequence[Mapping[str, Any]]) -> None:
    """Reject any teacher repair row that attempts to enter an on-policy RLVR group."""
    for i, s in enumerate(samples):
        if s.get("is_on_policy_rlvr") is False:
            raise ValueError(f"sample[{i}] is not on-policy RLVR (is_on_policy_rlvr=False)")
        if str(s.get("source_lane", "")) == "verified_repair_companion":
            raise ValueError(f"sample[{i}] is a teacher repair companion row; cannot mix into RLVR")
        if str(s.get("repair_stage", "")) in ("schema_only", "teacher_minimal_repair"):
            raise ValueError(f"sample[{i}] carries repair_stage={s.get('repair_stage')}; cannot mix into RLVR")


def compute_drgrpo_advantages(
    raw_rewards: Sequence[float],
    completion_lengths: Sequence[int],
    format_violations: Sequence[bool],
    cfg: RLVRConfig = RLVRConfig(),
) -> tuple[list[float] | None, dict[str, Any]]:
    """Compute Dr.GRPO advantages without std-normalization bias.

    Hard guarantee: returns `(None, stats)` with `reason="missing_reward_signal"` whenever
    `pass_rate == 0.0` — even if some rollouts avoided format penalties (`0.0` vs `-1.0`)!
    """
    g = len(raw_rewards)
    if g < 2 or len(completion_lengths) != g or len(format_violations) != g:
        raise ValueError("group requires >=2 aligned rollouts")

    solved = [1 if (not fv and r >= 0.999) else 0 for r, fv in zip(raw_rewards, format_violations)]
    pass_rate = sum(solved) / float(g)

    # Hard invariant: 0/G solved MUST return None even when rewards differ (0.0 vs -1.0 format penalty).
    if pass_rate == 0.0:
        return None, {
            "kept": False,
            "pass_rate": 0.0,
            "reason": "missing_reward_signal",
            "format_violations": sum(1 for fv in format_violations if fv),
        }

    if pass_rate == 1.0 or pass_rate > cfg.max_pass_rate or (max(raw_rewards) - min(raw_rewards) < 1e-6):
        return None, {
            "kept": False,
            "pass_rate": round(pass_rate, 4),
            "reason": "unanimous_or_high_pass",
        }

    adj_rewards: list[float] = []
    penalties: list[float] = []
    span = float(max(1, cfg.len_max_tokens - cfg.len_target_tokens))
    for r, length, fv in zip(raw_rewards, completion_lengths, format_violations):
        if fv:
            adj_rewards.append(cfg.format_violation_reward)
            penalties.append(0.0)
        else:
            excess = max(0, int(length) - cfg.len_target_tokens)
            pen = cfg.len_penalty_max * min(1.0, excess / span)
            adj_rewards.append(float(r) - pen)
            penalties.append(pen)

    mean_r = sum(adj_rewards) / float(g)
    advs = [round(r - mean_r, 6) for r in adj_rewards]
    return advs, {
        "kept": True,
        "pass_rate": round(pass_rate, 4),
        "mean_adj_reward": round(mean_r, 4),
        "mean_len_penalty": round(sum(penalties) / float(g), 4),
        "adv_min": min(advs),
        "adv_max": max(advs),
    }


def truncated_log_probs_and_score_center(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    top_k: int = 512,
    top_p: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(logp_full, logp_trunc)` with detached support mask for exact score centering."""
    vocab = logits.size(-1)
    logp_full = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    k = min(int(top_k), vocab)
    with torch.no_grad():
        top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
        probs_k = F.softmax(top_vals, dim=-1)
        cum_p = torch.cumsum(probs_k, dim=-1)
        keep_k = (cum_p - probs_k) < top_p
        keep_k[:, 0] = True
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask.scatter_(dim=-1, index=top_idx, src=keep_k)
        mask.scatter_(dim=-1, index=target_ids.unsqueeze(-1), value=True)

    masked_logits = logits.masked_fill(~mask, float("-inf"))
    logp_trunc = F.log_softmax(masked_logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return logp_full, logp_trunc
