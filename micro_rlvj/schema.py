"""Typed schemas & fail-closed GRPO-readiness gate for Micro-PrimeRL (RLVJ)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from eval_suite.schema import sha256_canonical

from . import (
    TIER_CONFLICT,
    TIER_DUAL,
    TIER_EXECUTABLE,
    TIER_JUDGE_ONLY,
)


@dataclass(frozen=True)
class CandidateRollout:
    candidate_id: str
    text: str
    completion_tokens: int
    policy_version_sha: str
    sampled_logprobs_present: bool = False
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RolloutGroup:
    root_id: str
    pillar: str
    benchmark_id: str
    system: str
    user: str
    candidates: list[CandidateRollout]
    verifier_spec: dict[str, Any] | None = None
    policy_version_sha: str = ""
    npu_model: str = "basil-1b-npu"


@dataclass(frozen=True)
class JudgedCandidate:
    candidate_id: str
    text: str
    completion_tokens: int
    verifier_pass: bool | None
    verifier_reason: str
    judge_score_fwd: float | None
    judge_score_rev: float | None
    judge_score_mean: float | None
    swap_consistent: bool | None
    evidence_tier: str
    conflict_reason: str | None = None


@dataclass(frozen=True)
class GrpoReadinessReport:
    policy_version_match: bool
    logprobs_available: bool
    tokenizer_eos_match: bool
    logprob_kl_sanity_ok: bool
    max_abs_logprob_diff: float | None
    unlocked_mode: str
    block_reasons: list[str]


def check_grpo_readiness(
    *,
    rollout_policy_sha: str,
    trainer_policy_sha: str,
    all_candidates_have_logprobs: bool,
    tokenizer_eos_match: bool,
    max_abs_logprob_diff: float | None,
    kl_diff_ceiling: float = 0.10,
) -> GrpoReadinessReport:
    """Fail-closed qualification gate blocking GRPO on unqualified NPU rollouts."""
    reasons: list[str] = []
    pol_ok = bool(rollout_policy_sha and trainer_policy_sha and rollout_policy_sha == trainer_policy_sha)
    if not pol_ok:
        reasons.append("policy_version_mismatch_or_missing")
    if not all_candidates_have_logprobs:
        reasons.append("sampled_token_logprobs_missing")
    if not tokenizer_eos_match:
        reasons.append("tokenizer_or_eos_mismatch")
    kl_ok = max_abs_logprob_diff is not None and float(max_abs_logprob_diff) <= kl_diff_ceiling
    if not kl_ok:
        reasons.append("logprob_kl_sanity_unqualified")
    mode = "grpo_qualified" if not reasons else "dpo_from_judged_prefs_only"
    return GrpoReadinessReport(
        policy_version_match=pol_ok,
        logprobs_available=bool(all_candidates_have_logprobs),
        tokenizer_eos_match=bool(tokenizer_eos_match),
        logprob_kl_sanity_ok=kl_ok,
        max_abs_logprob_diff=max_abs_logprob_diff,
        unlocked_mode=mode,
        block_reasons=reasons,
    )


def classify_evidence_tier(
    *,
    verifier_pass: bool | None,
    judge_score: float | None,
    swap_consistent: bool | None,
    false_accept_judge_thresh: float = 0.70,
    false_reject_judge_thresh: float = 0.30,
) -> tuple[str, str | None]:
    """Classify candidate epistemically without ever conflating judge & verifier."""
    if swap_consistent is False:
        return TIER_CONFLICT, "judge_swap_order_disagreement"
    if verifier_pass is not None and judge_score is not None:
        if (not verifier_pass) and judge_score >= false_accept_judge_thresh:
            return TIER_CONFLICT, "judge_false_accept_vs_verifier"
        if verifier_pass and judge_score <= false_reject_judge_thresh:
            return TIER_CONFLICT, "judge_false_reject_vs_verifier"
        return TIER_DUAL, None
    if verifier_pass is not None:
        return TIER_EXECUTABLE, None
    if judge_score is not None:
        return TIER_JUDGE_ONLY, None
    return TIER_CONFLICT, "no_verifier_or_judge_signal"


def seal_dict(payload: dict[str, Any], key_name: str = "receipt_sha256") -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != key_name}
    body[key_name] = sha256_canonical(body)
    return body


def to_dict(obj: Any) -> dict[str, Any]:
    return asdict(obj)
