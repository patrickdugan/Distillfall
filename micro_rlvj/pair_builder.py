"""RTR-II-compatible, length-guarded, conflict-free DPO pair builder for Micro-PrimeRL."""

from __future__ import annotations

from typing import Any

from eval_suite.schema import sha256_canonical

from . import SCHEMA_PAIR, TIER_CONFLICT, TIER_DUAL, TIER_EXECUTABLE, TIER_JUDGE_ONLY
from .schema import JudgedCandidate, RolloutGroup


def build_dpo_pairs_from_group(
    group: RolloutGroup,
    judged: list[JudgedCandidate],
    *,
    judge_model_id: str,
    min_score_margin: float = 0.25,
    min_len_ratio: float = 0.50,
    max_len_ratio: float = 2.00,
    allow_judge_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(admitted_pairs, quarantined_pairs)` from one audited rollout group.

    Enforces:
      - Zero `CONFLICT_QUARANTINED` candidates in admitted DPO pairs.
      - Executable verifier strictly dominates judge score when both exist.
      - Swapped-order consistency required whenever a judge scored candidates.
      - Length-ratio guardrail `[0.50, 2.00]` blocks brevity/verbosity bias hacks.
    """
    admitted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    eligible_tiers = {TIER_EXECUTABLE, TIER_DUAL}
    if allow_judge_only:
        eligible_tiers.add(TIER_JUDGE_ONLY)

    n = len(judged)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = judged[i], judged[j]
            # Quarantine if either candidate has a verifier/judge or swap conflict
            if a.evidence_tier == TIER_CONFLICT or b.evidence_tier == TIER_CONFLICT:
                quarantined.append(
                    {
                        "root_id": group.root_id,
                        "pair": [a.candidate_id, b.candidate_id],
                        "quarantine_reason": a.conflict_reason or b.conflict_reason or "conflict",
                    }
                )
                continue
            if a.evidence_tier not in eligible_tiers or b.evidence_tier not in eligible_tiers:
                quarantined.append(
                    {
                        "root_id": group.root_id,
                        "pair": [a.candidate_id, b.candidate_id],
                        "quarantine_reason": "judge_only_disabled_by_policy",
                    }
                )
                continue
            if a.text.strip() == b.text.strip():
                continue

            # Determine preference strictly prioritizing executable verifier when available
            chosen = rejected = None
            basis = ""
            if a.verifier_pass is not None and b.verifier_pass is not None and a.verifier_pass != b.verifier_pass:
                chosen, rejected = (a, b) if a.verifier_pass else (b, a)
                basis = "executable_verifier_exact"
            elif (
                a.judge_score_mean is not None
                and b.judge_score_mean is not None
                and abs(a.judge_score_mean - b.judge_score_mean) >= min_score_margin
            ):
                chosen, rejected = (a, b) if a.judge_score_mean > b.judge_score_mean else (b, a)
                basis = "ruler_group_judge_margin"
            else:
                continue

            # Length-ratio anti-Goodharting gate (R4 length-bias quarantine lesson!)
            lc = max(1, len(chosen.text.strip()))
            lr = max(1, len(rejected.text.strip()))
            ratio = lc / lr
            if ratio < min_len_ratio or ratio > max_len_ratio:
                quarantined.append(
                    {
                        "root_id": group.root_id,
                        "pair": [chosen.candidate_id, rejected.candidate_id],
                        "quarantine_reason": f"length_ratio_bias:{ratio:.2f}",
                        "length_ratio": round(ratio, 4),
                    }
                )
                continue

            pair_tier = TIER_DUAL if (TIER_DUAL in (chosen.evidence_tier, rejected.evidence_tier)) else (
                TIER_EXECUTABLE if basis == "executable_verifier_exact" else TIER_JUDGE_ONLY
            )
            row: dict[str, Any] = {
                "schema": SCHEMA_PAIR,
                "root_id": group.root_id,
                "pillar": group.pillar,
                "benchmark_id": group.benchmark_id,
                "evidence_tier": pair_tier,
                "preference_basis": basis,
                "judge_model_id": judge_model_id,
                "judge_only": pair_tier == TIER_JUDGE_ONLY,
                "policy_version_sha": group.policy_version_sha,
                "npu_model": group.npu_model,
                "system": group.system,
                "user": group.user,
                "chosen_id": chosen.candidate_id,
                "rejected_id": rejected.candidate_id,
                "chosen": chosen.text,
                "rejected": rejected.text,
                "chosen_verifier_pass": chosen.verifier_pass,
                "rejected_verifier_pass": rejected.verifier_pass,
                "chosen_judge_score": chosen.judge_score_mean,
                "rejected_judge_score": rejected.judge_score_mean,
                "swap_consistent": bool(chosen.swap_consistent is not False and rejected.swap_consistent is not False),
                "length_ratio": round(ratio, 4),
                "cost_usd": 0.0,
            }
            row["pair_sha256"] = sha256_canonical(row)
            admitted.append(row)
    return admitted, quarantined
