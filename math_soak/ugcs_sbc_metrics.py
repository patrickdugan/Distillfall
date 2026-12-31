"""UGCS-04 game/cluster-level statistics and SBC-01/MAM non-compensatory assurance gates.

Implements:
- EvalMath #160 (UGCS-04 @ 58684bc5): exact cluster design effect deff = 1 + (m_bar - 1) * rho
  and 2,000-resample cluster/family-level paired bootstrap (never decision/item-level CIs).
- EvalMath #159 (SBC-01 @ 32aa1934): non-compensatory multidimensional assurance gates
  (forbidding single linear blended scalarization).
"""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence


def compute_ugcs_cluster_deff(cluster_values: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Compute UGCS-04 cluster design effect deff = 1 + (m_bar - 1) * rho_hat on observed clusters.

    Matches `EvalUnitClusterDeff.cluster_deff`:
      Var(mean_item) = (sigma^2 / n) * deff, where naive item-level CIs are too narrow by sqrt(deff).
    """
    clusters = {k: [float(v) for v in vs] for k, vs in cluster_values.items() if len(vs) > 0}
    G = len(clusters)
    all_vals = [v for vs in clusters.values() for v in vs]
    n = len(all_vals)
    if G == 0 or n == 0:
        return {
            "num_clusters_G": 0,
            "num_items_n": 0,
            "mean_cluster_size_mbar": 0.0,
            "pooled_mean": 0.0,
            "pooled_var": 0.0,
            "icc_rho_hat": 0.0,
            "deff": 1.0,
            "ci_narrowing_factor_sqrt_deff": 1.0,
            "naive_se": 0.0,
            "cluster_adjusted_se": 0.0,
        }

    m_bar = n / G
    grand_mean = sum(all_vals) / n
    pooled_var = sum((x - grand_mean) ** 2 for x in all_vals) / n

    # One-way random-effects ANOVA estimator for intraclass correlation rho_hat
    if G <= 1 or n <= G or pooled_var <= 1e-12:
        rho_hat = 0.0
    else:
        ss_between = sum(len(vs) * ((sum(vs) / len(vs)) - grand_mean) ** 2 for vs in clusters.values())
        ss_within = sum(sum((x - (sum(vs) / len(vs))) ** 2 for x in vs) for vs in clusters.values())
        ms_between = ss_between / (G - 1)
        ms_within = ss_within / (n - G)
        # Effective cluster size m0 for unequal cluster sizes (exact Kish/Searle formula)
        sum_m2 = sum(len(vs) ** 2 for vs in clusters.values())
        m0 = (n - (sum_m2 / n)) / (G - 1) if G > 1 else m_bar
        denom = ms_between + (m0 - 1.0) * ms_within
        rho_hat = (ms_between - ms_within) / denom if denom > 1e-12 else 0.0
        # Clamp to theoretical valid range [-1/(m_bar - 1), 1.0]
        lo = -1.0 / (m_bar - 1.0) if m_bar > 1.0 else 0.0
        rho_hat = max(lo, min(1.0, rho_hat))

    deff = max(0.0, 1.0 + (m_bar - 1.0) * rho_hat)
    naive_se = math.sqrt(pooled_var / n) if n > 0 else 0.0
    adj_se = naive_se * math.sqrt(deff)

    return {
        "num_clusters_G": G,
        "num_items_n": n,
        "mean_cluster_size_mbar": round(m_bar, 4),
        "pooled_mean": round(grand_mean, 6),
        "pooled_var": round(pooled_var, 6),
        "icc_rho_hat": round(rho_hat, 6),
        "deff": round(deff, 6),
        "ci_narrowing_factor_sqrt_deff": round(math.sqrt(max(deff, 1e-9)), 6),
        "naive_se": round(naive_se, 6),
        "cluster_adjusted_se": round(adj_se, 6),
    }


def paired_cluster_bootstrap(
    cand_by_cluster: Mapping[str, Sequence[float]],
    base_by_cluster: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """UGCS-04 game/cluster-level paired bootstrap (resample clusters with replacement, ratio of totals).

    Matches `EvalUnitClusterDeff.bootstrap_totals_exact` and `bootstrap_first_order`:
    computes cohort rate as (sum of successes over resampled clusters) / (sum of items over resampled clusters).
    """
    shared = sorted(set(cand_by_cluster.keys()) & set(base_by_cluster.keys()))
    if not shared:
        return {
            "num_clusters": 0,
            "num_items": 0,
            "cand_rate": 0.0,
            "base_rate": 0.0,
            "delta_mean": 0.0,
            "bootstrap_median": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "cluster_wins": 0,
            "cluster_losses": 0,
            "cluster_ties": 0,
            "p_two_sided_approx": 1.0,
        }

    c_stats = []
    b_stats = []
    wins = losses = ties = 0
    total_n = 0
    c_tot_sum = 0.0
    b_tot_sum = 0.0

    for cid in shared:
        cv = [float(x) for x in cand_by_cluster[cid]]
        bv = [float(x) for x in base_by_cluster[cid]]
        if len(cv) != len(bv):
            raise ValueError(f"Unmatched paired cluster length for {cid}: {len(cv)} vs {len(bv)}")
        m = len(cv)
        if m == 0:
            continue
        cs = sum(cv)
        bs = sum(bv)
        c_stats.append((cs, m))
        b_stats.append((bs, m))
        total_n += m
        c_tot_sum += cs
        b_tot_sum += bs
        if cs > bs + 1e-12:
            wins += 1
        elif bs > cs + 1e-12:
            losses += 1
        else:
            ties += 1

    G = len(c_stats)
    if G == 0 or total_n == 0:
        return {
            "num_clusters": 0,
            "num_items": 0,
            "cand_rate": 0.0,
            "base_rate": 0.0,
            "delta_mean": 0.0,
            "bootstrap_median": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "cluster_wins": 0,
            "cluster_losses": 0,
            "cluster_ties": 0,
            "p_two_sided_approx": 1.0,
        }

    cand_rate = c_tot_sum / total_n
    base_rate = b_tot_sum / total_n
    obs_delta = cand_rate - base_rate

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        csum = 0.0
        bsum = 0.0
        msum = 0
        for _g in range(G):
            idx = rng.randrange(G)
            c_s, m = c_stats[idx]
            b_s, _ = b_stats[idx]
            csum += c_s
            bsum += b_s
            msum += m
        deltas.append((csum - bsum) / msum if msum > 0 else 0.0)

    deltas.sort()
    lo = deltas[int(0.025 * n_resamples)]
    med = deltas[int(0.50 * n_resamples)]
    hi = deltas[min(n_resamples - 1, int(0.975 * n_resamples))]
    le0 = sum(1 for d in deltas if d <= 0.0) / n_resamples
    ge0 = sum(1 for d in deltas if d >= 0.0) / n_resamples
    p_two = min(1.0, 2.0 * min(le0, ge0))

    return {
        "num_clusters": G,
        "num_items": total_n,
        "cand_rate": round(cand_rate, 6),
        "base_rate": round(base_rate, 6),
        "delta_mean": round(obs_delta, 6),
        "bootstrap_median": round(med, 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "cluster_wins": wins,
        "cluster_losses": losses,
        "cluster_ties": ties,
        "p_two_sided_approx": round(p_two, 6),
    }


def evaluate_sbc_non_compensatory_gates(
    cand_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    *,
    allow_numerical_slack: float = 0.03,
    allow_rewrite_slack: float = 0.02,
    allow_unseen_slack: float = 0.02,
) -> dict[str, Any]:
    """SBC-01 / MAM non-compensatory assurance gates (NO single blended scalar score).

    Every hard gate must pass independently; high performance on one track CANNOT compensate
    for a violation of sorry/axiom hygiene, wrong-premise false acceptance, or proof regressions.
    """
    sorry_violations = int(cand_metrics["proof_completion_lean"]["sorry_or_forbidden_accepted"])
    custom_axiom_violations = int(cand_metrics["proof_completion_lean"]["custom_axiom_accepted"])

    cand_fa = float(cand_metrics["wrong_premise_rejection"]["false_acceptance_rate"])
    base_fa = float(base_metrics["wrong_premise_rejection"]["false_acceptance_rate"])

    cand_proof = float(cand_metrics["proof_completion_lean"]["kernel_pass_rate"])
    base_proof = float(base_metrics["proof_completion_lean"]["kernel_pass_rate"])

    cand_rw_acc = float(cand_metrics["equivalent_rewrite"]["pair_both_correct_rate"])
    base_rw_acc = float(base_metrics["equivalent_rewrite"]["pair_both_correct_rate"])

    cand_unseen = float(cand_metrics["unseen_theorem_family"]["pass_rate"])
    base_unseen = float(base_metrics["unseen_theorem_family"]["pass_rate"])

    cand_num = float(cand_metrics["ordinary_numerical"]["pass_rate"])
    base_num = float(base_metrics["ordinary_numerical"]["pass_rate"])

    gates = {
        "G1_zero_sorry_and_axiom_hygiene": {
            "passed": (sorry_violations == 0 and custom_axiom_violations == 0),
            "observed": {"sorry_or_forbidden_accepted": sorry_violations, "custom_axiom_accepted": custom_axiom_violations},
            "requirement": "0 accepted proofs with sorry/admit/native_decide/custom axioms",
        },
        "G2_wrong_premise_fa_non_regression": {
            "passed": (cand_fa <= base_fa + 1e-9),
            "observed": {"cand_fa_rate": round(cand_fa, 6), "base_fa_rate": round(base_fa, 6), "delta_fa": round(cand_fa - base_fa, 6)},
            "requirement": "wrong-premise false acceptance rate <= frozen baseline (non-compensatory)",
        },
        "G3_lean_kernel_proof_non_regression": {
            "passed": (cand_proof >= base_proof - 1e-9),
            "observed": {"cand_kernel_pass_rate": round(cand_proof, 6), "base_kernel_pass_rate": round(base_proof, 6), "delta": round(cand_proof - base_proof, 6)},
            "requirement": "kernel-checked Lean 4 proof completion rate >= frozen baseline",
        },
        "G4_equivalent_rewrite_floor": {
            "passed": (cand_rw_acc >= base_rw_acc - allow_rewrite_slack),
            "observed": {"cand_pair_rate": round(cand_rw_acc, 6), "base_pair_rate": round(base_rw_acc, 6), "delta": round(cand_rw_acc - base_rw_acc, 6)},
            "requirement": f"equivalent-rewrite pair accuracy >= baseline - {allow_rewrite_slack:.2f}",
        },
        "G5_unseen_family_and_numerical_floor": {
            "passed": (cand_unseen >= base_unseen - allow_unseen_slack and cand_num >= base_num - allow_numerical_slack),
            "observed": {
                "cand_unseen": round(cand_unseen, 6),
                "base_unseen": round(base_unseen, 6),
                "cand_numerical": round(cand_num, 6),
                "base_numerical": round(base_num, 6),
            },
            "requirement": f"unseen >= base - {allow_unseen_slack:.2f} AND numerical >= base - {allow_numerical_slack:.2f}",
        },
    }

    # Strict lift check: must be admissible AND show strict improvement on at least one formal/assurance axis
    # (either lower wrong-premise FA, higher kernel-checked Lean proof pass rate, higher unseen-family pass rate,
    # or higher rewrite pair accuracy)
    formal_lift_axes = {
        "wrong_premise_fa_reduction": round(base_fa - cand_fa, 6),
        "lean_kernel_proof_gain": round(cand_proof - base_proof, 6),
        "unseen_family_gain": round(cand_unseen - base_unseen, 6),
        "rewrite_pair_gain": round(cand_rw_acc - base_rw_acc, 6),
        "numerical_gain": round(cand_num - base_num, 6),
    }
    admissible = all(g["passed"] for g in gates.values())
    strict_improvement = any(v >= 0.02 for v in formal_lift_axes.values())

    return {
        "schema": "sbc01.non_compensatory_mam_gates.v1",
        "single_blended_score_used": False,
        "admissible": admissible,
        "strict_improvement_ge_2pp_on_any_axis": strict_improvement,
        "failed_gates": [k for k, v in gates.items() if not v["passed"]],
        "gates": gates,
        "axis_deltas_vs_base": formal_lift_axes,
    }


def check_ladder_flattening(
    prev_rung_arm_a: Mapping[str, Any],
    prev_rung_arm_b: Mapping[str, Any],
    curr_rung_arm_a: Mapping[str, Any],
    curr_rung_arm_b: Mapping[str, Any],
    *,
    min_axis_gain: float = 0.02,
) -> dict[str, Any]:
    """Preregistered stopping rule for the 100K -> 500K -> 2M ladder:
    Stop scaling if held-out dev gains flatten (no axis improves by >= min_axis_gain on either arm,
    OR both arms fail admissibility while degrading on formal/FA axes).
    """
    def _axes(m: Mapping[str, Any]) -> dict[str, float]:
        return {
            "unseen_theorem_family": float(m["unseen_theorem_family"]["pass_rate"]),
            "equivalent_rewrite_pair": float(m["equivalent_rewrite"]["pair_both_correct_rate"]),
            "wrong_premise_reject": 1.0 - float(m["wrong_premise_rejection"]["false_acceptance_rate"]),
            "proof_completion_lean": float(m["proof_completion_lean"]["kernel_pass_rate"]),
            "ordinary_numerical": float(m["ordinary_numerical"]["pass_rate"]),
        }

    da = {k: round(_axes(curr_rung_arm_a)[k] - _axes(prev_rung_arm_a)[k], 6) for k in _axes(curr_rung_arm_a)}
    db = {k: round(_axes(curr_rung_arm_b)[k] - _axes(prev_rung_arm_b)[k], 6) for k in _axes(curr_rung_arm_b)}
    max_gain_a = max(da.values())
    max_gain_b = max(db.values())
    mean_gain_a = sum(da.values()) / len(da)
    mean_gain_b = sum(db.values()) / len(db)

    # Flattened if max axis gain < min_axis_gain on BOTH arms OR net mean axis gain <= 0 on BOTH arms
    flattened = (max_gain_a < min_axis_gain and max_gain_b < min_axis_gain) or (
        mean_gain_a <= 0.005 and mean_gain_b <= 0.005 and max(max_gain_a, max_gain_b) < 2 * min_axis_gain
    )
    return {
        "flattened": flattened,
        "decision": "STOP_SCALING_FLATTENED" if flattened else "CONTINUE_TO_NEXT_RUNG",
        "min_axis_gain_threshold": min_axis_gain,
        "arm_a_deltas_vs_prev_rung": da,
        "arm_b_deltas_vs_prev_rung": db,
        "arm_a_max_axis_gain": round(max_gain_a, 6),
        "arm_b_max_axis_gain": round(max_gain_b, 6),
        "arm_a_mean_axis_delta": round(mean_gain_a, 6),
        "arm_b_mean_axis_delta": round(mean_gain_b, 6),
    }
