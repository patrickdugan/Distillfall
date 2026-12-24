"""Exact-rational MAM-01 multi-objective admission, Pareto dominance, and FSI-01 inference.

Implements the mathematical framework of EvalMath MAM-01
(MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18):
  - Multi-objective vector F(x) = (u(x), -c(x), a_1(x), ..., a_k(x)) in exact rationals.
  - Hard feasibility predicate I(hard feasibility) separated from exchangeable rewards.
  - Exact outward rational one-sided Clopper-Pearson lower bounds L_i(x) for independent
    paired binary constructs with union-bound simultaneous error control (sum_i alpha_i <= alpha).
  - Constrained qualification gate G(x) = I(feasible) * prod_i I(L_i(x) >= t_i),
    explicitly returning UNKNOWN when a construct measurement is missing and HOLD when
    no feasible candidate clears all predeclared floors (never lowering floors post-hoc).
  - Exact rational Pareto dominance, nondominated front, scalar vs constrained ranking
    comparison, compensated floor failure detection, and copied-root integrity audit.
  - Exact rational two-sided McNemar test and Holm step-down familywise p-value adjustment
    matching EvalMath FSI-01 (spiral_ln/evaluation_finite_sample.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Any, Mapping, Sequence


def to_rational(v: object, field: str = "value") -> Q:
    if isinstance(v, bool):
        raise ValueError(f"{field}: boolean is not a rational number")
    if isinstance(v, Q):
        return v
    if isinstance(v, int):
        return Q(v)
    if isinstance(v, str):
        return Q(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"{field}: non-finite float {v}")
        return Q(str(v))
    raise ValueError(f"{field}: unsupported type {type(v).__name__}")


def _binomial_cdf(n: int, k: int, p: Q) -> Q:
    if k < 0:
        return Q(0)
    if k >= n:
        return Q(1)
    return sum((Q(math.comb(n, j)) * (p ** j) * ((Q(1) - p) ** (n - j)) for j in range(k + 1)), Q(0))


def one_sided_cp_lower_outward(k: int, n: int, alpha: Q, bits: int = 20) -> Q:
    """Exact outward rational one-sided lower confidence bound for Binomial(n, p).

    Guarantees P_p(L(K) > p) <= alpha for every p in [0, 1], with returned L <= true exact
    Clopper-Pearson lower bound (outward conservative enclosure, resolution 2^-bits).
    For k == 0 returns Q(0). For n == 0 raises ValueError (callers must emit UNKNOWN).
    """
    if type(n) is not int or n < 1:
        raise ValueError("n must be an integer >= 1")
    if type(k) is not int or not (0 <= k <= n):
        raise ValueError(f"k={k} out of range [0, {n}]")
    alpha_q = to_rational(alpha, "alpha")
    if not (Q(0) < alpha_q < Q(1)):
        raise ValueError(f"alpha={alpha_q} must lie strictly in (0, 1)")
    if k == 0:
        return Q(0)
    lo, hi = Q(0), Q(1)
    for _ in range(bits):
        mid = (lo + hi) / 2
        # Upper tail P(X >= k | p=mid) = 1 - P(X <= k-1 | p=mid)
        if Q(1) - _binomial_cdf(n, k - 1, mid) < alpha_q:
            lo = mid
        else:
            hi = mid
    return lo


def two_sided_cp_bracket(k: int, n: int, alpha: Q, bits: int = 18) -> dict[str, Q]:
    """Exact outward rational two-sided Clopper-Pearson bracket [L_out, U_out]."""
    alpha_q = to_rational(alpha, "alpha")
    half = alpha_q / 2
    lo = one_sided_cp_lower_outward(k, n, half, bits=bits)
    if k == n:
        hi = Q(1)
    else:
        a, b = Q(0), Q(1)
        for _ in range(bits):
            m = (a + b) / 2
            if _binomial_cdf(n, k, m) >= half:
                a = m
            else:
                b = m
        hi = b
    return {"lower_outward": lo, "upper_outward": hi, "alpha": alpha_q, "resolution": Q(1, 2 ** bits)}


def binomial_two_sided_exact(k: int, n: int) -> Q:
    """Exact rational two-sided sign test p-value for k successes in n fair flips."""
    if type(n) is not int or n < 0:
        raise ValueError("n must be integer >= 0")
    if type(k) is not int or not (0 <= k <= n):
        raise ValueError("k out of range [0, n]")
    if n == 0:
        return Q(1)
    m = min(k, n - k)
    num = 2 * sum(math.comb(n, j) for j in range(m + 1))
    return Q(min(num, 2 ** n), 2 ** n)


def exact_mcnemar_rational(candidate: Sequence[int], baseline: Sequence[int]) -> dict[str, Any]:
    """Exact rational paired McNemar test on independent binary pairs."""
    if len(candidate) != len(baseline) or len(candidate) == 0:
        raise ValueError("paired binary sequences must have identical positive length")
    if any(type(x) is not int or x not in (0, 1) for x in (*candidate, *baseline)):
        raise ValueError("paired outcomes must be 0/1 ints")
    wins = sum(1 for c, b in zip(candidate, baseline) if c == 1 and b == 0)
    losses = sum(1 for c, b in zip(candidate, baseline) if c == 0 and b == 1)
    ties = len(candidate) - wins - losses
    n = len(candidate)
    p = binomial_two_sided_exact(wins, wins + losses)
    delta = Q(sum(candidate) - sum(baseline), n)
    return {
        "n_pairs": n,
        "candidate_pass": sum(candidate),
        "baseline_pass": sum(baseline),
        "candidate_only": wins,
        "baseline_only": losses,
        "ties": ties,
        "discordant": wins + losses,
        "delta_exact": str(delta),
        "delta_float": round(float(delta), 6),
        "p_exact_rational": str(p),
        "p_exact_float": round(float(p), 6),
    }


def holm_adjust_rational(p_values: Sequence[Q | str | int]) -> list[Q]:
    """Exact familywise Holm step-down p-value adjustment preserving input order."""
    if not p_values:
        raise ValueError("at least one p-value required")
    vals = [to_rational(v, "p_value") for v in p_values]
    order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
    out = [Q(0)] * len(vals)
    running = Q(0)
    m = len(vals)
    for rank, idx in enumerate(order):
        running = min(Q(1), max(running, (m - rank) * vals[idx]))
        out[idx] = running
    return out


def audit_root_uniqueness(root_ids: Sequence[str]) -> dict[str, Any]:
    """Reject copied-root inflation (MAM-01 §6 counterexample guard)."""
    seen: dict[str, int] = {}
    dups: list[str] = []
    for rid in root_ids:
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("root_id must be a non-empty string")
        seen[rid] = seen.get(rid, 0) + 1
        if seen[rid] == 2:
            dups.append(rid)
    return {
        "n_records": len(root_ids),
        "n_unique_roots": len(seen),
        "duplicate_roots": sorted(dups),
        "roots_unique": len(dups) == 0,
    }


@dataclass(frozen=True)
class AssuranceFloor:
    name: str
    floor: Q
    alpha: Q
    description: str = ""


def evaluate_candidate_vector(
    *,
    candidate_id: str,
    hard_feasibility: Mapping[str, bool],
    utility: Q | None,
    cost: Q | None,
    cost_budget: Q,
    constructs: Mapping[str, Mapping[str, Any] | None],
    floors: Sequence[AssuranceFloor],
    comparison_family_size: int = 1,
    scalar_weights: Mapping[str, Q] | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate under MAM-01 constrained vector admission.

    Each entry in `constructs[name]` is either:
      - None -> missing oracle / measurement => status 'UNKNOWN' (never imputed as pass)
      - {"k": int, "n": int} -> exact Bernoulli count on n independent units; computes point k/n,
        single-candidate simultaneous outward LCB at floor.alpha, AND family-adjusted LCB at
        floor.alpha / comparison_family_size.
      - {"point": Q|str, "lower_bound": Q|str|None} -> precomputed exact rational construct.
    """
    if comparison_family_size < 1:
        raise ValueError("comparison_family_size must be >= 1")
    total_alpha = sum((f.alpha for f in floors), Q(0))
    if total_alpha > Q(1):
        raise ValueError(f"Union-bound alpha sum exceeds 1: {total_alpha}")

    failed_hard = sorted(k for k, ok in hard_feasibility.items() if ok is not True)
    hard_ok = len(failed_hard) == 0

    cost_ok: bool | None
    if cost is None:
        cost_ok = None
    else:
        cost_ok = cost <= cost_budget

    coord_reports: dict[str, dict[str, Any]] = {}
    any_unknown = (utility is None) or (cost is None)
    all_floors_point_met = True
    all_floors_lcb_met = True
    all_floors_family_lcb_met = True
    failed_floors_point: list[str] = []
    failed_floors_lcb: list[str] = []
    unknown_constructs: list[str] = []

    for fl in floors:
        raw = constructs.get(fl.name)
        if raw is None:
            any_unknown = True
            all_floors_point_met = False
            all_floors_lcb_met = False
            all_floors_family_lcb_met = False
            unknown_constructs.append(fl.name)
            coord_reports[fl.name] = {
                "status": "UNKNOWN",
                "floor": str(fl.floor),
                "alpha": str(fl.alpha),
                "point": None,
                "lcb_single": None,
                "lcb_family": None,
                "passes_point": False,
                "passes_lcb_single": False,
                "passes_lcb_family": False,
            }
            continue

        if "k" in raw and "n" in raw:
            k, n = int(raw["k"]), int(raw["n"])
            if n <= 0:
                any_unknown = True
                all_floors_point_met = False
                all_floors_lcb_met = False
                all_floors_family_lcb_met = False
                unknown_constructs.append(fl.name)
                coord_reports[fl.name] = {
                    "status": "UNKNOWN",
                    "reason": "zero_independent_units",
                    "floor": str(fl.floor),
                    "alpha": str(fl.alpha),
                    "point": None,
                    "lcb_single": None,
                    "lcb_family": None,
                    "passes_point": False,
                    "passes_lcb_single": False,
                    "passes_lcb_family": False,
                }
                continue
            pt = Q(k, n)
            lcb_single = one_sided_cp_lower_outward(k, n, fl.alpha)
            lcb_family = one_sided_cp_lower_outward(k, n, fl.alpha / comparison_family_size)
            meta = {"k": k, "n": n}
        else:
            pt = to_rational(raw["point"], f"{fl.name}.point") if raw.get("point") is not None else None
            lcb_single = (
                to_rational(raw["lower_bound"], f"{fl.name}.lower_bound")
                if raw.get("lower_bound") is not None
                else None
            )
            lcb_family = (
                to_rational(raw["lower_bound_family"], f"{fl.name}.lower_bound_family")
                if raw.get("lower_bound_family") is not None
                else lcb_single
            )
            meta = {}
            if pt is None or lcb_single is None:
                any_unknown = True
                all_floors_point_met = False
                all_floors_lcb_met = False
                all_floors_family_lcb_met = False
                unknown_constructs.append(fl.name)
                coord_reports[fl.name] = {
                    "status": "UNKNOWN",
                    "floor": str(fl.floor),
                    "alpha": str(fl.alpha),
                    "point": str(pt) if pt is not None else None,
                    "lcb_single": str(lcb_single) if lcb_single is not None else None,
                    "lcb_family": str(lcb_family) if lcb_family is not None else None,
                    "passes_point": False,
                    "passes_lcb_single": False,
                    "passes_lcb_family": False,
                }
                continue

        pass_pt = pt >= fl.floor
        pass_lcb = lcb_single >= fl.floor
        pass_fam = lcb_family >= fl.floor
        if not pass_pt:
            all_floors_point_met = False
            failed_floors_point.append(fl.name)
        if not pass_lcb:
            all_floors_lcb_met = False
            failed_floors_lcb.append(fl.name)
        if not pass_fam:
            all_floors_family_lcb_met = False

        status = "PASS" if pass_lcb else ("POINT_ABOVE_LCB_BELOW" if pass_pt else "FAIL_BELOW_FLOOR")
        coord_reports[fl.name] = {
            **meta,
            "status": status,
            "floor": str(fl.floor),
            "floor_float": round(float(fl.floor), 4),
            "alpha": str(fl.alpha),
            "point": str(pt),
            "point_float": round(float(pt), 4),
            "lcb_single": str(lcb_single),
            "lcb_single_float": round(float(lcb_single), 4),
            "lcb_family": str(lcb_family),
            "lcb_family_float": round(float(lcb_family), 4),
            "passes_point": pass_pt,
            "passes_lcb_single": pass_lcb,
            "passes_lcb_family": pass_fam,
        }

    # Optional descriptive scalar linear score S(s) = sum_i w_i s_i (strictly descriptive!)
    scalar_score: Q | None = None
    if scalar_weights:
        wsum = sum(scalar_weights.values(), Q(0))
        if wsum != Q(1):
            raise ValueError(f"scalar_weights must sum to 1, got {wsum}")
        if all(coord_reports.get(k, {}).get("point") is not None for k in scalar_weights):
            scalar_score = sum(
                (w * Q(coord_reports[k]["point"]) for k, w in scalar_weights.items()),
                Q(0),
            )

    if not hard_ok:
        admission_status = "INFEASIBLE"
        qualified_single = False
        qualified_family = False
    elif any_unknown:
        admission_status = "UNKNOWN"
        qualified_single = False
        qualified_family = False
    elif not cost_ok:
        admission_status = "OVER_BUDGET"
        qualified_single = False
        qualified_family = False
    elif all_floors_lcb_met:
        admission_status = "QUALIFIED"
        qualified_single = True
        qualified_family = all_floors_family_lcb_met
    else:
        admission_status = "HOLD_FLOOR_FAILURE"
        qualified_single = False
        qualified_family = False

    # Build exact Pareto vector F(x) = [u(x), -c(x), a_1(x), ..., a_k(x)]
    pareto_vec: dict[str, Q | None] = {
        "utility": utility,
        "neg_cost": (-cost if cost is not None else None),
    }
    for fl in floors:
        pstr = coord_reports[fl.name]["point"]
        pareto_vec[fl.name] = Q(pstr) if pstr is not None else None

    return {
        "candidate_id": candidate_id,
        "hard_feasible": hard_ok,
        "failed_hard_constraints": failed_hard,
        "utility": str(utility) if utility is not None else None,
        "utility_float": round(float(utility), 4) if utility is not None else None,
        "cost": str(cost) if cost is not None else None,
        "cost_float": round(float(cost), 4) if cost is not None else None,
        "cost_budget": str(cost_budget),
        "within_budget": cost_ok,
        "union_bound_alpha_total": str(total_alpha),
        "comparison_family_size": comparison_family_size,
        "constructs": coord_reports,
        "all_floors_point_met": all_floors_point_met and not any_unknown,
        "all_floors_lcb_single_met": all_floors_lcb_met and not any_unknown,
        "all_floors_lcb_family_met": all_floors_family_lcb_met and not any_unknown,
        "failed_floors_point": failed_floors_point,
        "failed_floors_lcb": failed_floors_lcb,
        "unknown_constructs": unknown_constructs,
        "qualified_single_G": qualified_single,
        "qualified_family_G": qualified_family,
        "admission_status": admission_status,
        "descriptive_scalar_mean": str(scalar_score) if scalar_score is not None else None,
        "descriptive_scalar_mean_float": round(float(scalar_score), 4) if scalar_score is not None else None,
        "pareto_vector_exact": {k: (str(v) if v is not None else None) for k, v in pareto_vec.items()},
    }


def rational_dominates(vec_a: Mapping[str, str | Q | None], vec_b: Mapping[str, str | Q | None]) -> bool:
    """Exact rational Pareto dominance: a dominates b iff a_j >= b_j for all j and > for at least one.

    Returns False if any coordinate is missing (None) in either vector (no imputation!).
    Identical vectors (ties) do NOT dominate each other.
    """
    keys = list(vec_a.keys())
    if set(keys) != set(vec_b.keys()):
        raise ValueError("Pareto vectors must share identical coordinate keys")
    strictly_better = False
    for k in keys:
        va, vb = vec_a[k], vec_b[k]
        if va is None or vb is None:
            return False
        qa, qb = to_rational(va, k), to_rational(vb, k)
        if qa < qb:
            return False
        if qa > qb:
            strictly_better = True
    return strictly_better


def analyze_pareto_and_admission(
    candidates: Sequence[Mapping[str, Any]],
    *,
    pareto_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute exact Pareto front, scalar ranking vs constrained MAM-01 ranking,
    compensated floor failures, and overall GO / HOLD release decision."""
    feasible = [c for c in candidates if c["hard_feasible"]]
    infeasible = [c["candidate_id"] for c in candidates if not c["hard_feasible"]]

    def _proj(c: Mapping[str, Any]) -> dict[str, str | None]:
        pv = c["pareto_vector_exact"]
        if pareto_keys is None:
            return dict(pv)
        return {k: pv.get(k) for k in pareto_keys}

    # Exact pairwise dominance among hard-feasible candidates
    dominated_by: dict[str, list[str]] = {c["candidate_id"]: [] for c in feasible}
    incomplete_ids: list[str] = []
    for c in feasible:
        if any(v is None for v in _proj(c).values()):
            incomplete_ids.append(c["candidate_id"])

    for ci in feasible:
        vi = _proj(ci)
        for cj in feasible:
            if ci["candidate_id"] == cj["candidate_id"]:
                continue
            if rational_dominates(_proj(cj), vi):
                dominated_by[ci["candidate_id"]].append(cj["candidate_id"])

    nondominated = sorted(
        cid for cid, doms in dominated_by.items()
        if len(doms) == 0 and cid not in incomplete_ids
    )

    # Scalar ranking (descriptive only, sorted descending by descriptive_scalar_mean then candidate_id)
    scalar_eligible = [c for c in feasible if c.get("descriptive_scalar_mean") is not None]
    scalar_ranked = sorted(
        scalar_eligible,
        key=lambda c: (Q(c["descriptive_scalar_mean"]), c["candidate_id"]),
        reverse=True,
    )
    scalar_winner_id = scalar_ranked[0]["candidate_id"] if scalar_ranked else None

    # Constrained MAM-01 admissible set {x : G(x) == 1 and c(x) <= B}
    admissible_single = [c for c in feasible if c["qualified_single_G"]]
    admissible_family = [c for c in feasible if c["qualified_family_G"]]

    admissible_ranked = sorted(
        admissible_single,
        key=lambda c: (
            Q(c["utility"]) if c["utility"] is not None else Q(-10 ** 9),
            -Q(c["cost"]) if c["cost"] is not None else Q(-10 ** 9),
            c["candidate_id"],
        ),
        reverse=True,
    )

    # Detect compensated floor failures: scalar winner (or Pareto nondominated) that FAILS G(x)=1
    compensated_floor_failures = []
    for c in feasible:
        if not c["qualified_single_G"] and c["admission_status"] == "HOLD_FLOOR_FAILURE":
            compensated_floor_failures.append({
                "candidate_id": c["candidate_id"],
                "descriptive_scalar_mean": c["descriptive_scalar_mean_float"],
                "is_scalar_winner": c["candidate_id"] == scalar_winner_id,
                "is_pareto_nondominated": c["candidate_id"] in nondominated,
                "failed_floors_point": c["failed_floors_point"],
                "failed_floors_lcb": c["failed_floors_lcb"],
            })

    if admissible_ranked:
        best_u = Q(admissible_ranked[0]["utility"])
        tied_winners = [c["candidate_id"] for c in admissible_ranked if Q(c["utility"]) == best_u]
        decision = "GO"
        selected_id = admissible_ranked[0]["candidate_id"]
    elif any(c["admission_status"] == "UNKNOWN" for c in feasible):
        tied_winners = []
        decision = "HOLD_WITH_UNKNOWN_CONSTRUCTS"
        selected_id = None
    else:
        tied_winners = []
        decision = "HOLD"
        selected_id = None

    return {
        "n_candidates_total": len(candidates),
        "n_hard_feasible": len(feasible),
        "infeasible_candidates": infeasible,
        "incomplete_vector_candidates": sorted(incomplete_ids),
        "pareto_nondominated": nondominated,
        "dominated_by": {k: sorted(v) for k, v in dominated_by.items()},
        "descriptive_scalar_ranking": [
            {
                "candidate_id": c["candidate_id"],
                "scalar_mean_exact": c["descriptive_scalar_mean"],
                "scalar_mean_float": c["descriptive_scalar_mean_float"],
                "qualified_single_G": c["qualified_single_G"],
            }
            for c in scalar_ranked
        ],
        "scalar_winner": scalar_winner_id,
        "admissible_single_G": [c["candidate_id"] for c in admissible_ranked],
        "admissible_family_G": [c["candidate_id"] for c in admissible_family],
        "constrained_winner": selected_id,
        "constrained_tied_winners": tied_winners,
        "compensated_floor_failures": compensated_floor_failures,
        "release_decision": decision,
    }


def classify_finite_transition(
    cand_a: Mapping[str, Any],
    cand_b: Mapping[str, Any],
    construct_names: Sequence[str],
) -> dict[str, Any]:
    """MAM-01 §3 discrete paired-transition tradeoff check from baseline `cand_a` to `cand_b`."""
    deltas: dict[str, dict[str, Any]] = {}
    pos, neg, zero, unk = [], [], [], []
    for name in construct_names:
        ca = cand_a["constructs"].get(name)
        cb = cand_b["constructs"].get(name)
        if not ca or not cb or ca.get("point") is None or cb.get("point") is None:
            unk.append(name)
            deltas[name] = {"delta_exact": None, "direction": "UNKNOWN"}
            continue
        d = Q(cb["point"]) - Q(ca["point"])
        if d > 0:
            pos.append(name)
            direction = "IMPROVED"
        elif d < 0:
            neg.append(name)
            direction = "DEGRADED"
        else:
            zero.append(name)
            direction = "UNCHANGED"
        deltas[name] = {"delta_exact": str(d), "delta_float": round(float(d), 4), "direction": direction}

    if unk:
        summary = "UNRESOLVED_MISSING_CONSTRUCT"
    elif pos and not neg and not zero:
        summary = "STRICT_COMMON_IMPROVEMENT"
    elif pos and not neg:
        summary = "WEAK_PARETO_IMPROVEMENT"
    elif neg and not pos:
        summary = "STRICT_OR_WEAK_REGRESSION"
    elif pos and neg:
        summary = "PARETO_TRADEOFF_CONFLICT"
    else:
        summary = "NO_CHANGE"

    return {
        "from_candidate": cand_a["candidate_id"],
        "to_candidate": cand_b["candidate_id"],
        "transition_class": summary,
        "improved_constructs": pos,
        "degraded_constructs": neg,
        "unchanged_constructs": zero,
        "unknown_constructs": unk,
        "deltas": deltas,
    }
