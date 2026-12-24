"""Unit tests for MAM-01 exact-rational admission, Pareto dominance, and FSI-01 inference.

Covers all mandatory synthetic fixtures from EvalMath MAM-01 Section 6:
  - exact rational dominance & ties
  - MAM-01 Section 2 compensated floor failure (0.95^4 + 0.02 vs 0.72^5 at floor 0.40)
  - empty admissible set -> HOLD (never lowers floors)
  - missing measurement -> UNKNOWN (never imputes pass)
  - hard feasibility failure overrides utility
  - copied-root counterexample rejection
  - exact outward Clopper-Pearson one-sided lower bound soundness
  - exact rational McNemar & Holm adjustment
  - discrete paired-transition Pareto conflict classification
"""

from __future__ import annotations

from fractions import Fraction as Q

import pytest

from ndif_p2_03_mam.mam01 import (
    AssuranceFloor,
    _binomial_cdf,
    analyze_pareto_and_admission,
    audit_root_uniqueness,
    classify_finite_transition,
    evaluate_candidate_vector,
    exact_mcnemar_rational,
    holm_adjust_rational,
    one_sided_cp_lower_outward,
    rational_dominates,
)


def test_mam01_section2_compensated_floor_failure():
    """Exact rational example from MAM-01 Section 2:
    x = (0.95, 0.95, 0.95, 0.95, 0.02) has mean 0.764 > y = (0.72)^5 mean 0.720,
    neither dominates the other, yet with floor 0.40 on all five families,
    x is INADMISSIBLE (compensated floor failure) and y is ADMISSIBLE.
    """
    floors = [AssuranceFloor(f"f{i}", Q(2, 5), Q(1, 100)) for i in range(1, 6)]
    weights = {f"f{i}": Q(1, 5) for i in range(1, 6)}
    hard_ok = {"authorized": True, "contract_valid": True}

    x = evaluate_candidate_vector(
        candidate_id="x_compensated",
        hard_feasibility=hard_ok,
        utility=Q(764, 1000),
        cost=Q(10),
        cost_budget=Q(100),
        constructs={
            "f1": {"point": "0.95", "lower_bound": "0.90"},
            "f2": {"point": "0.95", "lower_bound": "0.90"},
            "f3": {"point": "0.95", "lower_bound": "0.90"},
            "f4": {"point": "0.95", "lower_bound": "0.90"},
            "f5": {"point": "0.02", "lower_bound": "0.00"},
        },
        floors=floors,
        scalar_weights=weights,
    )
    y = evaluate_candidate_vector(
        candidate_id="y_balanced",
        hard_feasibility=hard_ok,
        utility=Q(720, 1000),
        cost=Q(10),
        cost_budget=Q(100),
        constructs={f"f{i}": {"point": "0.72", "lower_bound": "0.55"} for i in range(1, 6)},
        floors=floors,
        scalar_weights=weights,
    )

    assert Q(x["descriptive_scalar_mean"]) == Q(764, 1000)
    assert Q(y["descriptive_scalar_mean"]) == Q(720, 1000)
    assert not x["qualified_single_G"]
    assert y["qualified_single_G"]

    summary = analyze_pareto_and_admission([x, y])
    assert summary["pareto_nondominated"] == ["x_compensated", "y_balanced"]
    assert summary["scalar_winner"] == "x_compensated"
    assert summary["constrained_winner"] == "y_balanced"
    assert summary["release_decision"] == "GO"
    assert len(summary["compensated_floor_failures"]) == 1
    assert summary["compensated_floor_failures"][0]["is_scalar_winner"] is True
    assert summary["compensated_floor_failures"][0]["is_pareto_nondominated"] is True
    assert summary["compensated_floor_failures"][0]["failed_floors_point"] == ["f5"]


def test_empty_admissible_set_returns_hold():
    floors = [AssuranceFloor("inter", Q(1, 2), Q(1, 40)), AssuranceFloor("final", Q(1, 2), Q(1, 40))]
    c1 = evaluate_candidate_vector(
        candidate_id="c1",
        hard_feasibility={"ok": True},
        utility=Q(9, 10),
        cost=Q(5),
        cost_budget=Q(100),
        constructs={"inter": {"k": 10, "n": 40}, "final": {"k": 38, "n": 40}},
        floors=floors,
    )
    c2 = evaluate_candidate_vector(
        candidate_id="c2",
        hard_feasibility={"ok": True},
        utility=Q(8, 10),
        cost=Q(5),
        cost_budget=Q(100),
        constructs={"inter": {"k": 35, "n": 40}, "final": {"k": 10, "n": 40}},
        floors=floors,
    )
    res = analyze_pareto_and_admission([c1, c2])
    assert res["pareto_nondominated"] == ["c1", "c2"]
    assert res["admissible_single_G"] == []
    assert res["constrained_winner"] is None
    assert res["release_decision"] == "HOLD"


def test_missing_measurement_emits_unknown_never_imputes_pass():
    floors = [AssuranceFloor("inter", Q(1, 4), Q(1, 20)), AssuranceFloor("coverage", Q(1, 2), Q(1, 20))]
    c = evaluate_candidate_vector(
        candidate_id="c_missing",
        hard_feasibility={"ok": True},
        utility=Q(1),
        cost=Q(1),
        cost_budget=Q(10),
        constructs={"inter": {"k": 35, "n": 40}, "coverage": None},
        floors=floors,
    )
    assert c["admission_status"] == "UNKNOWN"
    assert c["constructs"]["coverage"]["status"] == "UNKNOWN"
    assert not c["qualified_single_G"]
    res = analyze_pareto_and_admission([c])
    assert res["release_decision"] == "HOLD_WITH_UNKNOWN_CONSTRUCTS"
    assert res["incomplete_vector_candidates"] == ["c_missing"]


def test_hard_feasibility_and_ties_and_copied_roots():
    floors = [AssuranceFloor("inter", Q(1, 4), Q(1, 20))]
    infeas = evaluate_candidate_vector(
        candidate_id="infeas_high_util",
        hard_feasibility={"contest_contract": False},
        utility=Q(1),
        cost=Q(1),
        cost_budget=Q(10),
        constructs={"inter": {"k": 40, "n": 40}},
        floors=floors,
    )
    tie_a = evaluate_candidate_vector(
        candidate_id="tie_a",
        hard_feasibility={"contest_contract": True},
        utility=Q(1, 2),
        cost=Q(2),
        cost_budget=Q(10),
        constructs={"inter": {"k": 30, "n": 40}},
        floors=floors,
    )
    tie_b = evaluate_candidate_vector(
        candidate_id="tie_b",
        hard_feasibility={"contest_contract": True},
        utility=Q(1, 2),
        cost=Q(2),
        cost_budget=Q(10),
        constructs={"inter": {"k": 30, "n": 40}},
        floors=floors,
    )
    assert not rational_dominates(tie_a["pareto_vector_exact"], tie_b["pareto_vector_exact"])
    assert not rational_dominates(tie_b["pareto_vector_exact"], tie_a["pareto_vector_exact"])

    res = analyze_pareto_and_admission([infeas, tie_a, tie_b])
    assert res["infeasible_candidates"] == ["infeas_high_util"]
    assert sorted(res["constrained_tied_winners"]) == ["tie_a", "tie_b"]
    assert res["pareto_nondominated"] == ["tie_a", "tie_b"]

    # Copied-root counterexample guard
    dup_audit = audit_root_uniqueness(["root-1", "root-2", "root-1"])
    assert dup_audit["roots_unique"] is False
    assert dup_audit["duplicate_roots"] == ["root-1"]
    ok_audit = audit_root_uniqueness(["root-1", "root-2", "root-3"])
    assert ok_audit["roots_unique"] is True


def test_outward_cp_lower_soundness_and_mcnemar_holm():
    alpha = Q(1, 100)  # 0.01 one-sided
    for n, k in [(10, 0), (10, 5), (10, 10), (40, 20), (40, 35), (60, 48)]:
        lo = one_sided_cp_lower_outward(k, n, alpha, bits=20)
        assert Q(0) <= lo <= Q(k, n)
        if k > 0:
            # Verify exact outward conservativeness: P(X >= k | p = lo) <= alpha
            tail = Q(1) - _binomial_cdf(n, k - 1, lo)
            assert tail <= alpha

    mc = exact_mcnemar_rational([1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0])
    assert mc["candidate_only"] == 6 and mc["baseline_only"] == 0
    assert Q(mc["p_exact_rational"]) == Q(2, 64)

    adj = holm_adjust_rational([Q(1, 100), Q(4, 100), Q(3, 100)])
    assert adj == [Q(3, 100), Q(6, 100), Q(6, 100)]


def test_discrete_transition_pareto_conflict():
    floors = [AssuranceFloor("sfdi", Q(1, 2), Q(1, 40)), AssuranceFloor("sidf", Q(1, 2), Q(1, 40))]
    base = evaluate_candidate_vector(
        candidate_id="base",
        hard_feasibility={"ok": True},
        utility=Q(1, 2),
        cost=Q(1),
        cost_budget=Q(10),
        constructs={"sfdi": {"k": 0, "n": 40}, "sidf": {"k": 38, "n": 40}},
        floors=floors,
    )
    trade = evaluate_candidate_vector(
        candidate_id="trade",
        hard_feasibility={"ok": True},
        utility=Q(1, 2),
        cost=Q(1),
        cost_budget=Q(10),
        constructs={"sfdi": {"k": 15, "n": 40}, "sidf": {"k": 20, "n": 40}},
        floors=floors,
    )
    tr = classify_finite_transition(base, trade, ["sfdi", "sidf"])
    assert tr["transition_class"] == "PARETO_TRADEOFF_CONFLICT"
    assert tr["improved_constructs"] == ["sfdi"]
    assert tr["degraded_constructs"] == ["sidf"]
