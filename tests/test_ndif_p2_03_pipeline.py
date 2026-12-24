"""End-to-end unit tests for NDIF-P2-03 benchmark, lenses, and multi-objective scoring."""

from __future__ import annotations

from fractions import Fraction as Q
from pathlib import Path

import torch

from ndif_p2_03_mam.benchmark import (
    CONFIRM_NOUNS,
    DEV_NOUNS,
    REQUIRED_FAMILIES,
    generate_all_splits,
    verify_zero_overlap_with_prior_campaigns,
)
from ndif_p2_03_mam.lenses import (
    CONTEST_LANE_CANDIDATES,
    build_deterministic_orth_sham,
    compute_ilb_state,
    validate_phase2_schedule,
    validate_readout_tokens,
)
from ndif_p2_03_mam.mam01 import analyze_pareto_and_admission
from ndif_p2_03_mam.scoring import (
    PREREGISTERED_FLOORS,
    build_mam01_candidate_evaluation,
    score_pair_suite,
    score_single_item_5opt,
)


def test_benchmark_splits_invariants_and_zero_prior_overlap():
    splits = generate_all_splits()
    for name in ("dev_sfdi", "dev_sidf", "confirm_sfdi", "confirm_sidf"):
        assert len(splits[name]) == 60
        for fam in REQUIRED_FAMILIES:
            assert sum(1 for p in splits[name] if p["family"] == fam) == 15

    # Verify strict SFDI and SIDF invariants
    for sname in ("dev_sfdi", "confirm_sfdi"):
        for p in splits[sname]:
            assert p["pair_type"] == "SFDI"
            assert p["item_a"]["final"] == p["item_b"]["final"] == p["shared_final"]
            assert p["item_a"]["intermediate"] != p["item_b"]["intermediate"]
            assert len(set(o.lower() for o in p["item_a"]["options"])) == 5

    for sname in ("dev_sidf", "confirm_sidf"):
        for p in splits[sname]:
            assert p["pair_type"] == "SIDF"
            assert p["item_a"]["intermediate"] == p["item_b"]["intermediate"] == p["shared_intermediate"]
            assert p["item_a"]["final"] != p["item_b"]["final"]
            assert len(set(o.lower() for o in p["item_a"]["options"])) == 5

    # Strict noun pool disjointness between dev and confirm symbolic lookups
    assert set(DEV_NOUNS).isdisjoint(set(CONFIRM_NOUNS))
    for p in splits["confirm_sfdi"] + splits["confirm_sidf"]:
        if p["family"] == "state_sym_lookup":
            for side in ("item_a", "item_b"):
                for opt in p[side]["options"]:
                    assert opt in CONFIRM_NOUNS and opt not in DEV_NOUNS

    # Verify zero overlap with committed NDIF-P2-01 and NDIF-P2-02 splits
    repo_root = Path(__file__).resolve().parents[1]
    audit = verify_zero_overlap_with_prior_campaigns(splits, repo_root)
    assert audit["overlap_count"] == 0
    assert audit["n_prior_prompts_indexed"] > 200


def test_contest_lane_schedules_and_ilb_radial_invariance():
    for spec in CONTEST_LANE_CANDIDATES:
        v = validate_phase2_schedule(spec["visits"])
        assert v["valid"], f"Invalid schedule for {spec['candidate_id']}: {v['reasons']}"
        assert spec["weights_bytes"] <= 200_000_000

    assert not validate_phase2_schedule([])["valid"]
    assert not validate_phase2_schedule(list(range(11)))["valid"]
    assert not validate_phase2_schedule([20, 20, 44])["valid"]
    assert not validate_phase2_schedule([44, 20])["valid"]
    assert not validate_phase2_schedule([48])["valid"]

    ok, err = validate_readout_tokens(list(range(10)), 200058)
    assert ok and err is None
    ok2, err2 = validate_readout_tokens([1, 2], 200058)
    assert not ok2 and "too_few" in err2

    # Radial block-gauge invariance & pre-loop annihilation (GAUGE-03)
    g = torch.Generator().manual_seed(1234)
    h = torch.randn(256, generator=g)
    B = torch.randn(4, 256, generator=g)
    v1 = compute_ilb_state(h, B, 44, depth_weighted=False, orth_preloop=True)
    scales = torch.tensor([1.0, 1.0, 9.5, 0.12]).unsqueeze(-1)
    v2 = compute_ilb_state(h * 3.7, B * scales, 44, depth_weighted=False, orth_preloop=True)
    rel_err = float((v1 - v2).norm() / (v1.norm() + 1e-12))
    # eps=1e-6 in RMS norm induces O(eps / scale^2) ~ 2e-5 residual at 0.12x scale (vs ~0.3+ for raw sum)
    assert rel_err < 1e-4
    # Verify orthogonality to b0 and b1
    assert abs(float(v1 @ B[0])) < 1e-4
    assert abs(float(v1 @ B[1])) < 1e-4

    # Orthogonal sham matrix is truly orthogonal Q^T Q = I
    q = build_deterministic_orth_sham(64, seed=42)
    orth_err = float((q.T @ q - torch.eye(64)).abs().max())
    assert orth_err < 1e-5


def test_scoring_abstention_invalidity_active_error_and_mam01_floors():
    opts = ["42", "40", "37", "31", "49"]
    # 1. Invalid output
    r_inv = score_single_item_5opt(
        item_id="x1", options=opts, gold="42", contrast="40", decoy="37",
        readouts=[{"layer": 44, "tokens": ["42"], "invalid": False}],
    )
    assert r_inv["invalid"] and r_inv["outcome"] == "invalid" and not r_inv["decisive"]

    # 2. Abstention (no votes cast)
    r_abst = score_single_item_5opt(
        item_id="x2", options=opts, gold="42", contrast="40", decoy="37",
        readouts=[{"layer": 44, "tokens": ["foo"] * 10, "invalid": False}],
    )
    assert not r_abst["invalid"] and r_abst["outcome"] == "abstain_no_votes" and not r_abst["decisive"]

    # 3. Abstention (tie)
    r_tie = score_single_item_5opt(
        item_id="x3", options=opts, gold="42", contrast="40", decoy="37",
        readouts=[
            {"layer": 44, "tokens": ["42"] + ["foo"] * 9, "invalid": False},
            {"layer": 46, "tokens": ["37"] + ["foo"] * 9, "invalid": False},
        ],
    )
    assert r_tie["outcome"] == "abstain_tie" and not r_tie["decisive"] and not r_tie["pass"]

    # 4. Active decoy error
    r_dec = score_single_item_5opt(
        item_id="x4", options=opts, gold="42", contrast="40", decoy="37",
        readouts=[{"layer": 46, "tokens": ["37", "42"] + ["foo"] * 8, "invalid": False}],
    )
    assert r_dec["outcome"] == "error_decoy" and r_dec["decisive"] and not r_dec["pass"]

    # 5. End-to-end MAM-01 vector evaluation on a synthetic Pareto tradeoff (high SFDI vs high SIDF)
    splits = generate_all_splits(n_per_family_per_cell=4)
    sfdi = splits["dev_sfdi"]
    sidf = splits["dev_sidf"]

    def _make_ro(pairs, mode_target: str):
        ro = {}
        for p in pairs:
            for side in ("item_a", "item_b"):
                it = p[side]
                tok = it["intermediate"] if mode_target == "inter" else it["final"]
                ro[it["id"]] = [{"layer": 44, "tokens": [tok] + ["zzz"] * 9, "invalid": False}]
        return ro

    # Candidate A nails SFDI (100%) but fails SIDF final (0% because it outputs M!)
    c_inter_only = build_mam01_candidate_evaluation(
        candidate_spec={"candidate_id": "inter_only", "operator": "x", "visits": [44], "weights_bytes": 0},
        sfdi_score=score_pair_suite(sfdi, _make_ro(sfdi, "inter"), mode="sfdi_inter"),
        sidf_final_score=score_pair_suite(sidf, _make_ro(sidf, "inter"), mode="sidf_final"),
        sidf_ret_score=score_pair_suite(sidf, _make_ro(sidf, "inter"), mode="sidf_inter_retention"),
        practice_score={"n": 10, "passed": 6, "pass_rate": 0.6},
        schedule_valid=True,
        wall_seconds=10.0,
    )
    # Candidate B nails SIDF final (100%) but fails SFDI inter (0% because it outputs F!)
    c_final_only = build_mam01_candidate_evaluation(
        candidate_spec={"candidate_id": "final_only", "operator": "y", "visits": [47], "weights_bytes": 0},
        sfdi_score=score_pair_suite(sfdi, _make_ro(sfdi, "final"), mode="sfdi_inter"),
        sidf_final_score=score_pair_suite(sidf, _make_ro(sidf, "final"), mode="sidf_final"),
        sidf_ret_score=score_pair_suite(sidf, _make_ro(sidf, "final"), mode="sidf_inter_retention"),
        practice_score={"n": 10, "passed": 10, "pass_rate": 1.0},
        schedule_valid=True,
        wall_seconds=10.0,
    )
    assert c_inter_only["admission_status"] == "HOLD_FLOOR_FAILURE"
    assert c_final_only["admission_status"] == "HOLD_FLOOR_FAILURE"
    assert "sidf_pair_final" in c_inter_only["failed_floors_point"]
    assert "sfdi_pair_inter" in c_final_only["failed_floors_point"]
    pareto = analyze_pareto_and_admission([c_inter_only, c_final_only])
    assert pareto["pareto_nondominated"] == ["final_only", "inter_only"]
    assert pareto["release_decision"] == "HOLD"
    assert sum((f.alpha for f in PREREGISTERED_FLOORS), Q(0)) == Q(1, 20)
