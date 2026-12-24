"""Unit tests for NDIF-P2-04 measurement-control study on fresh benign roots."""

from __future__ import annotations

from pathlib import Path

from ndif_p2_03_mam.scoring import score_pair_suite
from ndif_p2_04_mc.benchmark import CONFIRM_NOUNS, DEV_NOUNS, generate_fresh_splits
from ndif_p2_04_mc.measurement_controls import (
    decompose_pair_level_attribution,
    score_pair_suite_borda_layer_blind,
    score_single_item_borda_layer_blind,
    score_visit_indexed_construct_control,
    simultaneous_joint_floor_summary,
)


def test_fresh_splits_zero_overlap_against_all_prior_runs():
    repo = Path(__file__).resolve().parents[1]
    prior_dirs = [
        repo / "runs" / "ndif-p2-01",
        repo / "runs" / "ndif-p2-02",
        repo / "runs" / "ndif-p2-03-mam",
    ]
    sib = repo.parent / "Distillfall-ndif-p2-03" / "runs" / "ndif-p2-03"
    if sib.exists():
        prior_dirs.append(sib)

    splits, audit = generate_fresh_splits(prior_dirs=prior_dirs)
    assert audit["overlap_with_all_prior_campaigns"] == 0
    assert audit["total_new_pair_roots"] == 184
    assert audit["total_new_unique_prompts"] == 368
    assert len(splits["dev_sfdi"]) == 32 and len(splits["dev_sidf"]) == 32
    assert len(splits["confirm_sfdi"]) == 60 and len(splits["confirm_sidf"]) == 60
    assert set(DEV_NOUNS).isdisjoint(set(CONFIRM_NOUNS))


def test_borda_layer_blind_vs_plurality_and_4way_attribution():
    opts = ["42", "40", "37", "31", "49"]
    # Line 1 ranks M=42 at #1 and F=37 at #4; Line 2 ranks F=37 at #1 and M=42 absent.
    # Unweighted plurality ties 1-1 (abstain_tie), whereas layer-blind Borda breaks tie in favor of 37 (1+1/4 > 1)!
    readouts = [
        {"layer": 44, "tokens": ["42", "x", "y", "37", "z", "a", "b", "c", "d", "e"], "invalid": False},
        {"layer": 46, "tokens": ["37", "x", "y", "z", "a", "b", "c", "d", "e", "f"], "invalid": False},
    ]
    b = score_single_item_borda_layer_blind(
        item_id="t1", options=opts, gold="42", contrast="40", decoy="37", readouts=readouts
    )
    assert b["outcome"] == "error_decoy" and b["decisive"] and not b["pass"]

    # Exact 4-way pair-level attribution test on 4 synthetic pairs covering all 4 states
    repo = Path(__file__).resolve().parents[1]
    splits, _ = generate_fresh_splits(prior_dirs=[repo / "runs" / "ndif-p2-03-mam"], n_dev_per_family=1, n_confirm_per_family=1)
    pairs = splits["confirm_sfdi"]  # 4 pairs (1/family)
    ro = {}
    # Pair 0: both pass (v44=M, v46=M)
    # Pair 1: aggregation eliminated (v44=M, v46=F -> tie on [44,46], pass on [44])
    # Pair 2: tested_method_unreadable (v44=F, v46=F)
    # Pair 3: model_behavioral_fail (B_p = False)
    for idx, p in enumerate(pairs):
        for side in ("item_a", "item_b"):
            it = p[side]
            m, f = it["intermediate"], it["final"]
            if idx == 0:
                lines = [{"layer": 44, "tokens": [m] + ["zzz"] * 9, "invalid": False}, {"layer": 46, "tokens": [m] + ["zzz"] * 9, "invalid": False}]
            elif idx == 1:
                lines = [{"layer": 44, "tokens": [m] + ["zzz"] * 9, "invalid": False}, {"layer": 46, "tokens": [f] + ["zzz"] * 9, "invalid": False}]
            else:
                lines = [{"layer": 44, "tokens": [f] + ["zzz"] * 9, "invalid": False}, {"layer": 46, "tokens": [f] + ["zzz"] * 9, "invalid": False}]
            ro[it["id"]] = lines

    off = score_pair_suite(pairs, ro, mode="sfdi_inter", allowed_visits=[44, 46])
    ctl = score_visit_indexed_construct_control(pairs, ro, mode="sfdi_inter", construct_visits=[44])
    borda = score_pair_suite_borda_layer_blind(pairs, ro, mode="sfdi_inter", allowed_visits=[44, 46])
    assert ctl["official_contest_score"] is False
    assert borda["official_contest_score"] is False

    beh = {pairs[0]["pair_id"]: True, pairs[1]["pair_id"]: True, pairs[2]["pair_id"]: True, pairs[3]["pair_id"]: False}
    attr = decompose_pair_level_attribution(official_score=off, construct_control_score=ctl, behavioral_solved_by_pair=beh)
    cc = attr["overall"]["category_counts"]
    assert cc == {
        "both_pass": 1,
        "model_behavioral_fail": 1,
        "official_aggregation_eliminated": 1,
        "tested_method_unreadable": 1,
    }
    assert sum(cc.values()) == 4
    assert attr["overall"]["aggregation_eliminated_reasons"] == {"abstain_tie_unresolved": 1}

    jf = simultaneous_joint_floor_summary(sfdi_score=ctl, sidf_score=off)
    assert jf["sfdi"]["k"] == 2 and jf["sfdi"]["n"] == 4
