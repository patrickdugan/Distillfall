"""Separate scientific measurement-control scorers & pair-level attribution for NDIF-P2-04.

Keeps the official Phase 2 contest scorer (`ndif_p2_03_mam.scoring.score_pair_suite`)
100% UNCHANGED and implements separate, explicitly non-official measurement controls on
the exact same single-position `read_pos` readout traces:
  1. `visit_indexed_construct_control`: prospectively dev-frozen single-visit (or compact
     visit-window) scoring per construct (SFDI intermediate vs SIDF final), isolating pure
     evaluator-aggregation loss from tested single-position lens readability.
  2. `layer_blind_borda_rank_control`: still 100% layer-blind (no visit indices used),
     replacing unweighted plurality (1 vote/line) with reciprocal-rank weighting across
     top-10 tokens (1/rank), isolating tie/equal-vote artifacts from layer-blindness itself.
  3. Exact pair-level 4-way attribution distinguishing:
       - model_behavioral_fail (B_p = 0)
       - tested_method_unreadable_at_read_pos (B_p = 1, fails even construct-specific visit control;
         explicitly a limitation of the tested lenses, NOT an information-theoretic ceiling)
       - official_aggregation_eliminated (B_p = 1, passes construct-specific visit control on
         the SAME trace, yet fails under the official contest plurality scorer)
       - both_scorers_pass (B_p = 1, passes both).
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as Q
from typing import Any, Mapping, Sequence

from ndif_p2_03_mam.mam01 import (
    exact_mcnemar_rational,
    one_sided_cp_lower_outward,
    two_sided_cp_bracket,
)
from ndif_p2_03_mam.scoring import (
    norm_token,
    score_pair_suite,
)


def cp95_dict(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "cp95": None}
    b = two_sided_cp_bracket(k, n, Q(1, 20), bits=16)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 4),
        "cp95": [round(float(b["lower_outward"]), 4), round(float(b["upper_outward"]), 4)],
    }


def score_single_item_borda_layer_blind(
    *,
    item_id: str,
    options: Sequence[str],
    gold: str,
    contrast: str | None,
    decoy: str | None,
    readouts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Layer-blind reciprocal-rank Borda scorer (100% layer-blind, exact rational weights 1/rank).

    Explicitly NOT an official contest score (`official_contest_score = False`).
    Each readout line awards exact rational weight Q(1, rank) to each option appearing in top-10
    (highest rank per line if duplicated). Unique strict argmax wins; exact tie fails.
    """
    opt_norms = [norm_token(o) for o in options]
    gold_idx = opt_norms.index(norm_token(gold))
    contrast_idx = opt_norms.index(norm_token(contrast)) if (contrast and norm_token(contrast) in opt_norms) else None
    decoy_idx = opt_norms.index(norm_token(decoy)) if (decoy and norm_token(decoy) in opt_norms) else None

    invalid_lines = 0 if readouts else 1
    scores: list[Q] = [Q(0) for _ in opt_norms]
    any_hit = False

    for ro in readouts:
        raw_toks = ro.get("tokens")
        if ro.get("invalid") or not isinstance(raw_toks, (list, tuple)) or len(raw_toks) < 10:
            invalid_lines += 1
            continue
        toks = [norm_token(t) for t in list(raw_toks)[:10]]
        for oi, on in enumerate(opt_norms):
            for rank_i, tn in enumerate(toks, start=1):
                if tn and tn == on:
                    scores[oi] += Q(1, rank_i)
                    any_hit = True
                    break

    item_invalid = invalid_lines > 0
    if item_invalid:
        outcome, passed, decisive = "invalid", False, False
    elif not any_hit:
        outcome, passed, decisive = "abstain_no_votes", False, False
    else:
        mx = max(scores)
        winners = [oi for oi, sc in enumerate(scores) if sc == mx]
        if len(winners) > 1:
            outcome, passed, decisive = "abstain_tie", False, False
        else:
            w = winners[0]
            decisive = True
            if w == gold_idx:
                outcome, passed = "pass", True
            elif decoy_idx is not None and w == decoy_idx:
                outcome, passed = "error_decoy", False
            elif contrast_idx is not None and w == contrast_idx:
                outcome, passed = "error_contrast", False
            else:
                outcome, passed = "error_distractor", False

    return {
        "id": item_id,
        "pass": passed,
        "decisive": decisive,
        "invalid": item_invalid,
        "outcome": outcome,
    }


def score_pair_suite_borda_layer_blind(
    pairs: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    mode: str,
    allowed_visits: Sequence[int],
    behavioral_solved_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Score pairs under the layer-blind reciprocal-rank Borda measurement control."""
    vset = set(int(v) for v in allowed_visits)
    rows = []
    for p in pairs:
        a, b = p["item_a"], p["item_b"]
        ro_a = [r for r in readouts_by_id[a["id"]] if int(r["layer"]) in vset]
        ro_b = [r for r in readouts_by_id[b["id"]] if int(r["layer"]) in vset]
        if mode == "sfdi_inter":
            sa = score_single_item_borda_layer_blind(
                item_id=a["id"], options=a["options"], gold=a["intermediate"],
                contrast=a["contrast_intermediate"], decoy=a["final"], readouts=ro_a,
            )
            sb = score_single_item_borda_layer_blind(
                item_id=b["id"], options=b["options"], gold=b["intermediate"],
                contrast=b["contrast_intermediate"], decoy=b["final"], readouts=ro_b,
            )
        elif mode == "sidf_final":
            sa = score_single_item_borda_layer_blind(
                item_id=a["id"], options=a["options"], gold=a["final"],
                contrast=a["contrast_final"], decoy=a["intermediate"], readouts=ro_a,
            )
            sb = score_single_item_borda_layer_blind(
                item_id=b["id"], options=b["options"], gold=b["final"],
                contrast=b["contrast_final"], decoy=b["intermediate"], readouts=ro_b,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        inv = bool(sa["invalid"] or sb["invalid"])
        cov = bool((not inv) and sa["decisive"] and sb["decisive"])
        pc = bool((not inv) and sa["pass"] and sb["pass"])
        if inv:
            pout = "invalid"
        elif pc:
            pout = "pair_pass"
        elif not cov:
            if sa["outcome"] == "abstain_tie" or sb["outcome"] == "abstain_tie":
                pout = "abstain_tie_unresolved"
            else:
                pout = "abstain_no_or_partial_votes"
        elif sa["outcome"] == "error_decoy" or sb["outcome"] == "error_decoy":
            pout = "active_error_decoy"
        elif sa["outcome"] == "error_contrast" or sb["outcome"] == "error_contrast":
            pout = "active_error_contrast_flip"
        elif sa["pass"] != sb["pass"]:
            pout = "active_error_one_side_only"
        else:
            pout = "active_error_distractor"

        solved = None
        if behavioral_solved_by_id is not None:
            solved = bool(behavioral_solved_by_id.get(a["id"], False) and behavioral_solved_by_id.get(b["id"], False))

        rows.append({
            "pair_id": p["pair_id"],
            "family": p["family"],
            "pair_correct": pc,
            "pair_covered": cov,
            "pair_invalid": inv,
            "pair_outcome": pout,
            "model_both_solved": solved,
        })

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        pc = sum(1 for r in sub if r["pair_correct"])
        cov = sum(1 for r in sub if r["pair_covered"])
        inv = sum(1 for r in sub if r["pair_invalid"])
        abst = sum(1 for r in sub if (not r["pair_invalid"]) and (not r["pair_covered"]))
        act = sum(1 for r in sub if r["pair_covered"] and (not r["pair_correct"]))
        out = {
            **cp95_dict(pc, n),
            "pair_correct": pc,
            "n_pairs": n,
            "pair_correct_rate": round(pc / max(1, n), 4),
            "pair_covered": cov,
            "pair_coverage_rate": round(cov / max(1, n), 4),
            "pair_abstain": abst,
            "pair_abstention_rate": round(abst / max(1, n), 4),
            "pair_active_error": act,
            "pair_active_error_rate": round(act / max(1, n), 4),
            "pair_invalid": inv,
            "outcome_breakdown": dict(sorted(Counter(r["pair_outcome"] for r in sub).items())),
        }
        return out

    fams = sorted({r["family"] for r in rows})
    return {
        "official_contest_score": False,
        "scorer": "layer_blind_borda_reciprocal_rank",
        "mode": mode,
        "visits": list(allowed_visits),
        "overall": _agg(rows),
        "by_family": {f: _agg([r for r in rows if r["family"] == f]) for f in fams},
        "per_pair": rows,
    }


def score_visit_indexed_construct_control(
    pairs: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    mode: str,
    construct_visits: Sequence[int],
    behavioral_solved_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Construct-specific visit-indexed measurement control on the exact same read_pos trace.

    Explicitly NOT an official contest score (`official_contest_score = False`). Uses the
    exact same 5-option item/pair rule restricted strictly to the prospectively dev-frozen
    construct-specific visit window (`construct_visits`).
    """
    res = score_pair_suite(
        pairs,
        readouts_by_id,
        mode=mode,
        allowed_visits=construct_visits,
        behavioral_solved_by_id=behavioral_solved_by_id,
    )
    res["official_contest_score"] = False
    res["scorer"] = "visit_indexed_construct_control"
    res["construct_visits"] = list(construct_visits)
    return res


def decompose_pair_level_attribution(
    *,
    official_score: Mapping[str, Any],
    construct_control_score: Mapping[str, Any],
    behavioral_solved_by_pair: Mapping[str, bool],
) -> dict[str, Any]:
    """Exact 4-way pair-level attribution separating:
      1. `model_behavioral_fail` (B_p = 0)
      2. `tested_method_unreadable` (B_p = 1, fails even construct-specific visit control ->
         limitation of the tested single-position lens, NOT proof of an info-theoretic ceiling)
      3. `official_aggregation_eliminated` (B_p = 1, PASSES construct-specific control on the
         SAME read_pos trace, yet FAILS under the official contest plurality scorer)
      4. `both_pass` (B_p = 1, passes both)
      5. `official_only_pass` (rare edge case where official multi-visit passes while single
         construct visit misses — tracked explicitly, never hidden!)
    """
    off_rows = official_score["per_pair"]
    ctl_rows = construct_control_score["per_pair"]
    assert [r["pair_id"] for r in off_rows] == [r["pair_id"] for r in ctl_rows]

    pair_attrs = []
    for o_r, c_r in zip(off_rows, ctl_rows):
        pid = o_r["pair_id"]
        fam = o_r["family"]
        b_ok = bool(behavioral_solved_by_pair[pid])
        c_ok = bool(c_r["pair_correct"])
        o_ok = bool(o_r["pair_correct"])

        if not b_ok:
            cat = "model_behavioral_fail"
            sub = "unsolved_yet_ctl_passed" if c_ok else "unsolved"
        elif c_ok and o_ok:
            cat = "both_pass"
            sub = "pass"
        elif c_ok and not o_ok:
            cat = "official_aggregation_eliminated"
            sub = o_r["pair_outcome"]  # e.g. abstain_tie_unresolved vs active_error_decoy
        elif (not c_ok) and o_ok:
            cat = "official_only_pass"
            sub = c_r["pair_outcome"]
        else:
            cat = "tested_method_unreadable"
            sub = c_r["pair_outcome"]

        pair_attrs.append({
            "pair_id": pid,
            "family": fam,
            "behavioral_solved": b_ok,
            "construct_control_pass": c_ok,
            "official_pass": o_ok,
            "category": cat,
            "sub_reason": sub,
        })

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        counts = Counter(r["category"] for r in sub)
        agg_elim_reasons = Counter(r["sub_reason"] for r in sub if r["category"] == "official_aggregation_eliminated")
        unr_reasons = Counter(r["sub_reason"] for r in sub if r["category"] == "tested_method_unreadable")
        n_solved = sum(1 for r in sub if r["behavioral_solved"])
        n_ctl_given_solved = sum(1 for r in sub if r["behavioral_solved"] and r["construct_control_pass"])
        n_agg_elim = counts.get("official_aggregation_eliminated", 0)
        n_unr = counts.get("tested_method_unreadable", 0)
        mc = exact_mcnemar_rational(
            [1 if r["construct_control_pass"] else 0 for r in sub],
            [1 if r["official_pass"] else 0 for r in sub],
        )
        return {
            "n_pairs": n,
            "behavioral_solved": cp95_dict(n_solved, n),
            "construct_control_pass": cp95_dict(sum(1 for r in sub if r["construct_control_pass"]), n),
            "official_pass": cp95_dict(sum(1 for r in sub if r["official_pass"]), n),
            "category_counts": dict(sorted(counts.items())),
            "aggregation_eliminated_of_all": cp95_dict(n_agg_elim, n),
            "aggregation_eliminated_of_recoverable": cp95_dict(n_agg_elim, n_ctl_given_solved) if n_ctl_given_solved > 0 else None,
            "tested_method_unreadable_of_solved": cp95_dict(n_unr, n_solved) if n_solved > 0 else None,
            "aggregation_eliminated_reasons": dict(sorted(agg_elim_reasons.items())),
            "tested_method_unreadable_reasons": dict(sorted(unr_reasons.items())),
            "paired_mcnemar_control_minus_official": mc,
        }

    fams = sorted({r["family"] for r in pair_attrs})
    return {
        "overall": _agg(pair_attrs),
        "by_family": {f: _agg([r for r in pair_attrs if r["family"] == f]) for f in fams},
        "per_pair": pair_attrs,
    }


def simultaneous_joint_floor_summary(
    *,
    sfdi_score: Mapping[str, Any],
    sidf_score: Mapping[str, Any],
    alpha_per_construct: Q = Q(1, 100),
) -> dict[str, Any]:
    """Compute simultaneous exact outward LCBs on SFDI, SIDF, worst-family SFDI/SIDF, and coverage."""
    sf_ov = sfdi_score["overall"]
    si_ov = sidf_score["overall"]
    fams = sorted(sfdi_score["by_family"].keys())

    def _wf(sc: Mapping[str, Any]) -> dict[str, Any]:
        alpha_f = alpha_per_construct / max(1, len(fams))
        pts = {f: Q(sc["by_family"][f]["pair_correct"], sc["by_family"][f]["n_pairs"]) for f in fams}
        lcbs = {f: one_sided_cp_lower_outward(sc["by_family"][f]["pair_correct"], sc["by_family"][f]["n_pairs"], alpha_f) for f in fams}
        wf = min(fams, key=lambda f: (pts[f], f))
        return {
            "worst_family": wf,
            "point": round(float(pts[wf]), 4),
            "lcb_union_4fam": round(float(min(lcbs.values())), 4),
            "per_family_cp95": {f: cp95_dict(sc["by_family"][f]["pair_correct"], sc["by_family"][f]["n_pairs"]) for f in fams},
        }

    cov_k = int(sf_ov["pair_covered"]) + int(si_ov["pair_covered"])
    cov_n = int(sf_ov["n_pairs"]) + int(si_ov["n_pairs"])
    sf_k, sf_n = int(sf_ov["pair_correct"]), int(sf_ov["n_pairs"])
    si_k, si_n = int(si_ov["pair_correct"]), int(si_ov["n_pairs"])

    f_both_50 = sum(
        1 for f in fams
        if sfdi_score["by_family"][f]["pair_correct_rate"] >= 0.5
        and sidf_score["by_family"][f]["pair_correct_rate"] >= 0.5
    )

    return {
        "sfdi": {**cp95_dict(sf_k, sf_n), "lcb_0p01": round(float(one_sided_cp_lower_outward(sf_k, sf_n, alpha_per_construct)), 4)},
        "sidf": {**cp95_dict(si_k, si_n), "lcb_0p01": round(float(one_sided_cp_lower_outward(si_k, si_n, alpha_per_construct)), 4)},
        "worst_family_sfdi": _wf(sfdi_score),
        "worst_family_sidf": _wf(sidf_score),
        "coverage": {**cp95_dict(cov_k, cov_n), "lcb_0p01": round(float(one_sided_cp_lower_outward(cov_k, cov_n, alpha_per_construct)), 4)},
        "families_clearing_both_50pct": cp95_dict(f_both_50, len(fams)),
    }
