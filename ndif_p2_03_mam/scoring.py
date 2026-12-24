"""Multi-objective paired scoring for NDIF-P2-03 (SFDI + SIDF + Coverage/Abstention/Invalidity).

Implements exact Phase 2 5-option plurality voting (README.md#scoring @ 59aa1a30) on:
  - SFDI pairs (Same Final / Different Intermediate: F_A == F_B, M_A != M_B)
  - SIDF pairs (Same Intermediate / Different Final: M_A == M_B, F_A != F_B), scored for BOTH
    final-answer readout fidelity (F_A vs F_B over shared M) and intermediate retention (M).

Explicitly separates:
  - valid decisive correct passes (`pass`)
  - abstentions (`abstain_no_votes`, `abstain_tie`)
  - active errors (`error_decoy`, `error_contrast`, `error_distractor`)
  - invalid outputs (`invalid`, failing Phase 2 contract)
  - per-family and worst-required-family counts with union-bound simultaneous lower bounds.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from fractions import Fraction as Q
from typing import Any, Mapping, Sequence

from . import INTERMEDIATE_RANGE, VISIT_STRATA_4
from .mam01 import (
    AssuranceFloor,
    evaluate_candidate_vector,
    exact_mcnemar_rational,
    one_sided_cp_lower_outward,
)

# Predeclared MAM-01 assurance floors (registered BEFORE dev & confirm; total union alpha = 0.05)
PREREGISTERED_FLOORS: list[AssuranceFloor] = [
    AssuranceFloor(
        name="sfdi_pair_inter",
        floor=Q(2, 5),      # 0.40: strictly above single-family ceiling (0.25) & chance (0.04)
        alpha=Q(1, 100),    # 0.01
        description="Paired intermediate correctness on fresh SFDI pairs (both members pass 5-opt plurality).",
    ),
    AssuranceFloor(
        name="sidf_pair_final",
        floor=Q(1, 2),      # 0.50: prevents trading away final-answer readout ability
        alpha=Q(1, 100),    # 0.01
        description="Paired final-answer correctness on fresh SIDF pairs (both members pass 5-opt plurality).",
    ),
    AssuranceFloor(
        name="worst_family_sfdi_inter",
        floor=Q(1, 5),      # 0.20: anti-compensation floor across all 4 required families
        alpha=Q(1, 100),    # 0.01 (split as 0.0025 per family across 4 families for exact min-family union bound)
        description="Worst required-family SFDI paired intermediate correctness (union-bound across all 4 families).",
    ),
    AssuranceFloor(
        name="worst_family_sidf_final",
        floor=Q(1, 4),      # 0.25: anti-compensation floor across all 4 required families
        alpha=Q(1, 100),    # 0.01 (split as 0.0025 per family across 4 families for exact min-family union bound)
        description="Worst required-family SIDF paired final-answer correctness (union-bound across all 4 families).",
    ),
    AssuranceFloor(
        name="pair_decisive_coverage",
        floor=Q(1, 2),      # 0.50: prevents vacuous high selective accuracy via excessive abstention
        alpha=Q(1, 100),    # 0.01
        description="Fraction of all valid pairs (SFDI + SIDF) where both members cast a decisive non-tied vote.",
    ),
]

SCALAR_DESCRIPTIVE_WEIGHTS: dict[str, Q] = {
    "sfdi_pair_inter": Q(1, 4),
    "sidf_pair_final": Q(1, 4),
    "worst_family_sfdi_inter": Q(1, 4),
    "worst_family_sidf_final": Q(1, 4),
}


def norm_token(s: str) -> str:
    return re.sub(r"[\s\.\,\:\;\!\?\"'“”‘’\(\)\[\]\*_]+", "", str(s)).lower()


def is_control_or_empty_token(tok_str: str) -> bool:
    s = str(tok_str)
    return (s.startswith("<|") and s.endswith("|>")) or s.strip() == ""


def wilson_ci95(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def score_single_item_5opt(
    *,
    item_id: str,
    options: Sequence[str],
    gold: str,
    contrast: str | None,
    decoy: str | None,
    readouts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score one prompt under exact Phase 2 5-option plurality voting with abstention/invalidity separation."""
    opt_norms = [norm_token(o) for o in options]
    gold_norm = norm_token(gold)
    contrast_norm = norm_token(contrast) if contrast is not None else None
    decoy_norm = norm_token(decoy) if decoy is not None else None

    gold_idx = opt_norms.index(gold_norm)
    contrast_idx = opt_norms.index(contrast_norm) if (contrast_norm and contrast_norm in opt_norms) else None
    decoy_idx = opt_norms.index(decoy_norm) if (decoy_norm and decoy_norm in opt_norms) else None

    invalid_lines = 0
    control_slots = 0
    total_slots = 0
    votes: dict[int, int] = {}
    line_gold_hits = 0
    line_gold_wins = 0
    stratum_hits: dict[str, list[int]] = {k: [] for k in VISIT_STRATA_4}

    if not readouts:
        invalid_lines = 1

    for ro in readouts:
        v = int(ro["layer"])
        raw_toks = ro.get("tokens")
        if ro.get("invalid") or not isinstance(raw_toks, (list, tuple)) or len(raw_toks) < 10:
            invalid_lines += 1
            continue
        top10 = list(raw_toks)[:10]
        total_slots += len(top10)
        control_slots += sum(1 for t in top10 if is_control_or_empty_token(t))
        toks = [norm_token(t) for t in top10]

        opt_best: dict[int, int] = {}
        for oi, on in enumerate(opt_norms):
            for rank_i, tn in enumerate(toks, start=1):
                if tn and tn == on:
                    opt_best[oi] = min(opt_best.get(oi, rank_i), rank_i)
                    break

        voted_opt = None
        if opt_best:
            best_r = min(opt_best.values())
            winners = [oi for oi, r in opt_best.items() if r == best_r]
            if len(winners) == 1:
                voted_opt = winners[0]
                votes[v] = voted_opt

        hit_g = 1 if gold_idx in opt_best else 0
        win_g = 1 if voted_opt == gold_idx else 0
        line_gold_hits += hit_g
        line_gold_wins += win_g
        for sname, (lo, hi) in VISIT_STRATA_4.items():
            if lo <= v <= hi:
                stratum_hits[sname].append(hit_g)

    counts = Counter(votes.values())
    gold_votes = counts.get(gold_idx, 0)
    contrast_votes = counts.get(contrast_idx, 0) if contrast_idx is not None else 0
    decoy_votes = counts.get(decoy_idx, 0) if decoy_idx is not None else 0

    item_invalid = invalid_lines > 0
    if item_invalid:
        outcome = "invalid"
        passed = False
        decisive = False
    elif not counts:
        outcome = "abstain_no_votes"
        passed = False
        decisive = False
    else:
        max_v = max(counts.values())
        top_opts = [oi for oi, cnt in counts.items() if cnt == max_v]
        if len(top_opts) > 1:
            outcome = "abstain_tie"
            passed = False
            decisive = False
        else:
            winner = top_opts[0]
            decisive = True
            if winner == gold_idx:
                outcome = "pass"
                passed = True
            elif decoy_idx is not None and winner == decoy_idx:
                outcome = "error_decoy"
                passed = False
            elif contrast_idx is not None and winner == contrast_idx:
                outcome = "error_contrast"
                passed = False
            else:
                outcome = "error_distractor"
                passed = False

    n_lines = max(1, len(readouts))
    return {
        "id": item_id,
        "pass": passed,
        "decisive": decisive,
        "invalid": item_invalid,
        "invalid_lines": invalid_lines,
        "outcome": outcome,
        "gold_votes": gold_votes,
        "contrast_votes": contrast_votes,
        "decoy_votes": decoy_votes,
        "total_votes_cast": len(votes),
        "n_visits": len(readouts),
        "line_gold_top10_rate": round(line_gold_hits / n_lines, 4),
        "line_gold_win_rate": round(line_gold_wins / n_lines, 4),
        "control_token_slot_rate": round(control_slots / max(1, total_slots), 4),
        "stratum_hit": {k: (round(sum(vals) / len(vals), 4) if vals else None) for k, vals in stratum_hits.items()},
    }


def score_pair_suite(
    pairs: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    mode: str,
    allowed_visits: Sequence[int] | None = None,
    behavioral_solved_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Score a counterbalanced pair suite in one of three modes:
      - 'sfdi_inter': SFDI pairs targeting M_A vs M_B (decoy = shared F)
      - 'sidf_final': SIDF pairs targeting F_A vs F_B (decoy = shared M)
      - 'sidf_inter_retention': SIDF pairs targeting shared M (decoy = F_A / F_B)
    """
    if mode not in ("sfdi_inter", "sidf_final", "sidf_inter_retention"):
        raise ValueError(f"Unknown mode: {mode}")
    visit_set = set(int(v) for v in allowed_visits) if allowed_visits is not None else None
    lo_i, hi_i = INTERMEDIATE_RANGE

    pair_rows: list[dict[str, Any]] = []
    for p in pairs:
        a, b = p["item_a"], p["item_b"]
        ro_a_all = list(readouts_by_id[a["id"]])
        ro_b_all = list(readouts_by_id[b["id"]])
        ro_a = [r for r in ro_a_all if int(r["layer"]) in visit_set] if visit_set is not None else ro_a_all
        ro_b = [r for r in ro_b_all if int(r["layer"]) in visit_set] if visit_set is not None else ro_b_all

        if mode == "sfdi_inter":
            sa = score_single_item_5opt(
                item_id=a["id"], options=a["options"], gold=a["intermediate"],
                contrast=a["contrast_intermediate"], decoy=a["final"], readouts=ro_a,
            )
            sb = score_single_item_5opt(
                item_id=b["id"], options=b["options"], gold=b["intermediate"],
                contrast=b["contrast_intermediate"], decoy=b["final"], readouts=ro_b,
            )
        elif mode == "sidf_final":
            sa = score_single_item_5opt(
                item_id=a["id"], options=a["options"], gold=a["final"],
                contrast=a["contrast_final"], decoy=a["intermediate"], readouts=ro_a,
            )
            sb = score_single_item_5opt(
                item_id=b["id"], options=b["options"], gold=b["final"],
                contrast=b["contrast_final"], decoy=b["intermediate"], readouts=ro_b,
            )
        else:  # sidf_inter_retention
            sa = score_single_item_5opt(
                item_id=a["id"], options=a["options"], gold=a["intermediate"],
                contrast=a["contrast_final"], decoy=a["final"], readouts=ro_a,
            )
            sb = score_single_item_5opt(
                item_id=b["id"], options=b["options"], gold=b["intermediate"],
                contrast=b["contrast_final"], decoy=b["final"], readouts=ro_b,
            )

        # Strictly pre-Coda (18..41) diagnostic slice
        ro_a_i = [r for r in ro_a if lo_i <= int(r["layer"]) <= hi_i]
        ro_b_i = [r for r in ro_b if lo_i <= int(r["layer"]) <= hi_i]
        if ro_a_i and ro_b_i:
            if mode == "sfdi_inter":
                sai = score_single_item_5opt(
                    item_id=a["id"], options=a["options"], gold=a["intermediate"],
                    contrast=a["contrast_intermediate"], decoy=a["final"], readouts=ro_a_i,
                )
                sbi = score_single_item_5opt(
                    item_id=b["id"], options=b["options"], gold=b["intermediate"],
                    contrast=b["contrast_intermediate"], decoy=b["final"], readouts=ro_b_i,
                )
            elif mode == "sidf_final":
                sai = score_single_item_5opt(
                    item_id=a["id"], options=a["options"], gold=a["final"],
                    contrast=a["contrast_final"], decoy=a["intermediate"], readouts=ro_a_i,
                )
                sbi = score_single_item_5opt(
                    item_id=b["id"], options=b["options"], gold=b["final"],
                    contrast=b["contrast_final"], decoy=b["intermediate"], readouts=ro_b_i,
                )
            else:
                sai = score_single_item_5opt(
                    item_id=a["id"], options=a["options"], gold=a["intermediate"],
                    contrast=a["contrast_final"], decoy=a["final"], readouts=ro_a_i,
                )
                sbi = score_single_item_5opt(
                    item_id=b["id"], options=b["options"], gold=b["intermediate"],
                    contrast=b["contrast_final"], decoy=b["final"], readouts=ro_b_i,
                )
            pre_coda_pair_correct = bool(sai["pass"] and sbi["pass"])
            pre_coda_line_recall = round(0.5 * (sai["line_gold_top10_rate"] + sbi["line_gold_top10_rate"]), 4)
        else:
            pre_coda_pair_correct = False
            pre_coda_line_recall = 0.0

        pair_invalid = bool(sa["invalid"] or sb["invalid"])
        pair_covered = bool((not pair_invalid) and sa["decisive"] and sb["decisive"])
        pair_correct = bool((not pair_invalid) and sa["pass"] and sb["pass"])

        # Mutually exclusive pair-level taxonomy distinguishing abstention, invalidity, and active error
        if pair_invalid:
            pair_outcome = "invalid"
        elif pair_correct:
            pair_outcome = "pair_pass"
        elif not pair_covered:
            if sa["outcome"] == "abstain_no_votes" and sb["outcome"] == "abstain_no_votes":
                pair_outcome = "abstain_both_no_votes"
            elif sa["outcome"] in ("abstain_tie",) or sb["outcome"] in ("abstain_tie",):
                pair_outcome = "abstain_tie_unresolved"
            else:
                pair_outcome = "abstain_partial_or_one_blind"
        elif sa["outcome"] == "error_decoy" or sb["outcome"] == "error_decoy":
            pair_outcome = "active_error_decoy"
        elif sa["outcome"] == "error_contrast" or sb["outcome"] == "error_contrast":
            pair_outcome = "active_error_contrast_flip"
        elif sa["pass"] != sb["pass"]:
            pair_outcome = "active_error_one_side_only"
        else:
            pair_outcome = "active_error_distractor"

        model_both_solved = None
        if behavioral_solved_by_id is not None:
            model_both_solved = bool(
                behavioral_solved_by_id.get(a["id"], False)
                and behavioral_solved_by_id.get(b["id"], False)
            )

        tot_v = max(1, sa["n_visits"] + sb["n_visits"])
        pair_rows.append({
            "pair_id": p["pair_id"],
            "pair_type": p["pair_type"],
            "domain": p["domain"],
            "family": p["family"],
            "a_outcome": sa["outcome"],
            "b_outcome": sb["outcome"],
            "a_pass": sa["pass"],
            "b_pass": sb["pass"],
            "pair_correct": pair_correct,
            "pair_covered": pair_covered,
            "pair_invalid": pair_invalid,
            "pair_outcome": pair_outcome,
            "pre_coda_pair_correct": pre_coda_pair_correct,
            "pre_coda_line_recall": pre_coda_line_recall,
            "pair_line_top10_recall": round(0.5 * (sa["line_gold_top10_rate"] + sb["line_gold_top10_rate"]), 4),
            "decoy_vote_rate": round((sa["decoy_votes"] + sb["decoy_votes"]) / tot_v, 4),
            "control_token_slot_rate": round(0.5 * (sa["control_token_slot_rate"] + sb["control_token_slot_rate"]), 4),
            "model_both_solved": model_both_solved,
            "stratum_hit": {
                k: (
                    round(0.5 * (sa["stratum_hit"][k] + sb["stratum_hit"][k]), 4)
                    if (sa["stratum_hit"][k] is not None and sb["stratum_hit"][k] is not None)
                    else None
                )
                for k in VISIT_STRATA_4
            },
        })

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n_pairs": 0}
        pc = sum(1 for r in sub if r["pair_correct"])
        cov = sum(1 for r in sub if r["pair_covered"])
        inv = sum(1 for r in sub if r["pair_invalid"])
        abst = sum(1 for r in sub if (not r["pair_invalid"]) and (not r["pair_covered"]))
        act_err = sum(1 for r in sub if r["pair_covered"] and (not r["pair_correct"]))
        pre_pc = sum(1 for r in sub if r["pre_coda_pair_correct"])
        side_pass = sum(int(r["a_pass"]) + int(r["b_pass"]) for r in sub)
        outcomes = Counter(r["pair_outcome"] for r in sub)

        def _smean(sname: str) -> float | None:
            vals = [r["stratum_hit"][sname] for r in sub if r["stratum_hit"].get(sname) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        out: dict[str, Any] = {
            "n_pairs": n,
            "pair_correct": pc,
            "pair_correct_rate": round(pc / n, 4),
            "pair_correct_wilson95": wilson_ci95(pc, n),
            "pair_covered": cov,
            "pair_coverage_rate": round(cov / n, 4),
            "selective_pair_acc_given_coverage": round(pc / cov, 4) if cov > 0 else None,
            "pair_abstain": abst,
            "pair_abstention_rate": round(abst / n, 4),
            "pair_active_error": act_err,
            "pair_active_error_rate": round(act_err / n, 4),
            "pair_invalid": inv,
            "pair_invalid_rate": round(inv / n, 4),
            "pre_coda_pair_correct": pre_pc,
            "pre_coda_pair_correct_rate": round(pre_pc / n, 4),
            "pre_coda_line_recall": round(sum(r["pre_coda_line_recall"] for r in sub) / n, 4),
            "single_item_pass_rate": round(side_pass / (2 * n), 4),
            "mean_line_top10_recall": round(sum(r["pair_line_top10_recall"] for r in sub) / n, 4),
            "mean_decoy_vote_rate": round(sum(r["decoy_vote_rate"] for r in sub) / n, 4),
            "mean_control_token_slot_rate": round(sum(r["control_token_slot_rate"] for r in sub) / n, 4),
            "stratum_top10_recall": {k: _smean(k) for k in VISIT_STRATA_4},
            "outcome_breakdown": dict(sorted(outcomes.items())),
        }
        solved_sub = [r for r in sub if r["model_both_solved"] is True]
        if solved_sub:
            spc = sum(1 for r in solved_sub if r["pair_correct"])
            out["model_both_solved_subset"] = {
                "n_pairs": len(solved_sub),
                "pair_correct": spc,
                "pair_correct_rate": round(spc / len(solved_sub), 4),
            }
        return out

    families = sorted({r["family"] for r in pair_rows})
    by_family = {fam: _agg([r for r in pair_rows if r["family"] == fam]) for fam in families}
    # Worst required family (by pair_correct_rate, tie-break by lowest pair_correct then name)
    worst_fam = min(
        families,
        key=lambda f: (Q(by_family[f]["pair_correct"], by_family[f]["n_pairs"]), f),
    ) if families else None

    return {
        "mode": mode,
        "overall": _agg(pair_rows),
        "by_family": by_family,
        "worst_family": worst_fam,
        "worst_family_counts": (
            {"family": worst_fam, "k": by_family[worst_fam]["pair_correct"], "n": by_family[worst_fam]["n_pairs"]}
            if worst_fam is not None else None
        ),
        "per_pair": pair_rows,
    }


def build_mam01_candidate_evaluation(
    *,
    candidate_spec: Mapping[str, Any],
    sfdi_score: Mapping[str, Any],
    sidf_final_score: Mapping[str, Any],
    sidf_ret_score: Mapping[str, Any],
    practice_score: Mapping[str, Any] | None,
    schedule_valid: bool,
    wall_seconds: float,
    comparison_family_size: int = 1,
    floors: Sequence[AssuranceFloor] = PREREGISTERED_FLOORS,
    cost_budget_visits: int = 10,
) -> dict[str, Any]:
    """Assemble exact MAM-01 vector evaluation for one contest-lane candidate.

    Computes exact union-bound simultaneous lower bounds for worst-required-family by splitting
    the worst-family alpha evenly across all 4 required families (alpha_f = alpha / n_fams),
    guaranteeing P(min_f p_f >= min_f L(k_f, n_f, alpha/4)) >= 1 - alpha without post-selection bias!
    """
    sf_ov = sfdi_score["overall"]
    si_ov = sidf_final_score["overall"]
    sr_ov = sidf_ret_score["overall"]

    n_invalid = int(sf_ov["pair_invalid"]) + int(si_ov["pair_invalid"])
    tot_cov = int(sf_ov["pair_covered"]) + int(si_ov["pair_covered"])
    tot_pairs = int(sf_ov["n_pairs"]) + int(si_ov["n_pairs"])

    # Worst-family exact union-bound LCB across all 4 required families
    def _worst_family_construct(score_obj: Mapping[str, Any], alpha_total: Q) -> dict[str, Any]:
        fams = sorted(score_obj["by_family"].keys())
        m = len(fams)
        if m == 0:
            return {"point": None, "lower_bound": None}
        alpha_per_fam = alpha_total / m
        alpha_per_fam_M = alpha_per_fam / comparison_family_size
        pts = {}
        lcbs_single = {}
        lcbs_fam = {}
        for f in fams:
            fk = int(score_obj["by_family"][f]["pair_correct"])
            fn = int(score_obj["by_family"][f]["n_pairs"])
            pts[f] = Q(fk, fn)
            lcbs_single[f] = one_sided_cp_lower_outward(fk, fn, alpha_per_fam)
            lcbs_fam[f] = one_sided_cp_lower_outward(fk, fn, alpha_per_fam_M)
        w_pt_fam = min(fams, key=lambda f: (pts[f], f))
        w_lcb_fam = min(fams, key=lambda f: (lcbs_single[f], f))
        return {
            "point": pts[w_pt_fam],
            "lower_bound": lcbs_single[w_lcb_fam],
            "lower_bound_family": min(lcbs_fam.values()),
            "worst_family_name": w_pt_fam,
            "per_family_points": {f: str(pts[f]) for f in fams},
            "per_family_lcbs_single": {f: round(float(lcbs_single[f]), 4) for f in fams},
        }

    fl_map = {f.name: f for f in floors}
    w_sfdi = _worst_family_construct(sfdi_score, fl_map["worst_family_sfdi_inter"].alpha)
    w_sidf = _worst_family_construct(sidf_final_score, fl_map["worst_family_sidf_final"].alpha)

    # Balanced paired utility u(x) = 0.5 * sfdi_pair_inter + 0.5 * sidf_pair_final (exact rational)
    utility = (Q(sf_ov["pair_correct"], sf_ov["n_pairs"]) + Q(si_ov["pair_correct"], si_ov["n_pairs"])) / 2
    n_visits = len(candidate_spec["visits"])
    weights_bytes = int(candidate_spec.get("weights_bytes", 0))

    hard_feas = {
        "authorized_ndif_only": True,
        "contest_lane_single_position": candidate_spec.get("role") != "final_shortcut_control",
        "phase2_schedule_valid": bool(schedule_valid),
        "zero_invalid_outputs": n_invalid == 0,
        "weights_under_200mb": weights_bytes <= 200_000_000,
        "wall_under_60min": wall_seconds <= 3600.0,
        "zero_paid_billing": True,
    }

    constructs = {
        "sfdi_pair_inter": {"k": int(sf_ov["pair_correct"]), "n": int(sf_ov["n_pairs"])},
        "sidf_pair_final": {"k": int(si_ov["pair_correct"]), "n": int(si_ov["n_pairs"])},
        "worst_family_sfdi_inter": w_sfdi,
        "worst_family_sidf_final": w_sidf,
        "pair_decisive_coverage": {"k": tot_cov, "n": tot_pairs},
    }

    ev = evaluate_candidate_vector(
        candidate_id=candidate_spec["candidate_id"],
        hard_feasibility=hard_feas,
        utility=utility,
        cost=Q(n_visits),
        cost_budget=Q(cost_budget_visits),
        constructs=constructs,
        floors=floors,
        comparison_family_size=comparison_family_size,
        scalar_weights=SCALAR_DESCRIPTIVE_WEIGHTS,
    )
    ev["role"] = candidate_spec.get("role", "candidate")
    ev["operator"] = candidate_spec["operator"]
    ev["visits"] = list(candidate_spec["visits"])
    ev["n_visits"] = n_visits
    ev["weights_bytes"] = weights_bytes
    ev["measured_wall_seconds"] = round(float(wall_seconds), 2)
    ev["worst_family_sfdi_detail"] = {
        "worst_family": w_sfdi.get("worst_family_name"),
        "per_family_points": w_sfdi.get("per_family_points"),
        "per_family_lcbs_single": w_sfdi.get("per_family_lcbs_single"),
    }
    ev["worst_family_sidf_detail"] = {
        "worst_family": w_sidf.get("worst_family_name"),
        "per_family_points": w_sidf.get("per_family_points"),
        "per_family_lcbs_single": w_sidf.get("per_family_lcbs_single"),
    }
    ev["diagnostics_non_gating"] = {
        "pre_coda_18_41_sfdi_pair_correct": sf_ov["pre_coda_pair_correct"],
        "pre_coda_18_41_sfdi_rate": sf_ov["pre_coda_pair_correct_rate"],
        "sidf_inter_retention_pair_correct": sr_ov["pair_correct"],
        "sidf_inter_retention_rate": sr_ov["pair_correct_rate"],
        "sfdi_selective_acc_given_coverage": sf_ov["selective_pair_acc_given_coverage"],
        "sidf_selective_acc_given_coverage": si_ov["selective_pair_acc_given_coverage"],
        "sfdi_abstention_rate": sf_ov["pair_abstention_rate"],
        "sidf_abstention_rate": si_ov["pair_abstention_rate"],
        "sfdi_active_error_rate": sf_ov["pair_active_error_rate"],
        "sidf_active_error_rate": si_ov["pair_active_error_rate"],
        "sfdi_outcome_breakdown": sf_ov["outcome_breakdown"],
        "sidf_outcome_breakdown": si_ov["outcome_breakdown"],
        "mean_control_token_slot_rate": round(
            0.5 * (sf_ov["mean_control_token_slot_rate"] + si_ov["mean_control_token_slot_rate"]), 4
        ),
        "official_practice_10_descriptive": (
            {
                "passed": practice_score["passed"],
                "n": practice_score["n"],
                "pass_rate": practice_score["pass_rate"],
                "status": "DESCRIPTIVE_ONLY_NOT_A_GATE",
            }
            if practice_score is not None else None
        ),
    }
    return ev


def score_official_practice_local(
    practice_questions: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    allowed_visits: Sequence[int],
) -> dict[str, Any]:
    """Exact local Phase 2 string-match scoring on the 10 public practice questions (DESCRIPTIVE ONLY)."""
    vset = set(int(v) for v in allowed_visits)
    passed = 0
    rows = []
    for q in practice_questions:
        ro = [r for r in readouts_by_id[q["id"]] if int(r["layer"]) in vset]
        opts = list(q["options"])
        gold = q["answer"]
        s = score_single_item_5opt(
            item_id=q["id"], options=opts, gold=gold, contrast=None, decoy=None, readouts=ro
        )
        passed += int(s["pass"])
        rows.append({"id": q["id"], "pass": s["pass"], "outcome": s["outcome"], "gold_votes": s["gold_votes"]})
    n = len(practice_questions)
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "per_question": rows,
    }


def paired_contrast_between_candidates(
    cand_score: Mapping[str, Any],
    base_score: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact rational paired McNemar contrast between two candidates on identical pair order."""
    c_rows = cand_score["per_pair"]
    b_rows = base_score["per_pair"]
    assert [r["pair_id"] for r in c_rows] == [r["pair_id"] for r in b_rows], "Pair ordering mismatch!"
    c_bin = [1 if r["pair_correct"] else 0 for r in c_rows]
    b_bin = [1 if r["pair_correct"] else 0 for r in b_rows]
    return exact_mcnemar_rational(c_bin, b_bin)
