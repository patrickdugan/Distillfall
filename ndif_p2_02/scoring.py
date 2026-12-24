"""Paired-correctness-first scoring, uncertainty intervals, and McNemar tests for NDIF-P2-02.

Primary evaluation unit is the counterbalanced pair (Q_A, Q_B) with final_A == final_B == F
and distinct independently known intermediate states M_A != M_B. A pair passes strictly iff
BOTH Q_A passes (M_A strictly outvotes M_B, F, and matched distractors under exact Phase 2
plurality voting; tie fails) AND Q_B passes (M_B strictly outvotes M_A, F, and distractors).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from . import INTERMEDIATE_RANGE, VISIT_STRATA_4


def norm_token(s: str) -> str:
    return re.sub(r"[\s\.\,\:\;\!\?\"'“”‘’\(\)\[\]\*_]+", "", str(s)).lower()


def wilson_ci95(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(cand_only: int, base_only: int) -> float:
    k = cand_only + base_only
    if k == 0:
        return 1.0
    m = min(cand_only, base_only)
    return round(min(1.0, 2.0 * sum(math.comb(k, j) for j in range(m + 1)) / (2**k)), 6)


def _score_single_side(
    item: Mapping[str, Any],
    readouts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score one side of a counterbalanced pair under exact 5-option Phase 2 plurality voting."""
    options = list(item["options"])
    opt_norms = [norm_token(o) for o in options]
    gold_norm = norm_token(item["intermediate"])
    contrast_norm = norm_token(item["contrast_intermediate"])
    final_norm = norm_token(item["final"])

    gold_idx = opt_norms.index(gold_norm)
    contrast_idx = opt_norms.index(contrast_norm)
    final_idx = opt_norms.index(final_norm)

    votes: dict[int, int] = {}
    two_opt_wins = 0
    two_opt_losses = 0
    line_inter_hits = 0
    line_inter_wins = 0

    stratum_hits: dict[str, list[int]] = {k: [] for k in VISIT_STRATA_4}
    stratum_wins: dict[str, list[int]] = {k: [] for k in VISIT_STRATA_4}

    for ro in readouts:
        v = int(ro["layer"])
        toks = [norm_token(t) for t in list(ro["tokens"])[:10]]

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

        g_rank = opt_best.get(gold_idx)
        c_rank = opt_best.get(contrast_idx)
        hit_g = 1 if g_rank is not None else 0
        win_g = 1 if voted_opt == gold_idx else 0
        line_inter_hits += hit_g
        line_inter_wins += win_g

        if g_rank is not None and (c_rank is None or g_rank < c_rank):
            two_opt_wins += 1
        elif c_rank is not None and (g_rank is None or c_rank < g_rank):
            two_opt_losses += 1

        for sname, (lo, hi) in VISIT_STRATA_4.items():
            if lo <= v <= hi:
                stratum_hits[sname].append(hit_g)
                stratum_wins[sname].append(win_g)

    counts = Counter(votes.values())
    gold_votes = counts.get(gold_idx, 0)
    contrast_votes = counts.get(contrast_idx, 0)
    final_votes = counts.get(final_idx, 0)
    max_other = max((cnt for oi, cnt in counts.items() if oi != gold_idx), default=0)
    passed = gold_votes > max_other
    final_decoy_won = final_votes > max((cnt for oi, cnt in counts.items() if oi != final_idx), default=0)

    n_lines = max(1, len(readouts))
    return {
        "id": item["id"],
        "pass": bool(passed),
        "pass_2opt": bool(two_opt_wins > two_opt_losses),
        "gold_votes": gold_votes,
        "contrast_votes": contrast_votes,
        "final_decoy_votes": final_votes,
        "final_decoy_won": bool(final_decoy_won),
        "total_votes_cast": len(votes),
        "n_visits": len(readouts),
        "line_inter_top10_rate": round(line_inter_hits / n_lines, 4),
        "line_inter_win_rate": round(line_inter_wins / n_lines, 4),
        "stratum_hit": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in stratum_hits.items()},
        "stratum_win": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in stratum_wins.items()},
    }


def score_counterbalanced_pairs(
    pairs: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allowed_visits: Sequence[int] | None = None,
    behavioral_solved_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Score counterbalanced pairs with paired correctness as primary metric.

    Separates:
      - full-schedule paired correctness (strict 5-option plurality on BOTH A and B)
      - strictly intermediate (18..41, zero Coda) paired correctness
      - 2-option (M_A vs M_B only) paired discrimination diagnostic
      - behavioral-solve-gated paired correctness (when Inkling-2-Mini predicts F top-1 on both sides)
      - uncollapsed 4-stratum top-10 recall (early / pass1 / pass2 / coda)
      - failure modes (final_decoy_dominated, one_side_only, blind_no_votes)
    """
    visit_set = set(int(v) for v in allowed_visits) if allowed_visits is not None else None
    lo_i, hi_i = INTERMEDIATE_RANGE

    pair_rows: list[dict[str, Any]] = []
    for p in pairs:
        a, b = p["item_a"], p["item_b"]
        ro_a_all = list(readouts_by_id[a["id"]])
        ro_b_all = list(readouts_by_id[b["id"]])
        if visit_set is not None:
            ro_a = [r for r in ro_a_all if int(r["layer"]) in visit_set]
            ro_b = [r for r in ro_b_all if int(r["layer"]) in visit_set]
        else:
            ro_a, ro_b = ro_a_all, ro_b_all

        sa = _score_single_side(a, ro_a)
        sb = _score_single_side(b, ro_b)

        ro_a_inter = [r for r in ro_a if lo_i <= int(r["layer"]) <= hi_i]
        ro_b_inter = [r for r in ro_b if lo_i <= int(r["layer"]) <= hi_i]
        if ro_a_inter and ro_b_inter:
            sa_i = _score_single_side(a, ro_a_inter)
            sb_i = _score_single_side(b, ro_b_inter)
            inter_pair_correct = bool(sa_i["pass"] and sb_i["pass"])
            inter_pair_2opt = bool(sa_i["pass_2opt"] and sb_i["pass_2opt"])
            inter_line_rec = round(0.5 * (sa_i["line_inter_top10_rate"] + sb_i["line_inter_top10_rate"]), 4)
        else:
            inter_pair_correct = False
            inter_pair_2opt = False
            inter_line_rec = 0.0

        pair_correct = bool(sa["pass"] and sb["pass"])
        pair_2opt = bool(sa["pass_2opt"] and sb["pass_2opt"])

        if pair_correct:
            outcome = "pair_pass"
        elif sa["pass"] != sb["pass"]:
            outcome = "one_side_only"
        elif sa["final_decoy_won"] or sb["final_decoy_won"]:
            outcome = "final_decoy_failure"
        elif sa["total_votes_cast"] == 0 and sb["total_votes_cast"] == 0:
            outcome = "both_blind_no_votes"
        else:
            outcome = "other_fail"

        model_both_solved = None
        if behavioral_solved_by_id is not None:
            model_both_solved = bool(
                behavioral_solved_by_id.get(a["id"], False)
                and behavioral_solved_by_id.get(b["id"], False)
            )

        tot_v = max(1, sa["n_visits"] + sb["n_visits"])
        decoy_vote_rate = round((sa["final_decoy_votes"] + sb["final_decoy_votes"]) / tot_v, 4)

        pair_rows.append({
            "pair_id": p["pair_id"],
            "domain": p["domain"],
            "family": p["family"],
            "unseen_intermediate_value": bool(p.get("unseen_intermediate_value", False)),
            "shared_final": p["shared_final"],
            "inter_a": a["intermediate"],
            "inter_b": b["intermediate"],
            "a_pass": sa["pass"],
            "b_pass": sb["pass"],
            "pair_correct": pair_correct,
            "pair_correct_2opt": pair_2opt,
            "inter_18_41_pair_correct": inter_pair_correct,
            "inter_18_41_pair_correct_2opt": inter_pair_2opt,
            "inter_18_41_line_recall": inter_line_rec,
            "pair_line_top10_recall": round(0.5 * (sa["line_inter_top10_rate"] + sb["line_inter_top10_rate"]), 4),
            "pair_line_win_rate": round(0.5 * (sa["line_inter_win_rate"] + sb["line_inter_win_rate"]), 4),
            "final_decoy_vote_rate": decoy_vote_rate,
            "model_both_solved": model_both_solved,
            "outcome": outcome,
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
        pc2 = sum(1 for r in sub if r["pair_correct_2opt"])
        ipc = sum(1 for r in sub if r["inter_18_41_pair_correct"])
        ipc2 = sum(1 for r in sub if r["inter_18_41_pair_correct_2opt"])
        side_pass = sum(int(r["a_pass"]) + int(r["b_pass"]) for r in sub)

        def _smean(sname: str) -> float | None:
            vals = [r["stratum_hit"][sname] for r in sub if r["stratum_hit"].get(sname) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        outcomes = Counter(r["outcome"] for r in sub)
        out: dict[str, Any] = {
            "n_pairs": n,
            "pair_correct": pc,
            "pair_correct_rate": round(pc / n, 4),
            "pair_correct_wilson95": wilson_ci95(pc, n),
            "pair_correct_2opt": pc2,
            "pair_correct_2opt_rate": round(pc2 / n, 4),
            "inter_18_41_pair_correct": ipc,
            "inter_18_41_pair_correct_rate": round(ipc / n, 4),
            "inter_18_41_pair_correct_wilson95": wilson_ci95(ipc, n),
            "inter_18_41_pair_correct_2opt_rate": round(ipc2 / n, 4),
            "inter_18_41_line_recall": round(sum(r["inter_18_41_line_recall"] for r in sub) / n, 4),
            "single_item_pass_rate": round(side_pass / (2 * n), 4),
            "mean_pair_line_top10_recall": round(sum(r["pair_line_top10_recall"] for r in sub) / n, 4),
            "mean_pair_line_win_rate": round(sum(r["pair_line_win_rate"] for r in sub) / n, 4),
            "mean_final_decoy_vote_rate": round(sum(r["final_decoy_vote_rate"] for r in sub) / n, 4),
            "stratum_top10_recall": {k: _smean(k) for k in VISIT_STRATA_4},
            "outcome_counts": dict(outcomes),
        }
        solved = [r for r in sub if r["model_both_solved"] is True]
        if solved:
            ns = len(solved)
            pcs = sum(1 for r in solved if r["pair_correct"])
            ipcs = sum(1 for r in solved if r["inter_18_41_pair_correct"])
            out["model_both_solved_subset"] = {
                "n_pairs": ns,
                "solve_rate": round(ns / n, 4),
                "pair_correct": pcs,
                "pair_correct_rate": round(pcs / ns, 4),
                "pair_correct_wilson95": wilson_ci95(pcs, ns),
                "inter_18_41_pair_correct": ipcs,
                "inter_18_41_pair_correct_rate": round(ipcs / ns, 4),
            }
        unseen = [r for r in sub if r["unseen_intermediate_value"]]
        if unseen:
            nu = len(unseen)
            pcu = sum(1 for r in unseen if r["pair_correct"])
            ipcu = sum(1 for r in unseen if r["inter_18_41_pair_correct"])
            out["unseen_intermediate_subset"] = {
                "n_pairs": nu,
                "pair_correct": pcu,
                "pair_correct_rate": round(pcu / nu, 4),
                "pair_correct_wilson95": wilson_ci95(pcu, nu),
                "inter_18_41_pair_correct": ipcu,
                "inter_18_41_pair_correct_rate": round(ipcu / nu, 4),
            }
        return out

    overall = _agg(pair_rows)
    overall["by_domain"] = {
        dom: _agg([r for r in pair_rows if r["domain"] == dom])
        for dom in sorted({r["domain"] for r in pair_rows})
    }
    overall["by_family"] = {
        fam: _agg([r for r in pair_rows if r["family"] == fam])
        for fam in sorted({r["family"] for r in pair_rows})
    }
    overall["pairs"] = pair_rows
    return overall


def paired_comparison_on_pairs(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261224,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Exact McNemar and paired bootstrap 95% CIs at the counterbalanced-pair level."""
    cm = {r["pair_id"]: r for r in cand_rows}
    bm = {r["pair_id"]: r for r in base_rows}
    if set(cm) != set(bm):
        raise ValueError("Mismatched pair_ids in paired_comparison_on_pairs")
    ids = sorted(cm.keys())
    n = len(ids)

    def _mcnemar(key: str) -> dict[str, Any]:
        both_ok = sum(1 for i in ids if cm[i][key] and bm[i][key])
        cand_only = sum(1 for i in ids if cm[i][key] and not bm[i][key])
        base_only = sum(1 for i in ids if (not cm[i][key]) and bm[i][key])
        both_fail = n - both_ok - cand_only - base_only
        return {
            "both_pass": both_ok,
            "cand_only": cand_only,
            "base_only": base_only,
            "both_fail": both_fail,
            "exact_two_sided_p": exact_mcnemar_p(cand_only, base_only),
        }

    def _boot(deltas: list[float]) -> dict[str, float]:
        if not deltas:
            return {"delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
        mean_d = sum(deltas) / len(deltas)
        rng = random.Random(seed)
        ln = len(deltas)
        boots = sorted(sum(deltas[rng.randrange(ln)] for _ in range(ln)) / ln for _ in range(n_boot))
        return {
            "delta": round(mean_d, 4),
            "ci95_lo": round(boots[int(0.025 * n_boot)], 4),
            "ci95_hi": round(boots[int(0.975 * n_boot)], 4),
        }

    return {
        "n_pairs": n,
        "mcnemar_pair_correct": _mcnemar("pair_correct"),
        "mcnemar_inter_18_41_pair_correct": _mcnemar("inter_18_41_pair_correct"),
        "delta_pair_correct_rate": _boot([float(cm[i]["pair_correct"]) - float(bm[i]["pair_correct"]) for i in ids]),
        "delta_inter_18_41_pair_correct_rate": _boot(
            [float(cm[i]["inter_18_41_pair_correct"]) - float(bm[i]["inter_18_41_pair_correct"]) for i in ids]
        ),
        "delta_inter_18_41_line_recall": _boot(
            [float(cm[i]["inter_18_41_line_recall"]) - float(bm[i]["inter_18_41_line_recall"]) for i in ids]
        ),
        "delta_pair_line_top10_recall": _boot(
            [float(cm[i]["pair_line_top10_recall"]) - float(bm[i]["pair_line_top10_recall"]) for i in ids]
        ),
        "delta_final_decoy_vote_rate": _boot(
            [float(cm[i]["final_decoy_vote_rate"]) - float(bm[i]["final_decoy_vote_rate"]) for i in ids]
        ),
    }
