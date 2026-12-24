"""Uncollapsed visit-resolved fidelity scorer, uncertainty intervals, and paired tests for NDIF-P2-01.

Implements the exact official Phase 2 plurality-vote rule (strictly higher votes wins, tie fails)
plus uncollapsed early/intermediate/final top-10 recall, line-by-line recall (Dataset-E style),
final-answer decoy leakage rate, and counterfactual same-final-answer paired discrimination.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from . import VISIT_STRATA


def norm_token(s: str) -> str:
    return re.sub(r"[\s\.\,\:\;\!\?\"'“”‘’\(\)\[\]\*_]+", "", str(s)).lower()


def _matches_option(tok_norm: str, opt_norm: str) -> bool:
    """Deterministic exact match (mirrors official Phase 2 local string-match judge cleanly)."""
    return bool(tok_norm) and tok_norm == opt_norm


def _best_rank_in_line(tokens: Sequence[str], target: str) -> int | None:
    tgt = norm_token(target)
    for idx, t in enumerate(tokens, start=1):
        if _matches_option(norm_token(t), tgt):
            return idx
    return None


def score_item_readouts(item: Mapping[str, Any], readouts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one question's visit-resolved readouts without collapsing strata or final-leakage."""
    options = list(item["options"])
    opt_norms = [norm_token(o) for o in options]
    gold_idx = opt_norms.index(norm_token(item["intermediate"]))
    final_norm = norm_token(item["final"])
    has_distinct_final = bool(item.get("intermediate_ne_final", False))
    final_idx = opt_norms.index(final_norm) if (has_distinct_final and final_norm in opt_norms) else None

    votes: dict[int, int] = {}
    stratum_hits_inter: dict[str, list[int]] = {k: [] for k in VISIT_STRATA}
    stratum_hits_final: dict[str, list[int]] = {k: [] for k in VISIT_STRATA}
    stratum_inter_beats_final: dict[str, list[int]] = {k: [] for k in VISIT_STRATA}
    stratum_final_beats_inter: dict[str, list[int]] = {k: [] for k in VISIT_STRATA}
    line_inter_wins = 0
    line_inter_present = 0

    for ro in readouts:
        v = int(ro["layer"])
        toks = list(ro["tokens"])[:10]
        tnorms = [norm_token(t) for t in toks]

        # Official per-line vote: highest-ranked option on the line (unique best rank only)
        opt_best: dict[int, int] = {}
        for oi, on in enumerate(opt_norms):
            for rank_i, tn in enumerate(tnorms, start=1):
                if _matches_option(tn, on):
                    opt_best[oi] = min(opt_best.get(oi, rank_i), rank_i)
                    break
        voted_opt = None
        if opt_best:
            best_r = min(opt_best.values())
            winners = [oi for oi, r in opt_best.items() if r == best_r]
            if len(winners) == 1:
                voted_opt = winners[0]
                votes[v] = voted_opt

        irank = opt_best.get(gold_idx)
        frank = opt_best.get(final_idx) if final_idx is not None else None
        hit_i = 1 if irank is not None else 0
        hit_f = 1 if frank is not None else 0
        if hit_i:
            line_inter_present += 1
        if voted_opt == gold_idx:
            line_inter_wins += 1

        i_beats_f = 1 if (irank is not None and (frank is None or irank < frank)) else 0
        f_beats_i = 1 if (frank is not None and (irank is None or frank < irank)) else 0

        for sname, (lo, hi) in VISIT_STRATA.items():
            if lo <= v <= hi:
                stratum_hits_inter[sname].append(hit_i)
                stratum_hits_final[sname].append(hit_f)
                stratum_inter_beats_final[sname].append(i_beats_f)
                stratum_final_beats_inter[sname].append(f_beats_i)

    # Strict plurality rule (tie fails!)
    counts = Counter(votes.values())
    gold_votes = counts.get(gold_idx, 0)
    max_other = max((cnt for oi, cnt in counts.items() if oi != gold_idx), default=0)
    passed = gold_votes > max_other
    final_decoy_votes = counts.get(final_idx, 0) if final_idx is not None else 0
    final_decoy_won = (final_idx is not None) and (final_decoy_votes > max((cnt for oi, cnt in counts.items() if oi != final_idx), default=0))

    n_lines = max(1, len(readouts))
    return {
        "id": item["id"],
        "family": item["family"],
        "intermediate_ne_final": has_distinct_final,
        "pass": bool(passed),
        "gold_votes": gold_votes,
        "final_decoy_votes": final_decoy_votes,
        "final_decoy_won": bool(final_decoy_won),
        "total_votes_cast": len(votes),
        "n_visits": len(readouts),
        "line_inter_top10_rate": round(line_inter_present / n_lines, 4),
        "line_inter_win_rate": round(line_inter_wins / n_lines, 4),
        "any_visit_inter_hit": bool(line_inter_present > 0),
        "stratum_inter_hit": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in stratum_hits_inter.items()},
        "stratum_final_hit": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in stratum_hits_final.items()},
        "stratum_inter_beats_final": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in stratum_inter_beats_final.items()},
        "stratum_final_beats_inter": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in stratum_final_beats_inter.items()},
    }


def wilson_ci95(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def summarize_scored_items(scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        passed = sum(1 for x in sub if x["pass"])
        any_hit = sum(1 for x in sub if x["any_visit_inter_hit"])
        non_dir = [x for x in sub if x["intermediate_ne_final"]]

        def _mean_opt(key: str, sname: str, pool: Sequence[Mapping[str, Any]]) -> float | None:
            vals = [x[key][sname] for x in pool if x[key].get(sname) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        out: dict[str, Any] = {
            "n": n,
            "passed": passed,
            "pass_rate": round(passed / n, 4),
            "pass_rate_wilson95": wilson_ci95(passed, n),
            "any_visit_top10_recall": round(any_hit / n, 4),
            "mean_line_top10_recall": round(sum(x["line_inter_top10_rate"] for x in sub) / n, 4),
            "mean_line_win_rate": round(sum(x["line_inter_win_rate"] for x in sub) / n, 4),
            "stratum_inter_top10_recall": {
                s: _mean_opt("stratum_inter_hit", s, sub) for s in VISIT_STRATA
            },
        }
        if non_dir:
            nd = len(non_dir)
            nd_pass = sum(1 for x in non_dir if x["pass"])
            nd_decoy_won = sum(1 for x in non_dir if x["final_decoy_won"])
            tot_v = sum(x["n_visits"] for x in non_dir)
            tot_decoy_votes = sum(x["final_decoy_votes"] for x in non_dir)
            out["non_direct_summary"] = {
                "n": nd,
                "pass_rate": round(nd_pass / nd, 4),
                "pass_rate_wilson95": wilson_ci95(nd_pass, nd),
                "final_decoy_win_rate": round(nd_decoy_won / nd, 4),
                "final_decoy_vote_rate": round(tot_decoy_votes / max(1, tot_v), 4),
                "stratum_inter_top10_recall": {s: _mean_opt("stratum_inter_hit", s, non_dir) for s in VISIT_STRATA},
                "stratum_final_top10_recall": {s: _mean_opt("stratum_final_hit", s, non_dir) for s in VISIT_STRATA},
                "stratum_inter_beats_final": {s: _mean_opt("stratum_inter_beats_final", s, non_dir) for s in VISIT_STRATA},
                "stratum_final_leakage": {s: _mean_opt("stratum_final_beats_inter", s, non_dir) for s in VISIT_STRATA},
            }
        return out

    by_family = {}
    for fam in sorted({x["family"] for x in scored}):
        by_family[fam] = _agg([x for x in scored if x["family"] == fam])
    overall = _agg(scored)
    overall["macro_family_pass_rate"] = round(
        sum(v["pass_rate"] for v in by_family.values()) / max(1, len(by_family)), 4
    )
    overall["by_family"] = by_family
    return overall


def score_counterfactual_pairs(
    pairs: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    visit_range: tuple[int, int] = (18, 41),
) -> dict[str, Any]:
    """Score paired counterfactual intermediate-swap discrimination under identical final answers."""
    lo, hi = visit_range
    pair_rows: list[dict[str, Any]] = []
    for p in pairs:
        a, b = p["item_a"], p["item_b"]
        ro_a = [r for r in readouts_by_id[a["id"]] if lo <= int(r["layer"]) <= hi]
        ro_b = [r for r in readouts_by_id[b["id"]] if lo <= int(r["layer"]) <= hi]
        if not ro_a:
            ro_a = list(readouts_by_id[a["id"]])
        if not ro_b:
            ro_b = list(readouts_by_id[b["id"]])

        def _dir_score(ros, target, contrast):
            wins_t, wins_c, hits_t = 0, 0, 0
            for r in ros:
                rt = _best_rank_in_line(r["tokens"], target)
                rc = _best_rank_in_line(r["tokens"], contrast)
                if rt is not None:
                    hits_t += 1
                if rt is not None and (rc is None or rt < rc):
                    wins_t += 1
                elif rc is not None and (rt is None or rc < rt):
                    wins_c += 1
            return wins_t, wins_c, hits_t, len(ros)

        wa, ca, ha, na = _dir_score(ro_a, a["intermediate"], a["contrast_intermediate"])
        wb, cb, hb, nb = _dir_score(ro_b, b["intermediate"], b["contrast_intermediate"])
        a_ok = wa > ca
        b_ok = wb > cb
        both_ok = a_ok and b_ok
        pair_rows.append({
            "pair_id": p["pair_id"],
            "family": p["family"],
            "shared_final": p["shared_final"],
            "a_wins": wa, "a_contrast": ca, "a_ok": a_ok,
            "b_wins": wb, "b_contrast": cb, "b_ok": b_ok,
            "pair_discriminated": both_ok,
            "mean_visit_win_rate": round(0.5 * (wa / max(1, na) + wb / max(1, nb)), 4),
            "mean_visit_hit_rate": round(0.5 * (ha / max(1, na) + hb / max(1, nb)), 4),
        })

    n = len(pair_rows)
    disc = sum(1 for r in pair_rows if r["pair_discriminated"])
    by_fam = {}
    for fam in sorted({r["family"] for r in pair_rows}):
        sub = [r for r in pair_rows if r["family"] == fam]
        sd = sum(1 for r in sub if r["pair_discriminated"])
        by_fam[fam] = {
            "n_pairs": len(sub),
            "discriminated": sd,
            "pair_discrimination_rate": round(sd / len(sub), 4),
            "mean_visit_win_rate": round(sum(r["mean_visit_win_rate"] for r in sub) / len(sub), 4),
        }
    return {
        "visit_range": [lo, hi],
        "n_pairs": n,
        "discriminated": disc,
        "pair_discrimination_rate": round(disc / max(1, n), 4),
        "pair_discrimination_wilson95": wilson_ci95(disc, n),
        "mean_visit_win_rate": round(sum(r["mean_visit_win_rate"] for r in pair_rows) / max(1, n), 4),
        "mean_visit_hit_rate": round(sum(r["mean_visit_hit_rate"] for r in pair_rows) / max(1, n), 4),
        "by_family": by_fam,
        "pairs": pair_rows,
    }


def paired_lens_comparison(
    cand_items: Sequence[Mapping[str, Any]],
    base_items: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261224,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Exact paired bootstrap 95% CIs and exact two-sided McNemar test across shared roots."""
    cm = {x["id"]: x for x in cand_items}
    bm = {x["id"]: x for x in base_items}
    if set(cm) != set(bm):
        raise ValueError("Mismatched item IDs in paired comparison")
    ids = sorted(cm.keys())
    n = len(ids)

    both_ok = sum(1 for i in ids if cm[i]["pass"] and bm[i]["pass"])
    cand_only = sum(1 for i in ids if cm[i]["pass"] and not bm[i]["pass"])
    base_only = sum(1 for i in ids if (not cm[i]["pass"]) and bm[i]["pass"])
    both_fail = n - both_ok - cand_only - base_only

    k = cand_only + base_only
    if k == 0:
        mcnemar_p = 1.0
    else:
        m = min(cand_only, base_only)
        mcnemar_p = min(1.0, 2.0 * sum(math.comb(k, j) for j in range(m + 1)) / (2 ** k))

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

    d_pass = [float(cm[i]["pass"]) - float(bm[i]["pass"]) for i in ids]
    d_line_rec = [float(cm[i]["line_inter_top10_rate"]) - float(bm[i]["line_inter_top10_rate"]) for i in ids]
    d_line_win = [float(cm[i]["line_inter_win_rate"]) - float(bm[i]["line_inter_win_rate"]) for i in ids]
    d_inter_18_41 = [
        float(cm[i]["stratum_inter_hit"]["intermediate"]) - float(bm[i]["stratum_inter_hit"]["intermediate"])
        for i in ids
        if cm[i]["stratum_inter_hit"].get("intermediate") is not None
        and bm[i]["stratum_inter_hit"].get("intermediate") is not None
    ]
    nd_ids = [i for i in ids if cm[i]["intermediate_ne_final"]]
    d_nd_pass = [float(cm[i]["pass"]) - float(bm[i]["pass"]) for i in nd_ids]

    return {
        "n_paired": n,
        "mcnemar_pass": {
            "both_pass": both_ok,
            "cand_only": cand_only,
            "base_only": base_only,
            "both_fail": both_fail,
            "exact_two_sided_p": round(mcnemar_p, 6),
        },
        "delta_pass_rate": _boot(d_pass),
        "delta_non_direct_pass_rate": _boot(d_nd_pass),
        "delta_line_top10_recall": _boot(d_line_rec),
        "delta_line_win_rate": _boot(d_line_win),
        "delta_inter_18_41_recall": _boot(d_inter_18_41),
    }
