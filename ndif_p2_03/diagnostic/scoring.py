"""Scoring, all-position readout aggregation, and causal mediation statistics for NDIF-P2-03.

Reuses the exact Phase-2 strict paired-correctness definition from NDIF-P2-02 (no drift in scoring
contract) and extends it with:
  - Per-(position_role, visit) zero-weight readout matrices (top-10 hit rate, median vocab rank,
    paired logit margin M_A - M_B, strict 5-option paired correctness across each position role)
  - Best-earlier-position vs contest read_pos paired comparison (exact McNemar + bootstrap 95% CI)
  - Position-resolved causal activation patching summary (behavioral F -> F_cf flip rate,
    logit shift Delta[logit(F_cf) - logit(F)], causal recovery fraction relative to step1_operands
    ceiling, v44 intermediate shift Delta[logit_v44(M_B) - logit_v44(M_A)], and matched sham tests).
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Mapping, Sequence

from ndif_p2_02.scoring import (
    exact_mcnemar_p,
    norm_token,
    paired_comparison_on_pairs,
    score_counterbalanced_pairs,
    wilson_ci95,
)


def bootstrap_mean_ci95(vals: Sequence[float], n_boot: int = 10000, seed: int = 20261224) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    n = len(vals)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        boots.append(s / n)
    boots.sort()
    return [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)]


def exact_sign_test_p(pos: int, neg: int) -> float:
    return exact_mcnemar_p(pos, neg)


def summarize_position_visit_matrix(
    pairs: Sequence[Mapping[str, Any]],
    pos_metrics_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    roles: Sequence[str],
    visits: Sequence[int],
) -> dict[str, Any]:
    """Summarize continuous paired margin, top-10 hit rate, and median rank across (role, visit).

    `pos_metrics_by_id[item_id][role][str(visit)]` holds:
      {"margin_g_minus_c": float, "margin_g_minus_f": float, "gold_rank": int,
       "top10_hit": bool, "tokens": list[str]}
    """
    def _agg_subset(sub_pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for role in roles:
            role_d: dict[str, Any] = {}
            for v in visits:
                vk = str(v)
                pair_margins = []
                pair_vs_f = []
                both_top10 = 0
                side_top10 = 0
                ranks = []
                n_valid = 0
                for p in sub_pairs:
                    ma = pos_metrics_by_id.get(p["item_a"]["id"], {}).get(role, {}).get(vk)
                    mb = pos_metrics_by_id.get(p["item_b"]["id"], {}).get(role, {}).get(vk)
                    if ma is None or mb is None:
                        continue
                    n_valid += 1
                    pm = 0.5 * (float(ma["margin_g_minus_c"]) + float(mb["margin_g_minus_c"]))
                    pf = 0.5 * (float(ma["margin_g_minus_f"]) + float(mb["margin_g_minus_f"]))
                    pair_margins.append(pm)
                    pair_vs_f.append(pf)
                    ha = bool(ma["top10_hit"])
                    hb = bool(mb["top10_hit"])
                    side_top10 += int(ha) + int(hb)
                    if ha and hb:
                        both_top10 += 1
                    ranks.extend([int(ma["gold_rank"]), int(mb["gold_rank"])])
                if n_valid == 0:
                    continue
                ranks_s = sorted(ranks)
                med_rank = ranks_s[len(ranks_s) // 2]
                pos_cnt = sum(1 for x in pair_margins if x > 0)
                role_d[vk] = {
                    "n_pairs": n_valid,
                    "mean_pair_margin_nats": round(sum(pair_margins) / n_valid, 4),
                    "mean_margin_vs_final_nats": round(sum(pair_vs_f) / n_valid, 4),
                    "pair_margin_pos_rate": round(pos_cnt / n_valid, 4),
                    "both_top10_count": both_top10,
                    "both_top10_rate": round(both_top10 / n_valid, 4),
                    "side_top10_rate": round(side_top10 / (2 * n_valid), 4),
                    "median_gold_rank": int(med_rank),
                }
            out[role] = role_d
        return out

    fams = sorted({p["family"] for p in pairs})
    return {
        "overall": _agg_subset(pairs),
        "by_family": {f: _agg_subset([p for p in pairs if p["family"] == f]) for f in fams},
    }


def score_role_with_schedule(
    pairs: Sequence[Mapping[str, Any]],
    pos_metrics_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    role: str,
    visits: Sequence[int],
    behavioral_solved_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Run exact NDIF-P2-02 5-option paired-correctness scoring using tokens read at `role`."""
    readouts_by_id: dict[str, list[dict[str, Any]]] = {}
    for p in pairs:
        for side in ("item_a", "item_b"):
            iid = p[side]["id"]
            rmap = pos_metrics_by_id[iid][role]
            readouts_by_id[iid] = [
                {"layer": int(v), "tokens": list(rmap[str(v)]["tokens"])}
                for v in visits
                if str(v) in rmap
            ]
    return score_counterbalanced_pairs(
        pairs,
        readouts_by_id,
        allowed_visits=visits,
        behavioral_solved_by_id=behavioral_solved_by_id,
    )


def summarize_causal_patching(pair_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize position-resolved causal activation patching records with sham controls."""
    base_arms = [
        "patch_step1_operands",
        "patch_step1_end",
        "patch_step1_end_sham",
        "patch_turn_boundary",
        "patch_turn_boundary_sham",
        "patch_read_pos_loops",
    ]
    extra_arms = []
    for r in pair_records:
        for k in r.get("arms", {}).keys():
            if k not in base_arms and k not in extra_arms:
                extra_arms.append(k)
    arms = base_arms + extra_arms

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n_pairs": 0}
        out: dict[str, Any] = {"n_pairs": n}
        has_cf_behavioral = [r for r in sub if r.get("cf_final") is not None]
        out["n_pairs_with_cf_final"] = len(has_cf_behavioral)

        # Ceiling denominator from step1_operands for CRF
        ceil_shifts = [
            float(r["arms"]["patch_step1_operands"]["delta_cf_minus_f_logit"])
            for r in has_cf_behavioral
            if r["arms"]["patch_step1_operands"].get("delta_cf_minus_f_logit") is not None
        ]
        mean_ceil = (sum(ceil_shifts) / len(ceil_shifts)) if ceil_shifts else 0.0
        out["mean_step1_operands_cf_logit_ceiling"] = round(mean_ceil, 4)

        arm_sum: dict[str, Any] = {}
        for arm in arms:
            cf_deltas = [
                float(r["arms"][arm]["delta_cf_minus_f_logit"])
                for r in has_cf_behavioral
                if arm in r["arms"] and r["arms"][arm].get("delta_cf_minus_f_logit") is not None
            ]
            cf_flips = [
                1 if r["arms"][arm].get("flipped_to_cf_top1") else 0
                for r in has_cf_behavioral
                if arm in r["arms"]
            ]
            cf_top5 = [
                1 if r["arms"][arm].get("cf_in_top5") else 0
                for r in has_cf_behavioral
                if arm in r["arms"]
            ]
            v44_ilb_deltas = [
                float(r["arms"][arm]["delta_v44_ilb_B_minus_A"])
                for r in sub
                if arm in r["arms"] and r["arms"][arm].get("delta_v44_ilb_B_minus_A") is not None
            ]
            v44_raw_deltas = [
                float(r["arms"][arm]["delta_v44_raw_B_minus_A"])
                for r in sub
                if arm in r["arms"] and r["arms"][arm].get("delta_v44_raw_B_minus_A") is not None
            ]
            v44_b_top10 = [
                1 if r["arms"][arm].get("v44_ilb_has_B") else 0
                for r in sub
                if arm in r["arms"]
            ]
            mean_cf_d = round(sum(cf_deltas) / len(cf_deltas), 4) if cf_deltas else None
            crf = round(mean_cf_d / mean_ceil, 4) if (mean_cf_d is not None and abs(mean_ceil) > 1e-6) else None
            arm_sum[arm] = {
                "n_behavioral": len(cf_deltas),
                "mean_delta_cf_minus_f_logit": mean_cf_d,
                "delta_cf_minus_f_ci95": bootstrap_mean_ci95(cf_deltas) if cf_deltas else None,
                "causal_recovery_fraction": crf,
                "flip_to_cf_top1_count": sum(cf_flips),
                "flip_to_cf_top1_rate": round(sum(cf_flips) / max(1, len(cf_flips)), 4) if cf_flips else None,
                "cf_in_top5_rate": round(sum(cf_top5) / max(1, len(cf_top5)), 4) if cf_top5 else None,
                "mean_delta_v44_ilb_B_minus_A": round(sum(v44_ilb_deltas) / len(v44_ilb_deltas), 4) if v44_ilb_deltas else None,
                "delta_v44_ilb_ci95": bootstrap_mean_ci95(v44_ilb_deltas) if v44_ilb_deltas else None,
                "mean_delta_v44_raw_B_minus_A": round(sum(v44_raw_deltas) / len(v44_raw_deltas), 4) if v44_raw_deltas else None,
                "v44_ilb_has_B_count": sum(v44_b_top10),
                "v44_ilb_has_B_rate": round(sum(v44_b_top10) / max(1, len(v44_b_top10)), 4),
            }
        out["by_arm"] = arm_sum

        # Direct paired target-vs-sham specificity tests
        s1_diffs = [
            float(r["arms"]["patch_step1_end"]["delta_cf_minus_f_logit"])
            - float(r["arms"]["patch_step1_end_sham"]["delta_cf_minus_f_logit"])
            for r in has_cf_behavioral
        ]
        s1_v44_diffs = [
            float(r["arms"]["patch_step1_end"]["delta_v44_ilb_B_minus_A"])
            - float(r["arms"]["patch_step1_end_sham"]["delta_v44_ilb_B_minus_A"])
            for r in sub
        ]
        tb_v44_diffs = [
            float(r["arms"]["patch_turn_boundary"]["delta_v44_ilb_B_minus_A"])
            - float(r["arms"]["patch_turn_boundary_sham"]["delta_v44_ilb_B_minus_A"])
            for r in sub
        ]
        rp_v44_diffs = [
            float(r["arms"]["patch_read_pos_loops"]["delta_v44_ilb_B_minus_A"])
            - float(r["arms"]["patch_read_pos_loops_sham"]["delta_v44_ilb_B_minus_A"])
            for r in sub
            if "patch_read_pos_loops_sham" in r["arms"]
        ]
        rp_raw_diffs = [
            float(r["arms"]["patch_read_pos_loops"]["delta_v44_raw_B_minus_A"])
            - float(r["arms"]["patch_read_pos_loops_sham"]["delta_v44_raw_B_minus_A"])
            for r in sub
            if "patch_read_pos_loops_sham" in r["arms"]
        ]
        prec_cf_diffs = [
            float(r["arms"]["patch_pre_c_space"]["delta_cf_minus_f_logit"])
            - float(r["arms"]["patch_pre_c_space_sham"]["delta_cf_minus_f_logit"])
            for r in has_cf_behavioral
            if "patch_pre_c_space" in r["arms"] and "patch_pre_c_space_sham" in r["arms"]
        ]
        out["target_minus_sham"] = {
            "step1_end_behavioral_cf_logit": {
                "n": len(s1_diffs),
                "mean_net_nats": round(sum(s1_diffs) / max(1, len(s1_diffs)), 4) if s1_diffs else None,
                "ci95": bootstrap_mean_ci95(s1_diffs) if s1_diffs else None,
                "target_exceeds_sham_count": sum(1 for x in s1_diffs if x > 0),
                "sign_test_p": exact_sign_test_p(sum(1 for x in s1_diffs if x > 0), sum(1 for x in s1_diffs if x < 0)) if s1_diffs else None,
            },
            "step1_end_v44_ilb_margin": {
                "n": len(s1_v44_diffs),
                "mean_net_nats": round(sum(s1_v44_diffs) / max(1, len(s1_v44_diffs)), 4),
                "ci95": bootstrap_mean_ci95(s1_v44_diffs),
                "target_exceeds_sham_count": sum(1 for x in s1_v44_diffs if x > 0),
                "sign_test_p": exact_sign_test_p(sum(1 for x in s1_v44_diffs if x > 0), sum(1 for x in s1_v44_diffs if x < 0)),
            },
            "turn_boundary_v44_ilb_margin": {
                "n": len(tb_v44_diffs),
                "mean_net_nats": round(sum(tb_v44_diffs) / max(1, len(tb_v44_diffs)), 4),
                "ci95": bootstrap_mean_ci95(tb_v44_diffs),
                "target_exceeds_sham_count": sum(1 for x in tb_v44_diffs if x > 0),
                "sign_test_p": exact_sign_test_p(sum(1 for x in tb_v44_diffs if x > 0), sum(1 for x in tb_v44_diffs if x < 0)),
            },
            "read_pos_loops_v44_ilb_margin": {
                "n": len(rp_v44_diffs),
                "mean_net_nats": round(sum(rp_v44_diffs) / max(1, len(rp_v44_diffs)), 4) if rp_v44_diffs else None,
                "ci95": bootstrap_mean_ci95(rp_v44_diffs) if rp_v44_diffs else None,
                "target_exceeds_sham_count": sum(1 for x in rp_v44_diffs if x > 0),
                "sign_test_p": exact_sign_test_p(sum(1 for x in rp_v44_diffs if x > 0), sum(1 for x in rp_v44_diffs if x < 0)) if rp_v44_diffs else None,
            },
            "read_pos_loops_v44_raw_margin": {
                "n": len(rp_raw_diffs),
                "mean_net_nats": round(sum(rp_raw_diffs) / max(1, len(rp_raw_diffs)), 4) if rp_raw_diffs else None,
                "ci95": bootstrap_mean_ci95(rp_raw_diffs) if rp_raw_diffs else None,
                "target_exceeds_sham_count": sum(1 for x in rp_raw_diffs if x > 0),
                "sign_test_p": exact_sign_test_p(sum(1 for x in rp_raw_diffs if x > 0), sum(1 for x in rp_raw_diffs if x < 0)) if rp_raw_diffs else None,
            },
            "pre_c_space_behavioral_cf_logit": {
                "n": len(prec_cf_diffs),
                "mean_net_nats": round(sum(prec_cf_diffs) / max(1, len(prec_cf_diffs)), 4) if prec_cf_diffs else None,
                "ci95": bootstrap_mean_ci95(prec_cf_diffs) if prec_cf_diffs else None,
                "target_exceeds_sham_count": sum(1 for x in prec_cf_diffs if x > 0),
                "sign_test_p": exact_sign_test_p(sum(1 for x in prec_cf_diffs if x > 0), sum(1 for x in prec_cf_diffs if x < 0)) if prec_cf_diffs else None,
            },
        }
        return out

    fams = sorted({r["family"] for r in pair_records})
    return {
        "overall": _agg(pair_records),
        "by_family": {f: _agg([r for r in pair_records if r["family"] == f]) for f in fams},
    }
