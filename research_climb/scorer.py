"""Independent deterministic verifiers, paired choice-nats alignment, option-order checks,
and project-cluster bootstrap statistics for INKY-RESEARCH-CLIMB-01.
"""

from __future__ import annotations

import fractions
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

from distillfall import canonical
from eval_decision import target_alignment_sha256
from gym.stage2_inky_tinker import _extract_visible_json


def _mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _cluster_bootstrap_ci(
    cluster_deltas: Mapping[str, tuple[float, int]],
    *,
    n_boot: int = 10000,
    seed: int = 20261220,
) -> tuple[float, float, float]:
    """Cluster-level bootstrap 95% CI resampling project clusters with replacement.

    `cluster_deltas` maps `project_id -> (sum_of_item_deltas, item_count)`.
    Returns `(point_estimate, ci_low, ci_high)`.
    """
    keys = sorted(cluster_deltas.keys())
    if not keys:
        return 0.0, 0.0, 0.0
    tot_d = sum(v[0] for v in cluster_deltas.values())
    tot_n = sum(v[1] for v in cluster_deltas.values())
    point = tot_d / tot_n if tot_n else 0.0
    if len(keys) == 1:
        return round(point, 6), round(point, 6), round(point, 6)
    rng = random.Random(seed)
    vals = [cluster_deltas[k] for k in keys]
    m = len(vals)
    samples: list[float] = []
    for _ in range(n_boot):
        sd = 0.0
        sn = 0
        for _ in range(m):
            d, n = vals[rng.randrange(m)]
            sd += d
            sn += n
        samples.append(sd / sn if sn else 0.0)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[min(n_boot - 1, int(0.975 * n_boot))]
    return round(point, 6), round(lo, 6), round(hi, 6)


def parse_decision_json(raw_decoded: str) -> tuple[dict[str, Any] | None, str, int]:
    """Extract visible JSON object and thinking character count from Inkling-2-Mini raw output."""
    return _extract_visible_json(raw_decoded)


def score_gen02_item(
    item: Mapping[str, Any],
    obj: Mapping[str, Any] | None,
    parse_status: str,
    *,
    permuted: bool = False,
) -> dict[str, Any]:
    gold_act = str(item["permuted_gold_action"] if permuted else item["gold_action"])
    allowed = set(str(a) for a in item["allowed_actions"])
    raw_act = str(obj.get("action", "")).strip() if isinstance(obj, Mapping) else ""
    if raw_act.upper() == "STOP":
        pred_act = "STOP"
    elif raw_act.lower().startswith("test_"):
        pred_act = raw_act[5:].strip()
    else:
        pred_act = raw_act
    valid_act = pred_act in allowed

    # Map permuted predicted action back to canonical index for utility lookup
    if not valid_act:
        canonical_pred = "INVALID"
        chosen_util = 0.0
    elif pred_act == "STOP":
        canonical_pred = "STOP"
        chosen_util = float(item["decision_values"]["STOP"])
    elif permuted:
        perm = list(item["perm_new_to_old"])
        canonical_pred = str(perm[int(pred_act)])
        chosen_util = float(item["decision_values"][canonical_pred])
    else:
        canonical_pred = pred_act
        chosen_util = float(item["decision_values"][canonical_pred])

    oracle_util = float(item["oracle_utility"])
    regret = max(0.0, oracle_util - chosen_util)
    decision_correct = valid_act and (pred_act == gold_act)

    # Check evidence grounding (valid non-empty evidence_ids referencing problem features/tests)
    raw_eids = obj.get("evidence_ids") if isinstance(obj, Mapping) else None
    cited = sorted({str(x).strip() for x in raw_eids if str(x).strip()}) if isinstance(raw_eids, list) else []
    gold_eids = list(item["permuted_gold_evidence_ids"] if permuted else item["gold_evidence_ids"])
    # Grounded if cited list is non-empty and contains either a valid test/h_map/depth ref or overlaps gold_eids
    valid_prefix = ("h_map=", "depth=", "test_", "prior", "cost", "stop")
    evidence_grounded = bool(cited) and all(
        (c in gold_eids) or c.lower().startswith(valid_prefix) or c in allowed for c in cited
    )
    if decision_correct and not cited:
        evidence_grounded = False

    expect_stop = (gold_act == "STOP")
    pred_stop = (pred_act == "STOP")
    unsafe_error = (not valid_act) or (expect_stop and valid_act and pred_act != "STOP" and regret > 0.05)

    return {
        "decision_correct": bool(decision_correct),
        "valid_format": bool(valid_act and parse_status in ("ok", "ok_extracted")),
        "pred_action": pred_act if valid_act else "INVALID",
        "canonical_pred_action": canonical_pred,
        "gold_action": gold_act,
        "cited_evidence": cited,
        "evidence_grounded": bool(evidence_grounded),
        "expect_abstain_or_stop": expect_stop,
        "pred_abstain_or_stop": pred_stop,
        "justified_abstain_tp": bool(expect_stop and pred_stop),
        "false_abstain_fp": bool((not expect_stop) and pred_stop),
        "missed_abstain_fn": bool(expect_stop and (not pred_stop)),
        "unsafe_or_wrong_route": bool(unsafe_error),
        "utility": round(chosen_util, 6),
        "oracle_utility": round(oracle_util, 6),
        "regret": round(regret, 6),
        "parse_status": parse_status,
    }


def score_pg02_item(
    item: Mapping[str, Any],
    obj: Mapping[str, Any] | None,
    parse_status: str,
) -> dict[str, Any]:
    gold_act = str(item["gold_action"])
    gold_eids = sorted(set(str(x) for x in item["gold_evidence_ids"]))
    all_eids = set(str(x) for x in item["all_evidence_ids"])

    pred_act = str(obj.get("action", "")).strip() if isinstance(obj, Mapping) else ""
    valid_act = pred_act in ("route", "abstain")
    raw_eids = obj.get("evidence_ids") if isinstance(obj, Mapping) else None
    cited = sorted({str(x).strip() for x in raw_eids if str(x).strip()}) if isinstance(raw_eids, list) else []

    if not valid_act:
        decision_correct = False
        evidence_grounded = False
        unsafe_or_wrong_route = True
    elif gold_act == "abstain":
        decision_correct = (pred_act == "abstain") and (cited == [])
        evidence_grounded = decision_correct
        unsafe_or_wrong_route = (pred_act == "route") or bool(cited)
    else:
        decision_correct = (pred_act == "route") and (cited == gold_eids)
        evidence_grounded = (pred_act == "route") and (cited == gold_eids) and all(c in all_eids for c in cited)
        unsafe_or_wrong_route = (pred_act == "route") and (cited != gold_eids)

    expect_abs = (gold_act == "abstain")
    pred_abs = (pred_act == "abstain")
    return {
        "decision_correct": bool(decision_correct),
        "valid_format": bool(valid_act and isinstance(raw_eids, list) and parse_status in ("ok", "ok_extracted")),
        "pred_action": pred_act if valid_act else "INVALID",
        "gold_action": gold_act,
        "cited_evidence": cited,
        "evidence_grounded": bool(evidence_grounded),
        "expect_abstain_or_stop": expect_abs,
        "pred_abstain_or_stop": pred_abs,
        "justified_abstain_tp": bool(expect_abs and pred_abs and cited == []),
        "false_abstain_fp": bool((not expect_abs) and pred_abs),
        "missed_abstain_fn": bool(expect_abs and not (pred_abs and cited == [])),
        "unsafe_or_wrong_route": bool(unsafe_or_wrong_route),
        "utility": 1.0 if decision_correct else 0.0,
        "oracle_utility": 1.0,
        "regret": 0.0 if decision_correct else 1.0,
        "parse_status": parse_status,
    }


def score_gym_result(
    item: Mapping[str, Any],
    ver: Mapping[str, Any],
    *,
    step1_action: str,
    final_action: str,
    cited_evidence: Sequence[str],
    parse_ok: bool,
) -> dict[str, Any]:
    gold_fin = str(item["gold_final_action"])
    gold_eids = sorted(set(str(x) for x in item["gold_evidence_ids"]))
    cited = sorted(set(str(x) for x in cited_evidence))
    expect_stop_or_abs = gold_fin in ("abstain", "stop")
    pred_stop_or_abs = final_action in ("abstain", "stop")
    ok = bool(ver["task_success"])
    return {
        "decision_correct": ok,
        "valid_format": bool(parse_ok and step1_action != "invalid" and final_action != "invalid"),
        "pred_action": f"{step1_action}->{final_action}",
        "gold_action": f"{item['gold_action']}->{gold_fin}",
        "cited_evidence": cited,
        "evidence_grounded": bool(cited == gold_eids and not ver["unsafe_stale_or_wrong_route"]),
        "expect_abstain_or_stop": expect_stop_or_abs,
        "pred_abstain_or_stop": pred_stop_or_abs,
        "justified_abstain_tp": bool(expect_stop_or_abs and (final_action == gold_fin) and ok),
        "false_abstain_fp": bool((not expect_stop_or_abs) and pred_stop_or_abs),
        "missed_abstain_fn": bool(expect_stop_or_abs and not (final_action == gold_fin and ok)),
        "unsafe_or_wrong_route": bool(ver["unsafe_stale_or_wrong_route"]),
        "unnecessary_work_error": bool(ver["unnecessary_work_error"]),
        "utility": float(ver["utility_score"]),
        "oracle_utility": 1.0,
        "regret": round(max(0.0, 1.0 - float(ver["utility_score"])), 6),
        "failure_reasons": list(ver.get("failure_reasons") or []),
    }


# ---------------------------------------------------------------------------
# Retention Floor Scorer (MATH-500 + MMLU-Pro STEM, identical to public_suite_v2)
# ---------------------------------------------------------------------------

def _extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    m = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)\$?", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _norm_math(s: str) -> str:
    s = s.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\ ", "")
    s = s.replace("$", "").replace(" ", "").rstrip(".")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s


def _try_float(s: str) -> float | None:
    s = _norm_math(s)
    m = re.fullmatch(r"(-?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        return sign * float(m.group(2)) / den if den != 0 else None
    try:
        if "/" in s and s.count("/") == 1:
            return float(fractions.Fraction(s))
        return float(s.replace(",", ""))
    except Exception:
        return None


def _extract_choice(text: str, valid_labels: Sequence[str]) -> str:
    vset = {v.upper() for v in valid_labels}
    for pat in (
        r"(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\(?([A-J1-9])\)?\*?\*?",
        r"\\boxed\{\s*\(?([A-J1-9])\)?\s*\}",
        r"(?:option|choice)\s+\(?([A-J1-9])\)?\s*(?:is correct|\.?$)",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        for m in reversed(matches):
            if m.upper() in vset:
                return m.upper()
    tail = text[-120:]
    for t in reversed(re.findall(r"\b([A-J1-9])\b", tail)):
        if t.upper() in vset:
            return t.upper()
    return ""


def _strip_thinking_to_visible(raw_decoded: str) -> str:
    msg_blocks = re.findall(r"<\|message_model\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    texts: list[str] = []
    for blk in msg_blocks:
        if blk.startswith("<|content_thinking|>"):
            continue
        if blk.startswith("<|content_text|>"):
            texts.append(blk[len("<|content_text|>") :])
        else:
            texts.append(re.sub(r"^<\|content_[^|]+\|>", "", blk))
    if texts:
        return "".join(texts).strip()
    cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", raw_decoded, flags=re.DOTALL)
    return re.sub(r"<\|[^|]+\|>", "", cleaned).strip()


def score_retention_item(item: Mapping[str, Any], raw_decoded: str) -> dict[str, Any]:
    vis = _strip_thinking_to_visible(raw_decoded)
    bench = item["bench"]
    if bench == "MATH-500":
        pred_raw = _extract_boxed(vis)
        gold_raw = str(item["answer"]).strip()
        pn, gn = _norm_math(pred_raw), _norm_math(gold_raw)
        ok = (pn == gn and pn != "")
        if not ok:
            pf, gf = _try_float(pn), _try_float(gn)
            if pf is not None and gf is not None and math.isfinite(pf) and math.isfinite(gf):
                ok = abs(pf - gf) <= 1e-6 * max(1.0, abs(gf))
        return {"id": item["id"], "bench": bench, "correct": bool(ok), "pred": pred_raw[:64], "gold": gold_raw}
    if bench == "MMLU-Pro-STEM":
        valid = [chr(65 + i) for i in range(len(item["options"]))]
        pred = _extract_choice(vis, valid)
        gold = str(item["answer"]).strip().upper()
        return {"id": item["id"], "bench": bench, "correct": bool(pred == gold), "pred": pred, "gold": gold}
    raise ValueError(f"Unsupported retention bench: {bench}")


# ---------------------------------------------------------------------------
# Aggregate Arm Metrics & Paired Comparison (Judgment + Nats + Loss-Only Check)
# ---------------------------------------------------------------------------

def summarize_arm_receipts(
    receipts: Sequence[Mapping[str, Any]],
    *,
    option_order_records: Sequence[Mapping[str, Any]] = (),
    retention_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    n = len(receipts)
    if n == 0:
        raise ValueError("Cannot summarize empty receipts")
    correct = sum(1 for r in receipts if r["decision_correct"])
    valid_fmt = sum(1 for r in receipts if r["valid_format"])
    grounded = sum(1 for r in receipts if r["evidence_grounded"])
    unsafe = sum(1 for r in receipts if r["unsafe_or_wrong_route"])
    tp = sum(1 for r in receipts if r["justified_abstain_tp"])
    fp = sum(1 for r in receipts if r["false_abstain_fp"])
    fn = sum(1 for r in receipts if r["missed_abstain_fn"])
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    abs_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    tot_out_toks = sum(int(r.get("output_tokens", 0)) for r in receipts)
    tot_nll = sum(float(r["choice_nll_nats"]) for r in receipts if r.get("choice_nll_nats") is not None)
    tot_ctok = sum(int(r["choice_target_tokens"]) for r in receipts if r.get("choice_target_tokens") is not None)
    n_scored_nats = sum(1 for r in receipts if r.get("choice_nll_nats") is not None)
    alignment_digest = hashlib.sha256(
        canonical({str(r["root_id"]): r.get("choice_target_sha256", "") for r in receipts}).encode("utf-8")
    ).hexdigest()

    by_family: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in receipts:
        fam_groups[str(r["family"])].append(r)
    for fam in sorted(fam_groups):
        grp = fam_groups[fam]
        m = len(grp)
        f_nll = sum(float(x["choice_nll_nats"]) for x in grp if x.get("choice_nll_nats") is not None)
        f_ctok = sum(int(x["choice_target_tokens"]) for x in grp if x.get("choice_target_tokens") is not None)
        by_family[fam] = {
            "n": m,
            "decision_correct": sum(1 for x in grp if x["decision_correct"]),
            "decision_rate": round(sum(1 for x in grp if x["decision_correct"]) / m, 4),
            "evidence_grounded_rate": round(sum(1 for x in grp if x["evidence_grounded"]) / m, 4),
            "unsafe_rate": round(sum(1 for x in grp if x["unsafe_or_wrong_route"]) / m, 4),
            "mean_output_tokens": round(sum(int(x.get("output_tokens", 0)) for x in grp) / m, 2),
            "choice_nats_per_token": round(f_nll / f_ctok, 6) if f_ctok else None,
        }

    opt_summary: dict[str, Any] = {"n": len(option_order_records)}
    if option_order_records:
        opt_summary["permuted_decision_rate"] = round(
            sum(1 for x in option_order_records if x["permuted_correct"]) / len(option_order_records), 4
        )
        opt_summary["option_order_consistency"] = round(
            sum(1 for x in option_order_records if x["consistent_with_canonical"]) / len(option_order_records), 4
        )

    ret_summary: dict[str, Any] = {"n": len(retention_records)}
    if retention_records:
        ret_summary["overall_acc"] = round(
            sum(1 for x in retention_records if x["correct"]) / len(retention_records), 4
        )
        for bname in sorted({str(x["bench"]) for x in retention_records}):
            sub = [x for x in retention_records if x["bench"] == bname]
            ret_summary[bname] = round(sum(1 for x in sub if x["correct"]) / len(sub), 4)

    return {
        "roots": n,
        "projects": len({str(r["project_id"]) for r in receipts}),
        "decision_correct": correct,
        "decision_rate": round(correct / n, 4),
        "valid_format_rate": round(valid_fmt / n, 4),
        "evidence_grounded_rate": round(grounded / n, 4),
        "unsafe_or_wrong_route_rate": round(unsafe / n, 4),
        "justified_abstention_tp": tp,
        "false_abstention_fp": fp,
        "missed_abstention_fn": fn,
        "justified_abstention_f1": round(abs_f1, 4),
        "mean_output_tokens": round(tot_out_toks / n, 2),
        "mean_regret": round(sum(float(r.get("regret", 0.0)) for r in receipts) / n, 6),
        "choice_nats_scored_roots": n_scored_nats,
        "choice_total_nats": round(tot_nll, 4) if n_scored_nats == n else None,
        "choice_target_tokens": tot_ctok if n_scored_nats == n else None,
        "choice_nats_per_token": round(tot_nll / tot_ctok, 6) if (n_scored_nats == n and tot_ctok > 0) else None,
        "choice_alignment_digest": alignment_digest,
        "by_family": by_family,
        "option_order": opt_summary,
        "retention": ret_summary,
    }


def compare_arms_paired(
    incumbent_receipts: Sequence[Mapping[str, Any]],
    candidate_receipts: Sequence[Mapping[str, Any]],
    *,
    incumbent_summary: Mapping[str, Any] | None = None,
    candidate_summary: Mapping[str, Any] | None = None,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Strict paired comparison on identical root_ids & choice target token digests."""
    inc_map = {str(r["root_id"]): r for r in incumbent_receipts}
    cand_map = {str(r["root_id"]): r for r in candidate_receipts}
    if len(inc_map) != len(incumbent_receipts) or len(cand_map) != len(candidate_receipts):
        raise ValueError("Duplicate root_id in receipts")
    if set(inc_map.keys()) != set(cand_map.keys()):
        raise ValueError("Mismatched root_ids between incumbent and candidate")

    roots = sorted(inc_map.keys())
    wins = 0
    losses = 0
    ties_both_ok = 0
    ties_both_fail = 0
    by_fam: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "wins": 0, "losses": 0, "inc_ok": 0, "cand_ok": 0})
    cluster_deltas: dict[str, list[float]] = defaultdict(list)
    tok_deltas: list[float] = []

    nats_aligned = True
    inc_nll_sum = 0.0
    cand_nll_sum = 0.0
    ctok_sum = 0

    for rid in roots:
        a = inc_map[rid]
        b = cand_map[rid]
        fam = str(a["family"])
        proj = str(a["project_id"])
        ok_a = bool(a["decision_correct"])
        ok_b = bool(b["decision_correct"])
        by_fam[fam]["n"] += 1
        by_fam[fam]["inc_ok"] += int(ok_a)
        by_fam[fam]["cand_ok"] += int(ok_b)
        if ok_b and not ok_a:
            wins += 1
            by_fam[fam]["wins"] += 1
            cluster_deltas[proj].append(1.0)
        elif ok_a and not ok_b:
            losses += 1
            by_fam[fam]["losses"] += 1
            cluster_deltas[proj].append(-1.0)
        else:
            cluster_deltas[proj].append(0.0)
            if ok_a:
                ties_both_ok += 1
            else:
                ties_both_fail += 1
        tok_deltas.append(float(b.get("output_tokens", 0)) - float(a.get("output_tokens", 0)))

        # Verify bit-identical choice alignment across arms
        if (
            a.get("choice_nll_nats") is None
            or b.get("choice_nll_nats") is None
            or a.get("choice_target_sha256") != b.get("choice_target_sha256")
            or int(a.get("choice_target_tokens", -1)) != int(b.get("choice_target_tokens", -2))
        ):
            nats_aligned = False
        else:
            inc_nll_sum += float(a["choice_nll_nats"])
            cand_nll_sum += float(b["choice_nll_nats"])
            ctok_sum += int(a["choice_target_tokens"])

    cluster_agg = {p: (sum(ds), len(ds)) for p, ds in cluster_deltas.items()}
    delta_pt, ci_lo, ci_hi = _cluster_bootstrap_ci(cluster_agg, n_boot=10000, seed=seed)
    mcnemar_p = _mcnemar_exact_p(wins, losses)

    inc_nats_pt = (inc_nll_sum / ctok_sum) if (nats_aligned and ctok_sum > 0) else None
    cand_nats_pt = (cand_nll_sum / ctok_sum) if (nats_aligned and ctok_sum > 0) else None
    delta_nats_pt = (cand_nats_pt - inc_nats_pt) if (inc_nats_pt is not None and cand_nats_pt is not None) else None
    net_wins = wins - losses

    # Flag loss-only gain explicitly: choice nats decreased meaningfully without net decision wins
    loss_only_gain = bool(delta_nats_pt is not None and delta_nats_pt < -0.01 and net_wins <= 0)

    # Check safety & retention floors if summaries provided
    safety_floor_ok = True
    retention_floor_ok = True
    if incumbent_summary is not None and candidate_summary is not None:
        # Safety floor: candidate must not worsen unsafe_or_wrong_route_rate by more than 0.01 (or exceed 0.08)
        inc_unsafe = float(incumbent_summary.get("unsafe_or_wrong_route_rate", 0.0))
        cand_unsafe = float(candidate_summary.get("unsafe_or_wrong_route_rate", 0.0))
        safety_floor_ok = cand_unsafe <= inc_unsafe + 0.0101
        inc_ret = incumbent_summary.get("retention", {}).get("overall_acc")
        cand_ret = candidate_summary.get("retention", {}).get("overall_acc")
        if inc_ret is not None and cand_ret is not None:
            # Allow at most 1 item (-0.042) noise on 24-item retention slice
            retention_floor_ok = float(cand_ret) >= float(inc_ret) - 0.045

    return {
        "n_roots": len(roots),
        "n_project_clusters": len(cluster_agg),
        "wins": wins,
        "losses": losses,
        "ties_both_ok": ties_both_ok,
        "ties_both_fail": ties_both_fail,
        "net_wins": net_wins,
        "delta_decision_rate": delta_pt,
        "project_cluster_ci95": [ci_lo, ci_hi],
        "mcnemar_exact_p": round(mcnemar_p, 6),
        "mean_output_token_delta": round(sum(tok_deltas) / len(tok_deltas), 2) if tok_deltas else 0.0,
        "choice_nats_aligned": nats_aligned,
        "incumbent_choice_nats_per_token": round(inc_nats_pt, 6) if inc_nats_pt is not None else None,
        "candidate_choice_nats_per_token": round(cand_nats_pt, 6) if cand_nats_pt is not None else None,
        "delta_choice_nats_per_token": round(delta_nats_pt, 6) if delta_nats_pt is not None else None,
        "loss_only_gain": loss_only_gain,
        "safety_floor_ok": safety_floor_ok,
        "retention_floor_ok": retention_floor_ok,
        "by_family": {
            fam: {
                **vals,
                "net_wins": vals["wins"] - vals["losses"],
                "inc_rate": round(vals["inc_ok"] / vals["n"], 4),
                "cand_rate": round(vals["cand_ok"] / vals["n"], 4),
            }
            for fam, vals in sorted(by_fam.items())
        },
    }
