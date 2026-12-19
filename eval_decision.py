"""Evaluate frozen DataOgre vs LoRA decision predictions at matched coverage."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from typing import Any, Mapping, Sequence


def _norm_ids(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, list) or any(not isinstance(x, str) or not x for x in value):
        return None
    if len(set(value)) != len(value):
        return None
    return tuple(sorted(value))


def target_alignment_sha256(
    target_token_ids: Sequence[int],
    target_mask: Sequence[int | float | bool] | None = None,
) -> str:
    """Hash exact gold target token IDs and binary supervision mask for paired nats checks."""
    ids = [int(t) for t in target_token_ids]
    if not ids:
        raise ValueError("target_token_ids must be non-empty")
    if target_mask is None:
        mask = [1] * len(ids)
    else:
        if len(target_mask) != len(ids):
            raise ValueError("target_mask length must match target_token_ids length")
        mask = [1 if bool(m) else 0 for m in target_mask]
    payload = json.dumps({"target_token_ids": ids, "target_mask": mask}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_target_alignment(pred: Mapping[str, Any], root_id: str, expected_tokens: int) -> str | None:
    raw_ids = pred.get("target_token_ids")
    raw_mask = pred.get("target_mask")
    explicit_sha = pred.get("target_tokens_sha256")
    if raw_ids is not None:
        if not isinstance(raw_ids, list) or not raw_ids or any(type(x) is not int for x in raw_ids):
            raise ValueError(f"invalid target_token_ids for {root_id}")
        if raw_mask is not None:
            if not isinstance(raw_mask, list) or len(raw_mask) != len(raw_ids):
                raise ValueError(f"invalid target_mask for {root_id}")
            supervised = sum(1 for m in raw_mask if bool(m))
        else:
            supervised = len(raw_ids)
        if supervised != expected_tokens:
            raise ValueError(
                f"target_tokens ({expected_tokens}) disagrees with supervised mask count ({supervised}) for {root_id}"
            )
        computed = target_alignment_sha256(raw_ids, raw_mask)
        if explicit_sha is not None and explicit_sha != computed:
            raise ValueError(f"target_tokens_sha256 disagrees with target_token_ids/mask for {root_id}")
        return computed
    if explicit_sha is not None:
        if not isinstance(explicit_sha, str) or len(explicit_sha) != 64:
            raise ValueError(f"invalid target_tokens_sha256 for {root_id}")
        return explicit_sha
    return None


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial sign test p-value for paired discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def _paired_bootstrap_ci(
    values: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    if weights is None:
        point = sum(values) / n
        if n == 1:
            return {"mean": round(point, 6), "ci95_low": round(point, 6), "ci95_high": round(point, 6)}
        rng = random.Random(seed)
        boots = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    else:
        w_sum = sum(weights)
        point = sum(v * w for v, w in zip(values, weights)) / w_sum
        if n == 1:
            return {"mean": round(point, 6), "ci95_low": round(point, 6), "ci95_high": round(point, 6)}
        rng = random.Random(seed)
        boots = []
        for _ in range(n_boot):
            num = 0.0
            den = 0.0
            for _ in range(n):
                idx = rng.randrange(n)
                num += values[idx] * weights[idx]
                den += weights[idx]
            boots.append(num / den if den > 0 else 0.0)
        boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": round(point, 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)}


def score_predictions(
    gold_rows: Sequence[Mapping[str, Any]],
    pred_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score held-out next-decision nats, evidence selection, wrong routes, and abstention."""
    if not gold_rows:
        raise ValueError("gold_rows must be non-empty")

    gold_ids_seen: set[str] = set()
    for gold in gold_rows:
        rid = str(gold["root_id"])
        if rid in gold_ids_seen:
            raise ValueError(f"duplicate root_id in gold_rows: {rid}")
        gold_ids_seen.add(rid)

    by_root: dict[str, Mapping[str, Any]] = {}
    for pred in pred_rows:
        rid = str(pred["root_id"])
        if rid in by_root:
            raise ValueError(f"duplicate root_id in pred_rows: {rid}")
        if rid not in gold_ids_seen:
            raise ValueError(f"unexpected root_id in pred_rows: {rid}")
        by_root[rid] = pred

    n = len(gold_rows)
    total_nll_nats = 0.0
    total_tokens = 0
    per_row_nats: list[float] = []
    missing_nats_roots: list[str] = []

    gold_route_total = 0
    correct_evidence = 0
    wrong_routes = 0
    routed_preds = 0
    format_errors = 0

    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0
    abstain_tn = 0

    scored_items: list[dict[str, Any]] = []

    for gold in gold_rows:
        root_id = str(gold["root_id"])
        gold_action = str(gold["action"])
        gold_ids = tuple(sorted(gold.get("evidence_ids", ())))
        if gold_action == "route":
            gold_route_total += 1

        pred = by_root.get(root_id)
        if pred is None:
            format_errors += 1
            missing_nats_roots.append(root_id)
            if gold_action == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
            scored_items.append({
                "root_id": root_id,
                "family_id": gold.get("family_id"),
                "task_family": gold.get("task_family"),
                "gold_action": gold_action,
                "pred_action": "invalid",
                "correct_evidence": False,
                "wrong_route": False,
                "exact_decision": False,
                "route_confidence": float("-inf"),
                "nll_nats": None,
                "target_tokens": None,
                "target_alignment_sha256": None,
            })
            continue

        nll = pred.get("nll_nats")
        tok_count = pred.get("target_tokens")
        row_nll: float | None = None
        row_tok: int | None = None
        row_align: str | None = None
        if nll is None or tok_count is None:
            missing_nats_roots.append(root_id)
        else:
            nll_f = float(nll)
            tok_i = int(tok_count)
            if not math.isfinite(nll_f) or nll_f < 0.0 or tok_i <= 0:
                raise ValueError(f"invalid nll/token count for {root_id}")
            row_align = _extract_target_alignment(pred, root_id, tok_i)
            row_nll = nll_f
            row_tok = tok_i
            total_nll_nats += nll_f
            total_tokens += tok_i
            per_row_nats.append(nll_f / tok_i)

        pred_action = pred.get("action")
        pred_ids = _norm_ids(pred.get("evidence_ids"))
        valid = pred_action in ("route", "abstain") and pred_ids is not None and ((pred_action == "route") == bool(pred_ids))
        if not valid:
            format_errors += 1
            pred_action = "invalid"
            is_correct_ev = False
            is_wrong_route = False
            exact_decision = False
            if gold_action == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
        elif pred_action == "route":
            routed_preds += 1
            if gold_action == "route" and pred_ids == gold_ids:
                correct_evidence += 1
                is_correct_ev = True
                is_wrong_route = False
                exact_decision = True
            else:
                wrong_routes += 1
                is_correct_ev = False
                is_wrong_route = True
                exact_decision = False
            if gold_action == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
        else:
            is_correct_ev = False
            is_wrong_route = False
            if gold_action == "abstain":
                abstain_tp += 1
                exact_decision = True
            else:
                abstain_fp += 1
                exact_decision = False

        route_conf = float(pred.get("route_confidence", 1.0 if pred_action == "route" else 0.0))
        scored_items.append({
            "root_id": root_id,
            "family_id": gold.get("family_id"),
            "task_family": gold.get("task_family"),
            "gold_action": gold_action,
            "pred_action": pred_action,
            "correct_evidence": is_correct_ev,
            "wrong_route": is_wrong_route,
            "exact_decision": exact_decision,
            "route_confidence": route_conf,
            "nll_nats": row_nll,
            "target_tokens": row_tok,
            "target_alignment_sha256": row_align,
        })

    nats_complete = len(missing_nats_roots) == 0 and total_tokens > 0
    abstain_prec = abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) else 0.0
    abstain_rec = abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) else 0.0
    abstain_f1 = (2 * abstain_prec * abstain_rec / (abstain_prec + abstain_rec)) if (abstain_prec + abstain_rec) else 0.0

    return {
        "n": n,
        "gold_route_total": gold_route_total,
        "gold_abstain_total": n - gold_route_total,
        "nats_complete": nats_complete,
        "missing_nats_roots": sorted(missing_nats_roots),
        "held_out_next_decision_nats": round(total_nll_nats / total_tokens, 6) if nats_complete else None,
        "mean_example_nats": round(sum(per_row_nats) / len(per_row_nats), 6) if nats_complete else None,
        "evaluated_target_tokens": total_tokens if nats_complete else 0,
        "route_coverage": round(routed_preds / n, 6),
        "correct_evidence_selection_rate": round(correct_evidence / gold_route_total, 6) if gold_route_total else 0.0,
        "wrong_route_rate": round(wrong_routes / n, 6),
        "exact_decision_rate": round((correct_evidence + abstain_tp) / n, 6),
        "abstention_rate": round((abstain_tp + abstain_fp) / n, 6),
        "abstention_accuracy": round((abstain_tp + abstain_tn) / n, 6),
        "abstention_precision": round(abstain_prec, 6),
        "abstention_recall": round(abstain_rec, 6),
        "abstention_f1": round(abstain_f1, 6),
        "format_error_rate": round(format_errors / n, 6),
        "counts": {
            "correct_evidence": correct_evidence,
            "wrong_routes": wrong_routes,
            "routed_preds": routed_preds,
            "abstain_tp": abstain_tp,
            "abstain_fp": abstain_fp,
            "abstain_fn": abstain_fn,
            "abstain_tn": abstain_tn,
            "format_errors": format_errors,
        },
        "items": scored_items,
    }


def evaluate_at_coverage(scored: Mapping[str, Any], target_route_count: int) -> dict[str, Any]:
    """Rank ONLY valid route predictions when selecting top-k routes at matched coverage."""
    items = list(scored["items"])
    n = len(items)
    valid_routes = [it for it in items if it["pred_action"] == "route"]
    k = max(0, min(len(valid_routes), target_route_count))
    ranked_routes = sorted(valid_routes, key=lambda x: (-float(x["route_confidence"]), str(x["root_id"])))
    routed_ids = {item["root_id"] for item in ranked_routes[:k]}

    gold_route_total = sum(1 for it in items if it["gold_action"] == "route")
    correct_ev = 0
    wrong_rt = 0
    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0
    abstain_tn = 0
    format_errors = 0

    for it in items:
        if it["pred_action"] == "invalid":
            format_errors += 1
            if it["gold_action"] == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
            continue
        choose_route = it["root_id"] in routed_ids
        if choose_route:
            if it["correct_evidence"]:
                correct_ev += 1
            else:
                wrong_rt += 1
            if it["gold_action"] == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
        else:
            if it["gold_action"] == "abstain":
                abstain_tp += 1
            else:
                abstain_fp += 1

    prec = abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) else 0.0
    rec = abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    actual_routed = len(routed_ids)
    return {
        "target_route_count": target_route_count,
        "available_valid_routes": len(valid_routes),
        "actual_routed_count": actual_routed,
        "target_coverage": round(target_route_count / n, 6),
        "actual_coverage": round(actual_routed / n, 6),
        "correct_evidence_selection_rate": round(correct_ev / gold_route_total, 6) if gold_route_total else 0.0,
        "wrong_route_rate": round(wrong_rt / n, 6),
        "exact_decision_rate": round((correct_ev + abstain_tp) / n, 6),
        "abstention_rate": round((abstain_tp + abstain_fp) / n, 6),
        "abstention_accuracy": round((abstain_tp + abstain_tn) / n, 6),
        "abstention_precision": round(prec, 6),
        "abstention_recall": round(rec, 6),
        "abstention_f1": round(f1, 6),
        "format_error_rate": round(format_errors / n, 6),
    }


def _check_paired_nats(
    frozen: Mapping[str, Any],
    lora: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify both arms scored identical gold target token IDs & mask on every eval root."""
    if not frozen["nats_complete"] or not lora["nats_complete"]:
        return {
            "eligible": False,
            "reason": "missing_nats_score",
            "frozen_missing_roots": frozen["missing_nats_roots"],
            "lora_missing_roots": lora["missing_nats_roots"],
            "delta_nats": None,
            "bootstrap_ci95": None,
        }

    f_items = {it["root_id"]: it for it in frozen["items"]}
    l_items = {it["root_id"]: it for it in lora["items"]}
    missing_alignment: list[str] = []
    mismatched_roots: list[str] = []

    deltas_per_tok: list[float] = []
    tok_weights: list[float] = []
    improved = 0
    worsened = 0
    tied = 0

    for rid in sorted(f_items):
        fi, li = f_items[rid], l_items[rid]
        fa, la = fi["target_alignment_sha256"], li["target_alignment_sha256"]
        if fa is None or la is None:
            missing_alignment.append(rid)
            continue
        if fa != la or fi["target_tokens"] != li["target_tokens"]:
            mismatched_roots.append(rid)
            continue
        ft = int(fi["target_tokens"])
        d = (float(li["nll_nats"]) - float(fi["nll_nats"])) / ft
        deltas_per_tok.append(d)
        tok_weights.append(float(ft))
        if d < -1e-12:
            improved += 1
        elif d > 1e-12:
            worsened += 1
        else:
            tied += 1

    if missing_alignment:
        return {
            "eligible": False,
            "reason": "missing_target_token_alignment",
            "missing_alignment_roots": missing_alignment,
            "delta_nats": None,
            "bootstrap_ci95": None,
        }
    if mismatched_roots:
        return {
            "eligible": False,
            "reason": "target_token_ids_or_mask_mismatch",
            "mismatched_roots": mismatched_roots,
            "delta_nats": None,
            "bootstrap_ci95": None,
        }

    delta_nats = round(float(lora["held_out_next_decision_nats"]) - float(frozen["held_out_next_decision_nats"]), 6)
    boot = _paired_bootstrap_ci(deltas_per_tok, weights=tok_weights)
    return {
        "eligible": True,
        "reason": "matched_gold_tokens_and_mask_all_roots",
        "matched_roots": len(deltas_per_tok),
        "matched_target_tokens": int(sum(tok_weights)),
        "delta_nats": delta_nats,
        "bootstrap_ci95": boot,
        "improved_roots": improved,
        "worsened_roots": worsened,
        "tied_roots": tied,
        "sign_test_p_two_sided": _exact_mcnemar_two_sided(improved, worsened),
    }


def _paired_behavior_uncertainty(
    frozen: Mapping[str, Any],
    lora: Mapping[str, Any],
) -> dict[str, Any]:
    f_items = {it["root_id"]: it for it in frozen["items"]}
    l_items = {it["root_id"]: it for it in lora["items"]}
    exact_lora_only = 0
    exact_frozen_only = 0
    wrong_lora_only = 0
    wrong_frozen_only = 0
    exact_deltas: list[float] = []
    wrong_deltas: list[float] = []

    for rid in sorted(f_items):
        fi, li = f_items[rid], l_items[rid]
        fe, le = bool(fi["exact_decision"]), bool(li["exact_decision"])
        fw, lw = bool(fi["wrong_route"]), bool(li["wrong_route"])
        exact_deltas.append(float(le) - float(fe))
        wrong_deltas.append(float(lw) - float(fw))
        if le and not fe:
            exact_lora_only += 1
        elif fe and not le:
            exact_frozen_only += 1
        if lw and not fw:
            wrong_lora_only += 1
        elif fw and not lw:
            wrong_frozen_only += 1

    return {
        "exact_decision": {
            "lora_only": exact_lora_only,
            "frozen_only": exact_frozen_only,
            "mcnemar_p_two_sided": _exact_mcnemar_two_sided(exact_lora_only, exact_frozen_only),
            "bootstrap_ci95": _paired_bootstrap_ci(exact_deltas),
        },
        "wrong_route": {
            "lora_only": wrong_lora_only,
            "frozen_only": wrong_frozen_only,
            "mcnemar_p_two_sided": _exact_mcnemar_two_sided(wrong_lora_only, wrong_frozen_only),
            "bootstrap_ci95": _paired_bootstrap_ci(wrong_deltas),
        },
    }


def _group_breakdown(
    gold_rows: Sequence[Mapping[str, Any]],
    frozen_preds: Sequence[Mapping[str, Any]],
    lora_preds: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in gold_rows:
        val = row.get(key)
        if val is not None:
            groups[str(val)].append(row)
    if not groups:
        return {}
    f_map = {str(p["root_id"]): p for p in frozen_preds}
    l_map = {str(p["root_id"]): p for p in lora_preds}
    out: dict[str, Any] = {}
    for gname in sorted(groups):
        g_gold = groups[gname]
        g_rids = {str(r["root_id"]) for r in g_gold}
        g_f = [f_map[rid] for rid in g_rids if rid in f_map]
        g_l = [l_map[rid] for rid in g_rids if rid in l_map]
        fs = score_predictions(g_gold, g_f)
        ls = score_predictions(g_gold, g_l)
        pn = _check_paired_nats(fs, ls)
        mk = min(fs["counts"]["routed_preds"], ls["counts"]["routed_preds"])
        fm = evaluate_at_coverage(fs, mk)
        lm = evaluate_at_coverage(ls, mk)
        out[gname] = {
            "n": len(g_gold),
            "frozen_nats": fs["held_out_next_decision_nats"],
            "lora_nats": ls["held_out_next_decision_nats"],
            "paired_nats_delta": pn["delta_nats"],
            "frozen_exact_evidence": fs["correct_evidence_selection_rate"],
            "lora_exact_evidence": ls["correct_evidence_selection_rate"],
            "frozen_wrong_route": fs["wrong_route_rate"],
            "lora_wrong_route": ls["wrong_route_rate"],
            "frozen_abstention_f1": fs["abstention_f1"],
            "lora_abstention_f1": ls["abstention_f1"],
            "frozen_format_error": fs["format_error_rate"],
            "lora_format_error": ls["format_error_rate"],
            "matched_route_count": mk,
            "matched_frozen_routed": fm["actual_routed_count"],
            "matched_lora_routed": lm["actual_routed_count"],
            "matched_frozen_exact_evidence": fm["correct_evidence_selection_rate"],
            "matched_lora_exact_evidence": lm["correct_evidence_selection_rate"],
            "matched_frozen_wrong_route": fm["wrong_route_rate"],
            "matched_lora_wrong_route": lm["wrong_route_rate"],
        }
    return out


def compare_frozen_vs_lora(
    gold_rows: Sequence[Mapping[str, Any]],
    frozen_preds: Sequence[Mapping[str, Any]],
    lora_preds: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare frozen DataOgre vs candidate LoRA at native and matched route coverage."""
    frozen = score_predictions(gold_rows, frozen_preds)
    lora = score_predictions(gold_rows, lora_preds)
    paired_nats = _check_paired_nats(frozen, lora)
    matched_k = min(frozen["counts"]["routed_preds"], lora["counts"]["routed_preds"])
    frozen_matched = evaluate_at_coverage(frozen, matched_k)
    lora_matched = evaluate_at_coverage(lora, matched_k)

    result: dict[str, Any] = {
        "schema": "distillfall.decision-eval-compare.v2",
        "n": len(gold_rows),
        "frozen": {k: v for k, v in frozen.items() if k != "items"},
        "lora": {k: v for k, v in lora.items() if k != "items"},
        "paired_nats": paired_nats,
        "paired_uncertainty": _paired_behavior_uncertainty(frozen, lora),
        "matched_coverage": {
            "matched_route_count": matched_k,
            "frozen_actual_routed_count": frozen_matched["actual_routed_count"],
            "lora_actual_routed_count": lora_matched["actual_routed_count"],
            "frozen": frozen_matched,
            "lora": lora_matched,
            "deltas": {
                "next_decision_nats": paired_nats["delta_nats"],
                "correct_evidence_selection_rate": round(
                    lora_matched["correct_evidence_selection_rate"] - frozen_matched["correct_evidence_selection_rate"], 6
                ),
                "wrong_route_rate": round(
                    lora_matched["wrong_route_rate"] - frozen_matched["wrong_route_rate"], 6
                ),
                "abstention_f1": round(
                    lora_matched["abstention_f1"] - frozen_matched["abstention_f1"], 6
                ),
            },
        },
    }
    by_family = _group_breakdown(gold_rows, frozen_preds, lora_preds, "family_id")
    if by_family:
        result["by_family"] = by_family
    by_task = _group_breakdown(gold_rows, frozen_preds, lora_preds, "task_family")
    if by_task:
        result["by_task_family"] = by_task
    return result


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
