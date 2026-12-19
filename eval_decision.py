"""Evaluate frozen DataOgre vs LoRA decision predictions at matched coverage."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence


def _norm_ids(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, list) or any(not isinstance(x, str) or not x for x in value):
        return None
    if len(set(value)) != len(value):
        return None
    return tuple(sorted(value))


def score_predictions(
    gold_rows: Sequence[Mapping[str, Any]],
    pred_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score held-out next-decision nats, evidence selection, wrong routes, and abstention."""
    by_root = {str(p["root_id"]): p for p in pred_rows}
    n = len(gold_rows)
    if n == 0:
        raise ValueError("gold_rows must be non-empty")

    total_nll_nats = 0.0
    total_tokens = 0
    per_row_nats: list[float] = []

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
            if gold_action == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
            scored_items.append({
                "root_id": root_id,
                "gold_action": gold_action,
                "pred_action": "invalid",
                "correct_evidence": False,
                "wrong_route": False,
                "route_confidence": float("-inf"),
            })
            continue

        nll = pred.get("nll_nats")
        tok_count = pred.get("target_tokens")
        if nll is not None and tok_count is not None:
            nll_f = float(nll)
            tok_i = int(tok_count)
            if not math.isfinite(nll_f) or nll_f < 0.0 or tok_i <= 0:
                raise ValueError(f"invalid nll/token count for {root_id}")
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
            else:
                wrong_routes += 1
                is_correct_ev = False
                is_wrong_route = True
            if gold_action == "abstain":
                abstain_fn += 1
            else:
                abstain_tn += 1
        else:
            is_correct_ev = False
            is_wrong_route = False
            if gold_action == "abstain":
                abstain_tp += 1
            else:
                abstain_fp += 1

        route_conf = float(pred.get("route_confidence", 1.0 if pred_action == "route" else 0.0))
        scored_items.append({
            "root_id": root_id,
            "gold_action": gold_action,
            "pred_action": pred_action,
            "correct_evidence": is_correct_ev,
            "wrong_route": is_wrong_route,
            "route_confidence": route_conf,
        })

    abstain_prec = abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) else 0.0
    abstain_rec = abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) else 0.0
    abstain_f1 = (2 * abstain_prec * abstain_rec / (abstain_prec + abstain_rec)) if (abstain_prec + abstain_rec) else 0.0

    return {
        "n": n,
        "gold_route_total": gold_route_total,
        "gold_abstain_total": n - gold_route_total,
        "held_out_next_decision_nats": round(total_nll_nats / total_tokens, 6) if total_tokens else None,
        "mean_example_nats": round(sum(per_row_nats) / len(per_row_nats), 6) if per_row_nats else None,
        "evaluated_target_tokens": total_tokens,
        "route_coverage": round(routed_preds / n, 6),
        "correct_evidence_selection_rate": round(correct_evidence / gold_route_total, 6) if gold_route_total else 0.0,
        "wrong_route_rate": round(wrong_routes / n, 6),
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
    """Select the top-k highest-confidence route candidates to evaluate abstention at matched coverage."""
    items = list(scored["items"])
    n = len(items)
    k = max(0, min(n, target_route_count))
    ranked = sorted(items, key=lambda x: (-float(x["route_confidence"]), str(x["root_id"])))
    routed_ids = {item["root_id"] for item in ranked[:k]}

    gold_route_total = sum(1 for it in items if it["gold_action"] == "route")
    correct_ev = 0
    wrong_rt = 0
    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0
    abstain_tn = 0

    for it in items:
        choose_route = it["root_id"] in routed_ids and it["pred_action"] == "route"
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
    actual_routed = sum(1 for it in items if it["root_id"] in routed_ids and it["pred_action"] == "route")
    return {
        "target_coverage": round(k / n, 6),
        "actual_coverage": round(actual_routed / n, 6),
        "correct_evidence_selection_rate": round(correct_ev / gold_route_total, 6) if gold_route_total else 0.0,
        "wrong_route_rate": round(wrong_rt / n, 6),
        "abstention_accuracy": round((abstain_tp + abstain_tn) / n, 6),
        "abstention_precision": round(prec, 6),
        "abstention_recall": round(rec, 6),
        "abstention_f1": round(f1, 6),
    }


def compare_frozen_vs_lora(
    gold_rows: Sequence[Mapping[str, Any]],
    frozen_preds: Sequence[Mapping[str, Any]],
    lora_preds: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare frozen DataOgre vs candidate LoRA at native and matched route coverage."""
    frozen = score_predictions(gold_rows, frozen_preds)
    lora = score_predictions(gold_rows, lora_preds)
    matched_k = min(frozen["counts"]["routed_preds"], lora["counts"]["routed_preds"])
    frozen_matched = evaluate_at_coverage(frozen, matched_k)
    lora_matched = evaluate_at_coverage(lora, matched_k)

    delta_nats = None
    if frozen["held_out_next_decision_nats"] is not None and lora["held_out_next_decision_nats"] is not None:
        delta_nats = round(lora["held_out_next_decision_nats"] - frozen["held_out_next_decision_nats"], 6)

    return {
        "schema": "distillfall.decision-eval-compare.v1",
        "n": len(gold_rows),
        "frozen": {k: v for k, v in frozen.items() if k != "items"},
        "lora": {k: v for k, v in lora.items() if k != "items"},
        "matched_coverage": {
            "matched_route_count": matched_k,
            "frozen": frozen_matched,
            "lora": lora_matched,
            "deltas": {
                "next_decision_nats": delta_nats,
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


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
