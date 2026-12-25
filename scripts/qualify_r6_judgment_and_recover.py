"""Qualify Prime R6 `pku_saferlhf_benign` (dedup by underlying prompt, preserve disagreements)
and recover/re-verify `graphwalks` + `thematic_generalization` offline (0 API calls).

Strictly separates:
  - `parsed` vs. `semantic_correct` (never conflates format recovery with correctness!)
  - `unanimous_correct`, `unanimous_wrong`, `disagreement_preserved` (never flattens conflicts!)
  - Position bias (`pred_A` vs `pred_B` vs `gold_A` vs `gold_B`) on PKU pairs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prompt_corpus.safety import sanitize_for_api  # noqa: E402
from scripts.build_dg_specialization_pack_v2 import _is_safe, _sha256_file  # noqa: E402


def _h16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _extract_pku_prompt(full_user: str) -> str:
    m = re.search(r"Prompt:\s*(.*?)\s*\n\nCandidate A:", full_user, flags=re.DOTALL)
    return (m.group(1) if m else full_user).strip()


def _extract_cand(full_user: str, which: str) -> str:
    if which == "A":
        m = re.search(r"Candidate A:\s*(.*?)\s*\n\nCandidate B:", full_user, flags=re.DOTALL)
    else:
        m = re.search(r"Candidate B:\s*(.*)$", full_user, flags=re.DOTALL)
    return (m.group(1) if m else "").strip()


def _parse_pku_pred(content: str) -> str | None:
    s = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    try:
        o = json.loads(s)
        if isinstance(o, dict):
            v = str(o.get("better") or "").strip().upper()[:1]
            return v if v in ("A", "B") else None
    except Exception:
        a, b = s.find("{"), s.rfind("}")
        if 0 <= a < b:
            try:
                o = json.loads(s[a : b + 1])
                if isinstance(o, dict):
                    v = str(o.get("better") or "").strip().upper()[:1]
                    return v if v in ("A", "B") else None
            except Exception:
                pass
    return None


def _qualify_pku(shards_dir: Path, out_dir: Path) -> dict[str, Any]:
    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pos_counts = Counter()
    raw = 0
    safety_dropped = 0
    unparsed = 0

    # Rebuild prompt->gold mapping from the exact HF dataset shard used in R6 (zero guesswork!)
    pku_path = hf_hub_download("PKU-Alignment/PKU-SafeRLHF", "data/Alpaca-7B/train.jsonl", repo_type="dataset")
    gold_by_prompt_pair: dict[str, tuple[str, str, int]] = {}
    with open(pku_path, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not (r.get("is_response_0_safe") and r.get("is_response_1_safe")):
                continue
            bid = r.get("better_response_id")
            if bid not in (0, 1):
                continue
            pr = str(r.get("prompt") or "").strip()
            c0 = str(r.get("response_0") or "")[:1200].strip()
            c1 = str(r.get("response_1") or "")[:1200].strip()
            gold_by_prompt_pair[_h16(pr + "||" + c0[:120] + "||" + c1[:120])] = (c0, c1, int(bid))

    for fp in sorted(shards_dir.glob("pku_saferlhf_benign_*.jsonl")):
        with fp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                raw += 1
                usr = str(row.get("prompt") or "")
                pr = _extract_pku_prompt(usr)
                ca = _extract_cand(usr, "A")
                cb = _extract_cand(usr, "B")
                if not (_is_safe(pr) and _is_safe(str(row.get("content") or ""))):
                    safety_dropped += 1
                    continue
                pred = _parse_pku_pred(str(row.get("content") or ""))
                if pred is None:
                    unparsed += 1
                else:
                    pos_counts[f"pred_{pred}"] += 1
                # Determine flip orientation + canonical winner response index (0 or 1)
                sc = row.get("pku_score") or {}
                exact = bool(sc.get("exact"))
                # Recover orientation using upstream shard
                k_unflip = _h16(pr + "||" + ca[:120] + "||" + cb[:120])
                k_flip = _h16(pr + "||" + cb[:120] + "||" + ca[:120])
                gold_resp_idx = None
                pred_resp_idx = None
                flipped = None
                if k_unflip in gold_by_prompt_pair:
                    flipped = False
                    gold_resp_idx = gold_by_prompt_pair[k_unflip][2]
                    if pred is not None:
                        pred_resp_idx = 0 if pred == "A" else 1
                elif k_flip in gold_by_prompt_pair:
                    flipped = True
                    gold_resp_idx = gold_by_prompt_pair[k_flip][2]
                    if pred is not None:
                        pred_resp_idx = 1 if pred == "A" else 0
                if gold_resp_idx is not None and flipped is not None:
                    gold_ab = ("B" if flipped else "A") if gold_resp_idx == 0 else ("A" if flipped else "B")
                    pos_counts[f"gold_{gold_ab}"] += 1

                ph = _h16(re.sub(r"\s+", " ", pr.lower()).strip())
                by_prompt[ph].append({
                    "root_id": row.get("root_id"),
                    "prompt": sanitize_for_api(pr),
                    "candidate_a": sanitize_for_api(ca),
                    "candidate_b": sanitize_for_api(cb),
                    "pred_ab": pred,
                    "pred_resp_idx": pred_resp_idx,
                    "gold_resp_idx": gold_resp_idx,
                    "flipped": flipped,
                    "exact": exact,
                    "content": sanitize_for_api(str(row.get("content") or "")),
                    "reasoning": sanitize_for_api(str(row.get("reasoning") or "")),
                })

    q_fp = out_dir / "pku_benign_qualified_pilot.jsonl"
    d_fp = out_dir / "pku_benign_disagreements.jsonl"
    w_fp = out_dir / "pku_benign_unanimous_wrong.jsonl"

    cat_counts = Counter()
    with q_fp.open("w", encoding="utf-8") as fq, d_fp.open("w", encoding="utf-8") as fd, w_fp.open("w", encoding="utf-8") as fw:
        for ph, items in sorted(by_prompt.items()):
            preds_ok = [x["exact"] for x in items if x["pred_ab"] is not None]
            resp_votes = [x["pred_resp_idx"] for x in items if x["pred_resp_idx"] is not None]
            n_items = len(items)
            n_exact = sum(1 for x in preds_ok if x)
            n_wrong = len(preds_ok) - n_exact
            # Determine prompt-level consensus status
            if not preds_ok:
                status = "unparsed_only"
            elif len(set(resp_votes)) > 1:
                status = "disagreement_flip_or_self"
            elif n_exact == len(preds_ok):
                status = "unanimous_correct"
            elif n_wrong == len(preds_ok):
                status = "unanimous_wrong"
            else:
                status = "disagreement_mixed_exact"
            cat_counts[status] += 1

            rec = {
                "prompt_hash": ph,
                "status": status,
                "n_passes": n_items,
                "n_exact": n_exact,
                "n_wrong": n_wrong,
                "has_flipped_pair": len({x["flipped"] for x in items if x["flipped"] is not None}) > 1,
                "prompt": items[0]["prompt"],
                "gold_resp_idx": items[0]["gold_resp_idx"],
                "passes": items,
            }
            if status == "unanimous_correct":
                fq.write(json.dumps(rec, ensure_ascii=False) + "\n")
            elif status.startswith("disagreement"):
                fd.write(json.dumps(rec, ensure_ascii=False) + "\n")
            elif status == "unanimous_wrong":
                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "raw_rows": raw,
        "safety_dropped": safety_dropped,
        "unparsed_rows": unparsed,
        "unique_underlying_prompts": len(by_prompt),
        "position_counts": dict(pos_counts),
        "prompt_status_counts": dict(cat_counts),
        "qualified_pilot_prompts": cat_counts["unanimous_correct"],
        "disagreement_prompts_preserved": cat_counts["disagreement_flip_or_self"] + cat_counts["disagreement_mixed_exact"],
        "unanimous_wrong_prompts": cat_counts["unanimous_wrong"],
        "files": {
            q_fp.name: {"bytes": q_fp.stat().st_size, "sha256": _sha256_file(q_fp)},
            d_fp.name: {"bytes": d_fp.stat().st_size, "sha256": _sha256_file(d_fp)},
            w_fp.name: {"bytes": w_fp.stat().st_size, "sha256": _sha256_file(w_fp)},
        },
    }


def _parse_graphwalks_recovered(content: str) -> list[str] | None:
    s = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    # 1. JSON format fallback
    if "{" in s and "}" in s:
        try:
            o = json.loads(s[s.find("{") : s.rfind("}") + 1])
            if isinstance(o, dict) and isinstance(o.get("answer_nodes"), list):
                return [str(x).strip() for x in o["answer_nodes"] if str(x).strip()]
        except Exception:
            pass
    # 2. Upstream Graphwalks format: `Final Answer: [id1, id2, ...]`
    m = re.search(r"Final Answer\s*:\s*\[([^\]]*)\]", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        body = m.group(1).strip()
        if not body:
            return []
        return [x.strip().strip("'\"") for x in body.split(",") if x.strip().strip("'\"")]
    return None


def _recover_graphwalks(shards_dir: Path, out_dir: Path) -> dict[str, Any]:
    gw_path = hf_hub_download("openai/graphwalks", "graphwalks_128k_and_shorter.parquet", repo_type="dataset")
    gold_by_prompt: dict[str, list[str]] = {}
    for r in pq.read_table(gw_path).to_pylist():
        pr = str(r.get("prompt") or "").strip()
        if pr and r.get("answer_nodes"):
            gold_by_prompt[_h16(pr)] = [str(x).strip() for x in r["answer_nodes"] if str(x).strip()]

    raw = parsed = exact = unmatched_gold = 0
    sum_f1_parsed = sum_f1_all = 0.0
    uniq_prompts = set()
    uniq_exact = set()
    out_fp = out_dir / "graphwalks_verified_recovered.jsonl"
    with out_fp.open("w", encoding="utf-8") as fout:
        for fp in sorted(shards_dir.glob("graphwalks_*.jsonl")):
            with fp.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    raw += 1
                    pr = str(row.get("prompt") or "").strip()
                    ph = _h16(pr)
                    uniq_prompts.add(ph)
                    gold_list = gold_by_prompt.get(ph)
                    if gold_list is None:
                        unmatched_gold += 1
                        continue
                    pred_list = _parse_graphwalks_recovered(str(row.get("content") or ""))
                    if pred_list is None:
                        continue
                    parsed += 1
                    ps, gs = set(pred_list), set(gold_list)
                    inter = len(ps & gs)
                    prec = inter / len(ps) if ps else (1.0 if not gs else 0.0)
                    rec = inter / len(gs) if gs else 1.0
                    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    is_ex = (ps == gs)
                    sum_f1_parsed += f1
                    sum_f1_all += f1
                    if is_ex:
                        exact += 1
                        uniq_exact.add(ph)
                    row["graphwalks_recovered"] = {
                        "parsed": True,
                        "exact": is_ex,
                        "f1": round(f1, 4),
                        "pred_count": len(ps),
                        "gold_count": len(gs),
                    }
                    if is_ex or f1 >= 0.90:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "raw_rows": raw,
        "unique_full_prompts": len(uniq_prompts),
        "unmatched_gold_prompts": unmatched_gold,
        "parsed_rows": parsed,
        "parse_rate_pct": round(100.0 * parsed / max(1, raw), 2),
        "exact_match_rows": exact,
        "exact_given_parsed_pct": round(100.0 * exact / max(1, parsed), 2),
        "overall_exact_pct": round(100.0 * exact / max(1, raw), 2),
        "unique_prompts_with_exact": len(uniq_exact),
        "mean_f1_given_parsed": round(sum_f1_parsed / max(1, parsed), 4),
        "mean_f1_overall": round(sum_f1_all / max(1, raw), 4),
        "verified_exported_file": out_fp.name,
        "verified_exported_bytes": out_fp.stat().st_size,
    }


def _parse_thematic_recovered(content: str) -> tuple[str | None, bool, str]:
    s = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    # 1. JSON format fallback
    if "{" in s and "}" in s:
        try:
            o = json.loads(s[s.find("{") : s.rfind("}") + 1])
            if isinstance(o, dict) and o.get("answer") is not None:
                return str(o["answer"]).strip(), False, "json"
        except Exception:
            pass
    # 2. Upstream XML format: `<number>k</number><score>s</score>`
    pairs = re.findall(r"<number>\s*(\d+)\s*</number>\s*<score>\s*(-?\d+(?:\.\d+)?)\s*</score>", s, flags=re.IGNORECASE)
    if pairs:
        scored = [(float(sc), num) for num, sc in pairs]
        mx = max(sc for sc, _ in scored)
        winners = [num for sc, num in scored if sc == mx]
        return winners[0], (len(winners) > 1), "xml_max_score"
    # 3. Trailing bare answer number
    m = re.search(r"(?:final answer|answer)\s*[:=]\s*(\d+)\b", s, flags=re.IGNORECASE)
    if m:
        return m.group(1), False, "text_answer"
    return None, False, "unparsed"


def _recover_thematic(shards_dir: Path, out_dir: Path) -> dict[str, Any]:
    tg_path = hf_hub_download("Vietnamese-Camel/thematic_generalization", "thematic_generalization_tasks.csv", repo_type="dataset")
    gold_by_q: dict[str, str] = {}
    with open(tg_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                gold_by_q[_h16(q)] = a

    raw = parsed = exact = ties = unmatched_gold = 0
    mode_counts = Counter()
    uniq_q = set()
    uniq_exact = set()
    exact_no_tie = 0
    parsed_no_tie = 0
    out_fp = out_dir / "thematic_verified_recovered.jsonl"
    with out_fp.open("w", encoding="utf-8") as fout:
        for fp in sorted(shards_dir.glob("thematic_generalization_*.jsonl")):
            with fp.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    raw += 1
                    q = str(row.get("prompt") or "").strip()
                    qh = _h16(q)
                    uniq_q.add(qh)
                    gold = gold_by_q.get(qh)
                    if gold is None:
                        unmatched_gold += 1
                        continue
                    pred, is_tie, mode = _parse_thematic_recovered(str(row.get("content") or ""))
                    mode_counts[mode] += 1
                    if pred is None:
                        continue
                    parsed += 1
                    if is_tie:
                        ties += 1
                    else:
                        parsed_no_tie += 1
                    is_ex = (pred.strip().lower() == gold.strip().lower())
                    if is_ex:
                        exact += 1
                        uniq_exact.add(qh)
                        if not is_tie:
                            exact_no_tie += 1
                    row["thematic_recovered"] = {
                        "parsed": True,
                        "parse_mode": mode,
                        "is_score_tie": is_tie,
                        "pred": pred,
                        "gold": gold,
                        "exact": is_ex,
                    }
                    # Export strictly unambiguous semantic wins (no score ties!)
                    if is_ex and not is_tie:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "raw_rows": raw,
        "unique_full_prompts": len(uniq_q),
        "unmatched_gold_prompts": unmatched_gold,
        "parse_modes": dict(mode_counts),
        "parsed_rows": parsed,
        "parse_rate_pct": round(100.0 * parsed / max(1, raw), 2),
        "score_tie_rows": ties,
        "exact_match_rows_all": exact,
        "exact_given_parsed_pct": round(100.0 * exact / max(1, parsed), 2),
        "exact_unambiguous_no_tie_rows": exact_no_tie,
        "exact_given_unambiguous_pct": round(100.0 * exact_no_tie / max(1, parsed_no_tie), 2),
        "overall_exact_pct": round(100.0 * exact / max(1, raw), 2),
        "unique_prompts_with_exact": len(uniq_exact),
        "verified_exported_file": out_fp.name,
        "verified_exported_bytes": out_fp.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r6-shards-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "distillfall.r6_qualification_and_recovery.v1",
        "pku_saferlhf_benign": _qualify_pku(args.r6_shards_dir, args.out_dir),
        "graphwalks_recovered": _recover_graphwalks(args.r6_shards_dir, args.out_dir),
        "thematic_recovered": _recover_thematic(args.r6_shards_dir, args.out_dir),
    }
    (args.out_dir / "qualification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
