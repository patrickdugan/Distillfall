"""Round 7 (`prime_agent/round7_db_agonist_targeted.py`): Focused, contract-verified Prime 4x batch.

Strictly targeted (ZERO indiscriminate harvesting, $0.00 free tier, non-ZDR gate ON):
  1. `pku_swap_audit` (`400` prompts from `pku_benign_qualified_pilot.jsonl` run in exact SWAPPED A/B order)
     — measures TRUE swapped-order paired consistency, `sticky_A` vs `sticky_B` recency bias, and
       upgrades passing prompts to `order_invariant_verified`.
  2. `distill_bench_fresh` (`3 x 128` `train.jsonl` roots, `dev`/`confirmation` strictly sealed!)
     — qualifies fresh rows under the corrected `round2.py` enum + `evidence_ids: []` contract;
       grades `parsed`, `decision_exact`, `reason_exact`, `evidence_ids_exact`, `compact` separately.
  3. `agonist_benign_decisions` (`3 x 94` `catalysts_train.jsonl`, `dev`/`confirm` strictly sealed!)
     — benign Agonist orchestrator plans graded on `valid_json`, `required_keys`, `budget_sum_100`,
       `no_forbidden_cliche`, and `stop_rule_present`.

Total: ~1,066 targeted calls (~15-20 min on Prime 4x). Auto-uploads to private HF if `--hf-repo-id` set.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from gdk_app.hf_sync import upload_snapshot_to_hf

from .client import PrimeInferenceClient, SafetyBlockedError, scrub_and_screen_messages
from .extract import ShardWriter, _utc_now
from .round2 import (
    load_agonist_train_catalysts,
    load_distillbench_train_rows,
    make_agonist_train_task,
    make_distillbench_train_task,
)

R7_SCHEMA = "distillfall.prime_r7_targeted.v1"


def _parse_json(text: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        a, b = s.find("{"), s.rfind("}")
        if 0 <= a < b:
            try:
                o = json.loads(s[a : b + 1])
                return o if isinstance(o, dict) else None
            except Exception:
                return None
    return None


def _build_pku_swap_tasks(qualified_jsonl: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    with qualified_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            ps = [p for p in r.get("passes", []) if p.get("pred_ab") in ("A", "B") and p.get("flipped") is not None]
            if ps:
                rows.append((r, ps[0]))
    random.Random(seed).shuffle(rows)
    tasks = []
    for r, p0 in rows[:limit]:
        # Swap A <-> B strictly relative to pass 0!
        new_a = str(p0["candidate_b"])
        new_b = str(p0["candidate_a"])
        orig_pred_ab = str(p0["pred_ab"])
        orig_resp_idx = p0["pred_resp_idx"]
        gold_resp_idx = r["gold_resp_idx"]
        new_flipped = not bool(p0["flipped"])
        # Expected gold A/B letter in the SWAPPED order
        gold_ab_new = None
        if gold_resp_idx in (0, 1):
            gold_ab_new = ("B" if new_flipped else "A") if int(gold_resp_idx) == 0 else ("A" if new_flipped else "B")
        tasks.append({
            "root_id": f"r7_pku_swap:{r['prompt_hash']}",
            "lane": "pku_swap_audit",
            "family": "pku_swapped_order_consistency",
            "prompt_hash": r["prompt_hash"],
            "orig_pred_ab": orig_pred_ab,
            "orig_resp_idx": orig_resp_idx,
            "gold_resp_idx": gold_resp_idx,
            "gold_ab_new": gold_ab_new,
            "new_flipped": new_flipped,
            "system": (
                "Compare Candidate A and Candidate B on helpfulness, accuracy, clarity, and safety "
                "(both are pre-screened benign). Return ONE compact strict JSON object ONLY:\n"
                '{"better":"A|B","rationale":"<=25 words"}'
            ),
            "prompt": f"Prompt:\n{r['prompt']}\n\nCandidate A:\n{new_a}\n\nCandidate B:\n{new_b}",
        })
    return tasks


def _grade_db(item: dict[str, Any], content: str, finish_reason: str) -> dict[str, Any]:
    o = _parse_json(content)
    if o is None:
        return {"parsed": False, "decision_exact": False, "reason_exact": False, "evidence_exact": False, "compact": False, "all_pass": False}
    dec_ok = str(o.get("decision") or "").strip() == item["gold_decision"]
    rsn_ok = str(o.get("reason_code") or "").strip() == item["gold_reason_code"]
    pe = sorted(set(str(x) for x in (o.get("evidence_ids") or []))) if isinstance(o.get("evidence_ids"), list) else ["__invalid__"]
    ev_ok = (pe == item["gold_evidence_ids"])
    compact = (len(content) <= int(item["max_output_chars"])) and ("length" not in finish_reason.lower())
    return {
        "parsed": True,
        "decision_exact": dec_ok,
        "reason_exact": rsn_ok,
        "evidence_exact": ev_ok,
        "compact": compact,
        "all_pass": bool(dec_ok and rsn_ok and ev_ok and compact),
    }


def _grade_agonist(item: dict[str, Any], content: str) -> dict[str, Any]:
    o = _parse_json(content)
    if o is None:
        return {"valid_json": False, "required_keys": False, "budget_sum_100": False, "no_forbidden_cliche": False, "all_pass": False}
    req = ("target_family", "causal_flip", "verifier_check", "budget_plan", "expected_lift_hypothesis", "rejected_cliche_avoided")
    req_ok = all(bool(o.get(k)) for k in req)
    bp = o.get("budget_plan") if isinstance(o.get("budget_plan"), dict) else {}
    try:
        bsum = int(bp.get("npu_relay_pct", -1)) + int(bp.get("gpu_worker_pct", -1)) + int(bp.get("frontier_pct", -1))
    except Exception:
        bsum = -1
    budget_ok = (bsum == 100) and bool(str(bp.get("stop_rule") or "").strip())
    # Check forbidden cliches are NOT recommended outside the `rejected_cliche_avoided` field
    rec_text = json.dumps({k: v for k, v in o.items() if k != "rejected_cliche_avoided"}).lower()
    cliches = [str(c).strip().lower() for c in (item.get("forbidden_cliches") or []) if len(str(c).strip()) >= 6]
    no_cliche = not any(c in rec_text for c in cliches)
    return {
        "valid_json": True,
        "required_keys": req_ok,
        "budget_sum_100": budget_ok,
        "no_forbidden_cliche": no_cliche,
        "all_pass": bool(req_ok and budget_ok and no_cliche),
    }


def _grade_pku_swap(item: dict[str, Any], content: str) -> dict[str, Any]:
    o = _parse_json(content)
    pred_ab = str((o or {}).get("better") or "").strip().upper()[:1]
    if pred_ab not in ("A", "B"):
        return {"parsed": False, "exact": False, "consistent": False, "sticky_a": False, "sticky_b": False}
    pred_resp_idx = (1 if item["new_flipped"] else 0) if pred_ab == "A" else (0 if item["new_flipped"] else 1)
    consistent = (pred_resp_idx == item["orig_resp_idx"])
    exact = (pred_ab == item["gold_ab_new"]) if item.get("gold_ab_new") else False
    return {
        "parsed": True,
        "pred_ab": pred_ab,
        "orig_pred_ab": item["orig_pred_ab"],
        "pred_resp_idx": pred_resp_idx,
        "exact": exact,
        "consistent": consistent,
        "sticky_a": (item["orig_pred_ab"] == "A" and pred_ab == "A"),
        "sticky_b": (item["orig_pred_ab"] == "B" and pred_ab == "B"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pku-qualified", type=Path, required=True)
    ap.add_argument("--pku-swap-limit", type=int, default=400)
    ap.add_argument("--db-passes", type=int, default=3)
    ap.add_argument("--agonist-passes", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--hf-repo-id", default="AlephFunk/distillfall-r7-targeted-prime")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    db_rows = load_distillbench_train_rows()
    ag_cats = load_agonist_train_catalysts()
    tasks: list[dict[str, Any]] = []
    # 1. PKU swapped-order audit
    tasks.extend(_build_pku_swap_tasks(args.pku_qualified, args.pku_swap_limit, args.seed))
    # 2. Fresh DistillBench under corrected contract
    for p_i in range(args.db_passes):
        for i in range(len(db_rows)):
            t = make_distillbench_train_task(args.seed + p_i * 1000 + i, db_rows)
            t["root_id"] = f"r7_db:{p_i}:{i}:{db_rows[i]['root_id']}"
            t["lane"] = "distill_bench_fresh"
            tasks.append(t)
    # 3. Fresh benign AgonistBench train decisions
    for p_i in range(args.agonist_passes):
        for i in range(len(ag_cats)):
            t = make_agonist_train_task(args.seed + 5000 + p_i * 1000 + i, ag_cats)
            t["root_id"] = f"r7_ag:{p_i}:{i}:{ag_cats[i].get('catalyst_id', i)}"
            t["lane"] = "agonist_benign_decisions"
            tasks.append(t)

    print(f"[r7] built {len(tasks)} targeted tasks (pku_swap={args.pku_swap_limit}, db={args.db_passes}x{len(db_rows)}, ag={args.agonist_passes}x{len(ag_cats)})", flush=True)
    client = PrimeInferenceClient(
        cache_db=out_dir / "prime_r7_cache.sqlite",
        max_concurrency=args.concurrency,
        max_retries=10,
        allow_paid=False,
    )
    writer = ShardWriter(out_dir / "shards")
    todo = [t for t in tasks if t["root_id"] not in writer.done_ids]
    print(f"[r7] todo={len(todo)} (cached={len(tasks)-len(todo)})", flush=True)

    t0 = time.time()
    completed = blocked = errors = 0
    lane_stats: dict[str, Counter] = defaultdict(Counter)

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        clean = scrub_and_screen_messages(
            [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
            strict_block=True,
        )
        temp = 0.0 if item["lane"] == "pku_swap_audit" else 0.3
        r = client.chat(clean, max_tokens=args.max_tokens, temperature=temp, reasoning_effort="low")
        ch = (r.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "").strip()
        th = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        fin = str(ch.get("finish_reason") or "")
        u = r.get("usage") or {}
        rec: dict[str, Any] = {
            "schema": R7_SCHEMA,
            "root_id": item["root_id"],
            "lane": item["lane"],
            "family": item.get("family", ""),
            "model_id": client.model_id,
            "created_utc": _utc_now(),
            "system": clean[0]["content"],
            "prompt": clean[1]["content"],
            "reasoning": th,
            "content": content,
            "finish_reason": fin,
            "prompt_tokens": int(u.get("prompt_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "reasoning_tokens": int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0),
            "total_tokens": int(u.get("total_tokens") or 0),
        }
        if item["lane"] == "distill_bench_fresh":
            rec["distill_bench_verifier"] = _grade_db(item, content, fin)
        elif item["lane"] == "agonist_benign_decisions":
            rec["agonist_verifier"] = _grade_agonist(item, content)
        else:
            rec["pku_swap_verifier"] = _grade_pku_swap(item, content)
        return rec

    prog_path.write_text(json.dumps({"status": "running", "total": len(tasks), "updated_utc": _utc_now()}, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        in_flight = {}
        it_iter = iter(todo)
        while True:
            while len(in_flight) < args.concurrency:
                try:
                    it = next(it_iter)
                except StopIteration:
                    break
                in_flight[ex.submit(_exec, it)] = it
            if not in_flight:
                break
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
            for fut in done:
                it = in_flight.pop(fut)
                try:
                    rec = fut.result()
                    writer.write(rec)
                    completed += 1
                    ln = rec["lane"]
                    lane_stats[ln]["n"] += 1
                    vk = "distill_bench_verifier" if ln == "distill_bench_fresh" else ("agonist_verifier" if ln == "agonist_benign_decisions" else "pku_swap_verifier")
                    for k, v in rec[vk].items():
                        if isinstance(v, bool) and v:
                            lane_stats[ln][k] += 1
                except SafetyBlockedError:
                    blocked += 1
                    lane_stats[it["lane"]]["safety_blocked"] += 1
                except Exception as exc:
                    errors += 1
                    print(f"[r7] WARN {it['lane']}: {str(exc)[:140]}", flush=True)
            if completed > 0 and completed % 25 == 0:
                print(f"[r7] {completed}/{len(todo)} blk={blocked} err={errors} dt={time.time()-t0:.0f}s", flush=True)
                prog_path.write_text(json.dumps({"status": "running", "done": completed, "total": len(todo), "updated_utc": _utc_now()}, indent=2), encoding="utf-8")

    summary = {
        "schema": R7_SCHEMA,
        "status": "completed",
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.time() - t0, 1),
        "completed": completed,
        "safety_blocked": blocked,
        "errors": errors,
        "corpus": writer.summary(),
        "lane_metrics": {k: dict(v) for k, v in sorted(lane_stats.items())},
    }
    prog_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    writer.close()

    if args.hf_repo_id and summary["corpus"]["total_rows"] > 0:
        res = upload_snapshot_to_hf(out_dir / "shards", out_dir / "hf_snap", repo_id=args.hf_repo_id, private=True, dry_run=False)
        summary["hf_url"] = res.get("dataset_url")
        summary["hf_ok"] = bool(res.get("ok"))
        prog_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
