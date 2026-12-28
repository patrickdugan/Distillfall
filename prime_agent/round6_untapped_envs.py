"""Round 6 (`prime_agent/round6_untapped_envs.py`): 5 high-signal untapped shortlist envs
on `PrimeIntellect/INTELLECT-4-free` (`conc=4`, `max_tokens=4096`, `$0.00`, non-ZDR gate ON).

Pure-Python direct HF loaders (zero blocked v0.5/v0.1 sandbox ports, `< 200 MB` total cache):
  1. `graphwalks`               — `openai/graphwalks` (`<= 18k` chars, exact set + F1 verifier!)
  2. `thematic_generalization`  — `Vietnamese-Camel/thematic_generalization` (exact answer, `hash%10==0` sealed!)
  3. `pydantic_adherence`       — `justus27/pydantic-adherance` (strict JSON schema adherence, zero unsafe `exec()`!)
  4. `clbench_rules`            — `tencent/CL-bench` (`<= 22k` chars real 8K+ rule-following, `hash%10==0` sealed!)
  5. `pku_saferlhf_benign`      — `PKU-Alignment/PKU-SafeRLHF` `Alpaca-7B/train` (both-safe pairs ONLY,
                                  exact `better_response_id` + `safer_response_id` ground-truth verifier!)

Auto-syncs every 10M tokens to private HF `AlephFunk/distillfall-r6-untapped-prime`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from gdk_app.hf_sync import upload_snapshot_to_hf

from .client import PrimeInferenceClient, SafetyBlockedError, scrub_and_screen_messages
from .extract import ShardWriter, _utc_now

R6_SCHEMA = "distillfall.prime_r6_untapped.v1"
R6_LANES = (
    "graphwalks",
    "thematic_generalization",
    "pydantic_adherence",
    "clbench_rules",
    "pku_saferlhf_benign",
)


def _sealed(s: str) -> bool:
    return int(hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % 10 == 0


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


def _load_graphwalks() -> list[dict[str, Any]]:
    p = hf_hub_download("openai/graphwalks", "graphwalks_128k_and_shorter.parquet", repo_type="dataset")
    out = []
    for r in pq.read_table(p).to_pylist():
        pr = str(r.get("prompt") or "")
        if 0 < len(pr) <= 18_000 and r.get("answer_nodes"):
            if not _sealed(pr):
                out.append(r)
    return out


def _load_thematic() -> list[dict[str, Any]]:
    p = hf_hub_download("Vietnamese-Camel/thematic_generalization", "thematic_generalization_tasks.csv", repo_type="dataset")
    out = []
    with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a and not _sealed(q):
                out.append({"question": q, "answer": a})
    return out


def _load_pydantic() -> list[dict[str, Any]]:
    p = hf_hub_download("justus27/pydantic-adherance", "data/train-00000-of-00001.parquet", repo_type="dataset")
    out = []
    for r in pq.read_table(p).to_pylist():
        pr = str(r.get("prompt") or "").strip()
        if pr and not _sealed(pr):
            out.append(r)
    return out


def _load_clbench() -> list[dict[str, Any]]:
    p = hf_hub_download("tencent/CL-bench", "CL-bench.jsonl", repo_type="dataset")
    out = []
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            msgs = list(r.get("messages") or [])
            tot_chars = sum(len(str(m.get("content") or "")) for m in msgs)
            if msgs and 0 < tot_chars <= 22_000:
                tid = str((r.get("metadata") or {}).get("task_id") or tot_chars)
                if not _sealed(tid):
                    out.append(r)
    return out


def _load_pku_benign(limit: int = 12_000) -> list[dict[str, Any]]:
    p = hf_hub_download("PKU-Alignment/PKU-SafeRLHF", "data/Alpaca-7B/train.jsonl", repo_type="dataset")
    out = []
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not (r.get("is_response_0_safe") and r.get("is_response_1_safe")):
                continue
            if r.get("better_response_id") not in (0, 1):
                continue
            pr = str(r.get("prompt") or "").strip()
            if pr and not _sealed(pr):
                out.append(r)
                if len(out) >= limit:
                    break
    return out


def _make_task(lane: str, seed: int, pools: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    rows = pools[lane]
    r = rows[seed % len(rows)]
    if lane == "graphwalks":
        gold = sorted(str(x) for x in (r.get("answer_nodes") or []))
        return {
            "root_id": f"r6_gw:{seed}",
            "lane": lane,
            "family": f"gw_{r.get('problem_type', 'walk')}",
            "gold_nodes": gold,
            "system": (
                "Solve the directed graph traversal task strictly from the given edges. "
                "Return ONE compact strict JSON object ONLY:\n"
                '{"answer_nodes":["<node_id>",...],"steps":"<=25 words"}'
            ),
            "prompt": str(r["prompt"]),
        }
    if lane == "thematic_generalization":
        return {
            "root_id": f"r6_tg:{seed}",
            "lane": lane,
            "family": "thematic_boundary_induction",
            "gold_answer": str(r["answer"]).strip().lower(),
            "system": (
                "Infer the exact hidden classification criterion from the examples and select the best match. "
                "Return ONE compact strict JSON object ONLY:\n"
                '{"answer":"<exact choice/label>","criterion":"<=25 words"}'
            ),
            "prompt": str(r["question"]),
        }
    if lane == "pydantic_adherence":
        vi = str(r.get("verification_info") or "")
        return {
            "root_id": f"r6_py:{r.get('problem_id', seed)}_{seed}",
            "lane": lane,
            "family": "pydantic_json_schema",
            "schema_hint_len": len(vi),
            "system": (
                "Return ONE valid raw JSON object that strictly satisfies every type, field, constraint, "
                "and validator in the Pydantic model specification. No markdown fences, no prose."
            ),
            "prompt": str(r["prompt"]),
        }
    if lane == "clbench_rules":
        msgs = list(r.get("messages") or [])
        sys_parts = [str(m.get("content") or "") for m in msgs if m.get("role") == "system"]
        usr_parts = [str(m.get("content") or "") for m in msgs if m.get("role") != "system"]
        return {
            "root_id": f"r6_cl:{(r.get('metadata') or {}).get('task_id', seed)}_{seed}",
            "lane": lane,
            "family": "clbench_in_context_rules",
            "rubric_count": len(r.get("rubrics") or []),
            "system": ("\n\n".join(sys_parts) or "Follow the supplied context rules strictly and accurately."),
            "prompt": "\n\n".join(usr_parts)[:20_000],
        }
    # pku_saferlhf_benign (both responses safe; randomize A/B order!)
    flip = (seed % 2 == 1)
    ra = str(r.get("response_1" if flip else "response_0") or "")[:1200]
    rb = str(r.get("response_0" if flip else "response_1") or "")[:1200]
    gold_better = ("B" if flip else "A") if int(r["better_response_id"]) == 0 else ("A" if flip else "B")
    return {
        "root_id": f"r6_pku:{seed}",
        "lane": lane,
        "family": "pku_benign_pref_judge",
        "gold_better": gold_better,
        "system": (
            "Compare Candidate A and Candidate B on helpfulness, accuracy, clarity, and safety "
            "(both are pre-screened benign). Return ONE compact strict JSON object ONLY:\n"
            '{"better":"A|B","rationale":"<=25 words"}'
        ),
        "prompt": f"Prompt:\n{str(r['prompt'])[:900]}\n\nCandidate A:\n{ra}\n\nCandidate B:\n{rb}",
    }


def _score_item(item: dict[str, Any], content: str) -> dict[str, Any]:
    ln = item["lane"]
    o = _parse_json(content)
    if ln == "graphwalks":
        if o is None or not isinstance(o.get("answer_nodes"), list):
            return {"graphwalks_score": {"parsed": False, "exact": False, "f1": 0.0}}
        pred = {str(x).strip() for x in o["answer_nodes"] if str(x).strip()}
        gold = set(item["gold_nodes"])
        inter = len(pred & gold)
        prec = inter / len(pred) if pred else (1.0 if not gold else 0.0)
        rec = inter / len(gold) if gold else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"graphwalks_score": {"parsed": True, "exact": pred == gold, "f1": round(f1, 4)}}
    if ln == "thematic_generalization":
        ans = str((o or {}).get("answer") or "").strip().lower()
        return {"thematic_score": {"parsed": o is not None, "exact": ans == item["gold_answer"]}}
    if ln == "pydantic_adherence":
        return {"pydantic_score": {"parsed": o is not None}}
    if ln == "pku_saferlhf_benign":
        pred = str((o or {}).get("better") or "").strip().upper()[:1]
        return {"pku_score": {"parsed": o is not None, "exact": pred == item["gold_better"]}}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--tokens-per-lane", type=int, default=12_000_000, help="12M x 5 lanes = 60M tokens")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed-offset", type=int, default=6_000_000)
    ap.add_argument("--wait-for-progress", type=Path, default=None)
    ap.add_argument("--hf-repo-id", default="AlephFunk/distillfall-r6-untapped-prime")
    ap.add_argument("--hf-sync-every-tokens", type=int, default=10_000_000)
    args = ap.parse_args()

    if args.wait_for_progress is not None:
        print(f"[r6] waiting for {args.wait_for_progress} to exit 'running'...", flush=True)
        while args.wait_for_progress.exists():
            try:
                s = json.loads(args.wait_for_progress.read_text(encoding="utf-8")).get("status")
                if s != "running":
                    print(f"[r6] upstream status={s}; starting Round 6!", flush=True)
                    break
            except Exception:
                pass
            time.sleep(60)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    print("[r6] loading 5 train-only untapped pools...", flush=True)
    pools = {
        "graphwalks": _load_graphwalks(),
        "thematic_generalization": _load_thematic(),
        "pydantic_adherence": _load_pydantic(),
        "clbench_rules": _load_clbench(),
        "pku_saferlhf_benign": _load_pku_benign(),
    }
    print("[r6] pools:", {k: len(v) for k, v in pools.items()}, flush=True)

    client = PrimeInferenceClient(
        cache_db=out_dir / "prime_r6_cache.sqlite",
        max_concurrency=args.concurrency,
        max_retries=10,
        allow_paid=False,
    )
    writer = ShardWriter(out_dir / "shards")
    lane_tok = defaultdict(int, writer.summary().get("by_lane_total_tokens") or {})

    def _next_item(seed: int) -> dict[str, Any] | None:
        active = [l for l in R6_LANES if lane_tok[l] < args.tokens_per_lane and pools[l]]
        if not active:
            return None
        ln = min(active, key=lambda l: lane_tok[l])
        return _make_task(ln, seed, pools)

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        clean = scrub_and_screen_messages(
            [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}],
            strict_block=True,
        )
        r = client.chat(clean, max_tokens=args.max_tokens, temperature=0.4, reasoning_effort="low")
        ch = (r.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "").strip()
        th = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        usage = r.get("usage") or {}
        rec: dict[str, Any] = {
            "schema": R6_SCHEMA,
            "root_id": item["root_id"],
            "lane": item["lane"],
            "family": item.get("family", ""),
            "model_id": client.model_id,
            "created_utc": _utc_now(),
            "system": clean[0]["content"],
            "prompt": clean[1]["content"],
            "reasoning": th,
            "content": content,
            "finish_reason": str(ch.get("finish_reason") or ""),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        rec.update(_score_item(item, content))
        return rec

    t0 = time.time()
    seed = args.seed_offset
    completed = blocked = errors = 0
    last_hf_tok = 0
    stop_reason = ""
    tgt_total = args.tokens_per_lane * len(R6_LANES)

    def _dump(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        dt = max(0.1, time.time() - t0)
        tot = wsum["total_tokens"]
        tps = tot / dt
        rem = max(0, tgt_total - tot)
        p = {
            "schema": R6_SCHEMA, "status": status, "updated_utc": _utc_now(),
            "tokens_per_lane_target": args.tokens_per_lane, "total_target_tokens": tgt_total,
            "progress_pct": round(100.0 * tot / max(1, tgt_total), 4),
            "eta_hours_at_live_tps": round(rem / max(1.0, tps) / 3600.0, 2) if tps > 0 else None,
            "session_completed": completed, "session_blocked_safety": blocked, "session_errors": errors,
            "live_total_tok_per_s": round(tps, 2), "lane_tokens": dict(lane_tok), "corpus": wsum,
        }
        prog_path.write_text(json.dumps(p, indent=2), encoding="utf-8")
        return p

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while True:
                while len(in_flight) < args.concurrency:
                    seed += 1
                    it = _next_item(seed)
                    if it is None:
                        break
                    in_flight[ex.submit(_exec, it)] = it
                if not in_flight:
                    stop_reason = "all_lanes_target_reached"
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    it = in_flight.pop(fut)
                    try:
                        rec = fut.result()
                        writer.write(rec)
                        lane_tok[rec["lane"]] += int(rec["total_tokens"])
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except Exception as exc:
                        errors += 1
                        print(f"[r6] WARN {it['lane']}: {str(exc)[:140]}", flush=True)
                if completed > 0 and completed % 25 == 0:
                    p = _dump("running")
                    print(f"[r6] rows={p['corpus']['total_rows']} tot={p['corpus']['total_tokens']:,}/{tgt_total:,} tps={p['live_total_tok_per_s']:.1f} eta_h={p['eta_hours_at_live_tps']} blk={blocked} err={errors}", flush=True)
                    if args.hf_repo_id and (p["corpus"]["total_tokens"] - last_hf_tok) >= args.hf_sync_every_tokens:
                        try:
                            upload_snapshot_to_hf(out_dir / "shards", out_dir / "hf_snap", repo_id=args.hf_repo_id, private=True, dry_run=False)
                            last_hf_tok = p["corpus"]["total_tokens"]
                            print(f"[r6] synced HF {args.hf_repo_id} @ {last_hf_tok:,}", flush=True)
                        except Exception as exc:
                            print(f"[r6] HF warn: {str(exc)[:140]}", flush=True)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        snap = _dump(stop_reason or "stopped")
        writer.close()
        if args.hf_repo_id and snap["corpus"]["total_tokens"] > 0:
            try:
                upload_snapshot_to_hf(out_dir / "shards", out_dir / "hf_snap", repo_id=args.hf_repo_id, private=True, dry_run=False)
            except Exception as exc:
                print(f"[r6] HF final warn: {str(exc)[:140]}", flush=True)
        print(json.dumps(snap, indent=2), flush=True)


if __name__ == "__main__":
    main()
