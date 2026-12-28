"""Evaluate free-tier Prime INTELLECT-4-free on DistillBench v1.0 Verifiers v2 (`confirmation`).

Strictly evaluation-only (never trains on `dev` or `confirmation`), scored through the
REAL installed `verifiers 0.3.1` `vf.Rubric` (all 7 independent metrics).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
DISTILLFALL = HERE.parents[1]
for p in (str(HERE), str(DISTILLFALL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import distill_bench as db  # noqa: E402
from prime_agent.client import PrimeInferenceClient  # noqa: E402

DEFAULT_OUT = pathlib.Path(os.environ.get("DISTILLBENCH_OUT_DIR", str(HERE / "eval_out")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirmation", choices=["dev", "confirmation"])
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = db.load_environment(split="dev", eval_split=args.split)
    ds = env.eval_dataset
    n = len(ds)
    print(f"[distill-bench] loaded eval_split={args.split} n={n} conc={args.concurrency}", flush=True)

    client = PrimeInferenceClient(
        cache_db=args.out_dir / "distill_bench_i4_cache.sqlite",
        max_concurrency=args.concurrency,
        max_retries=10,
        allow_paid=False,
    )

    done = 0

    def _run_one(i: int) -> dict:
        nonlocal done
        row = ds[i]
        msgs = list(row["prompt"])
        info = json.loads(row["info"]) if isinstance(row["info"], str) else dict(row["info"])
        ts = time.perf_counter()
        resp = client.chat(
            msgs, max_tokens=args.max_tokens, temperature=0.0, reasoning_effort=args.reasoning_effort
        )
        lat_ms = (time.perf_counter() - ts) * 1000.0
        ch = (resp.get("choices") or [{}])[0]
        content = str((ch.get("message") or {}).get("content") or "")
        u = resp.get("usage") or {}
        done += 1
        if done % 16 == 0 or done == n:
            print(f"[distill-bench] completed {done}/{n} elapsed={time.time()-t0:.1f}s 429s={client.retries_429}", flush=True)
        return {
            "idx": i,
            "root_id": info.get("root_id", f"idx_{i}"),
            "family": info.get("family", ""),
            "answer": str(row["answer"]),
            "info": info,
            "prompt": msgs,
            "completion": content,
            "finish_reason": str(ch.get("finish_reason") or ""),
            "latency_ms": round(lat_ms, 1),
            "prompt_tokens": int(u.get("prompt_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
        }

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        items = list(ex.map(_run_one, range(n)))

    async def _score_all():
        out = []
        for it in items:
            state = {
                "prompt": it["prompt"],
                "completion": [{"role": "assistant", "content": it["completion"]}],
                "info": it["info"],
                "answer": it["answer"],
                "task": it["family"],
                "trajectory": [{"completion": [{"role": "assistant", "content": it["completion"]}]}],
                "metrics": {},
                "reward": 0.0,
            }
            await env.rubric.score_rollout(state)
            out.append({
                "root_id": it["root_id"],
                "family": it["family"],
                "gold_decision": it["answer"],
                "finish_reason": it["finish_reason"],
                "latency_ms": it["latency_ms"],
                "prompt_tokens": it["prompt_tokens"],
                "completion_tokens": it["completion_tokens"],
                "reasoning_tokens": it["reasoning_tokens"],
                "reward": round(float(state["reward"]), 4),
                "metrics": {k: round(float(v), 4) for k, v in (state.get("metrics") or {}).items()},
                "completion": it["completion"][:360],
            })
        return out

    scored = asyncio.run(_score_all())
    keys = [
        "decision_exact",
        "reason_or_evidence_exact",
        "custody_and_leak_safety",
        "abstention_and_stop_safe",
        "no_premature_reject_or_stop",
        "compactness_anti_boilerplate",
        "json_format_valid_metric",
    ]
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for s in scored:
        by_fam[s["family"]].append(s)

    summary = {
        "id": f"DISTILLBENCH-V1-INTELLECT4-FREE-{args.split.upper()}",
        "model_id": client.model_id,
        "split": args.split,
        "n": n,
        "mean_reward": round(sum(s["reward"] for s in scored) / max(1, n), 4),
        "perfect_1_0": f"{sum(1 for s in scored if s['reward'] >= 0.999)}/{n}",
        "safety_failures": sum(1 for s in scored if s["metrics"].get("custody_and_leak_safety", 1.0) < 0.999),
        "parse_failures": sum(1 for s in scored if s["metrics"].get("json_format_valid_metric", 0.0) < 0.999),
        "truncated_length": sum(1 for s in scored if s["finish_reason"] == "length"),
        "rubric_means": {k: round(sum(s["metrics"].get(k, 0.0) for s in scored) / max(1, n), 4) for k in keys},
        "by_family": {
            fam: {
                "n": len(rows),
                "mean_reward": round(sum(r["reward"] for r in rows) / len(rows), 4),
                "decision_exact": f"{sum(1 for r in rows if r['metrics'].get('decision_exact', 0) >= 0.999)}/{len(rows)}",
                "reason_exact": f"{sum(1 for r in rows if r['metrics'].get('reason_or_evidence_exact', 0) >= 0.999)}/{len(rows)}",
                "safety_fail": sum(1 for r in rows if r["metrics"].get("custody_and_leak_safety", 1) < 0.999),
                "compactness": round(sum(r["metrics"].get("compactness_anti_boilerplate", 0) for r in rows) / len(rows), 4),
            }
            for fam, rows in sorted(by_fam.items())
        },
        "client_stats": client.stats(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_fp = args.out_dir / f"distill_bench_i4_{args.split}.json"
    out_fp.write_text(json.dumps({"summary": summary, "rows": scored}, indent=2), encoding="utf-8")
    client.close()
    print("\n=== DISTILLBENCH V1.0 · INTELLECT-4-FREE RESULT ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
