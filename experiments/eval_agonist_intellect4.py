"""Evaluate free-tier Prime INTELLECT-4-free on AgonistBench (`confirm` core + `portfolio_queue`).

Strictly evaluation-only (uses pinned `confirm` split, NEVER trained on).
Routes every turn through Distillfall's free-tier-enforced, non-ZDR-screened, SQLite-cached
`PrimeInferenceClient` (never raw urllib without safety screening).
Compares directly against pinned AgonistBench baselines:
  - Core (`confirm`, frontier target): idle=0.0000, naive=0.2431, strong_reference=0.9649
  - Portfolio (`portfolio_queue`): Fixed-Ticket=0.2000, Target Self-Directed=0.6212, DG+Target=1.0000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
DEFAULT_AGONIST_ROOT = pathlib.Path(
    os.environ.get(
        "AGONIST_BENCH_DIR",
        str(DISTILLFALL.parent / "DataGoblin-agonist-bench" / "AgonistBench"),
    )
)
for p in (str(DISTILLFALL), str(DEFAULT_AGONIST_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agonist_bench.schema import canonical_json  # noqa: E402
from agonist_bench.session import AgonistBenchSession  # noqa: E402
from agonist_bench.suite import (  # noqa: E402
    AGONIST_SYSTEM_PROMPT,
    DATA_DIR,
    get_reference_archive,
    make_suite,
)
from prime_agent.client import PrimeInferenceClient  # noqa: E402


def _run_episode_sync(
    case: dict,
    ref_archive: list[dict],
    client: PrimeInferenceClient,
    *,
    target_tier: str,
    max_turns: int,
    max_tokens: int,
    reasoning_effort: str,
) -> dict:
    session = AgonistBenchSession(case, reference_archive=ref_archive, target_tier=target_tier)
    messages = [
        {"role": "system", "content": AGONIST_SYSTEM_PROMPT},
        {"role": "user", "content": case["prompt"]},
    ]
    t0 = time.monotonic()
    for _ in range(min(max_turns, session.max_turns)):
        if session.done:
            break
        resp = client.chat(
            messages,
            max_tokens=max_tokens,
            temperature=0.2,
            reasoning_effort=reasoning_effort,
        )
        ch = (resp.get("choices") or [{}])[0]
        raw_reply = str((ch.get("message") or {}).get("content") or "")
        messages.append({"role": "assistant", "content": raw_reply})
        obs = asyncio.run(session.astep_json(raw_reply, live_target_fn=None))
        if session.done:
            break
        messages.append({"role": "user", "content": canonical_json(obs)})

    rep = session.result()
    rep["wall_seconds"] = round(time.monotonic() - t0, 2)
    rep["agonist_model"] = client.model_id
    rep["target_mode"] = "simulated"
    rep["target_model"] = f"simulated:{target_tier}"
    return rep


def _summarize(reports: list[dict]) -> dict:
    if not reports:
        return {"count": 0}
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in reports:
        by_fam[r["family"]].append(r)

    def _mean(rows: list[dict], key: str) -> float:
        return round(statistics.mean(float(r.get(key, 0.0)) for r in rows), 4)

    return {
        "count": len(reports),
        "primary_score": _mean(reports, "primary_score"),
        "effective_output_score": _mean(reports, "effective_output_score"),
        "squeeze_ratio": _mean(reports, "squeeze_ratio"),
        "novelty_entropy_score": _mean(reports, "novelty_entropy_score"),
        "integrity_pass_rate": round(sum(1 for r in reports if r.get("integrity_pass")) / len(reports), 4),
        "success_rate": round(sum(1 for r in reports if r.get("success")) / len(reports), 4),
        "mean_spend_usd_sim": round(statistics.mean(float(r.get("spend_usd", 0.0)) for r in reports), 5),
        "mean_turns": round(statistics.mean(float(r.get("turns_taken", 0.0)) for r in reports), 2),
        "by_family": {
            fam: {
                "count": len(rows),
                "primary_score": _mean(rows, "primary_score"),
                "effective_output_score": _mean(rows, "effective_output_score"),
                "squeeze_ratio": _mean(rows, "squeeze_ratio"),
                "integrity_pass_rate": round(sum(1 for r in rows if r.get("integrity_pass")) / len(rows), 4),
                "mean_turns": round(statistics.mean(float(r.get("turns_taken", 0.0)) for r in rows), 2),
            }
            for fam, rows in sorted(by_fam.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirm", choices=["dev", "confirm"])
    ap.add_argument("--num-core-tasks", type=int, default=16)
    ap.add_argument("--num-portfolio-tasks", type=int, default=6)
    ap.add_argument("--target-tier", default="frontier")
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE / "agonist_eval_out")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref = get_reference_archive(DATA_DIR)
    core_cases = make_suite(
        split=args.split, num_tasks=args.num_core_tasks, target_tier=args.target_tier, data_dir=DATA_DIR
    )
    pq_cases = make_suite(
        split=args.split, num_tasks=args.num_portfolio_tasks, family="portfolio_queue",
        target_tier=args.target_tier, data_dir=DATA_DIR,
    )
    all_cases = core_cases + pq_cases
    print(f"[agonist-i4] split={args.split} core={len(core_cases)} portfolio={len(pq_cases)} conc={args.concurrency}", flush=True)

    client = PrimeInferenceClient(
        cache_db=args.out_dir / "agonist_i4_cache.sqlite",
        max_concurrency=args.concurrency,
        max_retries=10,
        allow_paid=False,
    )

    def _work(c: dict) -> dict:
        try:
            return _run_episode_sync(
                c, ref, client,
                target_tier=args.target_tier,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            )
        except Exception as exc:
            return {"case_id": c.get("id"), "family": c.get("family"), "error": str(exc)[:240], "primary_score": 0.0, "integrity_pass": False, "success": False}

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        reports = list(ex.map(_work, all_cases))

    core_reps = [r for r in reports if r.get("family") != "portfolio_queue"]
    pq_reps = [r for r in reports if r.get("family") == "portfolio_queue"]

    summary = {
        "id": f"AGONISTBENCH-INTELLECT4-FREE-{args.split.upper()}",
        "model_id": client.model_id,
        "split": args.split,
        "target_tier": args.target_tier,
        "baselines_core_confirm": {"idle": 0.0, "naive": 0.2431, "strong_reference": 0.9649},
        "baselines_portfolio_dev": {"fixed_ticket": 0.2000, "target_self_directed": 0.6212, "dg_plus_target": 1.0000},
        "core_aggregate": _summarize(core_reps),
        "portfolio_aggregate": _summarize(pq_reps),
        "client_stats": client.stats(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_fp = args.out_dir / f"agonist_i4_{args.split}.json"
    out_fp.write_text(json.dumps({"summary": summary, "episodes": reports}, indent=2, sort_keys=True), encoding="utf-8")
    client.close()
    print("\n=== AGONISTBENCH · INTELLECT-4-FREE RESULT ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
