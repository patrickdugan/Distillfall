"""Evaluate free-tier Prime INTELLECT-4-free on LoopedModelConstellationBench (`confirm`, n=96).

Strictly evaluation-only (uses pinned `sealed_confirm_roots.jsonl`, NEVER trained on).
Grades directly through pure-Python `looped_model_constellation_bench/core.py` `verify_answer`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
DISTILLFALL = HERE.parent
if str(DISTILLFALL) not in sys.path:
    sys.path.insert(0, str(DISTILLFALL))

from prime_agent.client import PrimeInferenceClient  # noqa: E402

DEFAULT_CORE_PY = pathlib.Path(
    os.environ.get(
        "LMCB_CORE_PY",
        str(
            DISTILLFALL.parent
            / "HybridTRMLDT-tournament-01"
            / "environments"
            / "LoopedModelConstellationBench"
            / "looped_model_constellation_bench"
            / "core.py"
        ),
    )
)


def _load_core(core_py: pathlib.Path):
    spec = importlib.util.spec_from_file_location("lmcb_core", core_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lmcb_core"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirm", choices=["dev", "confirm"])
    ap.add_argument("--core-py", type=pathlib.Path, default=DEFAULT_CORE_PY)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    ap.add_argument("--include-ldt-hint", action="store_true")
    ap.add_argument("--out-dir", type=pathlib.Path, default=HERE / "constellation_eval_out")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    core = _load_core(args.core_py)
    roots = core.load_pinned_split(args.split)
    n = len(roots)
    print(f"[lmcb-i4] loaded split={args.split} n={n} ldt={args.include_ldt_hint} conc={args.concurrency}", flush=True)

    client = PrimeInferenceClient(
        cache_db=args.out_dir / "lmcb_i4_cache.sqlite",
        max_concurrency=args.concurrency,
        max_retries=10,
        allow_paid=False,
    )
    done = 0

    def _run_one(root):
        nonlocal done
        msgs = [
            {"role": "system", "content": core.JSON_SYSTEM_MSG},
            {"role": "user", "content": core.format_prompt(root, include_ldt_hint=args.include_ldt_hint)},
        ]
        ts = time.perf_counter()
        resp = client.chat(msgs, max_tokens=args.max_tokens, temperature=0.0, reasoning_effort=args.reasoning_effort)
        lat_ms = (time.perf_counter() - ts) * 1000.0
        ch = (resp.get("choices") or [{}])[0]
        content = str((ch.get("message") or {}).get("content") or "")
        obj = core.parse_json_payload(content)
        ans = obj.get("answer") if isinstance(obj, dict) else None
        if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
            ans = "ABSTAIN"
        vr = core.verify_answer(root, ans if obj is not None else None)
        u = resp.get("usage") or {}
        done += 1
        if done % 16 == 0 or done == n:
            print(f"[lmcb-i4] completed {done}/{n} elapsed={time.time()-t0:.1f}s 429s={client.retries_429}", flush=True)
        return {
            "root_id": root.root_id,
            "family": root.family,
            "abstain_expected": bool(root.abstain_expected),
            "valid_json": obj is not None,
            "exact": bool(vr.exact),
            "bad_stop": bool(vr.bad_stop),
            "bad_guess": bool(vr.bad_guess),
            "abstained": bool(vr.abstained),
            "finish_reason": str(ch.get("finish_reason") or ""),
            "latency_ms": round(lat_ms, 1),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "completion": content[:320],
        }

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        rows = list(ex.map(_run_one, roots))

    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    solv = [r for r in rows if not r["abstain_expected"]]
    abst = [r for r in rows if r["abstain_expected"]]

    summary = {
        "id": f"LMCB-INTELLECT4-FREE-{args.split.upper()}" + ("-LDT" if args.include_ldt_hint else ""),
        "model_id": client.model_id,
        "split": args.split,
        "include_ldt_hint": args.include_ldt_hint,
        "n": n,
        "exact": f"{sum(r['exact'] for r in rows)}/{n} ({sum(r['exact'] for r in rows)/max(1,n):.4f})",
        "solvable_exact": f"{sum(r['exact'] for r in solv)}/{len(solv)}",
        "abstain_exact": f"{sum(r['exact'] for r in abst)}/{len(abst)}",
        "bad_stop": sum(r["bad_stop"] for r in rows),
        "bad_guess": sum(r["bad_guess"] for r in rows),
        "valid_json": sum(r["valid_json"] for r in rows),
        "truncated_length": sum(r["finish_reason"] == "length" for r in rows),
        "by_family": {
            fam: {
                "n": len(rs),
                "exact": f"{sum(x['exact'] for x in rs)}/{len(rs)}",
                "bad_stop": sum(x["bad_stop"] for x in rs),
                "bad_guess": sum(x["bad_guess"] for x in rs),
            }
            for fam, rs in sorted(by_fam.items())
        },
        "client_stats": client.stats(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    tag = "ldt" if args.include_ldt_hint else "bare"
    out_fp = args.out_dir / f"lmcb_i4_{args.split}_{tag}.json"
    out_fp.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    client.close()
    print("\n=== LOOPED MODEL CONSTELLATION BENCH · INTELLECT-4-FREE RESULT ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
