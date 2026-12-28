"""Resumable, free-tier-enforced Prime Agent / INTELLECT-4 bulk extraction runner.

Saturates `PrimeIntellect/INTELLECT-4-free`'s 4-concurrent limit across four interleaved lanes:
  - `prime_rlm`     : Live executing Python-REPL multi-turn RLM episodes
  - `dyads`         : DataGoblin teacher-student-critique dyadic traces
  - `dg_gym`        : Sanitized DataGoblin blueprint deep decompositions
  - `goose_fillout` : Real MCP/Toucan Goose `text_toolshim` trajectory fill-outs

Writes rolling 50 MB JSONL shards + `progress.json` + exact cumulative token ledger toward
a configurable target (default: 100,000,000 total tokens, strictly free tier $0.00).

Usage:
  python -u -m prime_agent.extract --out-dir <DIR> --target-tokens 100000000 --max-jobs 0
"""
from __future__ import annotations

import argparse
import datetime
import json
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from . import DEFAULT_KEY_PATH, DEFAULT_MAX_CONCURRENCY, FREE_INTELLECT4_MODEL, SCHEMA_VERSION
from .client import PrimeInferenceClient, QuotaExhaustedError, SafetyBlockedError
from .harness import run_prime_rlm_episode
from .sources import (
    load_dg_gym_items,
    load_goose_fillout_items,
    make_dyad_task,
    make_rlm_task,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ShardWriter:
    """Thread-safe rolling JSONL shard writer with automatic resume tracking."""

    def __init__(self, shards_dir: Path, max_bytes: int = 50 * 1024 * 1024) -> None:
        self.shards_dir = shards_dir
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._handles: dict[str, tuple[int, Any, int]] = {}
        self.done_ids: set[str] = set()
        self.lane_counts = Counter()
        self.lane_tokens = Counter()
        self.lane_comp_tokens = Counter()
        self.lane_reason_tokens = Counter()
        self._scan_existing()

    def _scan_existing(self) -> None:
        for fp in sorted(self.shards_dir.glob("*.jsonl")):
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    rid = r.get("root_id")
                    if rid:
                        self.done_ids.add(rid)
                    lane = str(r.get("lane") or "unknown")
                    self.lane_counts[lane] += 1
                    self.lane_tokens[lane] += int(r.get("total_tokens") or 0)
                    self.lane_comp_tokens[lane] += int(r.get("completion_tokens") or 0)
                    self.lane_reason_tokens[lane] += int(r.get("reasoning_tokens") or 0)

    def _get_handle(self, lane: str) -> tuple[int, Any, int]:
        if lane in self._handles:
            idx, fh, sz = self._handles[lane]
            if sz < self.max_bytes:
                return idx, fh, sz
            fh.close()
            idx += 1
        else:
            existing = sorted(self.shards_dir.glob(f"{lane}_*.jsonl"))
            idx = len(existing)
        fp = self.shards_dir / f"{lane}_{idx:04d}.jsonl"
        fh = fp.open("a", encoding="utf-8")
        sz = fp.stat().st_size if fp.exists() else 0
        self._handles[lane] = (idx, fh, sz)
        return idx, fh, sz

    def write(self, rec: dict[str, Any]) -> None:
        line = json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n"
        raw_len = len(line.encode("utf-8"))
        with self._lock:
            lane = str(rec.get("lane") or "unknown")
            idx, fh, sz = self._get_handle(lane)
            fh.write(line)
            fh.flush()
            self._handles[lane] = (idx, fh, sz + raw_len)
            self.done_ids.add(rec["root_id"])
            self.lane_counts[lane] += 1
            self.lane_tokens[lane] += int(rec.get("total_tokens") or 0)
            self.lane_comp_tokens[lane] += int(rec.get("completion_tokens") or 0)
            self.lane_reason_tokens[lane] += int(rec.get("reasoning_tokens") or 0)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            tot = sum(self.lane_tokens.values())
            comp = sum(self.lane_comp_tokens.values())
            reas = sum(self.lane_reason_tokens.values())
            return {
                "total_rows": sum(self.lane_counts.values()),
                "total_tokens": tot,
                "completion_tokens": comp,
                "reasoning_tokens": reas,
                "prompt_tokens": tot - comp,
                "by_lane_rows": dict(self.lane_counts),
                "by_lane_total_tokens": dict(self.lane_tokens),
                "by_lane_completion_tokens": dict(self.lane_comp_tokens),
                "by_lane_reasoning_tokens": dict(self.lane_reason_tokens),
            }

    def close(self) -> None:
        with self._lock:
            for _, fh, _ in self._handles.values():
                fh.close()
            self._handles.clear()


def _run_single_prompt_job(
    client: PrimeInferenceClient,
    item: dict[str, Any],
    *,
    max_tokens: int,
    reasoning_effort: str,
    temperature: float,
) -> dict[str, Any]:
    msgs = [
        {"role": "system", "content": item["system"]},
        {"role": "user", "content": item["prompt"]},
    ]
    resp = client.chat(
        msgs,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
    u = resp.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    return {
        "schema": SCHEMA_VERSION,
        "root_id": item["root_id"],
        "lane": item["lane"],
        "family": item.get("family", ""),
        "model_id": client.model_id,
        "created_utc": _utc_now(),
        "prompt": item["prompt"],
        "system": item["system"],
        "reasoning": str(msg.get("reasoning") or "").strip(),
        "content": str(msg.get("content") or "").strip(),
        "finish_reason": str((resp.get("choices") or [{}])[0].get("finish_reason") or ""),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "total_tokens": pt + ct,
    }


def _job_stream(
    done_ids: set[str],
    dg_items: list[dict[str, Any]],
    goose_items: list[dict[str, Any]],
    *,
    seed_offset: int,
):
    """Infinite balanced round-robin generator across all 4 extraction lanes."""
    dg_i = g_i = 0
    rlm_seed = seed_offset
    dyad_seed = seed_offset + 100_000
    tick = 0
    while True:
        slot = tick % 4
        tick += 1
        if slot == 0:
            item = make_rlm_task(rlm_seed)
            rlm_seed += 1
            if item["root_id"] not in done_ids:
                yield item
        elif slot == 1:
            item = make_dyad_task(dyad_seed)
            dyad_seed += 1
            if item["root_id"] not in done_ids:
                yield item
        elif slot == 2 and dg_i < len(dg_items):
            item = dg_items[dg_i]
            dg_i += 1
            if item["root_id"] not in done_ids:
                yield item
        elif slot == 3 and g_i < len(goose_items):
            item = goose_items[g_i]
            g_i += 1
            if item["root_id"] not in done_ids:
                yield item
        else:
            # Overflow into fresh procedural RLM/dyad tasks once static pools finish
            item = make_dyad_task(dyad_seed) if slot % 2 == 1 else make_rlm_task(rlm_seed)
            dyad_seed += 1
            rlm_seed += 1
            if item["root_id"] not in done_ids:
                yield item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--key-path", type=Path, default=Path(DEFAULT_KEY_PATH))
    ap.add_argument("--model-id", default=FREE_INTELLECT4_MODEL)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY)
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--max-jobs", type=int, default=0, help="0 = run until target-tokens reached")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--rlm-turns", type=int, default=6)
    ap.add_argument("--seed-offset", type=int, default=1)
    ap.add_argument("--allow-paid", action="store_true", help="Explicit override required for non-free models")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"

    writer = ShardWriter(out_dir / "shards")
    client = PrimeInferenceClient(
        model_id=args.model_id,
        key_path=args.key_path,
        cache_db=out_dir / "prime_cache.sqlite",
        max_concurrency=args.concurrency,
        allow_paid=args.allow_paid,
    )

    print(f"[prime-extract] model={client.model_id} free={client.model_meta.get('is_free')} conc={args.concurrency} target_tok={args.target_tokens:,}", flush=True)
    dg_items = load_dg_gym_items(12000)
    goose_items = load_goose_fillout_items(8000)
    print(f"[prime-extract] loaded dg_gym={len(dg_items)} goose_fillout={len(goose_items)} resume_done={len(writer.done_ids)}", flush=True)

    stream = _job_stream(writer.done_ids, dg_items, goose_items, seed_offset=args.seed_offset)
    t0 = time.time()
    submitted = 0
    completed = 0
    blocked = 0
    errors = 0
    stop_reason = ""

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        if item["lane"] == "prime_rlm":
            rec = run_prime_rlm_episode(
                client,
                item,
                max_turns=args.rlm_turns,
                max_tokens=min(args.max_tokens, 4096),
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
            )
            rec["schema"] = SCHEMA_VERSION
            rec["model_id"] = client.model_id
            rec["created_utc"] = _utc_now()
            return rec
        return _run_single_prompt_job(
            client,
            item,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
        )

    def _dump_progress(status: str) -> dict[str, Any]:
        wsum = writer.summary()
        cstats = client.stats()
        dt = max(0.1, time.time() - t0)
        rem_tok = max(0, args.target_tokens - wsum["total_tokens"])
        tps = cstats["live_total_tok_per_s"]
        eta_h = round(rem_tok / max(1.0, tps) / 3600.0, 2) if tps > 0 else None
        payload = {
            "schema": SCHEMA_VERSION,
            "status": status,
            "updated_utc": _utc_now(),
            "target_tokens": args.target_tokens,
            "progress_pct": round(100.0 * wsum["total_tokens"] / max(1, args.target_tokens), 4),
            "eta_hours_at_live_tps": eta_h,
            "session_completed": completed,
            "session_blocked_safety": blocked,
            "session_errors": errors,
            "session_elapsed_s": round(dt, 1),
            "corpus": wsum,
            "client": cstats,
        }
        prog_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while True:
                wsum = writer.summary()
                if wsum["total_tokens"] >= args.target_tokens:
                    stop_reason = "target_tokens_reached"
                    break
                if client.quota_exhausted.is_set():
                    stop_reason = "quota_exhausted"
                    break
                if args.max_jobs > 0 and submitted >= args.max_jobs and not in_flight:
                    stop_reason = "max_jobs_reached"
                    break

                while len(in_flight) < args.concurrency and (args.max_jobs == 0 or submitted < args.max_jobs):
                    item = next(stream)
                    fut = ex.submit(_exec, item)
                    in_flight[fut] = item
                    submitted += 1

                if not in_flight:
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=30)
                for fut in done:
                    item = in_flight.pop(fut)
                    try:
                        rec = fut.result()
                        writer.write(rec)
                        completed += 1
                    except SafetyBlockedError:
                        blocked += 1
                    except QuotaExhaustedError:
                        stop_reason = "quota_exhausted"
                    except Exception as exc:
                        errors += 1
                        print(f"[prime-extract] WARN {item['root_id']}: {str(exc)[:180]}", flush=True)

                if completed > 0 and (completed % 10 == 0 or args.max_jobs > 0 and completed == args.max_jobs):
                    p = _dump_progress("running")
                    print(
                        f"[prime-extract] rows={p['corpus']['total_rows']} tot_tok={p['corpus']['total_tokens']:,} "
                        f"comp_tok={p['corpus']['completion_tokens']:,} tps={p['client']['live_total_tok_per_s']:.1f} "
                        f"comp_tps={p['client']['live_comp_tok_per_s']:.1f} 429s={p['client']['retries_429']} "
                        f"eta_h={p['eta_hours_at_live_tps']}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        final_prog = _dump_progress(stop_reason or "stopped")
        writer.close()
        client.close()
        print("\n=== PRIME EXTRACTION SNAPSHOT ===")
        print(json.dumps(final_prog, indent=2), flush=True)


if __name__ == "__main__":
    main()
