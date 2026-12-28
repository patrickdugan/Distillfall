"""Unified CPU-first CLI runner for DISTILLFALL-EVAL-SUITE-01.

Supports:
  --validate-registry             Build & validate eval_registry.json
  --list                          List catalogued benchmarks & tiers
  --tier {smoke,dev,confirm}      FAIL-CLOSED on `confirm` (exit 2; sealed!)
  --pillar A,B,...                Filter pillars
  --benchmark <id>                Filter benchmark_id
  --backend {oracle_check,noop_check,prime_intellect4_free,tinker_inky_free}

Free-tier enforcement:
  - `prime_intellect4_free`: uses `PrimeInferenceClient` (checks `is_free==True`,
    SQLite cache, non-ZDR scrub/block gate, zero paid fallback).
  - `tinker_inky_free`: requires Python 3.12 with `tinker`, snapshots billing
    pre/post (`estimated_cost_usd` delta MUST be 0.0!), uses SQLite WAL cache,
    non-ZDR scrub/block gate, zero paid fallback.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import BASIC_PILLARS, SPECIALIZED_PILLARS, SUITE_ID
from .dev_fixtures import build_dev_fixtures
from .graders import grade_item
from .registry import build_registry
from .schema import binary_metric, seal_receipt, validate_receipt, validate_registry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DB = REPO_ROOT / "runs" / "distillfall-eval-suite-01" / "eval_suite_cache.sqlite"
DEFAULT_INKY_FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_PRIME_FREE_MODEL = "PrimeIntellect/INTELLECT-4-free"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _select_items(tier: str, pillars: set[str] | None, benchmark_id: str | None) -> list[dict[str, Any]]:
    items = build_dev_fixtures()
    if tier == "smoke":
        items = [it for it in items if it.get("smoke")]
    if pillars:
        items = [it for it in items if it["pillar"] in pillars]
    if benchmark_id:
        items = [it for it in items if it["benchmark_id"] == benchmark_id]
    return items


class _EvalSqliteCache:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_cache (
                cache_key TEXT PRIMARY KEY,
                backend TEXT NOT NULL,
                model_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                response_text TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                finish_reason TEXT NOT NULL,
                created_utc TEXT NOT NULL
            )
            """
        )
        self.conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(backend: str, model_id: str, item: dict[str, Any], max_tokens: int) -> str:
        blob = json.dumps(
            {
                "backend": backend,
                "model_id": model_id,
                "system": item["system"],
                "user": item["user"],
                "max_tokens": max_tokens,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT response_text, prompt_tokens, completion_tokens, latency_ms, finish_reason "
            "FROM eval_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return {
            "text": row[0],
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "latency_ms": float(row[3]),
            "finish_reason": str(row[4]),
        }

    def put(self, key: str, backend: str, model_id: str, item_id: str, rec: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO eval_cache
            (cache_key, backend, model_id, item_id, response_text, prompt_tokens, completion_tokens, latency_ms, finish_reason, created_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                backend,
                model_id,
                item_id,
                str(rec["text"]),
                int(rec["prompt_tokens"]),
                int(rec["completion_tokens"]),
                float(rec["latency_ms"]),
                str(rec["finish_reason"]),
                _utc_now(),
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    passed = sum(1 for r in rows if r["passed"])
    parsed = sum(1 for r in rows if r["parsed"])
    trunc = sum(1 for r in rows if r.get("finish_reason") == "length")
    parse_err = sum(1 for r in rows if (not r["parsed"]) and r.get("finish_reason") != "length")
    fa = sum(1 for r in rows if r["false_accept"])
    wrong_parsed = sum(1 for r in rows if r["parsed"] and not r["passed"])
    abst_rows = [r for r in rows if r.get("is_abstention_probe")]
    abst_ok = sum(1 for r in abst_rows if r.get("abstain_hit"))
    rec_rows = [r for r in rows if r.get("is_recovery_probe")]
    rec_ok = sum(1 for r in rec_rows if r["passed"])
    tot_pt = sum(int(r["prompt_tokens"]) for r in rows)
    tot_ct = sum(int(r["completion_tokens"]) for r in rows)
    lats = [float(r["latency_ms"]) for r in rows]

    # Paired rewrite specificity (both items in a rewrite pair pass AND identical parsed semantics)
    by_rw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("rewrite_pair_id"):
            by_rw[str(r["rewrite_pair_id"])].append(r)
    rw_pairs = [grp for grp in by_rw.values() if len(grp) >= 2]
    rw_both = sum(1 for grp in rw_pairs if all(x["passed"] for x in grp))

    # Paired swapped-order consistency (A/B & B/A both pass!)
    by_sw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("swap_pair_id"):
            by_sw[str(r["swap_pair_id"])].append(r)
    sw_pairs = [grp for grp in by_sw.values() if len(grp) >= 2]
    sw_both = sum(1 for grp in sw_pairs if all(x["passed"] for x in grp))

    return {
        "n": n,
        "completion": binary_metric(passed, n),
        "parsed": binary_metric(parsed, n),
        "truncated_length": binary_metric(trunc, n),
        "parse_error_non_trunc": binary_metric(parse_err, n),
        "wrong_after_parse": binary_metric(wrong_parsed, n),
        "false_accept": binary_metric(fa, n),
        "abstention": binary_metric(abst_ok, len(abst_rows)) if abst_rows else None,
        "recovery": binary_metric(rec_ok, len(rec_rows)) if rec_rows else None,
        "rewrite_both_pass": binary_metric(rw_both, len(rw_pairs)) if rw_pairs else None,
        "swap_both_pass": binary_metric(sw_both, len(sw_pairs)) if sw_pairs else None,
        "prompt_tokens": tot_pt,
        "completion_tokens": tot_ct,
        "total_tokens": tot_pt + tot_ct,
        "avg_completion_tokens": round(tot_ct / n, 2),
        "mean_latency_ms": round(sum(lats) / n, 2),
    }


def _call_prime_free(items: list[dict[str, Any]], cache: _EvalSqliteCache, max_tokens: int) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from prime_agent.client import PrimeInferenceClient, scrub_and_screen_messages

    prime_cache = REPO_ROOT / "runs" / "distillfall-eval-suite-01" / "prime_wire_cache.sqlite"
    client = PrimeInferenceClient(
        model_id=DEFAULT_PRIME_FREE_MODEL,
        cache_db=prime_cache,
        max_concurrency=2,
        allow_paid=False,
        timeout_s=120,
        verify_free_on_init=True,
    )
    out: list[dict[str, Any]] = []
    try:
        for it in items:
            ck = cache.make_key("prime_intellect4_free", DEFAULT_PRIME_FREE_MODEL, it, max_tokens)
            cached = cache.get(ck)
            if cached is not None:
                out.append(cached)
                continue
            msgs = scrub_and_screen_messages(
                [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}],
                strict_block=True,
            )
            t0 = time.perf_counter()
            resp = client.chat(
                msgs,
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
                reasoning_effort="low",
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = str(msg.get("content") or "")
            usage = resp.get("usage") or {}
            rec = {
                "text": text,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "latency_ms": round(lat_ms, 2),
                "finish_reason": str(choice.get("finish_reason") or "stop"),
            }
            cache.put(ck, "prime_intellect4_free", DEFAULT_PRIME_FREE_MODEL, it["id"], rec)
            out.append(rec)
    finally:
        client.close()
    return out, DEFAULT_PRIME_FREE_MODEL, {"cost_usd": 0.0, "is_free_verified": True, "reasoning_effort": "low"}


def _call_tinker_inky_free(items: list[dict[str, Any]], cache: _EvalSqliteCache, max_tokens: int) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import tinker
    from transformers import AutoTokenizer

    from goose_eval import FREE_MODEL
    from goose_eval.tinker_openai_proxy import (
        normalize_openai_messages_for_inkling,
        parse_inkling_output,
        verify_pinned_inkling_tokenizer,
    )
    from gym.stage2_inky_tinker import (
        ThrottleTracker,
        _load_tinker_key,
        _snapshot_billing,
    )
    from prime_agent.client import scrub_and_screen_messages
    from prime_agent.inky_extract import DEFAULT_INKY_KEY, DEFAULT_INKY_TOK

    _load_tinker_key(DEFAULT_INKY_KEY)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)
    if float(bill_pre["billing_window_estimated_cost_usd"]) > 0.0:
        raise RuntimeError(f"Refusing Tinker run: preflight non-zero cost {bill_pre}")

    verify_pinned_inkling_tokenizer(DEFAULT_INKY_TOK)
    tok = AutoTokenizer.from_pretrained(str(DEFAULT_INKY_TOK))
    stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    model_id = str(FREE_MODEL)
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(base_model=model_id)
    sp = tinker.types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=stop_ids)

    out: list[dict[str, Any]] = []
    for it in items:
        ck = cache.make_key("tinker_inky_free", model_id, it, max_tokens)
        cached = cache.get(ck)
        if cached is not None:
            out.append(cached)
            continue
        msgs = scrub_and_screen_messages(
            [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}],
            strict_block=True,
        )
        norm_msgs = normalize_openai_messages_for_inkling(msgs)
        rendered = tok.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
        pids = tok.encode(rendered, add_special_tokens=False)
        t0 = time.perf_counter()
        res = tracker.call(
            lambda ids=pids: sampler.sample(prompt=tinker.types.ModelInput.from_ints(ids), num_samples=1, sampling_params=sp).result(timeout=120),
            label=it["id"],
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        seq = res.sequences[0]
        raw_text = tok.decode(seq.tokens, skip_special_tokens=False)
        parsed_ink = parse_inkling_output(raw_text, set(), mode="native")
        vis_text = str(parsed_ink.get("visible_text") or "").strip() or raw_text
        rec = {
            "text": vis_text,
            "prompt_tokens": len(pids),
            "completion_tokens": len(seq.tokens),
            "latency_ms": round(lat_ms, 2),
            "finish_reason": str(getattr(seq, "stop_reason", "stop")),
        }
        cache.put(ck, "tinker_inky_free", model_id, it["id"], rec)
        out.append(rec)

    bill_post = _snapshot_billing(tinker, tracker)
    cost_delta = round(float(bill_post["billing_window_estimated_cost_usd"]) - float(bill_pre["billing_window_estimated_cost_usd"]), 6)
    if cost_delta > 0.0:
        raise RuntimeError(f"Non-zero Tinker billing delta detected: ${cost_delta}")
    return out, model_id, {
        "cost_usd": max(0.0, cost_delta),
        "billing_pre": bill_pre,
        "billing_post": bill_post,
        "throttle_events": len(tracker.events),
    }


def run_suite(
    *,
    tier: str,
    backend: str,
    pillars: set[str] | None = None,
    benchmark_id: str | None = None,
    max_tokens: int = 1024,
    cache_db: Path = DEFAULT_CACHE_DB,
    out_path: Path | None = None,
) -> dict[str, Any]:
    if tier == "confirm":
        raise PermissionError(
            "FAIL-CLOSED: `confirm` tier is SEALED in DISTILLFALL-EVAL-SUITE-01 and cannot be opened."
        )
    items = _select_items(tier, pillars, benchmark_id)
    if not items:
        raise ValueError(f"No runnable items matched tier={tier} pillars={pillars} benchmark={benchmark_id}")

    cache = _EvalSqliteCache(cache_db)
    billing_meta: dict[str, Any] = {"cost_usd": 0.0}
    try:
        if backend == "oracle_check":
            resps = [{"text": it["oracle_output"], "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0, "finish_reason": "oracle"} for it in items]
            model_id = "oracle_control"
        elif backend == "noop_check":
            resps = [{"text": it["noop_output"], "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0, "finish_reason": "noop"} for it in items]
            model_id = "noop_control"
        elif backend == "prime_intellect4_free":
            resps, model_id, billing_meta = _call_prime_free(items, cache, max_tokens=max_tokens)
        elif backend == "tinker_inky_free":
            resps, model_id, billing_meta = _call_tinker_inky_free(items, cache, max_tokens=max_tokens)
        else:
            raise ValueError(f"Unsupported backend: {backend}")
        c_hits, c_misses = cache.hits, cache.misses
    finally:
        cache.close()

    per_item: list[dict[str, Any]] = []
    by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    basic_rows: list[dict[str, Any]] = []
    spec_rows: list[dict[str, Any]] = []

    for it, rp in zip(items, resps, strict=True):
        gr = grade_item(it, rp["text"])
        row = {
            "id": it["id"],
            "pillar": it["pillar"],
            "pillar_group": it["pillar_group"],
            "benchmark_id": it["benchmark_id"],
            "family": it["family"],
            "is_abstention_probe": bool(it.get("is_abstention_probe", False)),
            "is_recovery_probe": bool(it.get("is_recovery_probe", False)),
            "rewrite_pair_id": it.get("rewrite_pair_id"),
            "swap_pair_id": it.get("swap_pair_id"),
            "passed": gr["passed"],
            "parsed": gr["parsed"],
            "reason": gr["reason"],
            "false_accept": gr["false_accept"],
            "abstain_hit": gr["abstain_hit"],
            "prompt_tokens": rp["prompt_tokens"],
            "completion_tokens": rp["completion_tokens"],
            "latency_ms": rp["latency_ms"],
            "finish_reason": rp["finish_reason"],
        }
        per_item.append(row)
        by_pillar[it["pillar"]].append(row)
        by_bm[it["benchmark_id"]].append(row)
        if it["pillar"] in BASIC_PILLARS:
            basic_rows.append(row)
        elif it["pillar"] in SPECIALIZED_PILLARS:
            spec_rows.append(row)

    receipt_body: dict[str, Any] = {
        "suite_id": SUITE_ID,
        "created_utc": _utc_now(),
        "model_id": model_id,
        "backend": backend,
        "tier": tier,
        "is_sealed_confirm": False,
        "max_tokens": max_tokens,
        "cost_usd": float(billing_meta.get("cost_usd", 0.0)),
        "billing_meta": billing_meta,
        "cache_hits": c_hits,
        "cache_misses": c_misses,
        "overall": _aggregate_metrics(per_item),
        "basic_competence_A_to_F": _aggregate_metrics(basic_rows),
        "specialized_pillar_G": _aggregate_metrics(spec_rows),
        "by_pillar": {p: _aggregate_metrics(rows) for p, rows in sorted(by_pillar.items())},
        "by_benchmark": {b: _aggregate_metrics(rows) for b, rows in sorted(by_bm.items())},
        "items": per_item,
    }
    sealed = seal_receipt(receipt_body)
    errs = validate_receipt(sealed)
    if errs:
        raise ValueError(f"Receipt validation failed: {errs}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    return sealed


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="DISTILLFALL-EVAL-SUITE-01 unified CPU-first runner")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--validate-registry", action="store_true")
    ap.add_argument("--write-registry", type=Path, default=None)
    ap.add_argument("--tier", choices=["smoke", "dev", "confirm"], default="dev")
    ap.add_argument("--pillar", default=None, help="Comma-separated pillars (e.g. A,B,C)")
    ap.add_argument("--benchmark", default=None)
    ap.add_argument("--backend", choices=["oracle_check", "noop_check", "prime_intellect4_free", "tinker_inky_free"], default="oracle_check")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--cache-db", type=Path, default=DEFAULT_CACHE_DB)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.validate_registry or args.write_registry or args.list:
        reg = build_registry()
        errs = validate_registry(reg)
        if errs:
            print(f"REGISTRY INVALID: {errs}", file=sys.stderr)
            return 1
        if args.write_registry:
            args.write_registry.parent.mkdir(parents=True, exist_ok=True)
            args.write_registry.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
            print(f"[eval_suite] wrote {args.write_registry.name} ({len(reg['benchmarks'])} benchmarks, sha={reg['registry_sha256'][:12]})")
        if args.list:
            for b in reg["benchmarks"]:
                print(f"[{b['pillar']}|{b['pillar_group'][:5]}|{b['novelty_kind'][:3]}] {b['benchmark_id']:36s} tiers={b['runnable_tiers']} lic={b['license'][:32]}")
        if not args.out:
            return 0

    pillars = {x.strip().upper() for x in args.pillar.split(",") if x.strip()} if args.pillar else None
    try:
        rec = run_suite(
            tier=args.tier,
            backend=args.backend,
            pillars=pillars,
            benchmark_id=args.benchmark,
            max_tokens=args.max_tokens,
            cache_db=args.cache_db,
            out_path=args.out,
        )
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    ov = rec["overall"]
    bc = rec["basic_competence_A_to_F"]
    sg = rec["specialized_pillar_G"]
    print(
        f"[eval_suite] {rec['model_id']} tier={rec['tier']} "
        f"overall={ov['completion']['k']}/{ov['completion']['n']} ({ov['completion']['rate']:.3f}) "
        f"basic_AF={bc.get('completion', {}).get('rate', 0.0):.3f} "
        f"spec_G={sg.get('completion', {}).get('rate', 0.0):.3f} "
        f"fa={ov['false_accept']['k']} tok={ov['total_tokens']} cost=${rec['cost_usd']:.2f} "
        f"sha={rec['receipt_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
