"""Thread-safe local SQLite cache, bounded Tinker free-tier inference queue,
exponential backoff on rate limits, and fail-closed quota-exhaustion detector.

Guarantees:
  - Strictly free-tier Tinker inference only (zero paid fallback).
  - Exact deterministic cache key `(arm_name, checkpoint_uri, sha256(prompt_ids, max_tokens, temp, stops))`.
  - On HTTP 429 / transient errors: bounded exponential backoff and resume.
  - On HTTP 402 / billing / quota exhaustion: sets `quota_exhausted` immediately so callers
    can save partial results cleanly without switching to paid.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from goose_eval import (
    ANNOTOGRE_V1_SAMPLER_URI,
    DATAOGRE_V3_SAMPLER_URI,
    DISTILLOGRE_V1_SAMPLER_URI,
    FREE_MODEL,
)

INKY_WITH_GOOSE_R8_URI = (
    "tinker://d3f636b5-64c0-5dc7-9d53-3006fe98c937:train:0/"
    "sampler_weights/distillfall-goose02-with-goose-matched-r8-s20261219"
)

GOOSE03_ARMS: dict[str, dict[str, Any]] = {
    "frozen_inky": {
        "kind": "base",
        "uri": FREE_MODEL,
        "label": "Frozen Inkling-2-Mini (unadapted free base)",
    },
    "dataogre_v3": {
        "kind": "sampler",
        "uri": DATAOGRE_V3_SAMPLER_URI,
        "label": "DataOgre v3 (r=32 budgeted GRPO general incumbent; effort=0.2)",
    },
    "distillogre": {
        "kind": "sampler",
        "uri": DISTILLOGRE_V1_SAMPLER_URI,
        "label": "DistillOgre (r=32 fast DCA/DistillBench/CoCoNot specialist; effort=0.0; does not replace DataOgre v3)",
    },
    "annotogre_v1": {
        "kind": "sampler",
        "uri": ANNOTOGRE_V1_SAMPLER_URI,
        "label": "AnnotOgre v1 (r=32 DataAnnotation confirm_v3_west specialist; balanced PKU/LMCB/MRMB/DB/JSON-reconciled)",
    },
    "dataogre_v4": {
        "kind": "sampler",
        "uri": DISTILLOGRE_V1_SAMPLER_URI,
        "label": "Alias for DistillOgre (saved Tinker URI data-ogre-04-west-r32-final)",
    },
    "inky_with_goose_r8": {
        "kind": "sampler",
        "uri": INKY_WITH_GOOSE_R8_URI,
        "label": "Inky-with-Goose r=8 (72 verified Goose rows, 6,712 tok)",
    },
}


class QuotaExhaustedError(RuntimeError):
    """Raised when the free Tinker route reports billing/quota exhaustion (never falls back to paid)."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_quota_or_billing_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "billing" in name
        or "quota" in name
        or "402" in msg
        or "payment required" in msg
        or "quota exceeded" in msg
        or "free tier limit" in msg
        or "insufficient credit" in msg
    )


def _is_retryable_rate_or_transient(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "429" in msg
        or "rate" in msg
        or "too many requests" in msg
        or "timeout" in name
        or "timeout" in msg
        or "502" in msg
        or "503" in msg
        or "504" in msg
        or "temporar" in msg
        or "connection" in name
        or "internalserver" in name
        or "overloaded" in msg
    )


class DiskResponseCache:
    """Thread-safe SQLite WAL cache for Tinker sampling responses."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sample_cache (
                cache_key TEXT PRIMARY KEY,
                arm_name TEXT NOT NULL,
                model_uri TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                stop_reason TEXT NOT NULL,
                tokens_json TEXT NOT NULL,
                created_utc TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        *,
        arm_name: str,
        model_uri: str,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        stops: list[int],
    ) -> str:
        payload = json.dumps(
            {
                "arm": arm_name,
                "uri": model_uri,
                "prompt_ids": prompt_ids,
                "max_tokens": int(max_tokens),
                "temperature": round(float(temperature), 6),
                "stops": list(stops),
            },
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> tuple[list[int], str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT tokens_json, stop_reason FROM sample_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return list(json.loads(row[0])), str(row[1])

    def put(
        self,
        *,
        cache_key: str,
        arm_name: str,
        model_uri: str,
        prompt_tokens: int,
        out_ids: list[int],
        stop_reason: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sample_cache
                (cache_key, arm_name, model_uri, prompt_tokens, completion_tokens, stop_reason, tokens_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    arm_name,
                    model_uri,
                    int(prompt_tokens),
                    len(out_ids),
                    str(stop_reason),
                    json.dumps(list(out_ids)),
                    _utc_now(),
                ),
            )
            self._conn.commit()

    def stats(self) -> dict[str, int]:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) FROM sample_cache").fetchone()[0])
            return {"cache_hits": self.hits, "cache_misses": self.misses, "total_cached_entries": total}

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class CachedTinkerInferenceQueue:
    """Bounded-concurrency free-tier Tinker inference client with local SQLite cache & rate-limit backoff."""

    def __init__(
        self,
        *,
        cache_db: Path,
        max_in_flight: int = 6,
        max_retries: int = 8,
        base_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        sample_timeout_s: float = 180.0,
    ) -> None:
        self.cache = DiskResponseCache(cache_db)
        self._sem = threading.Semaphore(max(1, int(max_in_flight)))
        self.max_retries = int(max_retries)
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.sample_timeout_s = float(sample_timeout_s)

        self._lock = threading.Lock()
        self.quota_exhausted = threading.Event()
        self.quota_error_message: str | None = None
        self.retry_events: list[dict[str, Any]] = []
        self.total_backoff_s: float = 0.0
        self.live_api_calls: int = 0
        self.live_prompt_tokens: int = 0
        self.live_completion_tokens: int = 0

    def make_sample_fn(self, *, arm_name: str, model_uri: str, sampling_client: Any, types_mod: Any):
        def _sample(prompt_ids: list[int], max_toks: int, temp: float, stops: list[int]) -> tuple[list[int], str]:
            ck = self.cache.make_key(
                arm_name=arm_name,
                model_uri=model_uri,
                prompt_ids=prompt_ids,
                max_tokens=max_toks,
                temperature=temp,
                stops=stops,
            )
            cached = self.cache.get(ck)
            if cached is not None:
                return cached

            if self.quota_exhausted.is_set():
                raise QuotaExhaustedError(self.quota_error_message or "Free-tier Tinker quota exhausted")

            sp = types_mod.SamplingParams(max_tokens=max_toks, temperature=temp, stop=stops)
            attempt = 0
            while True:
                if self.quota_exhausted.is_set():
                    raise QuotaExhaustedError(self.quota_error_message or "Free-tier Tinker quota exhausted")
                try:
                    with self._sem:
                        fut = sampling_client.sample(
                            prompt=types_mod.ModelInput.from_ints(prompt_ids),
                            num_samples=1,
                            sampling_params=sp,
                        )
                        res = fut.result(timeout=self.sample_timeout_s)
                    out_ids = list(res.sequences[0].tokens)
                    stop_reason = str(res.sequences[0].stop_reason)
                    with self._lock:
                        self.live_api_calls += 1
                        self.live_prompt_tokens += len(prompt_ids)
                        self.live_completion_tokens += len(out_ids)
                    self.cache.put(
                        cache_key=ck,
                        arm_name=arm_name,
                        model_uri=model_uri,
                        prompt_tokens=len(prompt_ids),
                        out_ids=out_ids,
                        stop_reason=stop_reason,
                    )
                    return out_ids, stop_reason
                except Exception as exc:
                    if _is_quota_or_billing_error(exc):
                        with self._lock:
                            self.quota_error_message = f"{type(exc).__name__}: {exc}"
                            self.quota_exhausted.set()
                        raise QuotaExhaustedError(self.quota_error_message) from exc
                    attempt += 1
                    if not _is_retryable_rate_or_transient(exc) or attempt > self.max_retries:
                        raise
                    delay = min(self.max_backoff_s, self.base_backoff_s * (2 ** (attempt - 1)))
                    with self._lock:
                        self.total_backoff_s += delay
                        self.retry_events.append(
                            {
                                "utc": _utc_now(),
                                "arm": arm_name,
                                "attempt": attempt,
                                "delay_s": round(delay, 2),
                                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                            }
                        )
                    time.sleep(delay)

        return _sample

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self.cache.stats(),
                "live_api_calls": self.live_api_calls,
                "live_prompt_tokens": self.live_prompt_tokens,
                "live_completion_tokens": self.live_completion_tokens,
                "retry_events_count": len(self.retry_events),
                "total_backoff_s": round(self.total_backoff_s, 2),
                "quota_exhausted": self.quota_exhausted.is_set(),
                "quota_error_message": self.quota_error_message,
            }

    def close(self) -> None:
        self.cache.close()
