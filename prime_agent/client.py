"""Resumable, free-tier-enforced Prime Inference client for Distillfall.

Guarantees:
- Never prints, logs, or returns the API key.
- Hard-enforces `PrimeIntellect/INTELLECT-4-free` (verifies `is_free == True` via `/v1/models`
  at startup; refuses paid routes unless `allow_paid=True` is explicitly passed).
- Non-ZDR outbound safety gate: blocks secrets/PII/exploits and redacts local paths,
  loopback URLs, and 64-hex digests before every outbound request.
- Exact concurrency semaphore (default 4, matching live Prime Inference limit).
- Thread-safe SQLite WAL response cache for 100% resumable long-horizon extraction.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import requests

from prompt_corpus.safety import (
    _CRED_RE,
    _EXPLOIT_RE,
    _PII_RE,
    sanitize_for_api,
)

from . import (
    DEFAULT_KEY_PATH,
    DEFAULT_MAX_CONCURRENCY,
    FREE_INTELLECT4_MODEL,
    PRIME_API_BASE,
)


class SafetyBlockedError(RuntimeError):
    """Raised when an outbound payload fails non-ZDR secret/PII/exploit screening."""


class QuotaExhaustedError(RuntimeError):
    """Raised when Prime Inference reports billing/quota exhaustion (never falls back to paid)."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_prime_api_key(key_path: Path | str | None = None) -> str:
    env_k = os.environ.get("PRIME_API_KEY", "").strip()
    if env_k:
        return env_k
    p = Path(key_path or DEFAULT_KEY_PATH)
    if not p.exists():
        # Check alternate .txt without double extension
        alt = p.with_name("prime.txt")
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(f"Prime API key file not found at {p} (nor {alt})")
    raw = p.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    if not raw:
        raise ValueError(f"Prime API key file {p} is empty")
    return raw


def scrub_and_screen_messages(messages: list[dict[str, Any]], *, strict_block: bool = True) -> list[dict[str, Any]]:
    """Redact local paths/hashes/loopback URLs and hard-block secrets/PII/exploits (non-ZDR gate)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        mc = dict(m)
        content = mc.get("content")
        if isinstance(content, str):
            clean = sanitize_for_api(content)
            if strict_block:
                if _CRED_RE.search(clean):
                    raise SafetyBlockedError("Blocked outbound message: credential_or_secret")
                if _PII_RE.search(clean):
                    raise SafetyBlockedError("Blocked outbound message: pii_or_client_data")
                if _EXPLOIT_RE.search(clean):
                    raise SafetyBlockedError("Blocked outbound message: exploit_or_intrusion")
            mc["content"] = clean
        elif isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    clean = sanitize_for_api(part["text"])
                    if strict_block:
                        if _CRED_RE.search(clean):
                            raise SafetyBlockedError("Blocked outbound message part: credential_or_secret")
                        if _PII_RE.search(clean):
                            raise SafetyBlockedError("Blocked outbound message part: pii_or_client_data")
                        if _EXPLOIT_RE.search(clean):
                            raise SafetyBlockedError("Blocked outbound message part: exploit_or_intrusion")
                    new_parts.append({**part, "text": clean})
                else:
                    new_parts.append(part)
            mc["content"] = new_parts
        out.append(mc)
    return out


class PrimeResponseCache:
    """Thread-safe SQLite WAL cache for Prime Inference chat completion responses."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prime_cache (
                cache_key TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                reasoning_tokens INTEGER NOT NULL,
                response_json TEXT NOT NULL,
                created_utc TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM prime_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(row[0])

    def put(self, key: str, model_id: str, resp: dict[str, Any]) -> None:
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO prime_cache
                (cache_key, model_id, prompt_tokens, completion_tokens, reasoning_tokens, response_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, model_id, pt, ct, rt, json.dumps(resp, ensure_ascii=False), _utc_now()),
            )
            self._conn.commit()

    def totals(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), COALESCE(SUM(reasoning_tokens),0) FROM prime_cache"
            ).fetchone()
            return {
                "cached_requests": int(row[0]),
                "prompt_tokens": int(row[1]),
                "completion_tokens": int(row[2]),
                "reasoning_tokens": int(row[3]),
                "total_tokens": int(row[1]) + int(row[2]),
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class PrimeInferenceClient:
    """Thread-safe, rate-limited, free-tier-enforced OpenAI-compatible Prime Inference client."""

    def __init__(
        self,
        *,
        model_id: str = FREE_INTELLECT4_MODEL,
        key_path: Path | str | None = None,
        cache_db: Path,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        allow_paid: bool = False,
        base_url: str = PRIME_API_BASE,
        max_retries: int = 8,
        timeout_s: int = 240,
        verify_free_on_init: bool = True,
    ) -> None:
        if not allow_paid and (model_id != FREE_INTELLECT4_MODEL or not model_id.endswith("-free")):
            raise ValueError(
                f"Refusing non-free model_id={model_id!r}; expected {FREE_INTELLECT4_MODEL!r} (set allow_paid=True explicitly to override)"
            )
        self.model_id = model_id
        self.allow_paid = allow_paid
        self.base_url = base_url.rstrip("/")
        self._api_key = load_prime_api_key(key_path)
        self._headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._sem = threading.Semaphore(max(1, int(max_concurrency)))
        self.max_retries = int(max_retries)
        self.timeout_s = int(timeout_s)
        self.cache = PrimeResponseCache(cache_db)
        self.quota_exhausted = threading.Event()
        self._lock = threading.Lock()
        self._t_start = time.time()

        # Live telemetry (this process)
        self.live_requests = 0
        self.cache_hits = 0
        self.retries_429 = 0
        self.retries_other = 0
        self.live_prompt_tokens = 0
        self.live_completion_tokens = 0
        self.live_reasoning_tokens = 0
        self.model_meta: dict[str, Any] = {}

        if verify_free_on_init:
            self.model_meta = self._verify_model_free_live()

    def _verify_model_free_live(self) -> dict[str, Any]:
        r = requests.get(f"{self.base_url}/models", headers=self._headers, timeout=20)
        r.raise_for_status()
        for m in r.json().get("data", []):
            if m.get("id") == self.model_id:
                pr = m.get("pricing") or {}
                is_free = bool(m.get("is_free")) or (
                    float(pr.get("input_usd_per_mtok", 1)) == 0.0
                    and float(pr.get("output_usd_per_mtok", 1)) == 0.0
                )
                if not self.allow_paid and not is_free:
                    raise RuntimeError(f"Live /models check failed: {self.model_id} is NOT free ({pr})")
                return {"id": m["id"], "is_free": is_free, "pricing": pr, "context_length": m.get("context_length")}
        raise RuntimeError(f"Model {self.model_id!r} not found in Prime Inference /models")

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.6,
        top_p: float = 0.95,
        reasoning_effort: str = "high",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        use_cache: bool = True,
        strict_safety: bool = True,
    ) -> dict[str, Any]:
        if self.quota_exhausted.is_set():
            raise QuotaExhaustedError("Prime free-tier quota exhausted; stopping cleanly")

        clean_msgs = scrub_and_screen_messages(messages, strict_block=strict_safety)
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": clean_msgs,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "reasoning_effort": reasoning_effort,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        ck = self.cache.make_key(payload)
        if use_cache:
            hit = self.cache.get(ck)
            if hit is not None:
                with self._lock:
                    self.cache_hits += 1
                return hit

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            if self.quota_exhausted.is_set():
                raise QuotaExhaustedError("Prime free-tier quota exhausted")
            with self._sem:
                try:
                    r = requests.post(
                        f"{self.base_url}/chat/completions",
                        headers=self._headers,
                        json=payload,
                        timeout=self.timeout_s,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        usage = data.get("usage") or {}
                        pt = int(usage.get("prompt_tokens") or 0)
                        ct = int(usage.get("completion_tokens") or 0)
                        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                        if use_cache:
                            self.cache.put(ck, self.model_id, data)
                        with self._lock:
                            self.live_requests += 1
                            self.live_prompt_tokens += pt
                            self.live_completion_tokens += ct
                            self.live_reasoning_tokens += rt
                        return data
                    body_low = r.text.lower()
                    if r.status_code == 402 or "insufficient credit" in body_low or "quota exceeded" in body_low:
                        self.quota_exhausted.set()
                        raise QuotaExhaustedError(f"HTTP {r.status_code}: {r.text[:240]}")
                    if r.status_code == 429:
                        with self._lock:
                            self.retries_429 += 1
                        last_err = RuntimeError(f"HTTP 429: {r.text[:200]}")
                    elif r.status_code in (500, 502, 503, 504):
                        with self._lock:
                            self.retries_other += 1
                        last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    else:
                        raise RuntimeError(f"Prime HTTP {r.status_code}: {r.text[:300]}")
                except (requests.Timeout, requests.ConnectionError) as exc:
                    with self._lock:
                        self.retries_other += 1
                    last_err = exc
            # Exponential backoff with jitter outside semaphore so other slots proceed
            sleep_s = min(60.0, (1.5 * (2 ** attempt))) + random.uniform(0.2, 1.5)
            time.sleep(sleep_s)

        raise RuntimeError(f"Prime request failed after {self.max_retries} retries: {last_err}")

    def stats(self) -> dict[str, Any]:
        dt = max(0.1, time.time() - self._t_start)
        with self._lock:
            live_tot = self.live_prompt_tokens + self.live_completion_tokens
            out = {
                "model_id": self.model_id,
                "is_free": self.model_meta.get("is_free", not self.allow_paid),
                "live_requests": self.live_requests,
                "cache_hits": self.cache_hits,
                "retries_429": self.retries_429,
                "retries_other": self.retries_other,
                "live_prompt_tokens": self.live_prompt_tokens,
                "live_completion_tokens": self.live_completion_tokens,
                "live_reasoning_tokens": self.live_reasoning_tokens,
                "live_total_tokens": live_tot,
                "live_comp_tok_per_s": round(self.live_completion_tokens / dt, 2),
                "live_total_tok_per_s": round(live_tot / dt, 2),
                "uptime_s": round(dt, 1),
            }
        out["cache_cumulative"] = self.cache.totals()
        return out

    def close(self) -> None:
        self.cache.close()
