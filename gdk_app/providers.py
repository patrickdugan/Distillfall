"""Multi-provider connection registry & live probe engine for Distillfall GDK App.

Supports:
- Prime Inference (`PrimeIntellect/INTELLECT-4-free` default; paid requires explicit unlock)
- Tinker free-tier (`Inkling-2-Mini:peft:65536:free` + `dataogre_v3` sampler)
- Dexy's XDNA2 NPU local runners (`dory-1.0-4b-npu`, `nanbeige-4.2-3b-npu`, `basil-1b-npu`, `aleph-a-1b-npu`)
- Local llama-server / custom OpenAI-compatible endpoints (OpenRouter, HF Router, vLLM, Ollama, etc.)

Security:
- NEVER returns, logs, or persists raw API keys (key file path + presence/byte-length only).
- Non-ZDR outbound safety screening via `prime_agent.client.scrub_and_screen_messages`.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests

from prime_agent import DEFAULT_KEY_PATH, FREE_INTELLECT4_MODEL, PAID_INTELLECT4_MODEL, PRIME_API_BASE
from prime_agent.client import scrub_and_screen_messages

DEFAULT_TINKER_KEY = r"C:\Users\patri\OneDrive\Desktop\tinker.txt.txt"
DATAOGRE_V3_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/"
    "data-ogre-03-budgeted-grpo-r32-final"
)


@dataclass
class ConnectionSpec:
    id: str
    label: str
    provider: str  # "prime" | "tinker" | "openai_compat" | "npu_local"
    role: str  # "teacher" | "relay" | "student" | "any"
    base_url: str
    model_id: str
    key_path: str = ""
    env_var: str = ""
    is_free: bool = True
    non_zdr: bool = False
    max_concurrency: int = 4
    notes: str = ""
    builtin: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def key_status(self) -> dict[str, Any]:
        """Return non-secret key presence metadata only."""
        if self.provider in ("npu_local",) or (not self.key_path and not self.env_var):
            return {"required": False, "present": True, "source": "local_no_key"}
        if self.env_var and os.environ.get(self.env_var, "").strip():
            return {"required": True, "present": True, "source": f"env:{self.env_var}"}
        if self.key_path:
            p = Path(self.key_path)
            if p.exists():
                return {"required": True, "present": True, "source": p.name, "bytes": p.stat().st_size}
            alt = p.with_name(p.name.replace(".txt.txt", ".txt")) if p.name.endswith(".txt.txt") else p
            if alt.exists():
                return {"required": True, "present": True, "source": alt.name, "bytes": alt.stat().st_size}
            return {"required": True, "present": False, "source": p.name}
        return {"required": True, "present": False, "source": "unconfigured"}

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["key_status"] = self.key_status()
        return d


def default_connections() -> list[ConnectionSpec]:
    return [
        ConnectionSpec(
            id="prime_intellect4_free",
            label="Prime INTELLECT-4 (Free)",
            provider="prime",
            role="teacher",
            base_url=PRIME_API_BASE,
            model_id=FREE_INTELLECT4_MODEL,
            key_path=DEFAULT_KEY_PATH,
            env_var="PRIME_API_KEY",
            is_free=True,
            non_zdr=True,
            max_concurrency=4,
            notes="284B/13B MoE, 1M ctx, $0.00/M, hard 4-concurrent limit. Non-ZDR gate ON.",
        ),
        ConnectionSpec(
            id="prime_intellect4_paid",
            label="Prime INTELLECT-4 (Paid - Locked)",
            provider="prime",
            role="teacher",
            base_url=PRIME_API_BASE,
            model_id=PAID_INTELLECT4_MODEL,
            key_path=DEFAULT_KEY_PATH,
            env_var="PRIME_API_KEY",
            is_free=False,
            non_zdr=False,
            max_concurrency=16,
            notes="$0.10/M in, $0.40/M out. Requires explicit Allow Paid unlock.",
        ),
        ConnectionSpec(
            id="tinker_inky_dataogre_v3",
            label="Tinker InkyMini (DataOgre v3 Free)",
            provider="tinker",
            role="relay",
            base_url="tinker://free",
            model_id="thinkingmachines/Inkling-2-Mini:peft:65536:free",
            key_path=DEFAULT_TINKER_KEY,
            env_var="TINKER_API_KEY",
            is_free=True,
            non_zdr=False,
            max_concurrency=4,
            notes="Free-tier Tinker teacher/relay with DataOgre v3 sampler weights.",
            extra={"sampler_uri": DATAOGRE_V3_URI},
        ),
        ConnectionSpec(
            id="npu_dory_4b",
            label="XDNA2 NPU · Dory 1.0 4B",
            provider="npu_local",
            role="relay",
            base_url="http://127.0.0.1:18610/v1",
            model_id="dory-1.0-4b-npu",
            is_free=True,
            non_zdr=False,
            max_concurrency=1,
            notes="Local AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM, Dexy's NPU Runner).",
        ),
        ConnectionSpec(
            id="npu_nanbeige_3b",
            label="XDNA2 NPU · Nanbeige 4.2 3B",
            provider="npu_local",
            role="relay",
            base_url="http://127.0.0.1:18611/v1",
            model_id="nanbeige-4.2-3b-npu",
            is_free=True,
            non_zdr=False,
            max_concurrency=1,
            notes="Local AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM, Dexy's NPU Runner).",
        ),
        ConnectionSpec(
            id="npu_basil_1b",
            label="XDNA2 NPU · Basil 1B (Student)",
            provider="npu_local",
            role="student",
            base_url="http://127.0.0.1:18612/v1",
            model_id="basil-1b-npu",
            is_free=True,
            non_zdr=False,
            max_concurrency=1,
            notes="Local 1B looped student target on XDNA2 NPU (0 MiB GPU VRAM).",
        ),
        ConnectionSpec(
            id="npu_aleph_1b",
            label="XDNA2 NPU · Aleph-A 1B (Student)",
            provider="npu_local",
            role="student",
            base_url="http://127.0.0.1:18613/v1",
            model_id="aleph-a-1b-npu",
            is_free=True,
            non_zdr=False,
            max_concurrency=1,
            notes="Local Aleph-A-1B shard_104 student target on XDNA2 NPU.",
        ),
        ConnectionSpec(
            id="local_llama_server",
            label="Local llama-server (OpenAI)",
            provider="openai_compat",
            role="any",
            base_url="http://127.0.0.1:18520/v1",
            model_id="local-gguf",
            is_free=True,
            non_zdr=False,
            max_concurrency=2,
            notes="Any local llama-server / vLLM / Ollama OpenAI-compatible server.",
        ),
    ]


def _read_key_secret(spec: ConnectionSpec) -> str:
    if spec.env_var and os.environ.get(spec.env_var, "").strip():
        return os.environ[spec.env_var].strip()
    if spec.key_path:
        p = Path(spec.key_path)
        if not p.exists() and p.name.endswith(".txt.txt"):
            alt = p.with_name(p.name.replace(".txt.txt", ".txt"))
            if alt.exists():
                p = alt
        if p.exists():
            raw = p.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
            return raw.split("=", 1)[1].strip() if "=" in raw else raw
    return ""


class ConnectionRegistry:
    """Thread-safe registry persisted to JSON (secrets NEVER stored in JSON)."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self._lock = threading.Lock()
        self._specs: dict[str, ConnectionSpec] = {c.id: c for c in default_connections()}
        self._load_custom()

    def _load_custom(self) -> None:
        if not self.store_path.exists():
            return
        try:
            items = json.loads(self.store_path.read_text(encoding="utf-8"))
            for d in items:
                d = {k: v for k, v in d.items() if k != "key_status"}
                d["builtin"] = False
                spec = ConnectionSpec(**d)
                self._specs[spec.id] = spec
        except Exception:
            pass

    def _save_custom(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        custom = [asdict(s) for s in self._specs.values() if not s.builtin]
        self.store_path.write_text(json.dumps(custom, indent=2), encoding="utf-8")

    def list_public(self) -> list[dict[str, Any]]:
        with self._lock:
            return [s.to_public_dict() for s in self._specs.values()]

    def get(self, conn_id: str) -> ConnectionSpec | None:
        with self._lock:
            return self._specs.get(conn_id)

    def upsert_custom(self, data: dict[str, Any]) -> dict[str, Any]:
        cid = str(data.get("id") or "").strip()
        if not cid or not all(ch.isalnum() or ch in "_-." for ch in cid):
            raise ValueError("Invalid connection id (alphanumeric, _, -, . only)")
        with self._lock:
            if cid in self._specs and self._specs[cid].builtin:
                raise ValueError(f"Cannot overwrite built-in connection {cid!r}")
            spec = ConnectionSpec(
                id=cid,
                label=str(data.get("label") or cid).strip(),
                provider=str(data.get("provider") or "openai_compat").strip(),
                role=str(data.get("role") or "any").strip(),
                base_url=str(data.get("base_url") or "").strip().rstrip("/"),
                model_id=str(data.get("model_id") or "").strip(),
                key_path=str(data.get("key_path") or "").strip(),
                env_var=str(data.get("env_var") or "").strip(),
                is_free=bool(data.get("is_free", False)),
                non_zdr=bool(data.get("non_zdr", True)),
                max_concurrency=max(1, min(32, int(data.get("max_concurrency") or 2))),
                notes=str(data.get("notes") or "").strip(),
                builtin=False,
            )
            if not spec.base_url or not spec.model_id:
                raise ValueError("base_url and model_id are required")
            self._specs[cid] = spec
            self._save_custom()
            return spec.to_public_dict()

    def delete_custom(self, conn_id: str) -> bool:
        with self._lock:
            spec = self._specs.get(conn_id)
            if not spec or spec.builtin:
                return False
            del self._specs[conn_id]
            self._save_custom()
            return True

    def probe(self, conn_id: str) -> dict[str, Any]:
        spec = self.get(conn_id)
        if spec is None:
            return {"ok": False, "id": conn_id, "error": "unknown_connection"}
        t0 = time.time()
        ks = spec.key_status()
        if ks["required"] and not ks["present"]:
            return {"ok": False, "id": conn_id, "latency_ms": 0, "error": f"missing_key ({ks['source']})"}
        if spec.provider == "tinker":
            try:
                import tinker  # noqa: F401
                return {
                    "ok": True,
                    "id": conn_id,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "model_id": spec.model_id,
                    "is_free": spec.is_free,
                    "detail": "Tinker SDK available + key file present (free route).",
                }
            except Exception as exc:
                return {"ok": False, "id": conn_id, "error": f"tinker_unavailable: {exc}"}

        headers = {}
        key = _read_key_secret(spec)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            r = requests.get(f"{spec.base_url}/models", headers=headers, timeout=8)
            dt = round((time.time() - t0) * 1000, 1)
            if r.status_code != 200:
                return {"ok": False, "id": conn_id, "status_code": r.status_code, "latency_ms": dt, "error": r.text[:160]}
            models = r.json().get("data", []) if "application/json" in r.headers.get("content-type", "") else []
            found = next((m for m in models if m.get("id") == spec.model_id), None)
            detail = f"{len(models)} models listed"
            if found:
                pr = found.get("pricing") or {}
                detail += f"; matched {spec.model_id} free={found.get('is_free', spec.is_free)} pricing={pr}"
            return {"ok": True, "id": conn_id, "status_code": 200, "latency_ms": dt, "model_found": bool(found), "detail": detail}
        except Exception as exc:
            return {"ok": False, "id": conn_id, "latency_ms": round((time.time() - t0) * 1000, 1), "error": str(exc)[:180]}


def call_connection_chat(
    spec: ConnectionSpec,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 2048,
    temperature: float = 0.3,
    reasoning_effort: str = "low",
    allow_paid: bool = False,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Send a safety-screened chat completion to any registered OpenAI/Prime/NPU connection."""
    if not spec.is_free and not allow_paid:
        raise ValueError(f"Connection {spec.id!r} is marked paid; enable allow_paid explicitly to use it.")
    if spec.provider == "tinker":
        raise NotImplementedError("Use Distillfall goose_eval.goose03_cache_queue for Tinker SamplingClient runs.")

    clean_msgs = scrub_and_screen_messages(messages, strict_block=bool(spec.non_zdr or spec.provider == "prime"))
    headers = {"Content-Type": "application/json"}
    key = _read_key_secret(spec)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload: dict[str, Any] = {
        "model": spec.model_id,
        "messages": clean_msgs,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    if spec.provider == "prime":
        payload["reasoning_effort"] = reasoning_effort

    r = requests.post(f"{spec.base_url}/chat/completions", headers=headers, json=payload, timeout=timeout_s)
    if r.status_code != 200:
        raise RuntimeError(f"{spec.id} HTTP {r.status_code}: {r.text[:240]}")
    return r.json()
