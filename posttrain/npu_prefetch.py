"""Independent background Dexy's NPU prefetch worker with bounded queue.

Policy (from Distillfall @ de667cca PG-RWS-03):
  Local AMD Ryzen AI XDNA2 NPU (`nanbeige-4.2-3b-npu` at ~45-50s/call) missed every
  live 4s foreground retrieval deadline. Therefore this worker runs strictly as an
  asynchronous background training-data / minimal-repair generator filling a bounded
  prefetch queue. The RTX 5080 learner polls `pop_ready_nowait()` ONLY between steps
  and NEVER waits mid-step.

Uses `Dexy-s-NPU-Runners @ 78d76835aff7d357a2640a87bd9b264780913ec8` (`0 MiB` GPU VRAM,
`< 1` host CPU core). Measures real dispatch latency, valid (verifier-passing) examples
per hour, and host process RAM RSS (via Windows `GetProcessMemoryInfo` / `psutil` /
`resource` fallback so RSS is never silently reported as 0.0 MB on Windows).
"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .pgrws_adapter import AcpGateClient
from .repair_queue import (
    MinimalRepairQueue,
    RepairLedgerPaths,
    SplitGuard,
    _utc_now,
    append_jsonl,
    read_jsonl,
    verify_and_record_repair,
)

DEXYS_COMMIT = "78d76835aff7d357a2640a87bd9b264780913ec8"
DEFAULT_DEXYS_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch\Dexy-s-NPU-Runners")
DEFAULT_FLM_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bonsai-npu-runner\flm-bin\extracted")
DEFAULT_MODELS_DIR = Path(r"D:\bonsai-npu-models")


def measure_process_rss_mib(pid: int | None = None) -> float | None:
    """Accurately measure process RSS in MiB across Windows & POSIX (returns None if unreadable)."""
    try:
        import psutil  # type: ignore
        proc = psutil.Process(pid or os.getpid())
        return round(proc.memory_info().rss / (1024.0 ** 2), 2)
    except Exception:
        pass

    if os.name == "nt":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010
            target_pid = pid or os.getpid()
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, target_pid)
            if h:
                try:
                    pmc = PROCESS_MEMORY_COUNTERS_EX()
                    pmc.cb = ctypes.sizeof(pmc)
                    if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                        return round(pmc.WorkingSetSize / (1024.0 ** 2), 2)
                finally:
                    k32.CloseHandle(h)
        except Exception:
            pass
    else:
        try:
            with open(f"/proc/{pid or os.getpid()}/statm", "r", encoding="utf-8") as fh:
                rss_pages = int(fh.read().split()[1])
            return round(rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 ** 2), 2)
        except Exception:
            pass
    return None


def call_openai_npu_endpoint(
    base_url: str,
    prompt: str,
    *,
    model: str = "nanbeige-4.2-3b-npu",
    max_tokens: int = 128,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Send one repair prompt to a local Dexy's `npu_deli.openai_server` endpoint."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    usage = data.get("usage") or {}
    return {
        "text": str(msg.get("content", "")),
        "prompt_tokens": int(usage.get("prompt_tokens", max(1, len(prompt) // 4))),
        "completion_tokens": int(usage.get("completion_tokens", max(1, len(str(msg.get("content", ""))) // 4))),
        "latency_s": round(dt, 3),
        "reported_model": str(data.get("model", model)),
    }


def detect_npu_hardware() -> dict[str, Any]:
    """Read-only probe of AMD Ryzen AI XDNA2 device presence and local Dexy assets."""
    info: dict[str, Any] = {
        "dexys_commit": DEXYS_COMMIT,
        "dexys_checkout_exists": DEFAULT_DEXYS_ROOT.is_dir(),
        "flm_dir_exists": DEFAULT_FLM_DIR.is_dir(),
        "models_dir_exists": DEFAULT_MODELS_DIR.is_dir(),
        "models_present": [],
        "device_status": "unknown",
    }
    if DEFAULT_MODELS_DIR.is_dir():
        info["models_present"] = sorted(p.name for p in DEFAULT_MODELS_DIR.iterdir() if p.is_dir())
    if os.name == "nt":
        try:
            out = subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    "Get-PnpDevice -FriendlyName '*NPU Compute*' -ErrorAction SilentlyContinue | "
                    "Select-Object -First 1 -Property Status,FriendlyName | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            txt = (out.stdout or "").strip()
            if txt.startswith("{"):
                parsed = json.loads(txt)
                info["device_status"] = str(parsed.get("Status", "unknown"))
                info["friendly_name"] = str(parsed.get("FriendlyName", ""))
        except Exception as exc:
            info["device_probe_error"] = str(exc)[:200]
    return info


@dataclass
class PrefetchStats:
    dispatched: int = 0
    admitted: int = 0
    rejected: int = 0
    errors: int = 0
    learner_hits: int = 0
    learner_misses: int = 0
    total_dispatch_s: float = 0.0
    total_wall_s: float = 0.0
    peak_queue_depth: int = 0
    host_rss_mib_start: float | None = None
    host_rss_mib_peak: float | None = None
    worker_pid_rss_mib: float | None = None
    backpressure_waits: int = 0

    def to_receipt(self, *, backend_id: str, real_npu_dispatch: bool, gpu_vram_mib: int = 0) -> dict[str, Any]:
        wall_h = self.total_wall_s / 3600.0 if self.total_wall_s > 0 else 0.0
        disp_h = self.total_dispatch_s / 3600.0 if self.total_dispatch_s > 0 else 0.0
        return {
            "schema": "distillfall.npu_prefetch.receipt.v1",
            "captured_utc": _utc_now(),
            "dexys_commit": DEXYS_COMMIT,
            "backend_id": backend_id,
            "real_npu_dispatch": bool(real_npu_dispatch),
            "gpu_vram_mib": int(gpu_vram_mib),
            "live_retrieval_role": "EXCLUDED_MISSED_PG_RWS_03_4S_DEADLINES",
            "background_role": "BOUNDED_REPAIR_PREFETCH_QUEUE",
            "dispatched": self.dispatched,
            "admitted_verified": self.admitted,
            "rejected": self.rejected,
            "errors": self.errors,
            "learner_hits": self.learner_hits,
            "learner_misses": self.learner_misses,
            "backpressure_waits": self.backpressure_waits,
            "peak_queue_depth": self.peak_queue_depth,
            "total_dispatch_s": round(self.total_dispatch_s, 3),
            "total_wall_s": round(self.total_wall_s, 3),
            "mean_call_s": round(self.total_dispatch_s / max(1, self.dispatched), 3),
            "raw_examples_per_hour": round(self.dispatched / disp_h, 2) if disp_h > 0 else 0.0,
            "valid_examples_per_hour": round(self.admitted / wall_h, 2) if wall_h > 0 else 0.0,
            "host_rss_mib_start": self.host_rss_mib_start,
            "host_rss_mib_peak": self.host_rss_mib_peak,
            "worker_pid_rss_mib": self.worker_pid_rss_mib,
        }


class BoundedPrefetchWorker:
    """Background producer filling a bounded queue so the GPU learner NEVER blocks mid-step."""

    def __init__(
        self,
        repair_queue: MinimalRepairQueue,
        ledger: RepairLedgerPaths,
        call_fn: Callable[[str], Mapping[str, Any]],
        *,
        backend_id: str,
        max_queue_depth: int = 16,
        split_guard: SplitGuard | None = None,
        goblin_bin: Path | None = None,
        worker_pid: int | None = None,
        real_npu_dispatch: bool = False,
        gpu_vram_mib: int = 0,
    ) -> None:
        self.repair_queue = repair_queue
        self.ledger = ledger
        self.call_fn = call_fn
        self.backend_id = backend_id
        self.max_queue_depth = max(1, int(max_queue_depth))
        self.split_guard = split_guard
        self.goblin_bin = goblin_bin
        self.worker_pid = worker_pid
        self.real_npu_dispatch = real_npu_dispatch
        self.gpu_vram_mib = gpu_vram_mib

        self.ready: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=self.max_queue_depth)
        self.stats = PrefetchStats()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._t0 = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._t0 = time.perf_counter()
        self.stats.host_rss_mib_start = measure_process_rss_mib()
        self.stats.host_rss_mib_peak = self.stats.host_rss_mib_start
        if self.worker_pid is not None:
            self.stats.worker_pid_rss_mib = measure_process_rss_mib(self.worker_pid)
        self._thread = threading.Thread(target=self._loop, name="distillfall-npu-prefetch", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 10.0) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        self.stats.total_wall_s = max(0.0, time.perf_counter() - self._t0) if self._t0 > 0 else 0.0
        return self.stats.to_receipt(
            backend_id=self.backend_id,
            real_npu_dispatch=self.real_npu_dispatch,
            gpu_vram_mib=self.gpu_vram_mib,
        )

    def pop_ready_nowait(self) -> dict[str, Any] | None:
        """Non-blocking learner poll (call ONLY between optimizer steps; NEVER waits mid-step!)."""
        try:
            item = self.ready.get_nowait()
            with self._lock:
                self.stats.learner_hits += 1
            return item
        except queue.Empty:
            with self._lock:
                self.stats.learner_misses += 1
            return None

    def _update_rss(self) -> None:
        cur = measure_process_rss_mib()
        if cur is not None:
            with self._lock:
                if self.stats.host_rss_mib_peak is None or cur > self.stats.host_rss_mib_peak:
                    self.stats.host_rss_mib_peak = cur
        if self.worker_pid is not None:
            wr = measure_process_rss_mib(self.worker_pid)
            if wr is not None:
                with self._lock:
                    self.stats.worker_pid_rss_mib = wr

    def _loop(self) -> None:
        acp: AcpGateClient | None = None
        session_id: str | None = None
        try:
            if self.goblin_bin is not None and self.goblin_bin.is_file():
                self.ledger.root.mkdir(parents=True, exist_ok=True)
                acp = AcpGateClient(self.goblin_bin, (self.ledger.root / "npu_prefetch_acp_audit.jsonl").resolve())
                session_id = acp.request("session/new", {"cwd": str(self.ledger.root.resolve())})["result"]["sessionId"]

            while not self._stop.is_set() and len(self.repair_queue) > 0:
                # Bounded queue backpressure (worker waits; GPU learner NEVER waits!).
                while self.ready.full() and not self._stop.is_set():
                    with self._lock:
                        self.stats.backpressure_waits += 1
                    time.sleep(0.05)
                if self._stop.is_set():
                    break

                item = self.repair_queue.pop()
                prompt = str(item.payload["prompt"])
                try:
                    t_c = time.perf_counter()
                    resp = self.call_fn(prompt)
                    lat = float(resp.get("latency_s", time.perf_counter() - t_c))
                except Exception as exc:
                    with self._lock:
                        self.stats.errors += 1
                    append_jsonl(self.ledger.rejected_repairs, {
                        "schema": "distillfall.repair.rejected.v1",
                        "ts_utc": _utc_now(),
                        "failure_id": item.failure_id,
                        "root_id": item.root_id,
                        "repair_stage": "teacher_minimal_repair",
                        "reason": f"backend_error:{type(exc).__name__}",
                    })
                    self.repair_queue.record_judgment(item, accepted=False, feedback=str(exc)[:120])
                    continue

                self._update_rss()
                with self._lock:
                    self.stats.dispatched += 1
                    self.stats.total_dispatch_s += lat

                rec = verify_and_record_repair(
                    self.ledger,
                    failure_id=item.failure_id,
                    ep=item.payload["ep"],
                    failed_raw=item.payload["failed_raw"],
                    failure_category=item.payload["failure_category"],
                    compacted_summary=item.payload["compacted_summary"],
                    snapshot_revision=1,
                    proposal_raw=str(resp.get("text", "")),
                    repair_stage="teacher_minimal_repair",
                    backend_id=self.backend_id,
                    backend_meta={
                        "gpu_vram_mib": self.gpu_vram_mib,
                        "host_rss_mib": self.stats.worker_pid_rss_mib or self.stats.host_rss_mib_peak,
                        "latency_s": round(lat, 3),
                        "source_pin": DEXYS_COMMIT if self.real_npu_dispatch else "synthetic_test_backend",
                    },
                    prompt_tokens=int(resp.get("prompt_tokens", 0)),
                    completion_tokens=int(resp.get("completion_tokens", 0)),
                    split_guard=self.split_guard,
                    acp_client=acp,
                    session_id=session_id,
                )
                self.repair_queue.record_judgment(item, accepted=rec["admitted"], feedback=rec["reject_reason"])
                if rec["admitted"]:
                    with self._lock:
                        self.stats.admitted += 1
                    rows = read_jsonl(self.ledger.admitted_repairs)
                    if rows:
                        try:
                            self.ready.put_nowait(rows[-1])
                            with self._lock:
                                self.stats.peak_queue_depth = max(self.stats.peak_queue_depth, self.ready.qsize())
                        except queue.Full:
                            pass
                else:
                    with self._lock:
                        self.stats.rejected += 1
        finally:
            if acp is not None:
                try:
                    if session_id is not None:
                        acp.request("session/close", {"sessionId": session_id})
                finally:
                    acp.close()
            self._update_rss()
            with self._lock:
                self.stats.total_wall_s = max(0.0, time.perf_counter() - self._t0) if self._t0 > 0 else 0.0
