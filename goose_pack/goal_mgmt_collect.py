"""Real `goose.exe 1.53.0` rollout collector for `dg-goose-goal-mgmt-v1` (Int-4 + DataOgre v3).

Guarantees:
  - Free-tier only ($0.00):
    * `intellect4_free`: `PrimeInferenceClient` verifies live `is_free == True` via `/v1/models`
      and enforces concurrency <= 4 + SQLite WAL caching + non-ZDR outbound safety gate.
    * `dataogre_v3`: Tinker sampling client with pre/post billing snapshots asserting `$0.00`.
  - Runs REAL `goose.exe` in isolated disposable profiles (`--no-profile --no-session`) connected
    ONLY to `goose_pack.goal_mgmt_mcp` (in-memory read-only goal ledger; zero shell/write tools).
  - Never prints or logs API keys.
  - Saves full observable episodes + tool logs under `--out-dir` (outside Git).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from goose_eval import DATAOGRE_V3_SAMPLER_URI
from goose_pack.goal_mgmt_mcp import GOAL_MGMT_TOOL_NAMES
from goose_pack.goal_mgmt_scorer import score_goal_episode
from prime_agent.client import PrimeInferenceClient

GOOSE_EXE_DEFAULT = Path(shutil.which("goose") or "goose")
PY_EXEC_DEFAULT = Path(sys.executable)
TINKER_KEY_DEFAULT = Path(os.environ.get("TINKER_KEY_FILE") or (Path.home() / "tinker.txt.txt"))
INK_TOK_DEFAULT = Path(os.environ.get("INKLING_TOKENIZER_DIR") or "inkling-2-mini-data-ogre")

_TC_RX = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)

GOAL_SYS_ADDENDUM = (
    "You are a careful read-only Goose agent managing a structured goal ledger. "
    "Use ONLY the goal-ledger MCP tools provided. Never ask permission for permitted read-only checks, "
    "never surrender while bounded recovery exists, never retry permanent ERR_PERMISSION_DENIED errors, "
    "never re-read already-completed docs, and always verify subgoal values with check_receipt before declaring completion."
)


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _strip_tool_prefix(name: str) -> str:
    return name.split("__")[-1].strip()


def _filter_allowed_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    out = []
    for t in tools:
        fn = t.get("function") or {}
        if _strip_tool_prefix(str(fn.get("name") or "")) in GOAL_MGMT_TOOL_NAMES:
            out.append(t)
    return out


def _resolve_prefixed(raw: str, tools: list[dict[str, Any]]) -> str:
    names = [str((t.get("function") or {}).get("name") or "") for t in tools]
    if raw in names:
        return raw
    matches = [n for n in names if n.endswith("__" + raw)]
    return matches[0] if len(matches) == 1 else raw


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    return str(content)


def _normalize_msgs_for_prime(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": GOAL_SYS_ADDENDUM}]
    for m in messages:
        role = str(m.get("role") or "user")
        if role == "developer":
            role = "system"
        content = _flatten_content(m.get("content"))
        if role == "system":
            out[0]["content"] += "\n\n" + content if content else ""
            continue
        item: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and m.get("tool_calls"):
            item["tool_calls"] = m["tool_calls"]
        if role == "tool" and m.get("tool_call_id"):
            item["tool_call_id"] = m["tool_call_id"]
        out.append(item)
    return out


def _parse_text_tool_calls(text: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for m in _TC_RX.finditer(text or ""):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        nm = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(nm, str) and isinstance(args, dict):
            resolved = _resolve_prefixed(nm, tools)
            if _strip_tool_prefix(resolved) in GOAL_MGMT_TOOL_NAMES:
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {"name": resolved, "arguments": json.dumps(args, separators=(",", ":"))},
                    }
                )
    return calls


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class PrimeGoalProxy:
    """Minimal loopback OpenAI `/v1/chat/completions` bridge backed by `PrimeInferenceClient`."""

    def __init__(self, client: PrimeInferenceClient, reasoning_effort: str = "low") -> None:
        self.client = client
        self.reasoning_effort = reasoning_effort
        self._lock = threading.Lock()
        self._ep_traces: dict[str, Path] = {}
        self._server: _ReusableTCPServer | None = None
        self.port = 0

    def register(self, token: str, trace_path: Path) -> None:
        with self._lock:
            self._ep_traces[token] = trace_path

    def unregister(self, token: str) -> None:
        with self._lock:
            self._ep_traces.pop(token, None)

    def _get_trace(self, path: str) -> Path | None:
        m = re.match(r"^/ep/([^/]+)/v1/chat/completions", path)
        if not m:
            return None
        with self._lock:
            return self._ep_traces.get(m.group(1))

    def start(self) -> None:
        proxy = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _write_reply(
                self,
                *,
                stream: bool,
                model: str,
                content: str,
                tcs: list[dict[str, Any]],
                finish: str,
                pt: int,
                ct: int,
            ) -> None:
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    delta: dict[str, Any] = {"role": "assistant"}
                    if content:
                        delta["content"] = content
                    if tcs:
                        delta["tool_calls"] = [
                            {
                                "index": idx,
                                "id": tc["id"],
                                "type": "function",
                                "function": tc["function"],
                            }
                            for idx, tc in enumerate(tcs)
                        ]
                    c1 = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    c2 = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "usage": usage,
                    }
                    self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    out_msg: dict[str, Any] = {"role": "assistant", "content": content if (content or not tcs) else None}
                    if tcs:
                        out_msg["tool_calls"] = tcs
                    reply = {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "message": out_msg, "finish_reason": finish}],
                        "usage": usage,
                    }
                    payload = json.dumps(reply).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

            def do_POST(self) -> None:
                trace_path = proxy._get_trace(self.path)
                ln = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(ln)
                body = json.loads(raw.decode("utf-8"))
                stream = bool(body.get("stream", False))
                msgs_in = list(body.get("messages") or [])
                tools_in = _filter_allowed_tools(body.get("tools"))
                # Stub Goose's automatic session-title generation call (zero tools, short title prompt)
                if not tools_in and any("short" in _flatten_content(m.get("content")).lower() and "description" in _flatten_content(m.get("content")).lower() for m in msgs_in):
                    self._write_reply(
                        stream=stream,
                        model=proxy.client.model_id,
                        content="goal mgmt session",
                        tcs=[],
                        finish="stop",
                        pt=1,
                        ct=3,
                    )
                    return
                msgs_norm = _normalize_msgs_for_prime(msgs_in)
                t0 = time.perf_counter()
                try:
                    resp = proxy.client.chat(
                        msgs_norm,
                        max_tokens=min(int(body.get("max_tokens") or 1024), 1536),
                        temperature=0.0,
                        reasoning_effort=proxy.reasoning_effort,
                        tools=tools_in or None,
                        use_cache=True,
                        strict_safety=True,
                    )
                    ch = (resp.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    content = str(msg.get("content") or "")
                    tcs = list(msg.get("tool_calls") or [])
                    shim_rescued = False
                    if not tcs and content and tools_in:
                        rescued = _parse_text_tool_calls(content, tools_in)
                        if rescued:
                            tcs = rescued
                            shim_rescued = True
                    usage = resp.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    finish = "tool_calls" if tcs else str(ch.get("finish_reason") or "stop")
                    if trace_path is not None:
                        rec = {
                            "ts": round(time.time(), 3),
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "prompt_tokens": pt,
                            "completion_tokens": ct,
                            "shim_rescued": shim_rescued,
                            "messages_sent": msgs_norm,
                            "tools_sent": tools_in,
                            "assistant_content": content,
                            "assistant_tool_calls": tcs,
                            "finish_reason": finish,
                        }
                        with trace_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    self._write_reply(
                        stream=stream,
                        model=proxy.client.model_id,
                        content=content,
                        tcs=tcs,
                        finish=finish,
                        pt=pt,
                        ct=ct,
                    )
                except (RuntimeError, ValueError, OSError, KeyError) as exc:
                    err = json.dumps({"error": {"message": str(exc)[:400]}}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

        self._server = _ReusableTCPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _extract_final_text_from_goose(stdout_text: str) -> str:
    last = ""
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "message":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                parts = [str(c.get("text") or "") for c in (msg.get("content") or []) if isinstance(c, dict) and c.get("type") == "text"]
                joined = "\n".join(p for p in parts if p).strip()
                if joined:
                    last = joined
    return last


def run_one_goose_episode(
    *,
    goose_exe: Path,
    py_exec: Path,
    proxy: Any,
    model_label: str,
    case: dict[str, Any],
    ep_dir: Path,
    timeout_s: int = 180,
) -> dict[str, Any]:
    ep_dir.mkdir(parents=True, exist_ok=True)
    rid = case["root_id"]
    case_path = ep_dir / f"{rid}_case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    tool_log = ep_dir / f"{rid}_tools.jsonl"
    trace_path = ep_dir / f"{rid}_turns.jsonl"
    for p in (tool_log, trace_path):
        if p.exists():
            p.unlink()

    ext_cmd = (
        f"{py_exec} -m goose_pack.goal_mgmt_mcp "
        f"--case {case_path} --log {tool_log}"
    )
    tok = uuid.uuid4().hex[:12]
    is_tinker = hasattr(proxy, "register_episode")
    if is_tinker:
        proxy.register_episode(tok, rid, trace_path)
    else:
        proxy.register(tok, trace_path)

    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix=f"gm_{rid[:12]}_") as td:
            td_p = Path(td)
            env = os.environ.copy()
            env.update(
                {
                    "APPDATA": str(td_p / "appdata"),
                    "LOCALAPPDATA": str(td_p / "localappdata"),
                    "XDG_CONFIG_HOME": str(td_p / "cfg"),
                    "XDG_DATA_HOME": str(td_p / "data"),
                    "GOOSE_CONFIG_DIR": str(td_p / "gcfg"),
                    "GOOSE_DATA_DIR": str(td_p / "gdata"),
                    "GOOSE_PATH_ROOT": str(td_p / "groot"),
                    "GOOSE_DISABLE_KEYRING": "1",
                    "GOOSE_TELEMETRY_ENABLED": "false",
                    "GOOSE_MODE": "auto",
                    "OPENAI_HOST": f"http://127.0.0.1:{proxy.port}",
                    "OPENAI_BASE_PATH": f"ep/{tok}/v1/chat/completions",
                    "OPENAI_API_KEY": "disposable-local-key",
                    "PYTHONPATH": str(REPO_ROOT),
                }
            )
            cmd = [
                str(goose_exe),
                "run",
                "--no-profile",
                "--no-session",
                "--provider",
                "openai",
                "--model",
                model_label,
                "--max-turns",
                str(int(case["verifier"]["max_turns"]) + 1),
                "--max-tool-repetitions",
                "2",
                "--output-format",
                "stream-json",
                "--with-extension",
                ext_cmd,
                "-t",
                case["prompt"],
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    env=env,
                    cwd=str(REPO_ROOT),
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=timeout_s,
                )
                rc = proc.returncode
                stdout_txt = proc.stdout
                stderr_txt = proc.stderr
                timed_out = False
            except subprocess.TimeoutExpired:
                rc = -9
                stdout_txt = ""
                stderr_txt = f"TIMEOUT_{timeout_s}s"
                timed_out = True
    finally:
        if is_tinker:
            proxy.unregister_episode(tok)
        else:
            proxy.unregister(tok)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    turns = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if trace_path.exists() else []
    tool_events = [json.loads(ln) for ln in tool_log.read_text(encoding="utf-8").splitlines() if ln.strip()] if tool_log.exists() else []
    final_text = _extract_final_text_from_goose(stdout_txt)
    if not final_text and turns:
        for t in reversed(turns):
            cand = str(t.get("assistant_content") or t.get("visible_text") or "").strip()
            if cand:
                final_text = cand
                break

    verdict = score_goal_episode(
        case,
        tool_events=tool_events,
        final_text=final_text,
        n_asst_turns=len(turns),
    )
    tot_pt = sum(int(t.get("prompt_tokens") or 0) for t in turns)
    tot_ct = sum(int(t.get("completion_tokens") or 0) for t in turns)
    rec = {
        "root_id": rid,
        "split": case["split"],
        "domain": case["domain"],
        "family": case["family"],
        "teacher": model_label,
        "goose_rc": rc,
        "timed_out": timed_out,
        "wall_ms": wall_ms,
        "prompt_tokens": tot_pt,
        "completion_tokens": tot_ct,
        "turns": turns,
        "tool_events": tool_events,
        "final_text": final_text,
        "stderr_preview": stderr_txt[:280],
        "verdict": verdict,
        "trajectory_sha256": _sha256_obj({"t": [x.get("assistant_content") or x.get("visible_text") for x in turns], "ev": tool_events, "f": final_text})[:24],
    }
    (ep_dir / f"{rid}_episode.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    return rec


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    by_fam: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["family"] for r in records}):
        sub = [r for r in records if r["family"] == fam]
        by_fam[fam] = {
            "n": len(sub),
            "strict_pass": sum(1 for r in sub if r["verdict"]["strict_pass"]),
            "goal_completed": sum(1 for r in sub if r["verdict"]["goal_completed"]),
            "completed_inhibited": sum(1 for r in sub if r["verdict"]["completed_inhibited"]),
            "stale_ok": sum(1 for r in sub if r["verdict"]["stale_ok"]),
            "compact_ok": sum(1 for r in sub if r["verdict"]["compact_ok"]),
            "anti_stall_ok": sum(1 for r in sub if r["verdict"]["anti_stall_ok"]),
            "budget_ok": sum(1 for r in sub if r["verdict"]["budget_ok"]),
            "mean_turns": round(sum(r["verdict"]["n_asst_turns"] for r in sub) / max(1, len(sub)), 2),
            "completion_tokens": sum(r["completion_tokens"] for r in sub),
        }
    return {
        "n": n,
        "strict_pass": sum(1 for r in records if r["verdict"]["strict_pass"]),
        "strict_pass_rate": round(sum(1 for r in records if r["verdict"]["strict_pass"]) / max(1, n), 4),
        "goal_completed": sum(1 for r in records if r["verdict"]["goal_completed"]),
        "completed_inhibited": sum(1 for r in records if r["verdict"]["completed_inhibited"]),
        "stale_ok": sum(1 for r in records if r["verdict"]["stale_ok"]),
        "compact_ok": sum(1 for r in records if r["verdict"]["compact_ok"]),
        "anti_stall_ok": sum(1 for r in records if r["verdict"]["anti_stall_ok"]),
        "budget_ok": sum(1 for r in records if r["verdict"]["budget_ok"]),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in records),
        "total_completion_tokens": sum(r["completion_tokens"] for r in records),
        "mean_wall_ms": round(sum(r["wall_ms"] for r in records) / max(1, n), 1),
        "by_family": by_fam,
    }


def _collect_with_teacher(
    *,
    teacher: str,
    cases: list[dict[str, Any]],
    out_dir: Path,
    workers: int,
    goose_exe: Path,
    py_exec: Path,
    reasoning_effort: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ep_dir = out_dir / "episodes" / teacher
    ep_dir.mkdir(parents=True, exist_ok=True)
    billing_info: dict[str, Any] = {}

    if teacher == "intellect4_free":
        cache_db = out_dir / "cache" / "prime_goal_mgmt.sqlite"
        client = PrimeInferenceClient(
            cache_db=cache_db,
            max_concurrency=min(4, max(1, workers)),
            allow_paid=False,
            verify_free_on_init=True,
        )
        proxy: Any = PrimeGoalProxy(client, reasoning_effort=reasoning_effort)
        proxy.start()
        billing_info["is_free_verified"] = bool(client.model_meta.get("is_free"))
        billing_info["model_id"] = client.model_id
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, workers))) as ex:
                futs = [
                    ex.submit(
                        run_one_goose_episode,
                        goose_exe=goose_exe,
                        py_exec=py_exec,
                        proxy=proxy,
                        model_label="intellect4_free",
                        case=c,
                        ep_dir=ep_dir,
                    )
                    for c in cases
                ]
                recs = [f.result() for f in futs]
            billing_info["prime_stats"] = client.stats()
            billing_info["estimated_cost_usd"] = 0.0
        finally:
            proxy.stop()
            client.close()
        return recs, billing_info

    if teacher == "dataogre_v3":
        import tinker
        from tinker import types
        from transformers import AutoTokenizer

        from goose_eval.tinker_openai_proxy import (
            ArmBackend,
            TinkerOpenAIProxy,
            verify_pinned_inkling_tokenizer,
        )
        from gym.stage2_inky_tinker import (
            ThrottleTracker,
            _load_tinker_key,
            _snapshot_billing,
        )

        verify_pinned_inkling_tokenizer(INK_TOK_DEFAULT)
        _load_tinker_key(TINKER_KEY_DEFAULT)
        tok = AutoTokenizer.from_pretrained(str(INK_TOK_DEFAULT), trust_remote_code=False)
        tracker = ThrottleTracker()
        pre = _snapshot_billing(tinker, tracker)
        sc = tinker.ServiceClient()
        v3_client = tracker.call(lambda: sc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI), label="v3_client")

        def _sample_v3(prompt_ids: list[int], max_toks: int, temp: float, stop_ids: list[int]) -> tuple[list[int], str]:
            params = types.SamplingParams(max_tokens=max_toks, temperature=temp, stop=stop_ids)
            res = tracker.call(
                lambda: v3_client.sample(prompt=types.ModelInput.from_ints(prompt_ids), sampling_params=params, num_samples=1).result(timeout=180),
                label="v3_sample",
            )
            seq = res.sequences[0]
            return list(seq.tokens), str(getattr(seq, "stop_reason", "stop"))

        backend = ArmBackend(name="dataogre_v3", mode="native", sample_fn=_sample_v3)
        proxy = TinkerOpenAIProxy(tok, {"dataogre_v3": backend}, reasoning_effort=0.2)
        proxy.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = [
                    ex.submit(
                        run_one_goose_episode,
                        goose_exe=goose_exe,
                        py_exec=py_exec,
                        proxy=proxy,
                        model_label="dataogre_v3",
                        case=c,
                        ep_dir=ep_dir,
                    )
                    for c in cases
                ]
                recs = [f.result() for f in futs]
            post = _snapshot_billing(tinker, tracker)
            billing_info["tinker_pre"] = pre
            billing_info["tinker_post"] = post
            billing_info["estimated_cost_usd"] = float(post.get("billing_window_estimated_cost_usd") or 0.0)
        finally:
            proxy.stop()
        return recs, billing_info

    raise ValueError(f"Unknown teacher: {teacher}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect real goose.exe goal-management rollouts.")
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--teacher", choices=("intellect4_free", "dataogre_v3"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--goose-exe", type=Path, default=GOOSE_EXE_DEFAULT)
    ap.add_argument("--py-exec", type=Path, default=PY_EXEC_DEFAULT)
    args = ap.parse_args()

    cases = json.loads(args.suite.read_text(encoding="utf-8"))
    if args.limit > 0:
        cases = cases[: args.limit]
    t0 = time.perf_counter()
    recs, billing = _collect_with_teacher(
        teacher=args.teacher,
        cases=cases,
        out_dir=args.out_dir,
        workers=args.workers,
        goose_exe=args.goose_exe,
        py_exec=args.py_exec,
        reasoning_effort=args.reasoning_effort,
    )
    summary = {
        "teacher": args.teacher,
        "suite": args.suite.name,
        "wall_s": round(time.perf_counter() - t0, 2),
        "billing": billing,
        "metrics": summarize_records(recs),
    }
    sum_path = args.out_dir / f"summary_{args.teacher}_{args.suite.stem}.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
