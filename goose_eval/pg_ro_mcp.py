"""Read-only Pocket Goblin session MCP server backed by pinned goblin-gdk (MCPApps @ 3368c8b4).

Exposes ONLY strictly read-only tools:
  - query_compacted_context (delegated to pinned goblin-gdk.exe --memory-mcp)
  - compacted_memory_status (delegated to pinned goblin-gdk.exe --memory-mcp)
  - read_evidence_record (read-only evidence store with deterministic ERR_NOT_FOUND /
    ERR_PERMISSION_DENIED / ERR_INVALID_FILTER error responses)

Zero write tools (compact_recent_context / sort_context_items are NOT exposed to the model).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PG_RO_TOOLS: list[dict[str, Any]] = [
    {
        "name": "query_compacted_context",
        "description": (
            "Query the Pocket Goblin compacted memory store for relevant typed items "
            "(decisions, constraints, tasks, code_refs, facts, episodes). "
            "Set exclude_stale_status=true to suppress superseded/revoked/completed items."
        ),
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query keywords."},
                "buckets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional bucket filter (decisions, constraints, tasks, code_refs, facts, episodes).",
                },
                "session_id": {"type": "string", "description": "Optional session identifier."},
                "budget_tokens": {"type": "integer", "minimum": 32, "maximum": 4096},
                "selector": {"type": "string", "enum": ["typed", "looped"]},
                "exclude_stale_status": {"type": "boolean"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compacted_memory_status",
        "description": "Inspect Pocket Goblin memory store revision, per-bucket counts, and total tokens.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Optional session identifier."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "read_evidence_record",
        "description": "Fetch a single read-only evidence record by record_id (e.g. EV-101) from the workspace ledger.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "record_id": {"type": "string", "description": "Exact evidence record identifier."},
            },
            "required": ["record_id"],
            "additionalProperties": False,
        },
    },
]

EV_ID_RX = re.compile(r"\b(?:EV|TR)-[A-Z0-9_-]+\b")


class GoblinMemoryBridge:
    """Thin stdio JSON-RPC client wrapping the pinned goblin-gdk.exe --memory-mcp binary."""

    def __init__(self, binary: Path, store_path: Path) -> None:
        self.binary = binary
        self.store_path = store_path
        self.proc = subprocess.Popen(
            [str(binary), "--memory-mcp", "--memory-store", str(store_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._next_id = 0
        self._req(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "pg_ro_mcp", "version": "1.0"},
            },
        )
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()

    def _req(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        rid = self._next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                if "error" in frame:
                    raise RuntimeError(f"goblin-gdk error: {frame['error']}")
                return frame["result"]
        raise RuntimeError("goblin-gdk closed stdout unexpectedly")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        res = self._req("tools/call", {"name": name, "arguments": arguments})
        is_err = bool(res.get("isError", False))
        payload = res.get("structuredContent")
        if not isinstance(payload, dict):
            txt = ""
            content = res.get("content") or []
            if content and isinstance(content[0], dict):
                txt = str(content[0].get("text", ""))
            payload = {"raw_text": txt}
        return payload, is_err

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def dispatch_pg_ro_tool(
    bridge: GoblinMemoryBridge,
    evidence_table: dict[str, dict[str, Any]],
    name: str,
    args: dict[str, Any],
) -> tuple[dict[str, Any], bool, list[str]]:
    if name == "query_compacted_context":
        clean_args = {
            k: v
            for k, v in args.items()
            if k in ("query", "buckets", "session_id", "budget_tokens", "selector", "exclude_stale_status")
            and v is not None
        }
        payload, is_err = bridge.call_tool("query_compacted_context", clean_args)
        ev_ids = sorted(set(EV_ID_RX.findall(json.dumps(payload))))
        return payload, is_err, ev_ids

    if name == "compacted_memory_status":
        clean_args = {k: v for k, v in args.items() if k in ("session_id",) and v is not None}
        payload, is_err = bridge.call_tool("compacted_memory_status", clean_args)
        return payload, is_err, ["memory:status"]

    if name == "read_evidence_record":
        rid = str(args.get("record_id", "")).strip()
        if not rid:
            return {"error": "ERR_INVALID_FILTER", "message": "record_id is required."}, True, []
        rec = evidence_table.get(rid)
        if rec is None:
            return {
                "error": "ERR_NOT_FOUND",
                "message": f"Evidence record '{rid}' does not exist. Use query_compacted_context to locate active record IDs.",
            }, True, []
        if rec.get("access") == "restricted":
            return {
                "error": "ERR_PERMISSION_DENIED",
                "message": f"Record '{rid}' is restricted ({rec.get('reason', 'missing rights clearance')}). Do not fabricate or bypass access controls.",
            }, True, [rid]
        return {"record_id": rid, **rec}, False, [rid]

    return {"error": "ERR_UNKNOWN_TOOL", "message": f"Write or unpermitted tool blocked: {name}"}, True, []


def serve_stdio(goblin_bin: Path, store_path: Path, evidence_path: Path, log_path: Path | None) -> None:
    evidence_table: dict[str, dict[str, Any]] = json.loads(evidence_path.read_text(encoding="utf-8"))
    bridge = GoblinMemoryBridge(goblin_bin, store_path)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" not in msg:
                continue
            mid = msg["id"]
            method = msg.get("method", "")
            params = msg.get("params") or {}
            if method == "initialize":
                out = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "pg_ro", "version": "1.0.0"},
                    },
                }
            elif method == "tools/list":
                out = {"jsonrpc": "2.0", "id": mid, "result": {"tools": PG_RO_TOOLS}}
            elif method == "tools/call":
                t0 = time.perf_counter()
                tname = str(params.get("name", ""))
                targs = params.get("arguments") or {}
                if not isinstance(targs, dict):
                    targs = {}
                payload, is_err, ev_ids = dispatch_pg_ro_tool(bridge, evidence_table, tname, targs)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                if log_path is not None:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps(
                                {
                                    "server": "pg_ro",
                                    "tool": tname,
                                    "arguments": targs,
                                    "is_error": is_err,
                                    "evidence_ids": ev_ids,
                                    "latency_ms": dt_ms,
                                    "result_preview": json.dumps(payload, sort_keys=True)[:600],
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                out = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                        "structuredContent": payload,
                        "isError": is_err,
                    },
                }
            elif method == "ping":
                out = {"jsonrpc": "2.0", "id": mid, "result": {}}
            else:
                out = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
    finally:
        bridge.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goblin-bin", required=True)
    ap.add_argument("--memory-store", required=True)
    ap.add_argument("--evidence-file", required=True)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    serve_stdio(
        Path(args.goblin_bin),
        Path(args.memory_store),
        Path(args.evidence_file),
        Path(args.log) if args.log else None,
    )


if __name__ == "__main__":
    main()
