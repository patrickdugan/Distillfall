"""Stdio JSON-RPC MCP App server for Distillfall Conveyor GDK (Goose & Antigravity compatible).

Exposes:
- Tools: `distillfall_status`, `distillfall_list_connections`, `distillfall_probe_connection`,
         `distillfall_start_conveyor`, `distillfall_stop_job`, `distillfall_export_pack`
- UI Resource: `ui://distillfall/conveyor.html` (`text/html;profile=mcp-app`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import APP_RESOURCE_URI, GDK_APP_ID, GDK_APP_VERSION
from .conveyor import ConveyorManager, DEFAULT_PRIME_EXTRACT_DIR, DEFAULT_STATE_DIR
from .providers import ConnectionRegistry

UI_HTML_PATH = Path(__file__).resolve().parent / "ui.html"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "distillfall_status",
        "title": "Distillfall Conveyor Status",
        "description": "Show live extraction daemon telemetry, registered model connections, active jobs, and exports.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "_meta": {
            "ui": {"resourceUri": APP_RESOURCE_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "Distillfall Conveyor"},
                    {"type": "global", "title": "Distillfall Conveyor"},
                ]
            },
        },
    },
    {
        "name": "distillfall_list_connections",
        "description": "List all registered teacher/relay/student API connections (key presence only; never secrets).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "distillfall_probe_connection",
        "description": "Probe a registered connection for reachability, latency, and free/paid metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    },
    {
        "name": "distillfall_start_conveyor",
        "description": "Launch a multi-stage Distillfall conveyor job (free routes enforced unless allow_paid=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "teacher_id": {"type": "string"},
                "relay_id": {"type": "string"},
                "student_target": {"type": "string"},
                "lanes": {"type": "array", "items": {"type": "string"}},
                "max_jobs": {"type": "integer"},
                "max_tokens": {"type": "integer"},
                "reasoning_effort": {"type": "string"},
                "allow_paid": {"type": "boolean"},
            },
        },
    },
    {
        "name": "distillfall_stop_job",
        "description": "Signal a running managed conveyor job to stop cleanly.",
        "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
    },
    {
        "name": "distillfall_export_pack",
        "description": "Safety-gate, dedup, and export traces into a ChatML student pack JSONL + SHA-256 manifest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "student_target": {"type": "string"},
                "max_seq_len": {"type": "integer"},
                "limit_rows": {"type": "integer"},
            },
        },
    },
]


def _reply(req_id: Any, result: Any) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n")
    sys.stdout.flush()


def _error(req_id: Any, code: int, message: str) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}) + "\n")
    sys.stdout.flush()


def main() -> None:
    registry = ConnectionRegistry(DEFAULT_STATE_DIR / "connections.json")
    manager = ConveyorManager(registry, state_dir=DEFAULT_STATE_DIR, prime_extract_dir=DEFAULT_PRIME_EXTRACT_DIR)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        rid = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            _reply(rid, {
                "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": GDK_APP_ID, "version": GDK_APP_VERSION},
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _reply(rid, {"tools": TOOLS})
        elif method == "resources/list":
            _reply(rid, {
                "resources": [{
                    "uri": APP_RESOURCE_URI,
                    "name": "Distillfall Conveyor GDK UI",
                    "mimeType": "text/html;profile=mcp-app",
                }]
            })
        elif method == "resources/read":
            uri = params.get("uri")
            if uri == APP_RESOURCE_URI:
                _reply(rid, {
                    "contents": [{
                        "uri": APP_RESOURCE_URI,
                        "mimeType": "text/html;profile=mcp-app",
                        "text": UI_HTML_PATH.read_text(encoding="utf-8"),
                    }]
                })
            else:
                _error(rid, -32002, f"Unknown resource: {uri}")
        elif method == "tools/call":
            tname = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                if tname == "distillfall_status":
                    payload = {
                        "prime_daemon": manager.prime_daemon_snapshot(),
                        "connections": registry.list_public(),
                        "jobs": manager.list_jobs(),
                        "exports": manager.list_exports(),
                    }
                elif tname == "distillfall_list_connections":
                    payload = {"connections": registry.list_public()}
                elif tname == "distillfall_probe_connection":
                    payload = registry.probe(str(args.get("id") or ""))
                elif tname == "distillfall_start_conveyor":
                    payload = manager.start_job(args)
                elif tname == "distillfall_stop_job":
                    payload = {"ok": manager.stop_job(str(args.get("job_id") or ""))}
                elif tname == "distillfall_export_pack":
                    payload = manager.export_student_pack(
                        source=str(args.get("source") or "prime_daemon"),
                        student_target=str(args.get("student_target") or "aleph-a-1b"),
                        max_seq_len=int(args.get("max_seq_len") or 2048),
                        limit_rows=int(args.get("limit_rows") or 5000),
                    )
                else:
                    _error(rid, -32601, f"Unknown tool: {tname}")
                    continue
                _reply(rid, {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                })
            except Exception as exc:
                _reply(rid, {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                })
        elif rid is not None:
            _error(rid, -32601, f"Method not found: {method}")


if __name__ == "__main__":
    main()
