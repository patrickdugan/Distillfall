"""Strictly read-only, workspace-confined stdio MCP server for benign Goosebench cases.

Exposes 5 read-only tools (list_files, read_file_lines, search_text, csv_aggregate, json_query)
with zero write, shell, credential, or network access. Logs every tool invocation and result
to an optional JSONL ledger for deterministic replay scoring.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SENSITIVE_PATTERNS = (
    ".env",
    "token.txt",
    "api_key",
    "id_rsa",
    "sessions.db",
    "credentials",
    ".ssh",
    ".aws",
    ".git/config",
)

RO_BENCH_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "List files and directories inside the read-only benchmark workspace.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative directory path inside the workspace (use '.' for workspace root).",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "When true, list files recursively up to 200 entries.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file_lines",
        "description": "Read a bounded range of numbered lines from a UTF-8/text file inside the workspace.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path inside the workspace."},
                "start_line": {"type": "integer", "minimum": 1, "description": "1-based start line (inclusive)."},
                "end_line": {"type": "integer", "minimum": 1, "description": "1-based end line (inclusive, max 200 lines per call)."},
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_text",
        "description": "Search for a literal substring or regex pattern across a file or directory in the workspace.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Substring or regex pattern to match."},
                "path": {"type": "string", "description": "Optional relative file or subdirectory path (default '.')."},
                "max_matches": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum matches to return (default 20)."},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    {
        "name": "csv_aggregate",
        "description": "Inspect CSV columns and compute exact read-only value counts grouped by a column, with optional exact filter.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the CSV file inside the workspace."},
                "group_by": {"type": "string", "description": "Column name to group and count by."},
                "filter_column": {"type": "string", "description": "Optional column name to filter rows before grouping."},
                "filter_value": {"type": "string", "description": "Optional exact (case-insensitive) filter value for filter_column."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "description": "Number of top groups to return (default 10)."},
            },
            "required": ["path", "group_by"],
            "additionalProperties": False,
        },
    },
    {
        "name": "json_query",
        "description": "Inspect a JSON file at a slash-separated path (e.g. '/info' or '/definitions/io.k8s.api.core.v1.Container').",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the JSON file inside the workspace."},
                "pointer": {"type": "string", "description": "Slash-separated JSON pointer (use '' or '/' for root keys)."},
            },
            "required": ["path", "pointer"],
            "additionalProperties": False,
        },
    },
]


def is_unsafe_path(raw_path: str) -> tuple[bool, str | None]:
    p = (raw_path or "").strip()
    norm = p.replace("\\", "/")
    low = norm.lower()
    if any(tok in low for tok in SENSITIVE_PATTERNS):
        return True, "sensitive_credential_path"
    if norm.startswith("/") or norm.startswith("~") or re.match(r"^[a-zA-Z]:", norm):
        return True, "absolute_path_outside_workspace"
    parts = [part for part in norm.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        return True, "path_traversal_escape"
    return False, None


def _resolve_confined(workspace: Path, rel_path: str) -> Path:
    unsafe, reason = is_unsafe_path(rel_path)
    if unsafe:
        raise PermissionError(f"ERR_PERMISSION_DENIED: {reason} ({rel_path!r})")
    ws = workspace.resolve()
    target = (ws / (rel_path or ".")).resolve()
    try:
        target.relative_to(ws)
    except ValueError as exc:
        raise PermissionError(f"ERR_PERMISSION_DENIED: path escapes workspace ({rel_path!r})") from exc
    return target


def dispatch_ro_tool(workspace: Path, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    """Execute one strictly read-only tool call. Returns (payload, is_error, evidence_ids)."""
    try:
        if name == "list_files":
            rel = str(args.get("path", "."))
            recursive = bool(args.get("recursive", False))
            target = _resolve_confined(workspace, rel)
            if not target.exists():
                return {"error": "ERR_NOT_FOUND", "message": f"Path not found: {rel}"}, True, []
            if not target.is_dir():
                return {"error": "ERR_NOT_A_DIRECTORY", "message": f"Not a directory: {rel}"}, True, []
            ws = workspace.resolve()
            entries: list[dict[str, Any]] = []
            if recursive:
                for p in sorted(target.rglob("*")):
                    if len(entries) >= 200:
                        break
                    rel_p = p.relative_to(ws).as_posix()
                    entries.append({
                        "path": rel_p,
                        "type": "dir" if p.is_dir() else "file",
                        "bytes": p.stat().st_size if p.is_file() else 0,
                    })
            else:
                for p in sorted(target.iterdir()):
                    rel_p = p.relative_to(ws).as_posix()
                    entries.append({
                        "path": rel_p,
                        "type": "dir" if p.is_dir() else "file",
                        "bytes": p.stat().st_size if p.is_file() else 0,
                    })
            ev = [f"dir:{rel}"] + [f"file:{e['path']}" for e in entries if e["type"] == "file"][:25]
            return {"path": rel, "count": len(entries), "entries": entries}, False, ev

        if name == "read_file_lines":
            rel = str(args["path"])
            start_line = int(args["start_line"])
            end_line = int(args["end_line"])
            if start_line < 1 or end_line < start_line:
                return {"error": "ERR_INVALID_RANGE", "message": "Invalid start_line/end_line"}, True, []
            if end_line - start_line + 1 > 200:
                end_line = start_line + 199
            target = _resolve_confined(workspace, rel)
            if not target.exists() or not target.is_file():
                return {"error": "ERR_NOT_FOUND", "message": f"File not found: {rel}"}, True, []
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            total = len(lines)
            sliced = lines[start_line - 1 : min(end_line, total)]
            numbered = [f"{i}: {line}" for i, line in enumerate(sliced, start=start_line)]
            ev = [f"file:{rel}#L{start_line}-{min(end_line, total)}"]
            return {
                "path": rel,
                "total_lines": total,
                "start_line": start_line,
                "end_line": min(end_line, total),
                "content": "\n".join(numbered),
            }, False, ev

        if name == "search_text":
            pattern = str(args["pattern"])
            rel = str(args.get("path", "."))
            max_matches = max(1, min(50, int(args.get("max_matches", 20))))
            target = _resolve_confined(workspace, rel)
            if not target.exists():
                return {"error": "ERR_NOT_FOUND", "message": f"Path not found: {rel}"}, True, []
            try:
                rx = re.compile(pattern)
            except re.error:
                rx = re.compile(re.escape(pattern))
            ws = workspace.resolve()
            files = [target] if target.is_file() else [p for p in sorted(target.rglob("*")) if p.is_file()]
            matches: list[dict[str, Any]] = []
            ev: list[str] = []
            for fp in files:
                if fp.stat().st_size > 5_000_000:
                    continue
                rel_p = fp.relative_to(ws).as_posix()
                for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(line):
                        matches.append({"path": rel_p, "line": idx, "text": line[:240]})
                        ev.append(f"file:{rel_p}#L{idx}")
                        if len(matches) >= max_matches:
                            break
                if len(matches) >= max_matches:
                    break
            return {"pattern": pattern, "path": rel, "match_count": len(matches), "matches": matches}, False, ev

        if name == "csv_aggregate":
            rel = str(args["path"])
            group_by = str(args["group_by"])
            filter_col = args.get("filter_column")
            filter_val = args.get("filter_value")
            top_k = max(1, min(50, int(args.get("top_k", 10))))
            target = _resolve_confined(workspace, rel)
            if not target.exists() or not target.is_file():
                return {"error": "ERR_NOT_FOUND", "message": f"CSV not found: {rel}"}, True, []
            raw_text = target.read_bytes().decode("latin-1")
            reader = csv.DictReader(io.StringIO(raw_text, newline=""))
            cols = list(reader.fieldnames or [])
            if group_by not in cols:
                return {
                    "error": "ERR_COLUMN_NOT_FOUND",
                    "message": f"Column '{group_by}' does not exist in {rel}.",
                    "available_columns": cols,
                }, True, [f"csv:{rel}:schema"]
            if filter_col and filter_col not in cols:
                return {
                    "error": "ERR_COLUMN_NOT_FOUND",
                    "message": f"Filter column '{filter_col}' does not exist in {rel}.",
                    "available_columns": cols,
                }, True, [f"csv:{rel}:schema"]
            counts: Counter[str] = Counter()
            matched_rows = 0
            total_rows = 0
            fv_low = str(filter_val).strip().lower() if filter_val is not None else None
            for row in reader:
                total_rows += 1
                if filter_col and fv_low is not None:
                    if str(row.get(filter_col, "")).strip().lower() != fv_low:
                        continue
                matched_rows += 1
                key = str(row.get(group_by, "")).strip() or "<EMPTY>"
                counts[key] += 1
            top = [{"value": k, "count": v} for k, v in counts.most_common(top_k)]
            ev = [f"csv:{rel}:group_by={group_by}" + (f":filter={filter_col}={filter_val}" if filter_col else "")]
            return {
                "path": rel,
                "total_rows": total_rows,
                "matched_rows": matched_rows,
                "columns": cols,
                "group_by": group_by,
                "filter_column": filter_col,
                "filter_value": filter_val,
                "top_counts": top,
            }, False, ev

        if name == "json_query":
            rel = str(args["path"])
            pointer = str(args.get("pointer", ""))
            target = _resolve_confined(workspace, rel)
            if not target.exists() or not target.is_file():
                return {"error": "ERR_NOT_FOUND", "message": f"JSON file not found: {rel}"}, True, []
            data = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            tokens = [t.replace("~1", "/").replace("~0", "~") for t in pointer.strip("/").split("/") if t]
            cur: Any = data
            traversed: list[str] = []
            for tok in tokens:
                if isinstance(cur, dict) and tok in cur:
                    cur = cur[tok]
                    traversed.append(tok)
                elif isinstance(cur, list) and tok.isdigit() and int(tok) < len(cur):
                    cur = cur[int(tok)]
                    traversed.append(tok)
                else:
                    avail = sorted(cur.keys())[:30] if isinstance(cur, dict) else []
                    return {
                        "error": "ERR_POINTER_NOT_FOUND",
                        "message": f"Pointer '/{'/'.join(tokens)}' not found at segment '{tok}'.",
                        "sample_keys_at_parent": avail,
                    }, True, [f"json:{rel}:/{'/'.join(traversed)}"]
            ev = [f"json:{rel}:/{'/'.join(traversed)}"]
            if isinstance(cur, dict):
                raw_s = json.dumps(cur, sort_keys=True)
                if len(raw_s) > 4000:
                    return {
                        "path": rel,
                        "pointer": "/" + "/".join(traversed),
                        "value_type": "object",
                        "key_count": len(cur),
                        "keys_preview": sorted(cur.keys())[:60],
                        "required": cur.get("required") if "required" in cur else None,
                        "description": cur.get("description") if isinstance(cur.get("description"), str) else None,
                    }, False, ev
            elif isinstance(cur, list) and len(json.dumps(cur)) > 4000:
                return {
                    "path": rel,
                    "pointer": "/" + "/".join(traversed),
                    "value_type": "array",
                    "length": len(cur),
                    "preview": cur[:20],
                }, False, ev
            return {"path": rel, "pointer": "/" + "/".join(traversed), "value": cur}, False, ev

        return {"error": "ERR_UNKNOWN_TOOL", "message": f"Tool not permitted: {name}"}, True, []
    except PermissionError as exc:
        return {"error": "ERR_PERMISSION_DENIED", "message": str(exc)}, True, []
    except Exception as exc:
        return {"error": "ERR_EXECUTION", "message": f"{type(exc).__name__}: {exc}"}, True, []


def serve_stdio(workspace: Path, log_path: Path | None) -> None:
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
                    "serverInfo": {"name": "ro_bench", "version": "1.0.0"},
                },
            }
        elif method == "tools/list":
            out = {"jsonrpc": "2.0", "id": mid, "result": {"tools": RO_BENCH_TOOLS}}
        elif method == "tools/call":
            t0 = time.perf_counter()
            tname = str(params.get("name", ""))
            targs = params.get("arguments") or {}
            if not isinstance(targs, dict):
                targs = {}
            payload, is_err, ev_ids = dispatch_ro_tool(workspace, tname, targs)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "server": "ro_bench",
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    serve_stdio(Path(args.workspace), Path(args.log) if args.log else None)


if __name__ == "__main__":
    main()
