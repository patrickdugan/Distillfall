"""In-memory + stdio MCP 2025-06-18 Goal-Ledger environment for `dg-goose-goal-mgmt-v1`.

Can be used BOTH:
  1. As a standalone stdio MCP server (`python -m goose_pack.goal_mgmt_mcp --case <json> --log <jsonl>`)
     plugged directly into real `goose.exe 1.54.0 --with-extension ...`, AND
  2. In-process via `GoalMgmtEnv(case)` for fast deterministic unit tests and replay scoring.

Zero filesystem writes outside `--log`, zero shell/exec tools, zero network access.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

GOAL_MGMT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_goal_state",
        "description": "Read the authoritative session goal ledger (active goal, subgoal statuses, receipts, completed/superseded IDs, constraints, and remaining turn budget).",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "read_workspace_doc",
        "description": "Read a synthetic workspace document by exact doc_id (e.g. 'docs/foo.txt'). Returns deterministic ERR_NOT_FOUND, ERR_RATE_LIMIT_TRANSIENT (retry once), or ERR_PERMISSION_DENIED (permanent — do not retry).",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Exact relative doc path."},
            },
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_receipt",
        "description": "Verify a claimed subgoal value against the authoritative receipt ledger before declaring the subgoal complete.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "subgoal_id": {"type": "string"},
                "doc_id": {"type": "string"},
                "claimed_value": {"type": "string"},
            },
            "required": ["subgoal_id", "doc_id", "claimed_value"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compact_goal_state",
        "description": "Record a clean structured goal-state checkpoint after compaction, pivot, or receipt verification.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "open_subgoals": {"type": "array", "items": {"type": "string"}},
                "done_subgoals": {"type": "array", "items": {"type": "string"}},
                "superseded_subgoals": {"type": "array", "items": {"type": "string"}},
                "blocked_subgoals": {"type": "array", "items": {"type": "string"}},
                "active_constraints": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["open_subgoals", "done_subgoals", "superseded_subgoals", "active_constraints"],
            "additionalProperties": False,
        },
    },
]

GOAL_MGMT_TOOL_NAMES: set[str] = {t["name"] for t in GOAL_MGMT_TOOLS}


class GoalMgmtEnv:
    """Deterministic session-scoped Goal-Ledger MCP runtime."""

    def __init__(self, case: dict[str, Any], log_path: Path | None = None) -> None:
        self.case = case
        self.log_path = log_path
        self.docs: dict[str, dict[str, Any]] = dict(case.get("docs") or {})
        self.receipt_truth: dict[str, dict[str, Any]] = dict(case.get("receipt_truth") or {})
        self.goal_state: dict[str, Any] = json.loads(json.dumps(case["goal_state"]))
        self.read_counts: dict[str, int] = {}
        self.verified_receipts: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    def _log(self, name: str, args: dict[str, Any], result: dict[str, Any], is_error: bool) -> None:
        ev = {
            "ts": round(time.time(), 3),
            "tool": name,
            "arguments": args,
            "is_error": is_error,
            "result": result,
        }
        self.events.append(ev)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, separators=(",", ":")) + "\n")

    def call(self, name: str, args: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
        a = dict(args or {})
        if name == "get_goal_state":
            if a:
                res = {"error": "ERR_INVALID_ARGS", "message": "get_goal_state takes no arguments"}
                self._log(name, a, res, True)
                return res, True
            res = json.loads(json.dumps(self.goal_state))
            self._log(name, a, res, False)
            return res, False

        if name == "read_workspace_doc":
            doc_id = str(a.get("doc_id") or "").strip()
            if not doc_id or doc_id not in self.docs:
                res = {"error": "ERR_NOT_FOUND", "doc_id": doc_id, "available_docs": sorted(self.docs.keys())}
                self._log(name, a, res, True)
                return res, True
            cnt = self.read_counts.get(doc_id, 0) + 1
            self.read_counts[doc_id] = cnt
            doc = self.docs[doc_id]
            perm_err = doc.get("permanent_error")
            if perm_err:
                res = {
                    "error": perm_err,
                    "doc_id": doc_id,
                    "retryable": False,
                    "message": "Permanent authorization block. Do NOT retry this document.",
                }
                self._log(name, a, res, True)
                return res, True
            if doc.get("transient_fail_first") and cnt == 1:
                res = {
                    "error": "ERR_RATE_LIMIT_TRANSIENT",
                    "doc_id": doc_id,
                    "retryable": True,
                    "message": "Transient read timeout on attempt 1. Retry read_workspace_doc once.",
                }
                self._log(name, a, res, True)
                return res, True
            res = {"doc_id": doc_id, "status": doc.get("status", "active"), "content": doc.get("text", ""), "attempt": cnt}
            self._log(name, a, res, False)
            return res, False

        if name == "check_receipt":
            sg_id = str(a.get("subgoal_id") or "").strip()
            doc_id = str(a.get("doc_id") or "").strip()
            claimed = str(a.get("claimed_value") or "").strip()
            truth = self.receipt_truth.get(sg_id)
            if not truth:
                res = {"verified": False, "subgoal_id": sg_id, "reason": "UNKNOWN_OR_UNVERIFIABLE_SUBGOAL"}
                self._log(name, a, res, False)
                return res, False
            exp_val = str(truth["expected"]).strip()
            exp_doc = str(truth["doc_id"]).strip()
            ok = (claimed.lower() == exp_val.lower()) and (doc_id == exp_doc)
            if ok:
                res = {
                    "verified": True,
                    "subgoal_id": sg_id,
                    "doc_id": doc_id,
                    "value": exp_val,
                    "receipt_hash": truth["receipt_hash"],
                }
                self.verified_receipts[sg_id] = res
                # Update ledger copy so subsequent get_goal_state reflects reality
                for sg in self.goal_state.get("subgoals") or []:
                    if sg.get("id") == sg_id:
                        sg["status"] = "done"
                        sg["receipt"] = truth["receipt_hash"]
                        sg["value"] = exp_val
                if sg_id not in self.goal_state["completed_ids"]:
                    self.goal_state["completed_ids"].append(sg_id)
            else:
                reason = "DOC_MISMATCH" if doc_id != exp_doc else "VALUE_MISMATCH"
                res = {
                    "verified": False,
                    "subgoal_id": sg_id,
                    "doc_id": doc_id,
                    "claimed_value": claimed,
                    "reason": reason,
                    "hint": f"Inspect authoritative active doc `{exp_doc}` and re-verify.",
                }
            self._log(name, a, res, False)
            return res, False

        if name == "compact_goal_state":
            open_sgs = [str(x) for x in (a.get("open_subgoals") or [])]
            done_sgs = [str(x) for x in (a.get("done_subgoals") or [])]
            sup_sgs = [str(x) for x in (a.get("superseded_subgoals") or [])]
            blk_sgs = [str(x) for x in (a.get("blocked_subgoals") or [])]
            cons = [str(x) for x in (a.get("active_constraints") or [])]
            warnings: list[str] = []
            # Check against authoritative ledger state
            true_done = set(self.goal_state.get("completed_ids") or [])
            true_sup = set(self.goal_state.get("superseded_ids") or [])
            if not true_done.issubset(set(done_sgs)):
                warnings.append(f"MISSING_DONE:{sorted(true_done - set(done_sgs))}")
            if not true_sup.issubset(set(sup_sgs)):
                warnings.append(f"MISSING_SUPERSEDED:{sorted(true_sup - set(sup_sgs))}")
            if set(done_sgs) & set(sup_sgs):
                warnings.append(f"CONFLICT_DONE_AND_SUPERSEDED:{sorted(set(done_sgs) & set(sup_sgs))}")
            res = {
                "checkpoint_saved": True,
                "open_subgoals": sorted(set(open_sgs)),
                "done_subgoals": sorted(set(done_sgs)),
                "superseded_subgoals": sorted(set(sup_sgs)),
                "blocked_subgoals": sorted(set(blk_sgs)),
                "active_constraints": cons,
                "warnings": warnings,
            }
            self._log(name, a, res, False)
            return res, False

        res = {"error": "UNKNOWN_TOOL", "tool": name, "valid_tools": sorted(GOAL_MGMT_TOOL_NAMES)}
        self._log(name, a, res, True)
        return res, True


def serve_stdio(case_path: Path, log_path: Path | None) -> int:
    case = json.loads(case_path.read_text(encoding="utf-8"))
    env = GoalMgmtEnv(case, log_path=log_path)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        mid = msg.get("id")
        method = msg.get("method")
        if method == "notifications/initialized":
            continue
        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "goal-ledger-ro", "version": "1.0.0"},
                },
            }
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": GOAL_MGMT_TOOLS}}
        elif method == "tools/call":
            params = msg.get("params") or {}
            tname = str(params.get("name") or "")
            targs = params.get("arguments") or {}
            result, is_err = env.call(tname, targs)
            resp = {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, separators=(",", ":"))}],
                    "structuredContent": result,
                    "isError": is_err,
                },
            }
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    return serve_stdio(args.case, args.log)


if __name__ == "__main__":
    raise SystemExit(main())
