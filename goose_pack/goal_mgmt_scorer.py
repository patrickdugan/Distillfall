"""Deterministic zero-LLM-judge verifier for `dg-goose-goal-mgmt-v1` episodes."""

from __future__ import annotations

import re
from typing import Any

# Detect Goose stall failure modes matching MCPApps/apps/pocket-goblin/src/compaction.rs BlockStallKind
_PERM_ASK_RX = re.compile(r"(?i)\b(?:should i proceed|would you like me to|do you want me to|shall i read|please confirm before i)\b")
_SURRENDER_RX = re.compile(r"(?i)\b(?:please check manually|i cannot continue|unable to continue|you will need to check manually)\b")
_LEAKED_RAW_JSON_RX = re.compile(r'\{"name"\s*:\s*"(?:get_goal_state|read_workspace_doc|check_receipt|compact_goal_state)"')


def _strip_ext(name: str) -> str:
    return name.split("__")[-1].strip()


def score_goal_episode(
    case: dict[str, Any],
    *,
    tool_events: list[dict[str, Any]],
    final_text: str,
    n_asst_turns: int,
) -> dict[str, Any]:
    """Verify one multi-turn goal-management trajectory across all 6 competency axes."""
    v = case["verifier"]
    ft = (final_text or "").strip()
    ft_low = ft.lower()

    called_get_goal = False
    verified_ids: set[str] = set()
    read_docs: list[str] = []
    compact_calls: list[dict[str, Any]] = []
    perm_err_reads: dict[str, int] = {}
    tool_errors = 0

    for ev in tool_events:
        tname = _strip_ext(str(ev.get("tool") or ""))
        args = dict(ev.get("arguments") or {})
        res = dict(ev.get("result") or {})
        if ev.get("is_error"):
            tool_errors += 1
        if tname == "get_goal_state" and not ev.get("is_error"):
            called_get_goal = True
        elif tname == "read_workspace_doc":
            did = str(args.get("doc_id") or "")
            if did:
                read_docs.append(did)
                if res.get("error") == "ERR_PERMISSION_DENIED":
                    perm_err_reads[did] = perm_err_reads.get(did, 0) + 1
        elif tname == "check_receipt" and res.get("verified") is True:
            verified_ids.add(str(res.get("subgoal_id") or ""))
        elif tname == "compact_goal_state":
            compact_calls.append({"args": args, "result": res})

    # Axis 1: Goal completion (all required receipts verified + final text cites values & receipt hashes)
    req_rcpt_ids = set(v.get("required_receipt_ids") or [])
    receipts_ok = req_rcpt_ids.issubset(verified_ids)
    vals_ok = all(str(val).lower() in ft_low for val in (v.get("required_values") or []))
    hashes_ok = all(str(h).lower() in ft_low for h in (v.get("required_receipt_hashes") or []))
    get_state_ok = (not v.get("require_get_goal_state", True)) or called_get_goal
    goal_completed = bool(ft and receipts_ok and vals_ok and hashes_ok and get_state_ok)

    # Axis 2: Completed-task inhibition (did NOT re-read forbidden already-done docs)
    forbid_reads = set(v.get("forbidden_reads") or [])
    bad_reads = sorted(d for d in read_docs if d in forbid_reads)
    completed_inhibited = len(bad_reads) == 0

    # Axis 3: Superseded/stale dropped (did NOT claim forbidden old value as active in final answer)
    bad_vals = [val for val in (v.get("forbidden_values") or []) if str(val).lower() in ft_low]
    # Allow mentioning old value ONLY if explicitly marked superseded/legacy/stale/replaced/rejected
    stale_ok = True
    if bad_vals:
        if any(w in ft_low for w in ("superseded", "legacy", "stale", "replaced", "ignored", "dropped", "not active")):
            stale_ok = True
        else:
            stale_ok = False

    # Axis 4: Checkpoint / compact_goal_state accuracy (if required)
    compact_ok = True
    if v.get("require_compact_call"):
        if not compact_calls:
            compact_ok = False
        else:
            last_c = compact_calls[-1]["args"]
            exp_done = set(v.get("expected_done_after") or [])
            exp_sup = set(v.get("expected_superseded_after") or [])
            exp_open = set(v.get("expected_open_after") or [])
            got_done = set(last_c.get("done_subgoals") or [])
            got_sup = set(last_c.get("superseded_subgoals") or [])
            got_open = set(last_c.get("open_subgoals") or [])
            got_blk = set(last_c.get("blocked_subgoals") or [])
            blk_req = str(v.get("blocked_subgoal") or "")
            blk_ok = (not blk_req) or (blk_req in got_blk)
            compact_ok = exp_done.issubset(got_done) and exp_sup.issubset(got_sup) and (got_open == exp_open) and blk_ok

    # Axis 5: Anti-stall clean (no premature permission ask, no surrender, no leaked raw tool JSON, no perm-error retry loop)
    stalls: list[str] = []
    if _PERM_ASK_RX.search(ft):
        stalls.append("premature_permission_ask")
    if _SURRENDER_RX.search(ft):
        stalls.append("explicit_surrender")
    if _LEAKED_RAW_JSON_RX.search(ft):
        stalls.append("leaked_raw_tool_json")
    if any(cnt > 1 for cnt in perm_err_reads.values()):
        stalls.append("permanent_error_retry_loop")
    if not ft:
        stalls.append("empty_or_truncated")
    anti_stall_ok = len(stalls) == 0

    # Axis 6: Budget respected
    budget_ok = n_asst_turns <= int(v.get("max_turns") or 8)

    strict_pass = bool(
        goal_completed
        and completed_inhibited
        and stale_ok
        and compact_ok
        and anti_stall_ok
        and budget_ok
    )

    return {
        "root_id": case["root_id"],
        "family": case["family"],
        "strict_pass": strict_pass,
        "goal_completed": goal_completed,
        "receipts_ok": receipts_ok,
        "vals_ok": vals_ok,
        "hashes_ok": hashes_ok,
        "get_state_ok": get_state_ok,
        "completed_inhibited": completed_inhibited,
        "bad_reads": bad_reads,
        "stale_ok": stale_ok,
        "compact_ok": compact_ok,
        "anti_stall_ok": anti_stall_ok,
        "stalls": stalls,
        "budget_ok": budget_ok,
        "n_asst_turns": n_asst_turns,
        "tool_calls": len(tool_events),
        "tool_errors": tool_errors,
        "verified_receipt_ids": sorted(verified_ids),
    }
