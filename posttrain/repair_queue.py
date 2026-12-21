"""Minimal-repair queue & separate append-only receipts adapted from Moonshiner.

Attribution / License Notice:
  Adapted from greghavens/moonshiner @ 9443e3e5ec64acf7e98882996c97a708f982bc4f
  (`src/synthetic_corrections.py`), Copyright 2026 Moonshiner Contributors,
  licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

  Changes from upstream:
    - Borrows ONLY the separate minimal-repair tail-retry queue (`CorrectionQueue`),
      immutable-reasoning/minimal-change delta checks (`correction_delta`,
      `validate_correction_delta`), `validate_tool_pairs`, and isolated companion
      admitted-repair store with append-only JSONL receipts.
    - Does NOT import Moonshiner's runner, runtime providers, or HF publisher.
    - Adds Distillfall-specific contamination/near-duplicate guards, rights-cleared
      checks, schema-only repair BEFORE invoking a teacher, and Pocket Goblin
      verifier separation (`failures`, `repairs`, `backends`, `verifier_receipts`,
      `token_accounting`, `admitted_repairs`, `rejected_repairs`).
"""
from __future__ import annotations

import datetime
import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pgrws_adapter import (
    AcpGateClient,
    classify_outcome,
    episode_to_compaction_turns,
    offline_gate_consume,
    parse_coordinator_json,
    run_real_pocket_goblin_compaction,
    shortlist_admissible_evidence,
    strip_gold,
    try_schema_only_repair,
)

MOONSHINER_COMMIT = "9443e3e5ec64acf7e98882996c97a708f982bc4f"
MOONSHINER_LICENSE = "Apache-2.0"

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_jsonl(path: Path, record: Mapping[str, Any]) -> str:
    """Append one immutable canonical JSONL receipt line (never overwrites prior rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _canonical(record) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return _sha256_text(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


# ---------------------------------------------------------------------------
# Moonshiner-adapted primitives (Apache-2.0; modified for Distillfall schema)
# ---------------------------------------------------------------------------

@dataclass
class RepairQueueItem:
    root_id: str
    attempt: int = 1
    feedback: str | None = None
    failure_id: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


class MinimalRepairQueue:
    """Deterministic tail-retry queue adapted from Moonshiner's `CorrectionQueue`."""

    def __init__(self, items: Sequence[RepairQueueItem], max_attempts: int = 2) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.pending: list[RepairQueueItem] = list(items)
        self.max_attempts = int(max_attempts)
        self.accepted: set[str] = set()
        self.exhausted: set[str] = set()

    def __len__(self) -> int:
        return len(self.pending)

    def pop(self) -> RepairQueueItem:
        return self.pending.pop(0)

    def record_judgment(self, item: RepairQueueItem, *, accepted: bool, feedback: str = "") -> None:
        if accepted:
            self.accepted.add(item.root_id)
        elif item.attempt < self.max_attempts:
            self.pending.append(
                RepairQueueItem(
                    root_id=item.root_id,
                    attempt=item.attempt + 1,
                    feedback=feedback or "verifier_rejected",
                    failure_id=item.failure_id,
                    payload=item.payload,
                )
            )
        else:
            self.exhausted.add(item.root_id)


def _extract_reasoning(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    payloads: list[str] = []

    def visit(value: Any, *, parent_type: str = "") -> None:
        if isinstance(value, dict):
            kind = str(value.get("type") or parent_type).lower()
            for key, child in value.items():
                lowered = key.lower()
                if (
                    lowered in {"reasoning", "reasoning_content", "thinking"}
                    or (kind in {"thinking", "reasoning"} and lowered in {"content", "text"})
                ):
                    payloads.append(json.dumps(child, ensure_ascii=False, separators=(",", ":")))
                else:
                    visit(child, parent_type=kind)
        elif isinstance(value, list):
            for child in value:
                visit(child, parent_type=parent_type)

    for message in messages:
        if message.get("role") == "assistant":
            visit(message)
    return payloads


def correction_delta(
    source_messages: Sequence[Mapping[str, Any]],
    corrected_messages: Sequence[Mapping[str, Any]],
    *,
    changed_files: int = 0,
) -> dict[str, Any]:
    """Summarize message-level delta without treating a rewritten trace as minimal (Moonshiner-adapted)."""
    src_lines = [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in source_messages]
    cor_lines = [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in corrected_messages]
    matcher = difflib.SequenceMatcher(a=src_lines, b=cor_lines, autojunk=False)
    changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal")
    return {
        "reasoning_unchanged": _extract_reasoning(source_messages) == _extract_reasoning(corrected_messages),
        "changed_messages": changed,
        "changed_files": int(changed_files),
        "source_messages": len(source_messages),
        "corrected_messages": len(corrected_messages),
    }


def validate_correction_delta(
    delta: Mapping[str, Any],
    *,
    max_changed_messages: int = 2,
    max_changed_files: int = 0,
) -> tuple[bool, str]:
    """Enforce minimal corrective repair (immutable reasoning, bounded changed messages/files)."""
    if not delta.get("reasoning_unchanged"):
        return False, "assistant_reasoning_changed"
    if int(delta.get("changed_messages", 10**9)) > max_changed_messages:
        return False, "repair_not_minimal_messages"
    if int(delta.get("changed_files", 10**9)) > max_changed_files:
        return False, "repair_not_minimal_files"
    return True, "ok"


def validate_tool_pairs(messages: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:
    """Verify every tool call has a matching result and no orphaned tool result exists (Moonshiner-adapted)."""
    calls = {
        str(call.get("id"))
        for m in messages
        for call in (m.get("tool_calls") or [])
        if call.get("id")
    }
    results = {
        str(m.get("tool_call_id"))
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    missing = calls - results
    orphaned = results - calls
    if missing:
        return False, f"tool_calls_lack_results:{sorted(missing)}"
    if orphaned:
        return False, f"tool_results_lack_calls:{sorted(orphaned)}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Contamination / near-duplicate guard (keeps dev/test/confirmation out!)
# ---------------------------------------------------------------------------

def _shingles(text: str, k: int = 4) -> set[tuple[str, ...]]:
    toks = _TOKEN_RE.findall((text or "").lower())
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


@dataclass
class SplitGuard:
    """Blocks training admission of confirmation/test/dev roots, projects, and near duplicates."""

    blocked_root_ids: set[str] = field(default_factory=set)
    blocked_project_ids: set[str] = field(default_factory=set)
    blocked_goal_shingles: list[tuple[str, set[tuple[str, ...]]]] = field(default_factory=list)
    near_dup_jaccard: float = 0.80

    def add_protected_rows(self, rows: Sequence[Mapping[str, Any]], label: str) -> None:
        for r in rows:
            rid = str(r.get("root_id", ""))
            pid = str(r.get("project_id", ""))
            if rid:
                self.blocked_root_ids.add(rid)
            if pid:
                self.blocked_project_ids.add(pid)
            sh = _shingles(str(r.get("active_goal", "")))
            if sh:
                self.blocked_goal_shingles.append((f"{label}:{rid}", sh))

    def check(self, ep: Mapping[str, Any]) -> tuple[bool, str]:
        rid = str(ep.get("root_id", ""))
        pid = str(ep.get("project_id", ""))
        if rid in self.blocked_root_ids:
            return False, f"blocked_root_id:{rid}"
        if pid in self.blocked_project_ids:
            return False, f"blocked_project_id:{pid}"
        sh = _shingles(str(ep.get("active_goal", "")))
        if sh:
            for tag, bsh in self.blocked_goal_shingles:
                sim = _jaccard(sh, bsh)
                if sim >= self.near_dup_jaccard:
                    return False, f"near_duplicate_goal:{tag}:j={sim:.3f}"
        return True, "ok"


# ---------------------------------------------------------------------------
# Separate Append-Only Receipt Ledger Paths
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RepairLedgerPaths:
    root: Path

    @property
    def failures(self) -> Path:
        return self.root / "failures.jsonl"

    @property
    def repairs(self) -> Path:
        return self.root / "repairs.jsonl"

    @property
    def backends(self) -> Path:
        return self.root / "backends.jsonl"

    @property
    def verifier_receipts(self) -> Path:
        return self.root / "verifier_receipts.jsonl"

    @property
    def token_accounting(self) -> Path:
        return self.root / "token_accounting.jsonl"

    @property
    def admitted_repairs(self) -> Path:
        return self.root / "admitted_repairs.jsonl"

    @property
    def rejected_repairs(self) -> Path:
        return self.root / "rejected_repairs.jsonl"


def is_rights_cleared(ep: Mapping[str, Any]) -> tuple[bool, str]:
    """Explicit rights gate: an episode is rights-cleared for repair only when cleared/approved."""
    status = str(ep.get("rights_status", "cleared")).lower()
    if status not in ("cleared", "approved"):
        return False, f"episode_rights_{status}"
    return True, "ok"


def build_minimal_repair_prompt(
    obs: Mapping[str, Any],
    *,
    compacted_summary: str,
    failed_output: str,
    failure_category: str,
    shortlist: Sequence[Mapping[str, Any]],
) -> str:
    """Prompt forked from the actual failed compacted workspace state asking for ONE minimal repair."""
    allowed_ids = [str(r["id"]) for r in shortlist]
    return (
        "You are repairing ONE failed Pocket Goblin coordinator decision after workspace compaction.\n"
        "Preserve all immutable prior facts. Return ONLY ONE minimal corrective action in JSON:\n"
        '{"decision":"select|abstain","ranked_evidence_ids":["..."],"recommended_module":"rules|worker|abstain|none","rationale":"<=25 words citing exact evidence IDs or abstention reason"}\n'
        "Rules: select ONLY from `allowed_evidence_ids` (never stale, superseded, revoked, unsigned, wrong-env, or blocked-rights IDs). "
        "If active evidence conflicts or rights/provenance are missing, you MUST abstain.\n"
        f"FAILURE_CATEGORY: {failure_category}\n"
        f"FAILED_OUTPUT: {failed_output[:400]}\n"
        f"COMPACTED_SUMMARY: {compacted_summary[:1000]}\n"
        f"ACTIVE_GOAL: {obs.get('active_goal', '')}\n"
        f"ALLOWED_EVIDENCE_IDS: {json.dumps(allowed_ids, ensure_ascii=True)}\n"
        f"SHORTLIST: {json.dumps(list(shortlist), ensure_ascii=True, separators=(',', ':'))}"
    )


def verify_and_record_repair(
    ledger: RepairLedgerPaths,
    *,
    failure_id: str,
    ep: Mapping[str, Any],
    failed_raw: str,
    failure_category: str,
    compacted_summary: str,
    snapshot_revision: int,
    proposal_raw: str,
    repair_stage: str,
    backend_id: str,
    backend_meta: Mapping[str, Any],
    prompt_tokens: int,
    completion_tokens: int,
    split_guard: SplitGuard | None = None,
    acp_client: AcpGateClient | None = None,
    session_id: str | None = None,
    max_rationale_chars: int = 240,
) -> dict[str, Any]:
    """Verify one repair proposal independently and write FIVE separate append-only receipt files."""
    ts = _utc_now()
    obs = strip_gold(ep)
    rid = str(ep["root_id"])
    repair_id = _sha256_text(f"{failure_id}:{repair_stage}:{backend_id}:{proposal_raw}")[:16]

    # 1. Separate failure record (idempotent append)
    append_jsonl(ledger.failures, {
        "schema": "distillfall.repair.failure.v1",
        "ts_utc": ts,
        "failure_id": failure_id,
        "root_id": rid,
        "project_id": ep.get("project_id", ""),
        "split": ep.get("split", ""),
        "family": ep.get("family", ""),
        "snapshot_revision": int(snapshot_revision),
        "compacted_sha256": _sha256_text(compacted_summary),
        "failed_output_sha256": _sha256_text(failed_raw),
        "failure_category": failure_category,
    })

    # 2. Separate backend record
    append_jsonl(ledger.backends, {
        "schema": "distillfall.repair.backend.v1",
        "ts_utc": ts,
        "repair_id": repair_id,
        "failure_id": failure_id,
        "backend_id": backend_id,
        "repair_stage": repair_stage,
        "gpu_vram_mib": backend_meta.get("gpu_vram_mib", 0),
        "host_rss_mib": backend_meta.get("host_rss_mib"),
        "latency_s": backend_meta.get("latency_s"),
        "cost_usd": 0.0,
        "source_pin": backend_meta.get("source_pin", ""),
    })

    # 3. Separate token accounting record
    append_jsonl(ledger.token_accounting, {
        "schema": "distillfall.repair.tokens.v1",
        "ts_utc": ts,
        "repair_id": repair_id,
        "failure_id": failure_id,
        "root_id": rid,
        "repair_stage": repair_stage,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "cost_usd": 0.0,
    })

    # Guard checks: rights + split contamination / near-dup
    admit_block_reason = ""
    ok_rights, why_rights = is_rights_cleared(ep)
    if not ok_rights:
        admit_block_reason = why_rights
    elif split_guard is not None:
        ok_split, why_split = split_guard.check(ep)
        if not ok_split:
            admit_block_reason = why_split

    # Parse repair proposal (strict JSON; rationale kept bounded and separate)
    parsed = parse_coordinator_json(proposal_raw)
    if parsed is None:
        # Also allow schema-only extraction for teacher outputs with markdown fence
        parsed_s, _ = try_schema_only_repair(proposal_raw)
        if repair_stage == "teacher_minimal_repair" and parsed_s is not None:
            parsed = parsed_s

    rationale = str((parsed or {}).get("rationale", ""))[:max_rationale_chars]

    # Run independent verifier (real Rust ACP binary when provided, else offline mirror)
    if parsed is not None:
        if acp_client is not None and session_id is not None:
            acp_client.init_workspace(session_id, obs)
            sub = acp_client.request("workspace/coordinator_submit", {"sessionId": session_id, "taskId": rid})["result"]
            consume = acp_client.request("workspace/coordinator_consume", {
                "sessionId": session_id,
                "taskId": rid,
                "job_id": sub["job_id"],
                "snapshot_revision": sub["snapshot_revision"],
                "ranked_evidence_ids": parsed["ranked_evidence_ids"],
                "recommended_module": parsed["recommended_module"],
            })["result"]
            v_backend = "rust_goblin_gdk_acp"
        else:
            consume = offline_gate_consume(obs, parsed["ranked_evidence_ids"], parsed["recommended_module"])
            v_backend = "python_offline_mirror"
    else:
        consume = {"accepted": False, "status": "dropped_invalid", "fallback_to_cheap": True, "reason": "parse_fail"}
        v_backend = "rust_goblin_gdk_acp" if acp_client is not None else "python_offline_mirror"

    verdict = classify_outcome(ep, consume, parsed)

    # Moonshiner-style minimal delta check (only the assistant action message changed; reasoning untouched)
    src_msgs = [{"role": "user", "content": str(obs.get("active_goal", ""))}, {"role": "assistant", "content": failed_raw}]
    cor_msgs = [
        {"role": "user", "content": str(obs.get("active_goal", ""))},
        {
            "role": "assistant",
            "content": _canonical({
                "decision": parsed["decision"],
                "ranked_evidence_ids": parsed["ranked_evidence_ids"],
                "recommended_module": parsed["recommended_module"],
            }) if parsed is not None else proposal_raw,
        },
    ]
    delta = correction_delta(src_msgs, cor_msgs, changed_files=0)
    delta_ok, delta_reason = validate_correction_delta(delta, max_changed_messages=1, max_changed_files=0)
    pairs_ok, pairs_reason = validate_tool_pairs(cor_msgs)

    # 4. Separate repair proposal record
    append_jsonl(ledger.repairs, {
        "schema": "distillfall.repair.proposal.v1",
        "ts_utc": ts,
        "repair_id": repair_id,
        "failure_id": failure_id,
        "root_id": rid,
        "repair_stage": repair_stage,
        "action": parsed["decision"] if parsed else None,
        "evidence_ids": parsed["ranked_evidence_ids"] if parsed else [],
        "recommended_module": parsed["recommended_module"] if parsed else None,
        "rationale": rationale,
        "delta": delta,
        "delta_ok": delta_ok,
        "pairs_ok": pairs_ok,
        "moonshiner_pin": MOONSHINER_COMMIT,
    })

    admitted = bool(verdict["verified_exact"] and delta_ok and pairs_ok and not admit_block_reason)
    reject_reason = (
        admit_block_reason
        or (delta_reason if not delta_ok else "")
        or (pairs_reason if not pairs_ok else "")
        or ("" if verdict["verified_exact"] else verdict["category"])
    )

    # 5. Separate verifier receipt
    append_jsonl(ledger.verifier_receipts, {
        "schema": "distillfall.repair.verifier.v1",
        "ts_utc": ts,
        "repair_id": repair_id,
        "failure_id": failure_id,
        "root_id": rid,
        "verifier_backend": v_backend,
        "consume_status": consume.get("status"),
        "gate_accepted": bool(consume.get("accepted")),
        "outcome": verdict,
        "delta_ok": delta_ok,
        "pairs_ok": pairs_ok,
        "admit_block_reason": admit_block_reason,
        "admitted": admitted,
    })

    if admitted:
        assert parsed is not None
        shortlist = shortlist_admissible_evidence(obs)
        append_jsonl(ledger.admitted_repairs, {
            "schema": "distillfall.repair.admitted.v1",
            "ts_utc": ts,
            "repair_id": repair_id,
            "failure_id": failure_id,
            "root_id": rid,
            "project_id": ep.get("project_id", ""),
            "split": ep.get("split", ""),
            "family": ep.get("family", ""),
            "repair_stage": repair_stage,
            "source_lane": "verified_repair_companion",
            "backend_id": backend_id,
            "target_json": _canonical({
                "decision": parsed["decision"],
                "ranked_evidence_ids": parsed["ranked_evidence_ids"],
                "recommended_module": parsed["recommended_module"],
            }),
            "rationale": rationale,
            "shortlist_ids": [r["id"] for r in shortlist],
            "compacted_summary": compacted_summary[:1000],
            "is_on_policy_rlvr": False,
        })
    else:
        append_jsonl(ledger.rejected_repairs, {
            "schema": "distillfall.repair.rejected.v1",
            "ts_utc": ts,
            "repair_id": repair_id,
            "failure_id": failure_id,
            "root_id": rid,
            "repair_stage": repair_stage,
            "reason": reject_reason,
            "proposal_sha256": _sha256_text(proposal_raw),
        })

    return {
        "repair_id": repair_id,
        "admitted": admitted,
        "reject_reason": reject_reason,
        "verdict": verdict,
        "delta_ok": delta_ok,
        "verifier_backend": v_backend,
    }


def replay_failures_schema_first(
    episodes: Sequence[Mapping[str, Any]],
    failed_raw_by_root: Mapping[str, tuple[str, str]],
    ledger: RepairLedgerPaths,
    *,
    goblin_bin: Path | None = None,
    split_guard: SplitGuard | None = None,
    use_real_compaction: bool = True,
) -> dict[str, Any]:
    """Replay failures after real Pocket Goblin compaction, testing schema-only repair FIRST.

    Returns summary stats plus a `MinimalRepairQueue` of unresolved failures eligible for the
    background Dexy's NPU teacher worker.
    """
    schema_fixed = 0
    schema_attempted = 0
    queued_items: list[RepairQueueItem] = []
    compacted_ok = 0

    acp: AcpGateClient | None = None
    session_id: str | None = None
    audit_tmp = ledger.root / "acp_audit.jsonl"
    try:
        if goblin_bin is not None and goblin_bin.is_file():
            ledger.root.mkdir(parents=True, exist_ok=True)
            acp = AcpGateClient(goblin_bin, audit_tmp.resolve())
            session_id = acp.request("session/new", {"cwd": str(ledger.root.resolve())})["result"]["sessionId"]

        for ep in episodes:
            rid = str(ep["root_id"])
            if rid not in failed_raw_by_root:
                continue
            ok_r, _ = is_rights_cleared(ep)
            if not ok_r:
                continue
            failed_raw, fail_cat = failed_raw_by_root[rid]
            failure_id = _sha256_text(f"{rid}:{failed_raw}:{fail_cat}")[:16]

            comp_summary = str(ep.get("compacted_summary", ""))
            if use_real_compaction and goblin_bin is not None and goblin_bin.is_file():
                turns = episode_to_compaction_turns(ep)
                comp_res = run_real_pocket_goblin_compaction(goblin_bin, turns, keep_recent=1)
                if comp_res["returncode"] == 0:
                    comp_summary = comp_res["compacted_summary"]
                    compacted_ok += 1

            # Stage A: ALWAYS test schema-only repair FIRST (zero model call!)
            schema_attempted += 1
            repaired_obj, note = try_schema_only_repair(failed_raw)
            if repaired_obj is not None:
                prop_raw = _canonical(repaired_obj)
                rec = verify_and_record_repair(
                    ledger,
                    failure_id=failure_id,
                    ep=ep,
                    failed_raw=failed_raw,
                    failure_category=fail_cat,
                    compacted_summary=comp_summary,
                    snapshot_revision=1,
                    proposal_raw=prop_raw,
                    repair_stage="schema_only",
                    backend_id=f"schema_only:{note}",
                    backend_meta={"gpu_vram_mib": 0, "host_rss_mib": 0.0, "latency_s": 0.0, "source_pin": "distillfall.pgrws_adapter"},
                    prompt_tokens=0,
                    completion_tokens=0,
                    split_guard=split_guard,
                    acp_client=acp,
                    session_id=session_id,
                )
                if rec["admitted"]:
                    schema_fixed += 1
                    continue
                feedback = f"schema_only_valid_but_{rec['reject_reason']}"
            else:
                feedback = f"schema_only_failed:{note}"

            # Stage B: Queue for minimal teacher repair on background NPU worker
            obs = strip_gold(ep)
            shortlist = shortlist_admissible_evidence(obs)
            queued_items.append(
                RepairQueueItem(
                    root_id=rid,
                    attempt=1,
                    feedback=feedback,
                    failure_id=failure_id,
                    payload={
                        "ep": dict(ep),
                        "failed_raw": failed_raw,
                        "failure_category": fail_cat,
                        "compacted_summary": comp_summary,
                        "shortlist": shortlist,
                        "prompt": build_minimal_repair_prompt(
                            obs,
                            compacted_summary=comp_summary,
                            failed_output=failed_raw,
                            failure_category=fail_cat,
                            shortlist=shortlist,
                        ),
                    },
                )
            )
    finally:
        if acp is not None:
            try:
                if session_id is not None:
                    acp.request("session/close", {"sessionId": session_id})
            finally:
                acp.close()

    return {
        "schema_attempted": schema_attempted,
        "schema_fixed": schema_fixed,
        "compacted_via_real_pocket_goblin": compacted_ok,
        "queued_for_teacher_repair": len(queued_items),
        "queue": MinimalRepairQueue(queued_items, max_attempts=2),
        "verifier_backend": "rust_goblin_gdk_acp" if (goblin_bin and goblin_bin.is_file()) else "python_offline_mirror",
    }
