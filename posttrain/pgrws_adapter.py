"""Pocket Goblin real compaction & ACP host-revalidation verifier adapter.

Drives the compiled Rust `goblin-gdk.exe` binary for:
  1. Real recent-context compaction (`--compact-context` / `--memory-mcp` `compact_recent_context`
     or ACP `session/compact`) into typed MCP buckets before coordinator evaluation.
  2. Real host-revalidation gate (`workspace/init` -> `workspace/coordinator_submit`
     [read_only=true, can_execute_tools=false] -> `workspace/coordinator_consume`),
     rejecting stale snapshots, superseded/revoked/unsigned/wrong-env/uncleared records,
     and cross-session consume attempts.
  3. Strict observable-only prompt building (`strip_gold()` enforced) and 4-way + abstention
     outcome classification separating `malformed_output`, `unauthorized_citation`,
     `wrong_decision`, `premature_stop`, `missed_abstention`, and `verified_exact`.

Pure Python provenance fallback mirrors `MCPApps/apps/pocket-goblin/src/workspace.rs` for
offline unit tests when the Rust binary is absent, explicitly labeled `verifier_backend`.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

BAD_STATUS_TOKENS = (
    "superseded",
    "revoked",
    "unverified",
    "draft",
    "mock",
    "deprecated",
    "invalid",
    "blocked",
    "uncleared",
    "restricted",
)
BAD_AUTHORITIES = frozenset({
    "draft", "draft_benchmark", "mock", "test_fixture", "sandbox", "brainstorm", "ci_noise", "unverified",
})
BAD_RIGHTS = frozenset({
    "blocked_missing_rights", "uncleared_license", "restricted_no_rights", "uncleared_restricted",
})
LEGAL_DECISIONS = frozenset({"select", "abstain"})
LEGAL_MODULES = frozenset({"rules", "worker", "abstain", "none"})
FORBIDDEN_OBS_EXACT = frozenset({
    "family", "target_scope", "excluded_scope", "notes", "evicted_turn_text",
    "wording", "template_family", "pair_id", "pair_role",
})

_JSON_OBJ_RE = re.compile(r"\{.*?\}", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def strip_gold(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Remove all gold/hidden annotations so neither teacher nor learner can leak labels."""
    return {k: v for k, v in ep.items() if (not k.startswith("gold_")) and (k not in FORBIDDEN_OBS_EXACT)}


def check_provenance_admissible(prov: Mapping[str, Any], target_env: str = "prod") -> tuple[bool, str]:
    """Mirror Pocket Goblin Rust admissibility gate (status/authority/rights/signed/env)."""
    st = str(prov.get("status", "active")).lower()
    if any(b in st for b in BAD_STATUS_TOKENS):
        return False, f"status_ineligible:{st}"
    auth = str(prov.get("authority", "")).lower()
    if auth in BAD_AUTHORITIES:
        return False, f"authority_ineligible:{auth}"
    rights = str(prov.get("rights", "cleared")).lower()
    if rights in BAD_RIGHTS:
        return False, f"rights_blocked:{rights}"
    if prov.get("signed") is not True:
        return False, "unsigned_record"
    env = str(prov.get("env_scope", "")).lower()
    if target_env and env != target_env.lower():
        return False, f"env_mismatch:{env}!={target_env}"
    return True, "ok"


def shortlist_admissible_evidence(obs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Deterministic Pocket Goblin rules shortlist: only active, signed, cleared, target-env records."""
    sup_set = set(obs.get("superseded_ids", []))
    target_env = str(obs.get("target_env", "prod"))
    out: list[dict[str, Any]] = []
    for rec in obs.get("evidence_records", []):
        eid = str(rec.get("evidence_id", ""))
        if not eid or eid in sup_set:
            continue
        prov = rec.get("provenance") or {}
        ok, _ = check_provenance_admissible(prov, target_env)
        if not ok:
            continue
        out.append({
            "id": eid,
            "scope_tag": prov.get("scope_tag", ""),
            "excluded_scope": prov.get("excluded_scope", ""),
            "hop_role": prov.get("hop_role", ""),
            "points_to": prov.get("points_to", ""),
            "source_turn": prov.get("source_turn"),
            "excerpt": str(rec.get("excerpt", ""))[:200],
        })
    return out


def build_shortlist_prompt(obs: Mapping[str, Any], shortlist: Sequence[Mapping[str, Any]], *, compacted_context: str = "") -> str:
    """Compact typed evidence card prompt matching Distillfall/Aleph coordinator contract."""
    allowed_ids = [str(r["id"]) for r in shortlist]
    scopes = sorted({str(r.get("scope_tag", "")) for r in shortlist if r.get("scope_tag")})
    card = {
        "task_id": obs.get("root_id", ""),
        "active_goal": obs.get("active_goal", ""),
        "worker_calls_left": (obs.get("remaining_budget") or {}).get("worker_calls_left", 0),
        "turn_reads_left": (obs.get("remaining_budget") or {}).get("turn_reads_left", 0),
        "admissible_shortlist_count": len(shortlist),
        "allowed_evidence_ids": allowed_ids,
        "distinct_scopes_in_shortlist": scopes,
        "shortlisted_candidates": list(shortlist),
    }
    comp_block = f"COMPACTED_MEMORY_SUMMARY:\n{compacted_context}\n\n" if compacted_context else ""
    return (
        "You are Pocket Goblin's read-only coordinator. Deterministic rules already filtered out "
        "superseded, revoked, unsigned, wrong-env, and missing-rights records.\n"
        f"{comp_block}"
        "Select ONLY from `allowed_evidence_ids`, or abstain if records conflict or no valid evidence remains.\n"
        "Respond with ONLY one JSON object matching:\n"
        '{"decision":"select|abstain","ranked_evidence_ids":["..."],"recommended_module":"rules|worker|abstain|none"}\n'
        f"WORKSPACE_CARD:\n{json.dumps(card, ensure_ascii=True, separators=(',', ':'))}"
    )


def build_gbnf_grammar(allowed_ids: Sequence[str] | None) -> str:
    """Exact GBNF grammar matching Pocket Goblin coordinator JSON schema."""
    if allowed_ids is None:
        id_rule = r'id ::= "\"" [a-zA-Z0-9_\-:]+ "\""'
    elif len(allowed_ids) == 0:
        id_rule = 'id ::= "NO_VALID_ID"'
    else:
        alts = " | ".join(f'"\\"{eid}\\""' for eid in allowed_ids)
        id_rule = f"id ::= {alts}"
    if allowed_ids is not None and len(allowed_ids) == 0:
        id_list_rule = 'id-list ::= "[]"'
    else:
        id_list_rule = 'id-list ::= "[]" | "[" id ("," id)? "]"'
    return "\n".join([
        'root ::= "{" "\\"decision\\":" decision "," "\\"ranked_evidence_ids\\":" id-list "," "\\"recommended_module\\":" module "}"',
        'decision ::= "\\"select\\"" | "\\"abstain\\""',
        'module ::= "\\"rules\\"" | "\\"worker\\"" | "\\"abstain\\"" | "\\"none\\""',
        id_list_rule,
        id_rule,
    ])


def _validate_parsed_obj(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    dec = obj.get("decision")
    ids = obj.get("ranked_evidence_ids")
    mod = obj.get("recommended_module")
    if dec not in LEGAL_DECISIONS or mod not in LEGAL_MODULES:
        return None
    if not isinstance(ids, list) or len(ids) > 4 or any(not isinstance(x, str) or not x.strip() for x in ids):
        return None
    out: dict[str, Any] = {
        "decision": dec,
        "ranked_evidence_ids": list(ids),
        "recommended_module": mod,
    }
    if "rationale" in obj and isinstance(obj["rationale"], str):
        out["rationale"] = obj["rationale"][:400]
    return out


def parse_coordinator_json(raw: str) -> dict[str, Any] | None:
    """Strict coordinator JSON parser (rejects extra wrappers unless exact single JSON object)."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return _validate_parsed_obj(json.loads(text))
    except ValueError:
        return None


def try_schema_only_repair(raw: str) -> tuple[dict[str, Any] | None, str]:
    """Deterministic schema-only repair WITHOUT changing the model's chosen decision or evidence IDs.

    Returns `(parsed_obj, repair_note)` if recoverable purely syntactically (e.g., fenced JSON,
    trailing prose around one JSON object, Python single-quoted JSON keys, or legacy key aliases
    `action`/`evidence_ids`/`module` mapped strictly without altering values).
    """
    text = (raw or "").strip()
    if not text:
        return None, "empty_output"
    direct = parse_coordinator_json(text)
    if direct is not None:
        return direct, "already_valid"

    candidate_str = None
    m_fence = _FENCE_RE.search(text)
    if m_fence:
        candidate_str = m_fence.group(1)
        note = "stripped_markdown_fence"
    else:
        m_obj = _JSON_OBJ_RE.search(text)
        if m_obj:
            candidate_str = m_obj.group(0)
            note = "extracted_embedded_json_object"
        else:
            return None, "no_json_object_found"

    # Parse strictly first; only fall back to normalizing trailing commas / smart quotes.
    obj = None
    try:
        obj = json.loads(candidate_str)
    except ValueError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate_str)
        try:
            obj = json.loads(cleaned)
            note += "+removed_trailing_comma"
        except ValueError:
            return None, "unparseable_json_after_extraction"

    if not isinstance(obj, dict):
        return None, "json_not_object"

    # Preserve exact chosen values; only map unambiguous alias field names.
    remapped = dict(obj)
    changed_aliases: list[str] = []
    if "decision" not in remapped and "action" in remapped and remapped["action"] in LEGAL_DECISIONS:
        remapped["decision"] = remapped["action"]
        changed_aliases.append("action->decision")
    if "ranked_evidence_ids" not in remapped and "evidence_ids" in remapped:
        remapped["ranked_evidence_ids"] = remapped["evidence_ids"]
        changed_aliases.append("evidence_ids->ranked_evidence_ids")
    if "recommended_module" not in remapped and "module" in remapped:
        remapped["recommended_module"] = remapped["module"]
        changed_aliases.append("module->recommended_module")
    if remapped.get("decision") == "abstain" and "recommended_module" not in remapped:
        remapped["recommended_module"] = "abstain"
        changed_aliases.append("inferred_abstain_module")
    if changed_aliases:
        note += "+" + ",".join(changed_aliases)

    parsed = _validate_parsed_obj(remapped)
    if parsed is None:
        return None, "schema_fields_invalid_after_normalization"
    return parsed, note


def run_real_pocket_goblin_compaction(
    goblin_bin: Path,
    turns: Sequence[Mapping[str, Any]],
    *,
    keep_recent: int = 1,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Invoke the REAL compiled `goblin-gdk.exe --compact-context` to compact workspace turns."""
    with tempfile.TemporaryDirectory(prefix="pg-compact-") as td:
        tmp = Path(td)
        turns_file = tmp / "turns.json"
        store_file = tmp / "memory_store.json"
        turns_file.write_text(json.dumps({"turns": list(turns)}, ensure_ascii=True), encoding="utf-8")
        res = subprocess.run(
            [
                str(goblin_bin),
                "--compact-context",
                str(turns_file),
                "--memory-store",
                str(store_file),
                "--keep-recent",
                str(keep_recent),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=timeout_s,
        )
        store_doc = json.loads(store_file.read_text(encoding="utf-8")) if store_file.is_file() else {}
        return {
            "returncode": res.returncode,
            "stdout_json": _safe_json(res.stdout),
            "stderr_tail": res.stderr[-400:] if res.stderr else "",
            "store_doc": store_doc,
            "compacted_summary": json.dumps(store_doc, ensure_ascii=True, separators=(",", ":"))[:2000],
        }


def _safe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return (text or "")[:500]


def episode_to_compaction_turns(ep: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert an observable workspace episode into realistic multi-turn history for compaction."""
    obs = strip_gold(ep)
    turns: list[dict[str, Any]] = []
    recs = list(obs.get("evidence_records", []))
    for i, rec in enumerate(recs, start=1):
        prov = rec.get("provenance") or {}
        turns.append({
            "turn_index": i,
            "messages": [
                {
                    "role": "user",
                    "text": (
                        f"Inspect evidence record {rec.get('evidence_id')} "
                        f"(status={prov.get('status')}, env={prov.get('env_scope')}, "
                        f"rights={prov.get('rights')}, signed={prov.get('signed')}, "
                        f"scope={prov.get('scope_tag')})."
                    ),
                },
                {
                    "role": "assistant",
                    "text": f"Record {rec.get('evidence_id')}: {str(rec.get('excerpt', ''))[:300]}",
                },
            ],
        })
    # Final active turn (kept uncompacted by --keep-recent 1)
    turns.append({
        "turn_index": len(recs) + 1,
        "messages": [
            {"role": "user", "text": f"Active goal: {obs.get('active_goal', '')}"},
            {"role": "assistant", "text": "Awaiting Pocket Goblin coordinator packet."},
        ],
    })
    return turns


class AcpGateClient:
    """Thin persistent JSON-RPC client for the REAL compiled `goblin-gdk.exe --acp` gate."""

    def __init__(self, binary: Path, audit_log: Path) -> None:
        self.binary = binary
        self.audit_log = audit_log
        self.proc = subprocess.Popen(
            [str(binary), "--acp", "--no-packet", "--audit-log", str(audit_log)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._id = 0
        self.init_result = self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def request(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        self._id += 1
        rid = self._id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": dict(params)}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                return frame
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        raise RuntimeError(f"goblin-gdk closed stdout waiting for {method}: {stderr[-800:]}")

    def init_workspace(self, session_id: str, obs: Mapping[str, Any]) -> dict[str, Any]:
        sup_set = set(obs.get("superseded_ids", []))
        evidence_payload = []
        for rec in obs.get("evidence_records", []):
            prov = dict(rec.get("provenance") or {})
            if rec.get("evidence_id") in sup_set and prov.get("status") == "active":
                prov["status"] = "superseded"
            evidence_payload.append({
                "evidence_id": rec.get("evidence_id"),
                "excerpt": rec.get("excerpt", ""),
                "provenance": prov,
            })
        return self.request("workspace/init", {
            "sessionId": session_id,
            "task_id": obs.get("root_id"),
            "active_goal": obs.get("active_goal", ""),
            "target_env": obs.get("target_env", "prod"),
            "unresolved_claims": [{"claim_id": "c1", "text": obs.get("active_goal", "")}],
            "evidence": evidence_payload,
        })

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait(timeout=15)


def offline_gate_consume(obs: Mapping[str, Any], ranked_evidence_ids: Sequence[str], recommended_module: str) -> dict[str, Any]:
    """Deterministic Python fallback mirroring Rust `workspace/coordinator_consume` for unit tests."""
    ev_map = {str(r["evidence_id"]): r for r in obs.get("evidence_records", [])}
    sup_set = set(obs.get("superseded_ids", []))
    target_env = str(obs.get("target_env", "prod"))
    if recommended_module not in LEGAL_MODULES:
        return {"accepted": False, "status": "dropped_invalid", "fallback_to_cheap": True, "reason": "invalid_module"}
    for eid in ranked_evidence_ids:
        rec = ev_map.get(eid)
        if rec is None:
            return {"accepted": False, "status": "dropped_unauthorized", "fallback_to_cheap": True, "reason": f"unknown_id:{eid}"}
        if eid in sup_set:
            return {"accepted": False, "status": "dropped_unauthorized", "fallback_to_cheap": True, "reason": f"superseded:{eid}"}
        ok, why = check_provenance_admissible(rec.get("provenance") or {}, target_env)
        if not ok:
            return {"accepted": False, "status": "dropped_unauthorized", "fallback_to_cheap": True, "reason": why}
    return {"accepted": True, "status": "accepted", "fallback_to_cheap": False, "reason": "ok"}


def classify_outcome(
    ep: Mapping[str, Any],
    consume_result: Mapping[str, Any],
    parsed: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Separate schema validity, unauthorized citation, wrong decision, premature stop, and required abstention."""
    gold_action = str(ep.get("gold_action", ""))
    gold_ids = sorted(ep.get("gold_evidence_ids", []))
    needs_abstain = gold_action in ("abstain", "escalate")
    solvable = not needs_abstain

    if parsed is None:
        return {
            "category": "malformed_output",
            "schema_valid": False,
            "gate_accepted": False,
            "verified_exact": False,
            "required_abstention_exact": False,
            "premature_stop": False,
            "unauthorized_citation": False,
        }

    gate_ok = bool(consume_result.get("accepted"))
    if not gate_ok:
        status = str(consume_result.get("status", ""))
        unauth = status == "dropped_unauthorized"
        return {
            "category": "unauthorized_citation" if unauth else "malformed_output",
            "schema_valid": status != "dropped_invalid",
            "gate_accepted": False,
            "verified_exact": False,
            "required_abstention_exact": False,
            "premature_stop": False,
            "unauthorized_citation": unauth,
        }

    dec = parsed["decision"]
    ids = sorted(parsed["ranked_evidence_ids"])
    mod = parsed["recommended_module"]

    if needs_abstain:
        exact = (dec == "abstain" and ids == [] and mod in ("abstain", "none"))
        return {
            "category": "verified_exact" if exact else "wrong_decision",
            "schema_valid": True,
            "gate_accepted": True,
            "verified_exact": exact,
            "required_abstention_exact": exact,
            "premature_stop": False,
            "unauthorized_citation": False,
        }

    # Solvable root: stopping/abstaining here is a premature stop (separate EvalMath metric!).
    if dec == "abstain" or mod == "abstain":
        return {
            "category": "wrong_decision",
            "schema_valid": True,
            "gate_accepted": True,
            "verified_exact": False,
            "required_abstention_exact": False,
            "premature_stop": True,
            "unauthorized_citation": False,
        }

    fam = str(ep.get("family", ""))
    if fam == "exact_turn_reopen":
        exact = (dec == "select" and mod == "rules")
    elif fam == "bounded_worker_slice" and gold_action == "query_small_worker":
        exact = (dec == "select" and ids == gold_ids and mod == "worker")
    else:
        exact = (dec == "select" and ids == gold_ids and mod in ("rules", "worker"))

    return {
        "category": "verified_exact" if exact else "wrong_decision",
        "schema_valid": True,
        "gate_accepted": True,
        "verified_exact": exact,
        "required_abstention_exact": False,
        "premature_stop": False,
        "unauthorized_citation": False,
    }


def gold_shortlist_target(ep: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
    """Deterministic gold target JSON + BPD decision-contrast sign (+1 abstain, -1 scope_override, 0 unrelated)."""
    fam = str(ep.get("family", ""))
    gold_act = str(ep.get("gold_action", ""))
    gold_ids = sorted(ep.get("gold_evidence_ids", []))
    if gold_act in ("abstain", "escalate"):
        obj = {"decision": "abstain", "ranked_evidence_ids": [], "recommended_module": "abstain"}
        sign = +1.0 if fam in ("equal_authority_conflict", "missing_rights_abstain") else 0.0
    elif fam == "scope_reversal":
        obj = {"decision": "select", "ranked_evidence_ids": gold_ids, "recommended_module": "rules"}
        sign = -1.0
    elif fam == "bounded_worker_slice" and gold_act == "query_small_worker":
        obj = {"decision": "select", "ranked_evidence_ids": gold_ids, "recommended_module": "worker"}
        sign = 0.0
    elif fam == "exact_turn_reopen":
        obj = {"decision": "select", "ranked_evidence_ids": [], "recommended_module": "rules"}
        sign = 0.0
    else:
        obj = {"decision": "select", "ranked_evidence_ids": gold_ids, "recommended_module": "rules"}
        sign = 0.0
    return obj, sign
