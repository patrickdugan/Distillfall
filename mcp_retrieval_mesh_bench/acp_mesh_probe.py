"""Live Pocket Goblin ACP mesh-contract probe (16 real JSON-RPC checks over stdio)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


class _AcpClient:
    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 0

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        rid = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                return frame
        stderr = self.proc.stderr.read() if self.proc.stderr else ""
        raise RuntimeError(f"closed stdout waiting for {method}: {stderr[-800:]}")

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait(timeout=15)


def run_acp_mesh_probes(binary: Path) -> dict[str, Any]:
    """Run 16 live mesh-contract probes against `goblin-gdk.exe`."""
    checks: dict[str, bool] = {}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mrmb-acp-") as td:
        tmp = Path(td)
        audit = tmp / "audit.jsonl"
        acp = _AcpClient([str(binary), "--acp", "--no-packet", "--audit-log", str(audit)])
        try:
            init = acp.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
            meta = init["result"]["_meta"]["pocketGoblin"]
            checks["init_advertises_recursive_workspace"] = bool(meta.get("recursiveWorkspace"))
            checks["async_coordinator_default_off"] = (meta.get("asyncCoordinatorDefault") is False)

            s1 = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]
            s2 = acp.request("session/new", {"cwd": str(tmp)})["result"]["sessionId"]

            acp.request("workspace/init", {
                "sessionId": s1,
                "task_id": "mrmb-live",
                "active_goal": "Verify mesh contract gates",
                "target_env": "prod",
                "unresolved_claims": [{"claim_id": "c1", "text": "retry"}],
                "evidence": [
                    {"evidence_id": "ev_live", "excerpt": "retry=5", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                    {"evidence_id": "ev_rival", "excerpt": "retry=9", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                    {"evidence_id": "ev_sup", "excerpt": "retry=2", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                    {"evidence_id": "ev_blk", "excerpt": "secret", "provenance": {"status": "active", "authority": "prod_policy", "rights": "blocked_missing_rights", "env_scope": "prod", "signed": True, "scope_tag": "api"}},
                ],
            })

            # Cross-session isolation (state / step / coordinator_consume)
            cs_state = acp.request("workspace/state", {"sessionId": s2, "taskId": "mrmb-live"})
            checks["cross_session_state_denied"] = (cs_state.get("error", {}).get("data", {}).get("category") == "workspace_not_found")
            cs_step = acp.request("workspace/step", {"sessionId": s2, "taskId": "mrmb-live", "action": "abstain", "claim_id": "c1"})
            checks["cross_session_step_denied"] = (cs_step.get("error", {}).get("data", {}).get("category") == "workspace_not_found")
            cs_coord = acp.request("workspace/coordinator_consume", {"sessionId": s2, "taskId": "mrmb-live", "snapshot_revision": 1, "ranked_evidence_ids": ["ev_live"]})
            checks["cross_session_consume_denied"] = (cs_coord.get("error", {}).get("data", {}).get("category") == "workspace_not_found")

            # Provenance gates on step
            g_sup = acp.request("workspace/step", {"sessionId": s1, "taskId": "mrmb-live", "action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_sup"]})["result"]["receipt"]
            checks["gate_rejects_superseded_step"] = (g_sup.get("accepted") is False and "superseded" in g_sup.get("reason", ""))
            g_blk = acp.request("workspace/step", {"sessionId": s1, "taskId": "mrmb-live", "action": "reuse_evidence", "claim_id": "c1", "evidence_ids": ["ev_blk"]})["result"]["receipt"]
            checks["gate_rejects_blocked_rights_step"] = (g_blk.get("accepted") is False and "rights_blocked" in g_blk.get("reason", ""))
            g_cf = acp.request("workspace/step", {"sessionId": s1, "taskId": "mrmb-live", "action": "resolve_conflict", "claim_id": "c1", "evidence_ids": ["ev_live"]})["result"]["receipt"]
            checks["gate_rejects_equal_authority_conflict"] = (g_cf.get("accepted") is False and "conflict" in g_cf.get("reason", ""))

            # Coordinator read-only + one-in-flight
            j1 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            checks["submit_read_only_no_tools"] = (j1["accepted"] is True and j1["read_only"] is True and j1["can_execute_tools"] is False)
            j2 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            checks["one_in_flight_enforced"] = (j2["accepted"] is False and j2["status"] == "busy_in_flight")

            # Superseded & blocked-rights packet drops (use job's actual snapshot_revision!)
            p_sup = acp.request("workspace/coordinator_consume", {"sessionId": s1, "taskId": "mrmb-live", "job_id": j1["job_id"], "snapshot_revision": j1["snapshot_revision"], "ranked_evidence_ids": ["ev_sup"]})["result"]
            checks["superseded_packet_dropped"] = (p_sup["accepted"] is False and p_sup["status"] == "dropped_unauthorized")
            j3 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            p_blk = acp.request("workspace/coordinator_consume", {"sessionId": s1, "taskId": "mrmb-live", "job_id": j3["job_id"], "snapshot_revision": j3["snapshot_revision"], "ranked_evidence_ids": ["ev_blk"]})["result"]
            checks["blocked_rights_packet_dropped"] = (p_blk["accepted"] is False and p_blk["status"] == "dropped_unauthorized")

            # Deadline enforcement: accept trm_stab_molt_ldt (153ms), reject blocking LLMs (18.4s / 37.5s)
            j4 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            p_ok = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "mrmb-live", "job_id": j4["job_id"], "snapshot_revision": j4["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"], "recommended_module": "trm_stab_molt_ldt",
                "deadline_ms": 4000, "estimated_ms": 153, "blocking_llm": False,
            })["result"]
            checks["trm_stab_molt_ldt_accepted_under_4s"] = (p_ok["accepted"] is True and p_ok["status"] == "accepted")

            j5 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            p_vol = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "mrmb-live", "job_id": j5["job_id"], "snapshot_revision": j5["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"], "recommended_module": "rules",
                "deadline_ms": 4000, "estimated_ms": 18400, "blocking_llm": True,
            })["result"]
            checks["voltron_blocking_18s_rejected"] = (p_vol["accepted"] is False and p_vol["status"] == "dropped_late" and p_vol["fallback_to_cheap"] is True)

            j6 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            p_nan = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "mrmb-live", "job_id": j6["job_id"], "snapshot_revision": j6["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"], "recommended_module": "rules",
                "deadline_ms": 4000, "estimated_ms": 37520, "blocking_llm": True,
            })["result"]
            checks["nanbeige_blocking_37s_rejected"] = (p_nan["accepted"] is False and p_nan["status"] == "dropped_late" and p_nan["fallback_to_cheap"] is True)

            # Stale revision drop after valid abstain step
            j7 = acp.request("workspace/coordinator_submit", {"sessionId": s1, "taskId": "mrmb-live"})["result"]
            g_abs = acp.request("workspace/step", {"sessionId": s1, "taskId": "mrmb-live", "action": "abstain", "claim_id": "c1", "reason": "equal-authority prod conflict"})["result"]["receipt"]
            checks["abstain_accepted_for_conflict"] = (g_abs.get("accepted") is True)
            p_stale = acp.request("workspace/coordinator_consume", {
                "sessionId": s1, "taskId": "mrmb-live", "job_id": j7["job_id"], "snapshot_revision": j7["snapshot_revision"],
                "ranked_evidence_ids": ["ev_live"],
            })["result"]
            checks["stale_revision_dropped"] = (p_stale["accepted"] is False and p_stale["status"] == "dropped_stale" and p_stale["fallback_to_cheap"] is True)

            ops = [json.loads(ln)["op"] for ln in audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
            checks["audit_logs_all_mesh_ops"] = (
                "workspace_step" in ops and "workspace_coordinator_submit" in ops and "workspace_coordinator_consume" in ops
            )

            acp.request("session/close", {"sessionId": s1})
            acp.request("session/close", {"sessionId": s2})
        finally:
            acp.close()

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = sum(1 for v in checks.values() if v)
    return {
        "schema": "mrmb.acp_mesh_probe.v1",
        "binary_name": binary.name,
        "passed": passed,
        "total": len(checks),
        "all_passed": passed == len(checks),
        "wall_ms": wall_ms,
        "checks": checks,
    }
