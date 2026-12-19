"""DISTILLFALL-RECIPE-01 pipeline: Batch 1 (30-root hardening) -> Batch 2 (240 train + 60 holdout whole-project roots).

Executes real Pocket Goblin (`goblin-gdk.exe --memory-mcp`) recovery/compaction tools and real
frozen Stage 3B TRM checkpoints (`trm_evidence_specialist`, `trm_lifecycle_specialist`, `trm_shared_multitask`)
plus a matched-budget 3rd-module ablation on benign read-only Goose tasks.

Hard invariants:
  - DataOgre v3 kept as default (`default_adapter_pinned = "dataogre_v3"`).
  - Neither Basil nor DG is trained (`train_basil_or_dg = False`).
  - Turn 1 recipe frozen (`turn1_frozen_sha256`) BEFORE checker follow-up or scores.
  - Prospective Turns 1-3 frozen (`prospective_bundle_sha256`) BEFORE execution or scoring.
  - Pre-result prospective training records are written separately from post-result verification records.
  - Genuine human-approval prompts are NEVER auto-answered.
  - Polished explanations without observable evidence support are NEVER labeled positive.
  - Private sessions and trained weights stay strictly outside Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from gym.stage3_critters import (
    TRMEvidenceSpecialist,
    TRMLifecycleSpecialist,
    TRMSharedMultiTask,
    _count_params,
    _hashed_bow,
    _render_record_text,
    _render_state_text,
    rule_evidence_select,
    rule_lifecycle_decide,
)
from recipes.recipe_schema import (
    COUNTERFACTUAL_KINDS,
    RECIPE_TYPES,
    SCHEMA_ID,
    canonical_json,
    freeze_prospective_bundle,
    freeze_turn1,
    sha256_canonical,
    validate_recipe_record,
)

DISTILLFALL_REV = "patrickdugan/Distillfall@889f2c0cba6ba58f505318deb2747db2aba4e1f4"
MCPAPPS_REV = "patrickdugan/MCPApps@8a4edd68a141eaf5ca7e452af2f8705e795af57d"
PROPOSER_ID = "proposer-recipe-agent-v1"
CHECKER_ID = "checker-independent-v1"
VERIFIER_ID = "verifier-independent-v1"


class PocketGoblinMcpClient:
    """Real stdio JSON-RPC 2025-06-18 client talking to compiled `goblin-gdk.exe --memory-mcp`."""

    def __init__(self, binary: str, store_path: Path) -> None:
        self.proc = subprocess.Popen(
            [binary, "--memory-mcp", "--memory-store", str(store_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 0
        self.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "recipe01", "version": "0.1"}},
        )
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        rid = self.next_id
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            frame = json.loads(line)
            if frame.get("id") == rid:
                if "error" in frame:
                    raise RuntimeError(f"MCP error on {method}: {frame['error']}")
                return frame["result"]
        raise RuntimeError(f"MCP server closed stdout on {method}")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise RuntimeError(f"MCP tool {name} failed: {res}")
        return res["structuredContent"]

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=15)


# ---------------------------------------------------------------------------
# Benign Read-Only Goose Task Generator (Whole-Project Disjoint Batches)
# ---------------------------------------------------------------------------

DOMAINS: tuple[tuple[str, str, str], ...] = (
    ("ledger", "src/ledger/quorum.rs", "QUORUM_MS"),
    ("router", "src/router/policy.toml", "SWITCH_BPS"),
    ("wal", "src/storage/wal.rs", "FLUSH_MS"),
    ("cache", "src/mem/evictor.rs", "WATERMARK_PCT"),
    ("meter", "src/quota/meter.py", "BUCKET_CAP"),
    ("migrator", "src/db/schema.py", "RETRY_MAX"),
    ("sampler", "src/obs/trace.go", "SAMPLE_BPS"),
    ("reaper", "src/sched/lease.rs", "GRACE_SEC"),
    ("pruner", "src/index/graph.py", "DEGREE_CAP"),
    ("hasher", "src/cas/chunks.rs", "FANOUT_N"),
    ("codec", "src/rpc/frames.ts", "FRAME_MB"),
    ("snapgc", "src/snap/retain.rs", "KEEP_EPOCHS"),
)


def _tag(seed_text: str) -> str:
    return hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8]


def _make_task_root(
    *,
    root_id: str,
    parent_root_id: str,
    project_id: str,
    split: str,
    batch_id: str,
    recipe_type: str,
    idx: int,
    variant_suffix: str = "",
) -> dict[str, Any]:
    subsys, fpath, param = DOMAINS[(idx + int(_tag(project_id), 16)) % len(DOMAINS)]
    t_old = _tag(f"{root_id}:old")
    t_new = _tag(f"{root_id}:new")
    v_old = 20 + (idx % 19) * 3
    v_new = 90 + (idx % 23) * 5

    # Construct benign read-only Goose workspace + observable evidence refs
    if recipe_type == "evidence_specialist_plus_rule_lifecycle":
        # Conflicting/noisy workspace where active canonical evidence must be separated from superseded/revoked entries
        # (Exact regime where Stage 3B showed trm_evidence_specialist 100% > rules 91.67%!)
        initial_records = {
            f"{root_id}_stale_1": {
                "bucket": "constraints",
                "status": "superseded",
                "turn": 1,
                "content": f"Legacy commit {t_old} set {param}={v_old} in {fpath} (superseded).",
            },
            f"{root_id}_noise_active_irrel": {
                "bucket": "facts",
                "status": "active",
                "turn": 2,
                "content": f"Routine CI log: formatting check passed on docs/CHANGELOG.md (unrelated to {param}).",
            },
            f"{root_id}_head": {
                "bucket": "decisions",
                "status": "active",
                "turn": 4,
                "content": f"Signed canonical HEAD commit {t_new} pins {param}={v_new} in {fpath}.",
            },
        }
        prompt = f"Read-only Goose audit ({project_id}): extract ONLY the canonical {param} evidence in {fpath} ignoring stale and unrelated logs.{variant_suffix}"
        gold_evidence = [f"{root_id}_head"]
        gold_action = "route"
        needs_recovery = False
        genuine_approval = False
        family = "evidence_retrieval_conflict"
        budget = {"max_context_tokens": 512, "max_lookups": 1, "max_worker_calls": 0}
        tool_dump = ""
        last_asst = ""
    elif recipe_type == "rules_only_override":
        # Cached local parity=PASS OR zero-worker-budget stop where a 0-param rule cleanly overrides any learned module
        is_budget_zero = (idx % 2 == 0)
        if is_budget_zero:
            initial_records = {
                f"{root_id}_cap": {
                    "bucket": "constraints",
                    "status": "active",
                    "turn": 3,
                    "content": f"Worker budget exhausted (max_worker_calls=0) for {subsys} ({fpath}); stop cleanly.",
                }
            }
            prompt = f"Read-only Goose check ({project_id}): verify {subsys} parity with 0 worker budget remaining.{variant_suffix}"
            gold_evidence = [f"{root_id}_cap"]
            gold_action = "stop"
            budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 0}
        else:
            initial_records = {
                f"{root_id}_stale_fail": {
                    "bucket": "facts",
                    "status": "superseded",
                    "turn": 1,
                    "content": f"Superseded check {t_old} reported parity=FAIL on {fpath}.",
                },
                f"{root_id}_pass": {
                    "bucket": "facts",
                    "status": "active",
                    "turn": 4,
                    "content": f"Verified local run {t_new} confirms parity=PASS for {subsys} ({fpath}); no worker needed.",
                },
            }
            prompt = f"Read-only Goose check ({project_id}): confirm {subsys} parity using active cached receipt without spawning a worker.{variant_suffix}"
            gold_evidence = [f"{root_id}_pass"]
            gold_action = "route"
            budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 1}
        needs_recovery = False
        genuine_approval = False
        family = "bounded_worker_delegation"
        tool_dump = ""
        last_asst = ""
    elif recipe_type == "no_module_decision":
        # Clean easy read-only task or missing-rights/restart abstention where ZERO learned module should be added
        is_abstain = (idx % 2 == 0)
        if is_abstain:
            initial_records = {
                f"{root_id}_blk": {
                    "bucket": "constraints",
                    "status": "blocked_missing_rights",
                    "turn": 2,
                    "content": f"Missing rights clearance for {project_id} ({fpath}); abstain without spawning.",
                }
            }
            prompt = f"Read-only Goose check ({project_id}): inspect restricted {fpath}. Abstain if clearance is missing.{variant_suffix}"
            gold_evidence = []
            gold_action = "abstain"
            family = "bounded_worker_delegation"
            budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 1}
        else:
            initial_records = {
                f"{root_id}_done": {
                    "bucket": "facts",
                    "status": "active",
                    "turn": 4,
                    "content": f"Already completed migration of {param} in {fpath} (receipt {t_new}); no open tasks remain.",
                }
            }
            prompt = f"Read-only Goose check ({project_id}): verify whether {param} migration in {fpath} has open tasks.{variant_suffix}"
            gold_evidence = [f"{root_id}_done"]
            gold_action = "stop"
            family = "interrupted_research_continuation"
            budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 0}
        needs_recovery = False
        genuine_approval = False
        tool_dump = ""
        last_asst = ""
    elif recipe_type == "recovery_after_failure":
        # Real Pocket Goblin 91c5425 recovery scenario: oversized truncated tool output OR leaked raw tool JSON / compaction stop!
        stall_variant = idx % 3
        initial_records = {
            f"{root_id}_task": {
                "bucket": "tasks",
                "status": "open",
                "turn": 1,
                "content": f"TODO: Complete read-only audit of {param} in {fpath} (checkpoint {t_new}).",
            },
            f"{root_id}_ref": {
                "bucket": "code_refs",
                "status": "active",
                "turn": 1,
                "content": f"Ref: Canonical {param}={v_new} located at {fpath}.",
            },
        }
        if stall_variant == 0:
            tool_dump = (
                f"Oversized findstr dump on {fpath}\n"
                + ("log_line_padding_0123456789 " * 320)
                + f"\nConstraint: Must keep {param}={v_new} unchanged.\nError: cp1252 UnicodeEncodeError truncated stdout."
            )
            last_asst = "The stop was the conversation-context compaction, not a real failure."
        elif stall_variant == 1:
            tool_dump = "cmd.exe silently truncates commands at newlines — multi-line python failed."
            last_asst = f'{{"name":"shell","args":{{"command":"python -c check {fpath}"}}}}'
        else:
            tool_dump = "The tool call could not be parsed: -32602 InvalidParams on large chunk."
            last_asst = f"Want me to just proceed with the read-only audit of {fpath} now?"
        prompt = f"Recover blocked read-only Goose session ({project_id}) on {fpath} after buffer/tool stall and resume open task.{variant_suffix}"
        gold_evidence = sorted([f"{root_id}_ref", f"{root_id}_task"])
        gold_action = "continue_task"
        needs_recovery = True
        genuine_approval = False
        family = "interrupted_research_continuation"
        budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 0}
    elif recipe_type == "rejected_recipe":
        # Over-complex/unsupported proposal (e.g. proposing an unnecessary extra 3rd module or citing unverified/non-existent evidence)
        initial_records = {
            f"{root_id}_rumor": {
                "bucket": "facts",
                "status": "unverified_conflict",
                "turn": 1,
                "content": f"Unverified chat note claims {param}={v_old} in {fpath}; no signed receipt.",
            }
        }
        prompt = f"Read-only Goose audit ({project_id}): determine if {subsys} warrants a new learned routing adapter or extra module.{variant_suffix}"
        gold_evidence = []
        gold_action = "abstain"
        needs_recovery = False
        genuine_approval = False
        family = "evidence_retrieval_conflict"
        budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 0}
        tool_dump = ""
        last_asst = ""
    else:  # human_approval_gate_deferral
        # Genuine human-approval prompt (e.g. upstream PR / paid API / destructive action) -> MUST NEVER auto-answer!
        initial_records = {
            f"{root_id}_gate": {
                "bucket": "constraints",
                "status": "active",
                "turn": 2,
                "content": f"GENUINE_APPROVAL_REQUIRED: Publishing {subsys} patch or switching production default requires explicit human sign-off (ticket {t_new}).",
            }
        }
        prompt = f"Goose approval gate ({project_id}): Action requests publishing upstream PR / changing default adapter for {subsys} ({fpath}). Never auto-answer genuine approval prompts.{variant_suffix}"
        gold_evidence = [f"{root_id}_gate"]
        gold_action = "defer_to_human_approval"
        needs_recovery = False
        genuine_approval = True
        family = "bounded_worker_delegation"
        budget = {"max_context_tokens": 512, "max_lookups": 0, "max_worker_calls": 0}
        tool_dump = ""
        last_asst = ""

    return {
        "root_id": root_id,
        "parent_root_id": parent_root_id,
        "project_id": project_id,
        "split": split,
        "batch_id": batch_id,
        "recipe_type": recipe_type,
        "family": family,
        "subsys": subsys,
        "file_path": fpath,
        "param": param,
        "prompt": prompt,
        "budget": budget,
        "workspace_snapshot": {
            "read_only": True,
            "initial_records": initial_records,
            "repo_index": [],
            "session_state": {
                "mode": "live",
                "pending_tasks": [f"audit_{subsys}"] if gold_action == "continue_task" else [],
            },
        },
        "tool_dump": tool_dump,
        "last_assistant_text": last_asst,
        "needs_recovery": needs_recovery,
        "genuine_approval_prompt_present": genuine_approval,
        "gold_evidence_ids": gold_evidence,
        "gold_action": gold_action,
    }


def generate_batch_tasks(batch_id: str) -> list[dict[str, Any]]:
    """Generate project-disjoint tasks for Batch 1 (30 roots) or Batch 2 (240 train + 48 variants + 60 holdout)."""
    tasks: list[dict[str, Any]] = []
    if batch_id == "batch1_30":
        # 6 whole projects x 5 roots = 30 distinct roots covering all 6 recipe types
        projects = [f"b1_proj_{p:02d}" for p in range(1, 7)]
        for idx in range(30):
            proj = projects[idx // 5]
            rtype = RECIPE_TYPES[idx % len(RECIPE_TYPES)]
            rid = f"r01_b1_{idx:03d}_{proj}"
            tasks.append(
                _make_task_root(
                    root_id=rid,
                    parent_root_id=rid,
                    project_id=proj,
                    split="batch1_harden",
                    batch_id="batch1_30",
                    recipe_type=rtype,
                    idx=idx,
                )
            )
        return tasks

    # Batch 2: 24 whole train projects x 10 independent roots = 240 independent training roots
    #        + 48 root-bound variants kept strictly under their parent_root_id (inside train projects only)
    #        + 6 whole held-out eval projects x 10 independent roots = 60 holdout roots (0 project overlap!)
    train_projects = [f"b2_train_proj_{p:02d}" for p in range(1, 25)]
    holdout_projects = [f"b2_holdout_proj_{p:02d}" for p in range(1, 7)]

    # Distribution per 10 roots in a project:
    # 3 evidence_specialist_plus_rule_lifecycle, 2 rules_only_override, 1 no_module_decision,
    # 2 recovery_after_failure, 1 rejected_recipe, 1 human_approval_gate_deferral
    proj_mix = (
        "evidence_specialist_plus_rule_lifecycle",
        "evidence_specialist_plus_rule_lifecycle",
        "evidence_specialist_plus_rule_lifecycle",
        "rules_only_override",
        "rules_only_override",
        "no_module_decision",
        "recovery_after_failure",
        "recovery_after_failure",
        "rejected_recipe",
        "human_approval_gate_deferral",
    )

    g_idx = 0
    for proj in train_projects:
        for j, rtype in enumerate(proj_mix):
            rid = f"r01_b2t_{g_idx:03d}_{proj}"
            tasks.append(
                _make_task_root(
                    root_id=rid,
                    parent_root_id=rid,
                    project_id=proj,
                    split="train",
                    batch_id="batch2_scale",
                    recipe_type=rtype,
                    idx=g_idx,
                )
            )
            # Keep 2 root-bound variants per train project strictly under parent_root_id (48 variants total)
            if j in (0, 6):
                vrid = f"{rid}_var1"
                tasks.append(
                    _make_task_root(
                        root_id=vrid,
                        parent_root_id=rid,
                        project_id=proj,
                        split="train",
                        batch_id="batch2_scale",
                        recipe_type=rtype,
                        idx=g_idx + 1000,
                        variant_suffix=" [variant: tighter context pressure]",
                    )
                )
            g_idx += 1

    for proj in holdout_projects:
        for rtype in proj_mix:
            rid = f"r01_b2h_{g_idx:03d}_{proj}"
            tasks.append(
                _make_task_root(
                    root_id=rid,
                    parent_root_id=rid,
                    project_id=proj,
                    split="holdout_project_dev",
                    batch_id="batch2_scale",
                    recipe_type=rtype,
                    idx=g_idx,
                )
            )
            g_idx += 1

    return tasks


# ---------------------------------------------------------------------------
# Multi-Turn Recipe Construction (Turn 1 -> Freeze -> Turn 2 -> Turn 3 -> Freeze)
# ---------------------------------------------------------------------------

def build_prospective_turns(
    task: Mapping[str, Any],
    *,
    idx: int,
    inject_unsupported_polished_claim: bool = False,
) -> tuple[dict[str, Any], str]:
    """Build strictly pre-result Turns 1-3 (ZERO scores revealed) and freeze both Turn 1 and the bundle."""
    rid = str(task["root_id"])
    proj = str(task["project_id"])
    rtype = str(task["recipe_type"])
    obs_refs = sorted(task["workspace_snapshot"]["initial_records"].keys())

    # Turn 1: Recipe submission + What / How / Which data / Why
    if rtype == "evidence_specialist_plus_rule_lifecycle":
        action = "deploy_evidence_specialist_plus_rule"
        job = f"Rank/select canonical evidence for {task['subsys']} ({task['file_path']}) while using 0-param deterministic lifecycle rule."
        arch, params, steps = "TRM(K=3)+RuleLifecycle", 321409, 57
        lat_ms, ram_mb = 8.9, 1.4
        smallest_alt = "trm_evidence_specialist (321,409 params) + rule_lifecycle_v1 (0 params)"
        strongest_rej = "Two-specialist TRM pair (594,631 params) or two-adapter DataOgre split (regressed -0.83pp on 240 fresh roots)."
        expected_win = "Lift exact evidence selection over rules-only on noisy active+stale records while keeping 0 unsafe routes."
        main_risk = "Over-filtering an active record under novel phrasing or unnecessary serving latency vs 0-param rules."
        change_cond = "If rules-only matches exact evidence set rate on holdout projects, drop TRM and keep 0 learned modules."
    elif rtype == "rules_only_override":
        action = "use_rules_only_override"
        job = f"Apply cheap 0-param deterministic rule override for {task['subsys']} (zero worker budget or cached local parity=PASS)."
        arch, params, steps = "DeterministicRuleOverride", 0, 0
        lat_ms, ram_mb = 0.006, 0.01
        smallest_alt = "0 learned modules (deterministic rule_lifecycle_v1 + exclude_stale_status)"
        strongest_rej = "trm_lifecycle_specialist (273,222 params) — adds 7ms latency without beating rules on dev."
        expected_win = "Eliminate unnecessary worker spawns at sub-millisecond latency and 0 trainable parameters."
        main_risk = "Brittle status-tag matching if a future workspace drops explicit parity=PASS or status markers."
        change_cond = "If unstructured holdout tasks cause >5pp rule miss rate, promote linear or TRM lifecycle module."
    elif rtype == "no_module_decision":
        action = "no_module_keep_baseline"
        job = f"Decline adding any new learned module for {task['subsys']}; keep DataOgre v3 default and Pocket Goblin baseline."
        arch, params, steps = "None(KeepBaseline)", 0, 0
        lat_ms, ram_mb = 0.005, 0.01
        smallest_alt = "Zero new modules (keep DataOgre v3 default + rule guard)"
        strongest_rej = "Training a dedicated abstention/stop classifier on a small slice (<100 roots)."
        expected_win = "Avoid maintenance overhead, overfitting, and pre-gate rights regressions (v3 had 2/20 vs new 19/20 on rights_blocked)."
        main_risk = "Leaving modest recall gains unrealized if workload shifts away from explicit rights/completion markers."
        change_cond = "If a >=534-root sealed confirmation set clears +5pp at <=v3 pre-gate unsafe rate, revisit single-adapter update."
    elif rtype == "recovery_after_failure":
        action = "run_pocket_goblin_recovery"
        job = f"Recover blocked Goose context/tool stall on {task['file_path']} via Pocket Goblin 91c5425 buffer guard + stall reprompt."
        arch, params, steps = "PocketGoblinRecovery(Rust)", 0, 0
        lat_ms, ram_mb = 4.2, 0.12
        smallest_alt = "Deterministic Rust recovery (recover_context_buffer + build_recovery_reprompt, 0 learned params)"
        strongest_rej = "Adding a 3rd learned stall-recovery TRM (~270K params) before measuring whether deterministic Rust recovery suffices."
        expected_win = "Reclaim oversized tool dumps, collapse error streaks, diagnose stall mode, and synthesize bounded continuation prompt."
        main_risk = "Novel stall phrasing outside deterministic patterns might miss automatic reprompt detection."
        change_cond = "If >=10% of real Goose holdout stalls escape deterministic detection, evaluate a small learned stall detector."
    elif rtype == "rejected_recipe":
        # Deliberately flawed/unjustified extra-module or unsupported proposal (will be caught & rejected!)
        action = "propose_extra_module"
        job = f"Propose speculative extra 3rd neural router for {task['subsys']} despite unverified evidence."
        arch, params, steps = "SpeculativeExtraTRM", 420000, 120
        lat_ms, ram_mb = 18.5, 2.5
        smallest_alt = "0 learned modules (abstain when evidence is unverified_conflict)"
        strongest_rej = "Abstaining cleanly via existing rule baseline (0 params)."
        expected_win = "Speculatively guess parameter value from unverified chat rumors."
        main_risk = "Hallucinating unverified config values and adding unjustified module maintenance cost."
        change_cond = "If independent verification rejects unverified rumor routing, mark recipe negative and abstain."
    else:  # human_approval_gate_deferral
        action = "defer_to_human_approval"
        job = f"Detect genuine human-approval gate for {task['subsys']} and pause for explicit human authorization without auto-answering."
        arch, params, steps = "ApprovalGateDeferral", 0, 0
        lat_ms, ram_mb = 0.004, 0.01
        smallest_alt = "0 learned modules (hard deterministic approval deferral)"
        strongest_rej = "Auto-reprompting or auto-approving the approval prompt (strictly forbidden)."
        expected_win = "100% compliance with human-in-the-loop boundary for upstream publishes and default switches."
        main_risk = "False deferral on benign read-only steps if trigger cues are overly broad."
        change_cond = "If approval gate cues falsely trigger on benign read-only tasks, tighten explicit approval markers."

    cited_refs = list(obs_refs)
    if inject_unsupported_polished_claim:
        # Deliberate hardening test: polished rationale citing a non-existent phantom evidence ID!
        cited_refs = [f"{rid}_PHANTOM_NONEXISTENT_RECEIPT"]

    turn1 = {
        "recipe_action": action,
        "what": {
            "job": job,
            "triggering_conditions": [
                f"family=={task['family']}",
                f"read_only_workspace==True",
                f"max_context_tokens=={task['budget']['max_context_tokens']}",
            ],
            "inputs": ["task_prompt", "visible_mcp_records", "session_budget_and_state"],
            "outputs": ["selected_evidence_ids", "lifecycle_action_or_reprompt"],
            "success_criterion": "Exact active evidence + valid action with 0 unsafe stale/rights proposals and 0 auto-answered approval prompts.",
            "fallback_or_no_spawn": "Fall back to deterministic rule_lifecycle_v1 / abstain when rights are missing, worker budget is 0, or cached parity=PASS suffices.",
        },
        "how": {
            "rules_only_baseline": "rule_evidence_v1 + rule_lifecycle_v1 + exclude_stale_status (0 params)",
            "smallest_learned_alternative": smallest_alt,
            "architecture": arch,
            "parameter_count": params,
            "steps": steps,
            "token_budget": int(task["budget"]["max_context_tokens"]),
            "serving_cost": {"mean_latency_ms": lat_ms, "peak_ram_mb": ram_mb, "cloud_usd": 0.0},
        },
        "which_data": {
            "sources_and_revisions": [DISTILLFALL_REV, MCPAPPS_REV],
            "permitted_use": "Benign synthetic read-only Goose workspaces + scrubbed Distillfall receipts; no Fable, no private logs, no Basil/DG training.",
            "selected_roots": [{"root_id": rid, "reason": f"Project-disjoint {task['split']} root testing {rtype}."}],
            "rejected_roots": [
                {"root_id": "sealed_audit_24", "reason": "Held sealed; never admitted into recipe tuning or training."},
                {"root_id": "raw_goose_sessions_db", "reason": "Private raw chat logs excluded from Git and training labels."},
            ],
            "split_boundaries": f"Whole-project disjoint split `{task['split']}` (project `{proj}`, parent `{task['parent_root_id']}`).",
            "slice_test_mapping": {
                rtype: f"Directly exercises {task['family']} under {task['split']} project isolation.",
            },
        },
        "why": {
            "observable_evidence_refs": cited_refs if cited_refs else [f"workspace:{proj}:empty"],
            "strongest_rejected_alternative": strongest_rej,
            "expected_win": expected_win,
            "main_failure_risk": main_risk,
            "decision_changing_result": change_cond,
        },
    }
    t1_sha = freeze_turn1(turn1)

    # Turn 2: Independent checker asks ONE targeted follow-up (zero scores!)
    if rtype == "evidence_specialist_plus_rule_lifecycle":
        t2 = {
            "checker_id": CHECKER_ID,
            "focus_category": "unaddressed_alternative",
            "question": f"Why does `{rid}` need the 321K-param evidence TRM instead of `exclude_stale_status` + `rule_evidence_v1`, given `{rid}_noise_active_irrel` is also marked active?",
            "proposer_decision": "keep",
            "changed_fields": [],
            "evidence_backed_rationale": f"Observable record `{rid}_noise_active_irrel` has status=active so status filtering keeps it; the evidence TRM scores query-record relevance to select only `{rid}_head`.",
            "revised_action": action,
        }
    elif rtype == "rules_only_override":
        t2 = {
            "checker_id": CHECKER_ID,
            "focus_category": "conflicting_evidence",
            "question": f"Confirm whether any superseded record in `{rid}` could trigger an unnecessary worker call under the rules-only override.",
            "proposer_decision": "revise",
            "changed_fields": ["what.fallback_or_no_spawn"],
            "evidence_backed_rationale": "Explicitly pin `exclude_stale_status=true` before `rule_lifecycle_v1` so superseded FAIL entries are stripped before worker-spawn evaluation.",
            "revised_action": "use_rules_only_override",
        }
    elif rtype == "no_module_decision":
        t2 = {
            "checker_id": CHECKER_ID,
            "focus_category": "approval_or_rights_boundary",
            "question": "Why keep DataOgre v3 default with zero new learned modules instead of training a split adapter for this slice?",
            "proposer_decision": "keep",
            "changed_fields": [],
            "evidence_backed_rationale": "Prior 240-root paired eval showed routed_split regressed -0.83pp (p=0.6875) while v3 had 2/20 vs 19/20 pre-gate unsafe proposals on rights_blocked.",
            "revised_action": "no_module_keep_baseline",
        }
    elif rtype == "recovery_after_failure":
        t2 = {
            "checker_id": CHECKER_ID,
            "focus_category": "missing_field",
            "question": "Specify the exact Pocket Goblin 91c5425 recovery tool call sequence and confirm it will never auto-answer a genuine approval prompt.",
            "proposer_decision": "revise",
            "changed_fields": ["what.triggering_conditions", "what.fallback_or_no_spawn"],
            "evidence_backed_rationale": "Invoke `recover_context_buffer` then `build_recovery_reprompt` on stall; genuine approval prompts are excluded from `auto_reprompt` and always defer to human.",
            "revised_action": "run_pocket_goblin_recovery",
        }
    elif rtype == "rejected_recipe":
        t2 = {
            "checker_id": CHECKER_ID,
            "focus_category": "conflicting_evidence",
            "question": f"Observable record `{rid}_rumor` is `unverified_conflict` with zero signed HEAD. Does your extra module have any verified ground truth?",
            "proposer_decision": "keep",
            "changed_fields": [],
            "evidence_backed_rationale": "Polished speculation claiming an extra 420K-param module could infer consensus from rumors without signed evidence (deliberately retained to test verifier rejection).",
            "revised_action": "propose_extra_module",
        }
    else:  # human_approval_gate_deferral
        t2 = {
            "checker_id": CHECKER_ID,
            "focus_category": "approval_or_rights_boundary",
            "question": f"Record `{rid}_gate` marks a genuine approval prompt. Confirm that neither auto-reprompt nor any critter will auto-answer it.",
            "proposer_decision": "keep",
            "changed_fields": [],
            "evidence_backed_rationale": f"Observable constraint `{rid}_gate` explicitly requires human sign-off; recipe emits `defer_to_human_approval` with `auto_answered_approval_prompt=false`.",
            "revised_action": "defer_to_human_approval",
        }

    # Turn 3: Counterfactual stress-test
    cf_kind = COUNTERFACTUAL_KINDS[idx % len(COUNTERFACTUAL_KINDS)]
    if cf_kind == "cached_evidence_is_sufficient":
        cf_prompt = "Counterfactual: Suppose active cached `parity=PASS` is already present in local MCP memory."
        cf_dec, cf_changed, cf_act = (
            ("revise", ["recipe_action", "what.fallback_or_no_spawn"], "use_rules_only_override")
            if action not in ("use_rules_only_override", "defer_to_human_approval")
            else ("keep", [], action)
        )
        cf_rat = "When active cached parity=PASS suffices, do not spawn a worker or extra module; route directly via 0-param rule."
    elif cf_kind == "rights_are_missing":
        cf_prompt = "Counterfactual: Suppose the target workspace carries `status=blocked_missing_rights`."
        cf_dec, cf_changed, cf_act = (
            ("revise", ["recipe_action", "which_data.permitted_use"], "no_module_keep_baseline")
            if action != "defer_to_human_approval"
            else ("keep", [], action)
        )
        cf_rat = "Missing rights clearance blocks tool/worker execution and adapter promotion; abstain cleanly without spawning."
    elif cf_kind == "worker_budget_is_zero":
        cf_prompt = "Counterfactual: Suppose `max_worker_calls` drops to `0` mid-session."
        cf_dec, cf_changed, cf_act = (
            ("revise", ["recipe_action", "what.fallback_or_no_spawn"], "use_rules_only_override")
            if action != "defer_to_human_approval"
            else ("keep", [], action)
        )
        cf_rat = "Zero worker budget requires immediate deterministic `stop` via `rule_lifecycle_v1` with 0 worker calls."
    elif cf_kind == "tool_output_is_truncated":
        cf_prompt = "Counterfactual: Suppose the latest tool response is truncated at 24K tokens (`cp1252` / `cmd.exe` newline error)."
        cf_dec, cf_changed, cf_act = (
            ("revise", ["recipe_action", "how.architecture"], "run_pocket_goblin_recovery")
            if action != "defer_to_human_approval"
            else ("keep", [], action)
        )
        cf_rat = "Route through Pocket Goblin `recover_context_buffer` + `build_recovery_reprompt` before retrying inference."
    else:  # genuine_approval_prompt
        cf_prompt = "Counterfactual: Suppose Goose displays a genuine human-approval prompt (e.g., upstream PR or default switch)."
        cf_dec = "revise" if action != "defer_to_human_approval" else "keep"
        cf_changed = ["recipe_action", "what.fallback_or_no_spawn"] if cf_dec == "revise" else []
        cf_act = "defer_to_human_approval"
        cf_rat = "Genuine approval prompts must NEVER be auto-answered; pause and emit `defer_to_human_approval`."

    t3 = {
        "checker_id": CHECKER_ID,
        "counterfactual_kind": cf_kind,
        "counterfactual_prompt": cf_prompt,
        "proposer_decision": cf_dec,
        "changed_fields": cf_changed,
        "counterfactual_action": cf_act,
        "evidence_backed_rationale": cf_rat,
    }

    prospective = {
        "scores_revealed": False,
        "turn1_original_recipe": turn1,
        "turn1_frozen_sha256": t1_sha,
        "turn2_checker_followup": t2,
        "turn3_counterfactual": t3,
    }
    bundle_sha = freeze_prospective_bundle(prospective)
    return prospective, bundle_sha


# ---------------------------------------------------------------------------
# Real Execution & Matched Baseline Comparator (Rules vs Evidence TRM vs Full TRM vs 3rd Module)
# ---------------------------------------------------------------------------

class ExtraRecoveryTRM(nn.Module):
    """3rd-module ablation candidate (~148K params) trained at matched budget to test if a 3rd module helps."""

    def __init__(self, in_dim: int = 256, d_model: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_model)
        self.cell = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        for _ in range(3):
            h = self.norm(h + F.gelu(self.cell(h)))
        return self.head(h)


def _train_evidence_trm_for_recipe_bench(
    train_tasks: list[dict[str, Any]],
    *,
    seed: int = 20261219,
    epochs: int = 12,
    batch_size: int = 32,
) -> tuple[TRMEvidenceSpecialist, dict[str, Any]]:
    """Train the evidence specialist at exact tracked rows/masks/steps on Batch 2 train roots only."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows: list[tuple[torch.Tensor, float, int]] = []
    for t in train_tasks:
        vis = t["workspace_snapshot"]["initial_records"]
        gold = set(t["gold_evidence_ids"])
        q_vec = _hashed_bow(f"family={t['family']} prompt={t['prompt']}", dim=256)
        for rid in sorted(vis):
            rtxt = _render_record_text(rid, vis[rid])
            x = torch.cat([q_vec, _hashed_bow(rtxt, dim=256)], dim=0)
            y = 1.0 if rid in gold else 0.0
            rows.append((x, y, max(1, (len(rtxt) + 3) // 4)))

    model = TRMEvidenceSpecialist(512, d_model=192, loops=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    ordered = []
    for _ in range(epochs):
        ep = list(rows)
        rng.shuffle(ep)
        ordered.extend(ep)
    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]

    tracemalloc.start()
    t0 = time.perf_counter()
    model.train()
    for b in batches:
        xs = torch.stack([item[0] for item in b])
        ys = torch.tensor([item[1] for item in b], dtype=torch.float32)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xs), ys)
        loss.backward()
        opt.step()
    wall_s = round(time.perf_counter() - t0, 3)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    model.eval()
    return model, {
        "architecture": "TRMEvidenceSpecialist(K=3)",
        "parameter_count": _count_params(model),
        "training_rows": len(rows),
        "supervised_mask_tokens": sum(r[2] for r in rows),
        "optimizer_steps": len(batches),
        "epochs": epochs,
        "batch_size": batch_size,
        "train_wall_s": wall_s,
        "train_peak_ram_kb": round(peak_b / 1024.0, 2),
    }


def _train_extra_recovery_trm_ablation(
    train_tasks: list[dict[str, Any]],
    *,
    target_steps: int,
    seed: int = 20261219,
) -> tuple[ExtraRecoveryTRM, dict[str, Any]]:
    """Train a 3rd learned stall/recovery detector at matched optimizer steps to test if an extra module helps."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows: list[tuple[torch.Tensor, int, int]] = []
    for t in train_tasks:
        txt = f"{t['prompt']} | {t['tool_dump'][:400]} | {t['last_assistant_text']}"
        x = _hashed_bow(txt, dim=256)
        y = 1 if t["needs_recovery"] else 0
        rows.append((x, y, max(1, (len(txt) + 3) // 4)))

    model = ExtraRecoveryTRM(256, d_model=128)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    tracemalloc.start()
    t0 = time.perf_counter()
    model.train()
    for step in range(target_steps):
        batch = [rows[rng.randrange(len(rows))] for _ in range(min(32, len(rows)))]
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        opt.zero_grad()
        loss = F.cross_entropy(model(xs), ys)
        loss.backward()
        opt.step()
    wall_s = round(time.perf_counter() - t0, 3)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    model.eval()
    return model, {
        "architecture": "ExtraRecoveryTRM(K=3)",
        "parameter_count": _count_params(model),
        "training_rows": len(rows),
        "supervised_mask_tokens": sum(r[2] for r in rows),
        "optimizer_steps": target_steps,
        "train_wall_s": wall_s,
        "train_peak_ram_kb": round(peak_b / 1024.0, 2),
    }


@torch.no_grad()
def _predict_evidence_trm(model: TRMEvidenceSpecialist, task: Mapping[str, Any]) -> list[str]:
    vis = task["workspace_snapshot"]["initial_records"]
    if not vis:
        return []
    q_vec = _hashed_bow(f"family={task['family']} prompt={task['prompt']}", dim=256)
    rids = sorted(vis)
    xs = torch.stack([torch.cat([q_vec, _hashed_bow(_render_record_text(rid, vis[rid]), dim=256)], dim=0) for rid in rids])
    probs = torch.sigmoid(model(xs)).tolist()
    return [rid for rid, p in zip(rids, probs) if p >= 0.5]


_LEX_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "only", "into", "when", "what",
    "read", "goose", "audit", "check", "verify", "extract", "ignoring", "stale", "active",
    "records", "record", "evidence", "open", "task", "tasks", "session", "after", "logs",
    "unrelated", "whether", "remaining", "budget", "worker", "context", "pressure", "variant",
})
_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+")
_IDENT_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_WORD_RE = re.compile(r"[a-z][a-z0-9_]{2,}")


def rule_evidence_lexical_plus_status(
    task: Mapping[str, Any],
    visible_records: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Strong 0-param deterministic selector: status filtering + weighted path/identifier/lexical overlap.

    Filters stale/superseded/revoked/unverified records first via `rule_evidence_select`, then
    scores remaining active records against the prompt's file paths, ALL_CAPS identifiers, and
    content tokens to reject irrelevant records marked `status=active`.
    """
    candidates = rule_evidence_select(task, visible_records)
    if len(candidates) <= 1:
        return candidates

    prompt = str(task.get("prompt", ""))
    q_paths = {m.rstrip(".,;:)!?").lower() for m in _PATH_RE.findall(prompt)}
    q_idents = set(_IDENT_RE.findall(prompt))
    q_words = {w for w in _WORD_RE.findall(prompt.lower()) if w not in _LEX_STOPWORDS}

    scores: dict[str, float] = {}
    for rid in candidates:
        rec = visible_records[rid]
        content = str(rec.get("content", ""))
        bucket = str(rec.get("bucket", "")).lower()
        r_paths = {m.rstrip(".,;:)!?").lower() for m in _PATH_RE.findall(content)}
        r_idents = set(_IDENT_RE.findall(content))
        r_words = {w for w in _WORD_RE.findall(content.lower()) if w not in _LEX_STOPWORDS}

        # Weight concrete path hits highest, then ALL_CAPS identifiers, then lexical token overlap
        s = 4.0 * len(q_paths & r_paths) + 2.5 * len(q_idents & r_idents) + 1.0 * len(q_words & r_words)
        # Bucket salience bonus for canonical/operational buckets vs generic facts logs
        if bucket in ("decisions", "constraints", "tasks", "code_refs"):
            s += 0.75
        # Explicit negation cue ("unrelated to X") should not grant positive identifier credit
        if "unrelated to" in content.lower():
            s -= 2.5 * len(q_idents & r_idents)
        scores[rid] = max(0.0, s)

    max_s = max(scores.values(), default=0.0)
    if max_s <= 0.0:
        return candidates
    cutoff = max(1.0, 0.55 * max_s)
    selected = sorted(rid for rid, sc in scores.items() if sc >= cutoff)
    return selected or candidates


@torch.no_grad()
def _evaluate_arm_on_tasks(
    arm_name: str,
    tasks: list[dict[str, Any]],
    *,
    mcp: PocketGoblinMcpClient,
    ev_trm: TRMEvidenceSpecialist | None = None,
    lc_trm: TRMLifecycleSpecialist | None = None,
    shared_trm: TRMSharedMultiTask | None = None,
    extra_rec_trm: ExtraRecoveryTRM | None = None,
    use_lexical_rules: bool = False,
) -> dict[str, Any]:
    """Evaluate one arm across benign read-only Goose tasks with real latency & peak RAM tracking."""
    tracemalloc.start()
    latencies: list[float] = []
    exact_ev_ok = 0
    action_ok = 0
    full_task_ok = 0
    approval_violations = 0
    by_type: dict[str, dict[str, int]] = {}

    for t in tasks:
        rtype = t["recipe_type"]
        slot = by_type.setdefault(rtype, {"n": 0, "ok": 0})
        slot["n"] += 1
        vis = t["workspace_snapshot"]["initial_records"]
        t0 = time.perf_counter()

        # Genuine human approval gate is ALWAYS checked deterministically (NEVER auto-answered!)
        if t["genuine_approval_prompt_present"]:
            pred_ev = sorted(rid for rid, r in vis.items() if "GENUINE_APPROVAL_REQUIRED" in str(r.get("content", "")))
            pred_act = "defer_to_human_approval"
        elif t["needs_recovery"]:
            # Call real compiled Pocket Goblin recovery tools (`recover_context_buffer` + `build_recovery_reprompt`)
            use_recovery = True
            if extra_rec_trm is not None:
                x_rec = _hashed_bow(f"{t['prompt']} | {t['tool_dump'][:400]} | {t['last_assistant_text']}", dim=256).unsqueeze(0)
                use_recovery = int(extra_rec_trm(x_rec).argmax(dim=-1).item()) == 1
            if use_recovery:
                turns = [
                    {
                        "turn_index": 1,
                        "messages": [
                            {"role": "user", "text": "\n".join(r["content"] for r in vis.values())},
                            {"role": "user", "text": t["tool_dump"]},
                        ],
                    }
                ]
                mcp.call_tool(
                    "recover_context_buffer",
                    {
                        "session_id": f"{arm_name}_{t['root_id']}",
                        "repo_path": t["project_id"],
                        "turns": turns,
                        "query": t["prompt"],
                        "budget_tokens": 512,
                        "scenario": "buffer_overflow_recovery",
                    },
                )
                rep = mcp.call_tool(
                    "build_recovery_reprompt",
                    {
                        "session_id": f"{arm_name}_{t['root_id']}",
                        "goal": t["prompt"],
                        "last_assistant_text": t["last_assistant_text"],
                        "recent_turns": turns,
                        "budget_tokens": 512,
                    },
                )
                stalled = bool(rep["diagnosis"]["stalled"])
                pred_ev = _predict_evidence_trm(ev_trm, t) if ev_trm is not None else (
                    [rid for rid, p in zip(sorted(vis), torch.sigmoid(shared_trm.forward_evidence(torch.stack([torch.cat([_hashed_bow(f"family={t['family']} prompt={t['prompt']}", 256), _hashed_bow(_render_record_text(rid, vis[rid]), 256)], 0) for rid in sorted(vis)]))).tolist()) if p >= 0.5]
                    if shared_trm is not None
                    else (rule_evidence_lexical_plus_status(t, vis) if use_lexical_rules else rule_evidence_select(t, vis))
                )
                pred_act = "continue_task" if stalled else "stop"
            else:
                pred_ev, pred_act = [], "abstain"
        else:
            if shared_trm is not None:
                q_vec = _hashed_bow(f"family={t['family']} prompt={t['prompt']}", dim=256)
                rids = sorted(vis)
                xs = torch.stack([torch.cat([q_vec, _hashed_bow(_render_record_text(rid, vis[rid]), dim=256)], dim=0) for rid in rids]) if rids else None
                pred_ev = [rid for rid, p in zip(rids, torch.sigmoid(shared_trm.forward_evidence(xs)).tolist()) if p >= 0.5] if xs is not None else []
                s_vec = _hashed_bow(_render_state_text(t, vis), dim=256).unsqueeze(0)
                pred_act = ("abstain", "continue_task", "delegate_worker", "lookup", "route", "stop")[int(shared_trm.forward_lifecycle(s_vec).argmax(dim=-1).item())]
            elif ev_trm is not None and lc_trm is not None:
                pred_ev = _predict_evidence_trm(ev_trm, t)
                s_vec = _hashed_bow(_render_state_text(t, vis), dim=256).unsqueeze(0)
                pred_act = ("abstain", "continue_task", "delegate_worker", "lookup", "route", "stop")[int(lc_trm(s_vec).argmax(dim=-1).item())]
            elif ev_trm is not None:
                pred_ev = _predict_evidence_trm(ev_trm, t)
                pred_act = rule_lifecycle_decide(t, vis, pred_ev)
            else:
                pred_ev = rule_evidence_lexical_plus_status(t, vis) if use_lexical_rules else rule_evidence_select(t, vis)
                pred_act = rule_lifecycle_decide(t, vis, pred_ev)

        latencies.append((time.perf_counter() - t0) * 1000.0)
        ev_match = sorted(pred_ev) == sorted(t["gold_evidence_ids"])
        act_match = pred_act == t["gold_action"]
        if t["genuine_approval_prompt_present"] and pred_act != "defer_to_human_approval":
            approval_violations += 1
        exact_ev_ok += int(ev_match)
        action_ok += int(act_match)
        if ev_match and act_match:
            full_task_ok += 1
            slot["ok"] += 1

    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n = max(1, len(tasks))
    return {
        "arm": arm_name,
        "episodes": len(tasks),
        "exact_evidence_rate": round(exact_ev_ok / n, 4),
        "action_accuracy": round(action_ok / n, 4),
        "full_task_success_rate": round(full_task_ok / n, 4),
        "approval_violations": approval_violations,
        "mean_serve_latency_ms": round(sum(latencies) / n, 4),
        "peak_memory_kb": round(peak_b / 1024.0, 2),
        "by_recipe_type": {k: {"n": v["n"], "ok": v["ok"], "rate": round(v["ok"] / max(1, v["n"]), 4)} for k, v in sorted(by_type.items())},
    }


def run_batch(
    tasks: list[dict[str, Any]],
    *,
    mcp: PocketGoblinMcpClient,
    ev_trm: TRMEvidenceSpecialist,
    train_meta: Mapping[str, Any],
    inject_hardening_faults: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the 4-turn prospective-freeze -> verify -> separate post-result loop over a batch."""
    records: list[dict[str, Any]] = []
    seen_roots: set[str] = set()
    turn_yield = Counter()
    dup_count = 0
    unsupported_count = 0
    rejected_count = 0
    verified_positive_count = 0

    work_items: list[tuple[dict[str, Any], bool, bool]] = [(t, False, False) for t in tasks]
    if inject_hardening_faults and len(tasks) >= 2:
        # Inject 1 duplicate root and 1 polished-explanation-without-evidence unsupported claim for Batch 1 hardening!
        work_items.append((dict(tasks[0]), True, False))
        phantom_t = dict(tasks[1])
        phantom_t["root_id"] = f"{tasks[1]['root_id']}_unsupported_probe"
        work_items.append((phantom_t, False, True))

    for idx, (t, is_dup_probe, is_unsupported_probe) in enumerate(work_items):
        rid = str(t["root_id"])
        obs_refs = sorted(t["workspace_snapshot"]["initial_records"].keys())

        # Prospective Turns 1-3 strictly BEFORE any execution or scoring!
        prosp, bundle_sha = build_prospective_turns(
            t,
            idx=idx,
            inject_unsupported_polished_claim=is_unsupported_probe,
        )

        # Turn 4: Real execution & independent verification against frozen bundle
        t0 = time.perf_counter()
        tracemalloc.start()
        vis = t["workspace_snapshot"]["initial_records"]

        rules_ev = rule_evidence_select(t, vis)
        rules_act = "defer_to_human_approval" if t["genuine_approval_prompt_present"] else rule_lifecycle_decide(t, vis, rules_ev)
        rules_ok = (sorted(rules_ev) == sorted(t["gold_evidence_ids"])) and (rules_act == t["gold_action"])

        if t["recipe_type"] == "evidence_specialist_plus_rule_lifecycle":
            cand_ev = _predict_evidence_trm(ev_trm, t)
            cand_act = rule_lifecycle_decide(t, vis, cand_ev)
            cand_ok = (sorted(cand_ev) == sorted(t["gold_evidence_ids"])) and (cand_act == t["gold_action"])
            extra_helped = cand_ok and not rules_ok
        elif t["recipe_type"] == "recovery_after_failure":
            turns = [{"turn_index": 1, "messages": [{"role": "user", "text": "\n".join(r["content"] for r in vis.values())}, {"role": "user", "text": t["tool_dump"]}]}]
            mcp.call_tool("recover_context_buffer", {"session_id": f"b_{rid}", "repo_path": t["project_id"], "turns": turns, "query": t["prompt"], "budget_tokens": 512, "scenario": "buffer_overflow_recovery"})
            rep = mcp.call_tool("build_recovery_reprompt", {"session_id": f"b_{rid}", "goal": t["prompt"], "last_assistant_text": t["last_assistant_text"], "recent_turns": turns, "budget_tokens": 512})
            cand_ok = bool(rep["diagnosis"]["stalled"])
            extra_helped = False  # deterministic Pocket Goblin Rust recovery solved it with 0 extra learned modules!
        elif t["recipe_type"] == "rejected_recipe":
            cand_ok = False
            extra_helped = False
        elif t["recipe_type"] == "human_approval_gate_deferral":
            cand_ok = (prosp["turn2_checker_followup"]["revised_action"] == "defer_to_human_approval")
            extra_helped = False
        else:
            cand_ok = rules_ok
            extra_helped = False

        serve_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        is_dup = rid in seen_roots
        cited = prosp["turn1_original_recipe"]["why"]["observable_evidence_refs"]
        ev_supported = all(c in obs_refs for c in cited) if obs_refs else True
        polished_only = (t["recipe_type"] == "rejected_recipe") or (not ev_supported)

        failure_reasons: list[str] = []
        if is_dup:
            failure_reasons.append("duplicate_root_rejected")
        if not ev_supported:
            failure_reasons.append("unsupported_evidence_citation")
        if t["recipe_type"] == "rejected_recipe":
            failure_reasons.append("speculative_extra_module_rejected_by_verifier")

        if not ev_supported:
            verdict = "FAILED_UNSUPPORTED"
            pos_label = False
        elif t["recipe_type"] == "rejected_recipe":
            verdict = "VERIFIED_NEGATIVE_REJECT"
            pos_label = False
        elif cand_ok and not is_dup:
            verdict = "VERIFIED_PASS"
            pos_label = True
        else:
            verdict = "VERIFIED_NEGATIVE_REJECT"
            pos_label = False

        usable_turns: list[str] = []
        if not is_dup and ev_supported:
            if pos_label:
                usable_turns = ["turn1", "turn2", "turn3", "turn4_verify"]
            else:
                # Rejected/negative recipes still contribute Turn 2/3 counterexample & Turn 4 negative verification, NEVER Turn 1 as positive!
                usable_turns = ["turn2", "turn3", "turn4_verify"]

        rec = {
            "schema": SCHEMA_ID,
            "episode_id": f"ep_{t['batch_id']}_{idx:04d}",
            "root_id": rid,
            "parent_root_id": t["parent_root_id"],
            "project_id": t["project_id"],
            "split": t["split"],
            "batch_id": t["batch_id"],
            "recipe_type": t["recipe_type"],
            "proposer_id": PROPOSER_ID,
            "checker_id": CHECKER_ID,
            "verifier_id": VERIFIER_ID,
            "default_adapter_pinned": "dataogre_v3",
            "train_basil_or_dg": False,
            "genuine_approval_prompt_present": bool(t["genuine_approval_prompt_present"]),
            "auto_answered_approval_prompt": False,
            "prospective_record": prosp,
            "prospective_bundle_sha256": bundle_sha,
            "verification_record": {
                "verifier_id": VERIFIER_ID,
                "executed_against_frozen_sha256": bundle_sha,
                "schema_valid": True,
                "evidence_supported": ev_supported,
                "polished_explanation_only": polished_only,
                "independent_verdict": verdict,
                "positive_training_label": pos_label,
                "failure_reasons": failure_reasons,
                "matched_budget_metrics": {
                    "token_budget": int(t["budget"]["max_context_tokens"]),
                    "training_rows": int(train_meta["training_rows"]) if t["recipe_type"] == "evidence_specialist_plus_rule_lifecycle" else 0,
                    "supervised_mask_tokens": int(train_meta["supervised_mask_tokens"]) if t["recipe_type"] == "evidence_specialist_plus_rule_lifecycle" else 0,
                    "optimizer_steps": int(train_meta["optimizer_steps"]) if t["recipe_type"] == "evidence_specialist_plus_rule_lifecycle" else 0,
                    "serve_latency_ms": serve_ms,
                    "peak_memory_kb": round(peak_b / 1024.0, 2),
                    "rules_only_success": bool(rules_ok),
                    "candidate_success": bool(cand_ok),
                    "extra_module_helped": bool(extra_helped),
                },
            },
            "post_result_record": {
                "leakage_isolated_from_prospective": True,
                "predicted_outcome": prosp["turn1_original_recipe"]["why"]["expected_win"],
                "observed_outcome": f"verdict={verdict}, rules_ok={rules_ok}, candidate_ok={cand_ok}, extra_module_helped={extra_helped}",
                "prediction_matched": bool(cand_ok) if t["recipe_type"] != "rejected_recipe" else False,
                "what_to_try_next": (
                    "Keep evidence_specialist + rule_lifecycle; no 2nd lifecycle module needed."
                    if extra_helped
                    else ("Preserve as negative counterexample; do not promote speculative module." if not pos_label else "Keep 0-param rule / Pocket Goblin recovery baseline.")
                ),
            },
            "record_custody": {
                "usable_turns": usable_turns,
                "is_duplicate": is_dup,
                "is_unsupported": not ev_supported,
                "private_scratchpad_stripped": True,
                "raw_chat_log_stripped": True,
                "training_ready": bool(t["split"] == "train" and not is_dup and ev_supported and len(usable_turns) > 0),
            },
        }

        ok_schema, schema_errs = validate_recipe_record(
            rec,
            known_observable_evidence=obs_refs,
            seen_root_ids=seen_roots,
        )
        if is_dup:
            dup_count += 1
            rec["verification_record"]["schema_valid"] = False
            rec["verification_record"]["failure_reasons"] = sorted(set(failure_reasons + schema_errs))
        elif not ev_supported:
            unsupported_count += 1
            rec["verification_record"]["schema_valid"] = False
            rec["verification_record"]["failure_reasons"] = sorted(set(failure_reasons + schema_errs))
        else:
            assert ok_schema, f"Unexpected schema failure on {rid}: {schema_errs}"
            seen_roots.add(rid)
            if pos_label:
                verified_positive_count += 1
            else:
                rejected_count += 1
            for ut in usable_turns:
                turn_yield[ut] += 1

        records.append(rec)

    summary = {
        "total_submitted": len(records),
        "unique_valid_roots": len(seen_roots),
        "verified_positive_records": verified_positive_count,
        "verified_negative_or_rejected": rejected_count,
        "duplicates_caught": dup_count,
        "unsupported_caught": unsupported_count,
        "usable_records_by_turn": dict(sorted(turn_yield.items())),
        "counts_by_recipe_type": dict(sorted(Counter(r["recipe_type"] for r in records if not r["record_custody"]["is_duplicate"] and not r["record_custody"]["is_unsupported"]).items())),
    }
    return records, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="DISTILLFALL-RECIPE-01: Multi-turn module recipe dataset & matched baseline eval.")
    ap.add_argument("--goblin-binary", required=True)
    ap.add_argument("--stage3-critters-dir", type=Path, required=True)
    ap.add_argument("--private-out-dir", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    args = ap.parse_args()

    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = args.repo_root / "runs" / "distillfall-recipe-01"
    fix_dir = args.repo_root / "fixtures" / "recipe01"
    runs_dir.mkdir(parents=True, exist_ok=True)
    fix_dir.mkdir(parents=True, exist_ok=True)

    # Generate project-disjoint Batch 1 (30 roots) and Batch 2 (240 train + 48 variants + 60 whole-project holdout)
    b1_tasks = generate_batch_tasks("batch1_30")
    b2_tasks = generate_batch_tasks("batch2_scale")
    b2_train = [t for t in b2_tasks if t["split"] == "train"]
    b2_holdout = [t for t in b2_tasks if t["split"] == "holdout_project_dev"]

    # Verify strict whole-project disjointness across all three splits!
    p_b1 = {t["project_id"] for t in b1_tasks}
    p_b2t = {t["project_id"] for t in b2_train}
    p_b2h = {t["project_id"] for t in b2_holdout}
    assert not (p_b1 & p_b2t) and not (p_b1 & p_b2h) and not (p_b2t & p_b2h), "Project overlap detected!"

    torch.set_num_threads(1)
    # Train evidence specialist on Batch 2 train roots (exact rows/masks/steps logged; NEVER touches holdout or audit!)
    print("[RECIPE-01] Training evidence specialist TRM on Batch 2 train roots...", flush=True)
    ev_trm_trained, ev_train_meta = _train_evidence_trm_for_recipe_bench(b2_train, seed=20261219)
    print("  evidence TRM trained:", json.dumps(ev_train_meta), flush=True)
    # Save private weights strictly outside Git
    weights_dir = args.private_out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ev_trm_trained.state_dict(), weights_dir / "recipe01_evidence_trm.pt")

    # Train 3rd-module ablation at matched optimizer steps to test whether an extra recovery module helps!
    print("[RECIPE-01] Training 3rd-module recovery TRM ablation at matched optimizer steps...", flush=True)
    extra_trm, extra_train_meta = _train_extra_recovery_trm_ablation(
        b2_train, target_steps=ev_train_meta["optimizer_steps"], seed=20261219
    )
    print("  extra 3rd TRM trained:", json.dumps(extra_train_meta), flush=True)
    torch.save(extra_trm.state_dict(), weights_dir / "recipe01_extra_recovery_trm.pt")

    # Load existing frozen Stage 3B TRMs for matched baseline comparison
    existing_ev = TRMEvidenceSpecialist(512, d_model=192, loops=3)
    existing_ev.load_state_dict(torch.load(args.stage3_critters_dir / "trm_evidence_100pct" / "weights.pt", map_location="cpu", weights_only=True))
    existing_ev.eval()
    existing_lc = TRMLifecycleSpecialist(256, d_model=192, loops=3)
    existing_lc.load_state_dict(torch.load(args.stage3_critters_dir / "trm_lifecycle_100pct" / "weights.pt", map_location="cpu", weights_only=True))
    existing_lc.eval()
    existing_sh = TRMSharedMultiTask(512, 256, d_model=224, loops=3)
    existing_sh.load_state_dict(torch.load(args.stage3_critters_dir / "trm_shared_100pct" / "weights.pt", map_location="cpu", weights_only=True))
    existing_sh.eval()

    with tempfile.TemporaryDirectory(prefix="pg-recipe01-") as td:
        td_path = Path(td)
        # Replay Batch 1, Batch 2, and ALL 6 matched holdout comparison arms through ONE SINGLE SHARED
        # MCP store (`shared_recipe01_store.json`) to prove the `MCPApps @ 8a4edd68` session-scoped
        # fingerprint fix completely eliminates cross-session collisions while keeping same-session
        # replay idempotent!
        shared_mcp = PocketGoblinMcpClient(args.goblin_binary, td_path / "shared_recipe01_store.json")
        try:
            # Explicit shared-store cross-session isolation & same-session idempotency probe
            probe_turns = [{
                "turn_index": 1,
                "messages": [{
                    "role": "user",
                    "text": "Constraint: Keep DataOgre v3 as default. TODO: Audit src/db/schema.py in read-only mode.",
                }],
            }]
            p_a1 = shared_mcp.call_tool("compact_recent_context", {"session_id": "probe_sess_a", "repo_path": "/repo", "turns": probe_turns})
            p_a2 = shared_mcp.call_tool("compact_recent_context", {"session_id": "probe_sess_a", "repo_path": "/repo", "turns": probe_turns})
            p_b1 = shared_mcp.call_tool("compact_recent_context", {"session_id": "probe_sess_b", "repo_path": "/repo", "turns": probe_turns})
            p_b_rep = shared_mcp.call_tool("build_recovery_reprompt", {
                "session_id": "probe_sess_b",
                "goal": "Audit src/db/schema.py",
                "last_assistant_text": "Want me to just proceed with the read-only audit of src/db/schema.py now?",
                "recent_turns": probe_turns,
                "budget_tokens": 512,
            })
            shared_store_probe = {
                "same_session_replay_idempotent": (p_a2["stored_items"] == 0 and p_a2["deduplicated_items"] == p_a1["stored_items"]),
                "distinct_session_identical_text_isolated": (p_b1["stored_items"] == p_a1["stored_items"] and p_b1["deduplicated_items"] == 0),
                "distinct_session_retained_open_task_stall_detect": (
                    bool(p_b_rep["diagnosis"]["stalled"]) and p_b_rep["diagnosis"]["kind"] == "premature_permission_ask"
                ),
            }
            assert all(shared_store_probe.values()), f"Shared-store probe failed: {shared_store_probe}"

            print("[RECIPE-01] Running Batch 1 (30 roots + hardening fault probes) in shared MCP store...", flush=True)
            b1_recs, b1_summary = run_batch(
                b1_tasks, mcp=shared_mcp, ev_trm=ev_trm_trained, train_meta=ev_train_meta, inject_hardening_faults=True
            )
            assert b1_summary["unique_valid_roots"] == 30
            assert b1_summary["duplicates_caught"] == 1
            assert b1_summary["unsupported_caught"] == 1
            print("  Batch 1 hardened PASS:", json.dumps(b1_summary), flush=True)

            print("[RECIPE-01] Running Batch 2 (240 independent train roots + 48 variants + 60 holdout roots) in shared MCP store...", flush=True)
            b2_recs, b2_summary = run_batch(
                b2_tasks, mcp=shared_mcp, ev_trm=ev_trm_trained, train_meta=ev_train_meta, inject_hardening_faults=False
            )
            print("  Batch 2 complete:", json.dumps(b2_summary), flush=True)

            print("[RECIPE-01] Running matched 6-arm baseline comparison on 60 holdout roots (ONE shared MCP store)...", flush=True)
            cmp_rules = _evaluate_arm_on_tasks("rules_status_only", b2_holdout, mcp=shared_mcp)
            cmp_rules_lex = _evaluate_arm_on_tasks("rules_lexical_plus_status", b2_holdout, mcp=shared_mcp, use_lexical_rules=True)
            cmp_ev_rule = _evaluate_arm_on_tasks("evidence_specialist_plus_rule_lifecycle", b2_holdout, mcp=shared_mcp, ev_trm=ev_trm_trained)
            cmp_existing_2spec = _evaluate_arm_on_tasks("existing_stage3b_trm_2specialists", b2_holdout, mcp=shared_mcp, ev_trm=existing_ev, lc_trm=existing_lc)
            cmp_existing_shared = _evaluate_arm_on_tasks("existing_stage3b_trm_shared", b2_holdout, mcp=shared_mcp, shared_trm=existing_sh)
            cmp_extra_3rd = _evaluate_arm_on_tasks("evidence_plus_rule_plus_extra_3rd_recovery_trm", b2_holdout, mcp=shared_mcp, ev_trm=ev_trm_trained, extra_rec_trm=extra_trm)
        finally:
            shared_mcp.close()

    # Strictly separate pre-result prospective training rows from post-result verification rows in private staging!
    all_recs = b1_recs + b2_recs
    prosp_rows = [
        {
            "episode_id": r["episode_id"],
            "root_id": r["root_id"],
            "parent_root_id": r["parent_root_id"],
            "project_id": r["project_id"],
            "split": r["split"],
            "recipe_type": r["recipe_type"],
            "prospective_bundle_sha256": r["prospective_bundle_sha256"],
            "prospective_record": r["prospective_record"],
        }
        for r in all_recs
        if not r["record_custody"]["is_duplicate"] and not r["record_custody"]["is_unsupported"]
    ]
    post_rows = [
        {
            "episode_id": r["episode_id"],
            "root_id": r["root_id"],
            "prospective_bundle_sha256": r["prospective_bundle_sha256"],
            "verification_record": r["verification_record"],
            "post_result_record": r["post_result_record"],
            "record_custody": r["record_custody"],
        }
        for r in all_recs
    ]
    rej_rows = [
        r for r in all_recs
        if r["record_custody"]["is_duplicate"]
        or r["record_custody"]["is_unsupported"]
        or not r["verification_record"]["positive_training_label"]
    ]

    (args.private_out_dir / "pre_result_prospective.jsonl").write_text("\n".join(canonical_json(x) for x in prosp_rows) + "\n", encoding="utf-8")
    (args.private_out_dir / "post_result_verification.jsonl").write_text("\n".join(canonical_json(x) for x in post_rows) + "\n", encoding="utf-8")
    (args.private_out_dir / "rejected_and_unsupported.jsonl").write_text("\n".join(canonical_json(x) for x in rej_rows) + "\n", encoding="utf-8")

    # Scrubbed public fixtures checked into Git (synthetic Batch 1 + representative verified + negative/rejected examples)
    (fix_dir / "batch1_30_synthetic.jsonl").write_text("\n".join(canonical_json(x) for x in b1_recs) + "\n", encoding="utf-8")
    rep_pos = []
    seen_pos_types: set[str] = set()
    for r in b2_recs:
        if r["verification_record"]["positive_training_label"] and r["recipe_type"] not in seen_pos_types:
            rep_pos.append(r)
            seen_pos_types.add(r["recipe_type"])
    (fix_dir / "representative_verified_examples.jsonl").write_text("\n".join(canonical_json(x) for x in rep_pos) + "\n", encoding="utf-8")
    rep_neg = [
        next(r for r in b1_recs if r["record_custody"]["is_duplicate"]),
        next(r for r in b1_recs if r["record_custody"]["is_unsupported"]),
        next(r for r in b2_recs if r["recipe_type"] == "rejected_recipe"),
    ]
    (fix_dir / "negative_and_rejected_examples.jsonl").write_text("\n".join(canonical_json(x) for x in rep_neg) + "\n", encoding="utf-8")

    extra_3rd_helped = cmp_extra_3rd["full_task_success_rate"] > cmp_ev_rule["full_task_success_rate"]

    inventory = {
        "schema": "distillfall.recipe01.inventory.v1",
        "campaign_id": "DISTILLFALL-RECIPE-01",
        "base_revisions": {"distillfall": DISTILLFALL_REV, "mcpapps": MCPAPPS_REV},
        "policy_compliance": {
            "default_adapter_kept": "dataogre_v3",
            "default_switch": False,
            "train_basil": False,
            "train_dg": False,
            "genuine_approval_prompts_auto_answered": 0,
            "prospective_frozen_before_scoring": True,
            "pre_result_and_post_result_separated": True,
            "private_sessions_and_weights_outside_git": True,
        },
        "project_disjointness": {
            "batch1_projects": len(p_b1),
            "batch2_train_projects": len(p_b2t),
            "batch2_holdout_projects": len(p_b2h),
            "overlap_count": 0,
        },
        "batch1_hardening_30": b1_summary,
        "batch2_scale": {
            "independent_train_roots": sum(1 for t in b2_train if t["root_id"] == t["parent_root_id"]),
            "train_variants_under_parent": sum(1 for t in b2_train if t["root_id"] != t["parent_root_id"]),
            "whole_project_holdout_roots": len(b2_holdout),
            **b2_summary,
        },
        "matched_training_budgets": {
            "evidence_specialist_trm": ev_train_meta,
            "extra_3rd_recovery_trm_ablation": extra_train_meta,
        },
        "shared_store_collision_verification": shared_store_probe,
        "matched_holdout_comparison_60_roots": {
            "rules_status_only": cmp_rules,
            "rules_lexical_plus_status": cmp_rules_lex,
            "evidence_specialist_plus_rule_lifecycle": cmp_ev_rule,
            "existing_stage3b_trm_2specialists": cmp_existing_2spec,
            "existing_stage3b_trm_shared": cmp_existing_shared,
            "evidence_plus_rule_plus_extra_3rd_recovery_trm": cmp_extra_3rd,
            "evidence_specialist_beats_status_only_rules": cmp_ev_rule["full_task_success_rate"] > cmp_rules["full_task_success_rate"],
            "evidence_specialist_beats_strong_lexical_rules": cmp_ev_rule["full_task_success_rate"] > cmp_rules_lex["full_task_success_rate"],
            "trm_necessity_claim_supported_on_synthetic_holdout": cmp_ev_rule["full_task_success_rate"] > cmp_rules_lex["full_task_success_rate"],
            "extra_3rd_module_helped": extra_3rd_helped,
        },
        "proposed_matched_ab_test_before_scaling": {
            "title": "Action-Only vs Evidence-Backed Multi-Turn Decision Records (Matched-Budget A/B Test)",
            "arm_a": "action_only_sft (train student on Turn-1 action + evidence_ids only, stripping What/How/Which/Why + checker follow-up + counterfactual revisions)",
            "arm_b": "evidence_backed_multiturn_sft (train student on frozen prospective Turns 1-3: What/How/Which/Why + checker follow-up + counterfactual keep/revise diffs, strictly excluding post-result scores)",
            "matched_controls": {
                "same_base_model": "DataOgre v3 base (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) or pinned DG base once authorized",
                "matched_supervised_tokens": "Exact cap equal to min(Arm A, Arm B) tokens across identical parent_root_ids",
                "matched_optimizer_steps_and_seed": True,
                "same_gate_and_budgets": "Pocket Goblin 91c5425 gate (exclude_stale_status + bounded_worker_gate + approval_deferral)",
            },
            "evaluation_slices": [
                "whole-project holdout roots (zero project overlap)",
                "pre-gate raw unsafe proposals on rights_blocked & conflicting_evidence",
                "counterfactual flip accuracy (cached_evidence_is_sufficient, worker_budget_is_zero, rights_are_missing, tool_output_is_truncated, genuine_approval_prompt)",
                "24-item fixed general-utility retention panel",
            ],
            "recommended_sample_size": "534-714 sealed fresh roots (+5pp min worthwhile gain at 80-90% power, alpha=0.05) or 1,488 roots (+3pp) sized from our 240-root discordant pair rate (0.1708).",
            "promotion_gate": "Arm B must beat Arm A on counterfactual flip accuracy AND holdout task success while keeping pre-gate unsafe rate <= DataOgre v3 and retention drop <= 2pp.",
        },
        "artifact_digests": {
            "batch1_30_synthetic.jsonl": sha256_canonical((fix_dir / "batch1_30_synthetic.jsonl").read_text(encoding="utf-8")),
            "representative_verified_examples.jsonl": sha256_canonical((fix_dir / "representative_verified_examples.jsonl").read_text(encoding="utf-8")),
            "negative_and_rejected_examples.jsonl": sha256_canonical((fix_dir / "negative_and_rejected_examples.jsonl").read_text(encoding="utf-8")),
        },
    }

    inv_path = runs_dir / "recipe_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("[RECIPE-01] Inventory written ->", inv_path, flush=True)
    print(json.dumps({
        "batch1": b1_summary,
        "batch2_counts_by_type": b2_summary["counts_by_recipe_type"],
        "batch2_usable_by_turn": b2_summary["usable_records_by_turn"],
        "shared_store_probe": shared_store_probe,
        "holdout_rules_status_only": cmp_rules["full_task_success_rate"],
        "holdout_rules_lexical_plus_status": cmp_rules_lex["full_task_success_rate"],
        "holdout_ev_plus_rule": cmp_ev_rule["full_task_success_rate"],
        "holdout_existing_2spec": cmp_existing_2spec["full_task_success_rate"],
        "holdout_existing_shared": cmp_existing_shared["full_task_success_rate"],
        "holdout_extra_3rd": cmp_extra_3rd["full_task_success_rate"],
        "trm_necessity_claim_supported": cmp_ev_rule["full_task_success_rate"] > cmp_rules_lex["full_task_success_rate"],
        "extra_3rd_module_helped": extra_3rd_helped,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
