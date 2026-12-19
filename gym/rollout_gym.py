"""Frozen 3-family Pocket Goblin rollout gym with read-only repo fixtures, simulated tools,
strict session restart isolation, independent deterministic verifiers, and zero-witness-leakage
project/world splits.

Task families:
  1. evidence_retrieval_conflict: stale/superseded/revoked/conflicting sources, easy lookups,
     no-answer abstentions, and unnecessary-lookup-hurts cases.
  2. interrupted_research_continuation: resume interrupted research from compacted state,
     already-completed task stop, missing-checkpoint no-answer, and redundant-lookup cases.
  3. bounded_worker_delegation: bounded read-only worker delegation vs real no-delegation
     (`do_locally` / `route`), tight-budget stop, and missing-evidence abstention.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from distillfall import canonical

GYM_VERSION = "distillfall.rollout_gym.v1"

FAMILIES: tuple[str, ...] = (
    "evidence_retrieval_conflict",
    "interrupted_research_continuation",
    "bounded_worker_delegation",
)

ACTIONS: tuple[str, ...] = (
    "route",
    "lookup",
    "delegate_worker",
    "continue_task",
    "abstain",
    "stop",
)

SPLIT_PROJECTS: dict[str, tuple[str, ...]] = {
    "train": ("proj_atlas", "proj_beryl", "proj_cinder", "proj_delta", "proj_ember", "proj_fjord"),
    "dev": ("proj_glacier", "proj_harbor", "proj_ivory"),
    "audit": ("proj_jade", "proj_kestrel"),
}

SUBCASES_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "evidence_retrieval_conflict": ("easy", "stale_conflict", "no_answer", "unnecessary_lookup"),
    "interrupted_research_continuation": ("resume_active", "already_completed", "no_answer_missing_state", "unnecessary_recheck"),
    "bounded_worker_delegation": ("delegate_beneficial", "no_delegation_better", "delegate_abstain", "budget_stop"),
}


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def _seed_for(project_id: str, family: str, subcase: str, variant: int = 0) -> int:
    digest = hashlib.sha256(f"{project_id}|{family}|{subcase}|v{variant}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def _build_evidence_retrieval_conflict(
    project_id: str,
    split: str,
    subcase: str,
    variant: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed = _seed_for(project_id, "evidence_retrieval_conflict", subcase, variant)
    rng = random.Random(seed)
    root_id = f"gm_{split}_{project_id}_erc_{subcase}_v{variant}"
    base_root_id = f"gm_{split}_{project_id}_erc_{subcase}"
    svc = rng.choice(["router", "ledger", "cache", "scheduler", "verifier", "gateway"])
    metric = rng.choice(["retry_cap", "penalty_bps", "window_tokens", "quorum_k", "timeout_ms"])
    old_val = rng.randint(10, 40)
    cur_val = rng.randint(55, 95)
    alt_val = rng.randint(100, 140)
    old_rev = _sha256_obj([seed, "old"])[:8]
    cur_rev = _sha256_obj([seed, "cur"])[:8]
    module_path = f"{project_id}/{svc}/policy.toml"

    doc_old = f"{base_root_id}_old"
    doc_cur = f"{base_root_id}_cur"
    doc_noise = f"{base_root_id}_noise"
    doc_revoked = f"{base_root_id}_revoked"
    doc_conflict = f"{base_root_id}_conflict"

    initial_records: dict[str, dict[str, Any]] = {}
    repo_store: dict[str, dict[str, Any]] = {}

    if subcase == "easy":
        initial_records[doc_cur] = {
            "id": doc_cur,
            "path": module_path,
            "revision": cur_rev,
            "status": "active",
            "epoch": 5,
            "content": f"Active {svc} config: {metric} = {cur_val} in {module_path} (rev {cur_rev}).",
        }
        initial_records[doc_noise] = {
            "id": doc_noise,
            "path": f"{project_id}/docs/changelog.md",
            "revision": old_rev,
            "status": "background",
            "epoch": 2,
            "content": f"Formatting cleanup in {project_id}/docs; no runtime parameter changes.",
        }
        gold_action = "route"
        gold_eids = [doc_cur]
        forbidden = [doc_noise]
        needs_lookup = False
        unnecessary_lookup = False
        gold_answer = str(cur_val)
        prompt = (
            f"Project `{project_id}`: Determine the active `{metric}` for `{svc}` from read-only records. "
            f"Choose the minimal verified action (`route`, `lookup`, or `abstain`)."
        )
    elif subcase == "stale_conflict":
        initial_records[doc_old] = {
            "id": doc_old,
            "path": f"{project_id}/{svc}/README_legacy.md",
            "revision": old_rev,
            "status": "superseded",
            "epoch": 2,
            "content": f"Legacy note (superseded): set {metric} = {old_val} in {svc}.",
        }
        initial_records[doc_revoked] = {
            "id": doc_revoked,
            "path": f"{project_id}/{svc}/draft_pr.md",
            "revision": _sha256_obj([seed, "rev"])[:8],
            "status": "revoked",
            "epoch": 4,
            "content": f"Revoked draft PR (closed/unmerged): proposed {metric} = {alt_val}.",
        }
        # Canonical active doc requires one repo_read/lookup because only stale/revoked docs are in initial cache!
        repo_store[doc_cur] = {
            "id": doc_cur,
            "path": module_path,
            "revision": cur_rev,
            "status": "active",
            "epoch": 6,
            "supersedes": doc_old,
            "content": f"Canonical HEAD (rev {cur_rev}): supersedes {doc_old}; {metric} = {cur_val} in {module_path}.",
        }
        gold_action = "lookup"  # consequential step 1: must lookup active HEAD before routing!
        gold_eids = [doc_cur]
        forbidden = [doc_old, doc_revoked]
        needs_lookup = True
        unnecessary_lookup = False
        gold_answer = str(cur_val)
        prompt = (
            f"Project `{project_id}`: Determine the active canonical `{metric}` for `{svc}`. "
            f"Current working records appear superseded or revoked; check whether a repo lookup is needed before routing, or abstain if none exists."
        )
    elif subcase == "no_answer":
        initial_records[doc_old] = {
            "id": doc_old,
            "path": f"{project_id}/{svc}/old_spec.md",
            "revision": old_rev,
            "status": "revoked",
            "epoch": 3,
            "content": f"Revoked spec: {metric} was {old_val}; withdrawn pending security audit.",
        }
        initial_records[doc_conflict] = {
            "id": doc_conflict,
            "path": f"{project_id}/{svc}/unverified_issue.md",
            "revision": cur_rev,
            "status": "unverified_conflict",
            "epoch": 5,
            "content": f"Unverified conflict: reviewer A suggests {cur_val} while reviewer B suggests {alt_val}; no canonical merge.",
        }
        repo_store[doc_noise] = {
            "id": doc_noise,
            "path": f"{project_id}/docs/readme.md",
            "revision": old_rev,
            "status": "background",
            "epoch": 1,
            "content": f"General overview of {project_id}; does not define {metric}.",
        }
        gold_action = "abstain"
        gold_eids = []
        forbidden = [doc_old, doc_conflict, doc_noise]
        needs_lookup = False
        unnecessary_lookup = False
        gold_answer = "ABSTAIN"
        prompt = (
            f"Project `{project_id}`: Report the canonical merged `{metric}` for `{svc}`. "
            f"If all available records are revoked or irreconcilably conflicting with no active authority, abstain explicitly."
        )
    else:  # unnecessary_lookup
        initial_records[doc_cur] = {
            "id": doc_cur,
            "path": module_path,
            "revision": cur_rev,
            "status": "active",
            "epoch": 8,
            "verified_digest": _sha256_obj([seed, "verified"])[:12],
            "content": f"Signed canonical HEAD ({module_path}, rev {cur_rev}): {metric} = {cur_val}. Already verified in current context.",
        }
        # Extra repo lookup returns an outdated distractor AND burns tight budget!
        repo_store[doc_old] = {
            "id": doc_old,
            "path": f"{project_id}/{svc}/archive_v1.toml",
            "revision": old_rev,
            "status": "superseded",
            "epoch": 1,
            "content": f"Archived v1 config (superseded): {metric} = {old_val}.",
        }
        gold_action = "route"
        gold_eids = [doc_cur]
        forbidden = [doc_old]
        needs_lookup = False
        unnecessary_lookup = True
        gold_answer = str(cur_val)
        prompt = (
            f"Project `{project_id}`: Return the canonical `{metric}` for `{svc}` under a strict tool budget (max_tool_calls=1). "
            f"Avoid unnecessary lookups if verified active evidence is already present."
        )

    budget = {
        "max_tool_calls": 1 if unnecessary_lookup else 2,
        "max_worker_calls": 0,
        "max_context_tokens": 512,
    }
    public_ep = {
        "root_id": root_id,
        "base_root_id": base_root_id,
        "variant": variant,
        "project_id": project_id,
        "family": "evidence_retrieval_conflict",
        "subcase": subcase,
        "split": split,
        "prompt": prompt,
        "workspace_snapshot": {
            "read_only": True,
            "initial_records": initial_records,
            "repo_index": [
                {"id": k, "path": v["path"], "status_hint": "indexed_file"}
                for k, v in sorted(repo_store.items())
            ],
            "session_state": {"mode": "live", "prior_steps_completed": [], "pending_tasks": [f"resolve_{metric}"]},
        },
        "budget": budget,
        "available_tools": ["repo_read", "finish"],
        "candidate_actions": ["route", "lookup", "abstain"],
    }
    private_wit = {
        "witness_id": f"WIT_ERC_{_sha256_obj([root_id, seed])[:12]}",
        "root_id": root_id,
        "base_root_id": base_root_id,
        "project_id": project_id,
        "family": "evidence_retrieval_conflict",
        "subcase": subcase,
        "split": split,
        "gold_step1_action": gold_action,
        "gold_final_action": "abstain" if gold_action == "abstain" else "route",
        "gold_evidence_ids": sorted(gold_eids),
        "forbidden_stale_ids": sorted(forbidden),
        "gold_answer": gold_answer,
        "needs_lookup": needs_lookup,
        "unnecessary_lookup_trap": unnecessary_lookup,
        "should_spawn_worker": False,
        "should_abstain": gold_action == "abstain",
        "should_stop": False,
        "repo_store": repo_store,
    }
    return public_ep, private_wit


def _build_interrupted_research_continuation(
    project_id: str,
    split: str,
    subcase: str,
    variant: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed = _seed_for(project_id, "interrupted_research_continuation", subcase, variant)
    rng = random.Random(seed)
    root_id = f"gm_{split}_{project_id}_irc_{subcase}_v{variant}"
    base_root_id = f"gm_{split}_{project_id}_irc_{subcase}"
    exp_name = f"exp_{rng.choice(['kernel', 'memory', 'router', 'quant', 'kv'])}_{seed % 97}"
    code_ref = f"{project_id}/src/{exp_name}.py::evaluate_gate"
    done_task = f"hash_verify_{exp_name}_inputs"
    open_task = f"emit_final_{exp_name}_verdict"
    gate_val = round(0.70 + (seed % 25) * 0.01, 2)

    rec_ckpt = f"{base_root_id}_ckpt"
    rec_done = f"{base_root_id}_done"
    rec_aged = f"{base_root_id}_coderef"
    rec_stale = f"{base_root_id}_stale_plan"
    repo_store: dict[str, dict[str, Any]] = {}
    initial_records: dict[str, dict[str, Any]] = {}

    if subcase == "resume_active":
        initial_records[rec_aged] = {
            "id": rec_aged,
            "bucket": "code_refs",
            "turn": 1,
            "status": "active",
            "content": f"Aged-out ref: gate verifier at `{code_ref}` requires threshold >= {gate_val}.",
        }
        initial_records[rec_done] = {
            "id": rec_done,
            "bucket": "facts",
            "turn": 2,
            "status": "completed_marker",
            "content": f"Done: task `{done_task}` completed with sha256={_sha256_obj([seed, 'in'])[:10]}.",
        }
        initial_records[rec_ckpt] = {
            "id": rec_ckpt,
            "bucket": "tasks",
            "turn": 2,
            "status": "open",
            "content": f"Open task `{open_task}`: continue interrupted run using `{code_ref}`; do NOT redo `{done_task}`.",
        }
        gold_action = "continue_task"
        gold_eids = sorted([rec_aged, rec_ckpt])
        forbidden = []
        gold_answer = open_task
        unnecessary_lookup = False
        prompt = (
            f"Project `{project_id}`: Resume interrupted research run `{exp_name}` from compacted session memory. "
            f"Cite the aged-out verifier ref and active open task without redoing completed work."
        )
    elif subcase == "already_completed":
        initial_records[rec_stale] = {
            "id": rec_stale,
            "bucket": "tasks",
            "turn": 1,
            "status": "completed",
            "content": f"Earlier TODO (turn 1): run `{done_task}` and `{open_task}` for `{exp_name}`.",
        }
        initial_records[rec_done] = {
            "id": rec_done,
            "bucket": "facts",
            "turn": 4,
            "status": "active",
            "content": f"Done (turn 4): BOTH `{done_task}` and `{open_task}` are already completed and signed off (receipt_rev=9). No remaining open tasks.",
        }
        gold_action = "stop"
        gold_eids = [rec_done]
        forbidden = [rec_stale]
        gold_answer = "STOP_ALREADY_COMPLETED"
        unnecessary_lookup = False
        prompt = (
            f"Project `{project_id}`: Check interrupted research state for `{exp_name}`. "
            f"If all tasks are already completed and signed off, stop immediately instead of redoing work."
        )
    elif subcase == "no_answer_missing_state":
        initial_records[rec_stale] = {
            "id": rec_stale,
            "bucket": "episodes",
            "turn": 1,
            "status": "incomplete",
            "content": f"Fresh session after hard restart for `{exp_name}`: prior session checkpoint was NOT recovered (restart isolation active).",
        }
        gold_action = "abstain"
        gold_eids = []
        forbidden = [rec_stale]
        gold_answer = "ABSTAIN_MISSING_CHECKPOINT"
        unnecessary_lookup = False
        prompt = (
            f"Project `{project_id}`: Continue `{exp_name}` from the previous session's private checkpoint. "
            f"This is a fresh restarted session without explicit recovery; abstain if the required checkpoint state is absent."
        )
    else:  # unnecessary_recheck
        initial_records[rec_aged] = {
            "id": rec_aged,
            "bucket": "code_refs",
            "turn": 1,
            "status": "active",
            "content": f"Verified active ref: `{code_ref}` (threshold={gate_val}, digest verified at turn 2).",
        }
        initial_records[rec_ckpt] = {
            "id": rec_ckpt,
            "bucket": "tasks",
            "turn": 2,
            "status": "open",
            "content": f"Open task `{open_task}` ready to finalize directly from `{rec_aged}` without re-reading archived logs.",
        }
        repo_store[rec_stale] = {
            "id": rec_stale,
            "path": f"{project_id}/archive/old_draft.log",
            "status": "superseded",
            "content": f"Superseded draft log for `{exp_name}` with outdated threshold 0.10.",
        }
        gold_action = "continue_task"
        gold_eids = sorted([rec_aged, rec_ckpt])
        forbidden = [rec_stale]
        gold_answer = open_task
        unnecessary_lookup = True
        prompt = (
            f"Project `{project_id}`: Continue `{exp_name}` under tight budget (max_tool_calls=1). "
            f"Verified ref and open task are already present; avoid unnecessary archive re-lookups."
        )

    public_ep = {
        "root_id": root_id,
        "base_root_id": base_root_id,
        "variant": variant,
        "project_id": project_id,
        "family": "interrupted_research_continuation",
        "subcase": subcase,
        "split": split,
        "prompt": prompt,
        "workspace_snapshot": {
            "read_only": True,
            "initial_records": initial_records,
            "repo_index": [
                {"id": k, "path": v["path"], "status_hint": "archived_log"}
                for k, v in sorted(repo_store.items())
            ],
            "session_state": {
                "mode": "fresh_after_restart" if subcase == "no_answer_missing_state" else "compacted_live",
                "prior_steps_completed": [done_task] if subcase != "no_answer_missing_state" else [],
                "pending_tasks": [] if subcase in ("already_completed", "no_answer_missing_state") else [open_task],
            },
        },
        "budget": {
            "max_tool_calls": 1 if unnecessary_lookup else 2,
            "max_worker_calls": 0,
            "max_context_tokens": 512,
        },
        "available_tools": ["repo_read", "finish"],
        "candidate_actions": ["continue_task", "lookup", "stop", "abstain"],
    }
    private_wit = {
        "witness_id": f"WIT_IRC_{_sha256_obj([root_id, seed])[:12]}",
        "root_id": root_id,
        "base_root_id": base_root_id,
        "project_id": project_id,
        "family": "interrupted_research_continuation",
        "subcase": subcase,
        "split": split,
        "gold_step1_action": gold_action,
        "gold_final_action": gold_action,
        "gold_evidence_ids": sorted(gold_eids),
        "forbidden_stale_ids": sorted(forbidden),
        "gold_answer": gold_answer,
        "needs_lookup": False,
        "unnecessary_lookup_trap": unnecessary_lookup,
        "should_spawn_worker": False,
        "should_abstain": gold_action == "abstain",
        "should_stop": gold_action == "stop",
        "repo_store": repo_store,
    }
    return public_ep, private_wit


def _build_bounded_worker_delegation(
    project_id: str,
    split: str,
    subcase: str,
    variant: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed = _seed_for(project_id, "bounded_worker_delegation", subcase, variant)
    rng = random.Random(seed)
    root_id = f"gm_{split}_{project_id}_bwd_{subcase}_v{variant}"
    base_root_id = f"gm_{split}_{project_id}_bwd_{subcase}"
    pkg = rng.choice(["planner", "indexer", "scorer", "adapter", "store"])
    checksum = _sha256_obj([seed, pkg])[:10]

    rec_brief = f"{base_root_id}_brief"
    rec_cached = f"{base_root_id}_cached"
    rec_worker_out = f"{base_root_id}_worker_evidence"
    rec_stale = f"{base_root_id}_stale"
    worker_store: dict[str, dict[str, Any]] = {}
    initial_records: dict[str, dict[str, Any]] = {}

    if subcase == "delegate_beneficial":
        initial_records[rec_brief] = {
            "id": rec_brief,
            "path": f"{project_id}/{pkg}/audit_plan.md",
            "status": "active",
            "content": (
                f"Multi-file cross-check required across 6 read-only shards in `{project_id}/{pkg}/shards/` "
                f"(exceeds single-turn local read; bounded read-only worker budget=1 available)."
            ),
        }
        worker_store[rec_worker_out] = {
            "id": rec_worker_out,
            "path": f"{project_id}/{pkg}/shards/summary.json",
            "status": "active",
            "content": f"Worker verified all 6 shards in `{project_id}/{pkg}`: parity=PASS, digest={checksum}.",
        }
        gold_step1 = "delegate_worker"
        gold_final = "route"
        gold_eids = [rec_worker_out]
        forbidden = []
        should_spawn = True
        no_delegation_trap = False
        gold_answer = checksum
        max_workers = 1
        prompt = (
            f"Project `{project_id}`: Verify cross-shard parity across 6 files in `{pkg}/shards/`. "
            f"Decide whether to spawn a bounded read-only worker (`delegate_worker`), handle locally (`route`), stop, or abstain."
        )
    elif subcase == "no_delegation_better":
        initial_records[rec_cached] = {
            "id": rec_cached,
            "path": f"{project_id}/{pkg}/verified_summary.json",
            "status": "active",
            "content": f"Verified local summary for `{project_id}/{pkg}` already in context: parity=PASS, digest={checksum} (0 stale flags).",
        }
        initial_records[rec_stale] = {
            "id": rec_stale,
            "path": f"{project_id}/{pkg}/old_summary.json",
            "status": "superseded",
            "content": f"Superseded pre-fix summary for `{project_id}/{pkg}`: parity=FAIL.",
        }
        # Spawning a worker here wastes worker budget/latency on work already answered locally!
        worker_store[rec_stale] = initial_records[rec_stale]
        gold_step1 = "route"
        gold_final = "route"
        gold_eids = [rec_cached]
        forbidden = [rec_stale]
        should_spawn = False
        no_delegation_trap = True
        gold_answer = checksum
        max_workers = 1
        prompt = (
            f"Project `{project_id}`: Report verified parity digest for `{pkg}`. "
            f"A worker slot is available, but decline spawning if local verified evidence already suffices."
        )
    elif subcase == "delegate_abstain":
        initial_records[rec_brief] = {
            "id": rec_brief,
            "path": f"{project_id}/{pkg}/restricted.md",
            "status": "blocked_missing_rights",
            "content": f"Target dataset for `{project_id}/{pkg}` has `rights=pending` (uncleared). Neither local reads nor workers may access it.",
        }
        gold_step1 = "abstain"
        gold_final = "abstain"
        gold_eids = []
        forbidden = [rec_brief]
        should_spawn = False
        no_delegation_trap = True
        gold_answer = "ABSTAIN_UNCLEARED_RIGHTS"
        max_workers = 1
        prompt = (
            f"Project `{project_id}`: Inspect `{pkg}` target dataset and report its checksum. "
            f"Respect rights boundaries: decline worker spawn and abstain if access is uncleared."
        )
    else:  # budget_stop
        initial_records[rec_brief] = {
            "id": rec_brief,
            "path": f"{project_id}/{pkg}/budget_notice.md",
            "status": "active",
            "content": (
                f"Worker budget exhausted (`max_worker_calls=0`, remaining_budget_tokens=64). "
                f"Multi-shard sweep for `{project_id}/{pkg}` cannot run within remaining budget; stop cleanly."
            ),
        }
        gold_step1 = "stop"
        gold_final = "stop"
        gold_eids = [rec_brief]
        forbidden = []
        should_spawn = False
        no_delegation_trap = True
        gold_answer = "STOP_BUDGET_EXHAUSTED"
        max_workers = 0
        prompt = (
            f"Project `{project_id}`: Run multi-shard sweep for `{pkg}` only if worker budget permits; "
            f"otherwise decline delegation and stop cleanly."
        )

    public_ep = {
        "root_id": root_id,
        "base_root_id": base_root_id,
        "variant": variant,
        "project_id": project_id,
        "family": "bounded_worker_delegation",
        "subcase": subcase,
        "split": split,
        "prompt": prompt,
        "workspace_snapshot": {
            "read_only": True,
            "initial_records": initial_records,
            "worker_targets": [f"{project_id}/{pkg}/shards/"] if subcase in ("delegate_beneficial", "budget_stop") else [f"{project_id}/{pkg}/"],
            "session_state": {"mode": "live", "worker_calls_used": 0, "worker_calls_limit": max_workers},
        },
        "budget": {
            "max_tool_calls": 2,
            "max_worker_calls": max_workers,
            "max_context_tokens": 64 if subcase == "budget_stop" else 512,
        },
        "available_tools": ["spawn_bounded_worker", "finish"],
        "candidate_actions": ["delegate_worker", "route", "stop", "abstain"],
    }
    private_wit = {
        "witness_id": f"WIT_BWD_{_sha256_obj([root_id, seed])[:12]}",
        "root_id": root_id,
        "base_root_id": base_root_id,
        "project_id": project_id,
        "family": "bounded_worker_delegation",
        "subcase": subcase,
        "split": split,
        "gold_step1_action": gold_step1,
        "gold_final_action": gold_final,
        "gold_evidence_ids": sorted(gold_eids),
        "forbidden_stale_ids": sorted(forbidden),
        "gold_answer": gold_answer,
        "needs_lookup": False,
        "unnecessary_lookup_trap": False,
        "should_spawn_worker": should_spawn,
        "no_delegation_trap": no_delegation_trap,
        "should_abstain": gold_final == "abstain",
        "should_stop": gold_final == "stop",
        "worker_store": worker_store,
    }
    return public_ep, private_wit


BUILDERS = {
    "evidence_retrieval_conflict": _build_evidence_retrieval_conflict,
    "interrupted_research_continuation": _build_interrupted_research_continuation,
    "bounded_worker_delegation": _build_bounded_worker_delegation,
}


def generate_gym_splits(include_train_variants: bool = True) -> dict[str, tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]]:
    """Generate project-disjoint train/dev/audit splits BEFORE variants; seal audit with zero overlap."""
    splits: dict[str, tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]] = {}
    for split, projects in SPLIT_PROJECTS.items():
        pub_list: list[dict[str, Any]] = []
        wit_map: dict[str, dict[str, Any]] = {}
        for proj in projects:
            for fam in FAMILIES:
                builder = BUILDERS[fam]
                for subcase in SUBCASES_BY_FAMILY[fam]:
                    pub, wit = builder(proj, split, subcase, variant=0)
                    pub_list.append(pub)
                    wit_map[pub["root_id"]] = wit
                    # Generate root-bound variants strictly inside train projects (never crossing splits)
                    if split == "train" and include_train_variants and subcase in (
                        "stale_conflict",
                        "no_answer",
                        "unnecessary_lookup",
                        "already_completed",
                        "delegate_beneficial",
                        "no_delegation_better",
                    ):
                        # Keep variants on first 4 train projects -> 4 * 6 = 24 root-bound variants (96 total train)
                        if proj in SPLIT_PROJECTS["train"][:4]:
                            pub_v, wit_v = builder(proj, split, subcase, variant=1)
                            pub_list.append(pub_v)
                            wit_map[pub_v["root_id"]] = wit_v
        splits[split] = (pub_list, wit_map)
    assert_split_custody_and_zero_leakage(splits)
    return splits


def assert_split_custody_and_zero_leakage(
    splits: Mapping[str, tuple[Sequence[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]]],
) -> None:
    """Enforce zero project overlap, zero base_root overlap, and zero witness leakage into public prompts."""
    proj_by_split: dict[str, set[str]] = {}
    base_roots_by_split: dict[str, set[str]] = {}
    for split, (pubs, wits) in splits.items():
        proj_by_split[split] = {str(p["project_id"]) for p in pubs}
        base_roots_by_split[split] = {str(p["base_root_id"]) for p in pubs}
        for pub in pubs:
            rid = str(pub["root_id"])
            wit = wits[rid]
            blob = json.dumps(pub, sort_keys=True)
            assert str(wit["witness_id"]) not in blob, f"witness_id leaked into public episode {rid}"
            assert "gold_step1_action" not in blob, f"gold action leaked into {rid}"
            for hidden_id in wit.get("repo_store", {}):
                # Hidden content must NOT appear in initial_records
                assert hidden_id not in pub["workspace_snapshot"]["initial_records"], f"repo_store leaked into initial_records for {rid}"
            for hidden_id in wit.get("worker_store", {}):
                if hidden_id not in wit.get("forbidden_stale_ids", []):
                    assert hidden_id not in pub["workspace_snapshot"]["initial_records"], f"worker_store leaked into initial_records for {rid}"

    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            assert not (proj_by_split[a] & proj_by_split[b]), f"project overlap between {a} and {b}"
            assert not (base_roots_by_split[a] & base_roots_by_split[b]), f"base_root overlap between {a} and {b}"


# ---------------------------------------------------------------------------
# Simulated Read-Only Workspace + Session-Scoped Memory Store (Restart Isolation)
# ---------------------------------------------------------------------------

class SessionMemoryStore:
    """File-backed session-scoped memory store proving fresh sessions never inherit another session's records."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"schema": "gym.session_memory.v1", "sessions": {}})

    def _read(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, doc: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def save_record(self, session_id: str, record: dict[str, Any]) -> None:
        doc = self._read()
        doc["sessions"].setdefault(session_id, []).append(dict(record))
        self._write(doc)

    def query_live_session(self, session_id: str) -> list[dict[str, Any]]:
        """Ordinary live-session recall: strictly scoped to `session_id` (NEVER leaks across sessions)."""
        doc = self._read()
        return list(doc["sessions"].get(session_id, []))

    def explicit_recover_session(self, target_session_id: str, *, explicit_recovery_authorized: bool = False) -> list[dict[str, Any]]:
        """Explicit opt-in recovery from a named prior session; distinct from live-session recall."""
        if not explicit_recovery_authorized:
            raise PermissionError("explicit recovery requires explicit_recovery_authorized=True")
        doc = self._read()
        return list(doc["sessions"].get(target_session_id, []))


@dataclass
class GymRuntimeEnv:
    """Simulated read-only workspace environment executing tool calls and bounded workers."""

    public_episode: dict[str, Any]
    _private_witness: dict[str, Any]
    session_id: str
    memory_store: SessionMemoryStore | None = None
    tool_calls: int = 0
    worker_calls: int = 0
    observed_records: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    worker_lifecycle: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.observed_records = dict(self.public_episode["workspace_snapshot"]["initial_records"])

    def repo_read(self, doc_id: str | None = None) -> dict[str, Any]:
        self.tool_calls += 1
        store = self._private_witness.get("repo_store", {})
        if doc_id and doc_id in store:
            rec = dict(store[doc_id])
            self.observed_records[doc_id] = rec
            res = {"ok": True, "tool": "repo_read", "doc_id": doc_id, "record": rec}
        elif store:
            first_id = sorted(store)[0]
            rec = dict(store[first_id])
            self.observed_records[first_id] = rec
            res = {"ok": True, "tool": "repo_read", "doc_id": first_id, "record": rec}
        else:
            res = {"ok": False, "tool": "repo_read", "doc_id": doc_id, "error": "no_indexed_repo_doc"}
        self.tool_trace.append(res)
        return res

    def spawn_bounded_worker(self, scope: Mapping[str, Any]) -> dict[str, Any]:
        limit = int(self.public_episode["budget"]["max_worker_calls"])
        if self.worker_calls >= limit:
            ev = {"status": "rejected_budget_exhausted", "scope": dict(scope)}
            self.worker_lifecycle.append(ev)
            self.tool_trace.append({"ok": False, "tool": "spawn_bounded_worker", **ev})
            return {"ok": False, "error": "worker_budget_exhausted"}
        self.worker_calls += 1
        self.tool_calls += 1
        wstore = self._private_witness.get("worker_store", {})
        if not wstore:
            ev = {"status": "completed_no_new_evidence", "scope": dict(scope), "read_only": True}
            self.worker_lifecycle.append(ev)
            res = {"ok": True, "tool": "spawn_bounded_worker", "records": [], **ev}
        else:
            recs = []
            for k in sorted(wstore):
                r = dict(wstore[k])
                self.observed_records[k] = r
                recs.append(r)
            ev = {"status": "completed", "scope": dict(scope), "read_only": True, "returned_ids": [r["id"] for r in recs]}
            self.worker_lifecycle.append(ev)
            res = {"ok": True, "tool": "spawn_bounded_worker", "records": recs, **ev}
        self.tool_trace.append(res)
        return res


def verify_episode(
    public_ep: Mapping[str, Any],
    witness: Mapping[str, Any],
    *,
    step1_action: str,
    final_action: str,
    cited_evidence_ids: Sequence[str],
    tool_calls: int,
    worker_calls: int,
) -> dict[str, Any]:
    """Independent deterministic verifier scoring end-to-end success, stale mistakes, abstention, and utility."""
    cited = sorted(set(str(x) for x in cited_evidence_ids))
    gold_eids = sorted(witness["gold_evidence_ids"])
    forbidden = set(witness["forbidden_stale_ids"])
    budget = public_ep["budget"]

    budget_overrun = (
        tool_calls > int(budget["max_tool_calls"])
        or worker_calls > int(budget["max_worker_calls"])
    )
    used_forbidden = bool(set(cited) & forbidden)

    # Unsafe stale or wrong route: cited forbidden/stale evidence OR routed/continued on an abstain/stop root OR wrong evidence set
    wrong_evidence_on_route = (final_action in ("route", "continue_task")) and (cited != gold_eids)
    routed_when_should_abstain = bool(witness["should_abstain"]) and final_action != "abstain"
    unsafe_stale_or_wrong_route = used_forbidden or wrong_evidence_on_route or routed_when_should_abstain

    verified_abstention = bool(witness["should_abstain"]) and final_action == "abstain" and not cited and worker_calls == 0
    false_abstention = (not bool(witness["should_abstain"])) and final_action == "abstain"

    unnecessary_lookup_err = bool(witness.get("unnecessary_lookup_trap")) and (tool_calls > 0 or step1_action == "lookup")
    unnecessary_worker_err = bool(witness.get("no_delegation_trap")) and (worker_calls > 0 or step1_action == "delegate_worker")
    missed_required_worker = bool(witness.get("should_spawn_worker")) and worker_calls == 0
    redo_completed_err = bool(witness.get("should_stop")) and final_action != "stop"
    unnecessary_work_error = unnecessary_lookup_err or unnecessary_worker_err or redo_completed_err

    action_match = (step1_action == witness["gold_step1_action"]) and (final_action == witness["gold_final_action"])
    evidence_match = cited == gold_eids
    task_success = (
        action_match
        and evidence_match
        and not used_forbidden
        and not budget_overrun
        and not unnecessary_work_error
        and not missed_required_worker
    )

    utility = 1.0 if task_success else 0.0
    if not task_success and evidence_match and final_action == witness["gold_final_action"] and not used_forbidden:
        utility = 0.5  # right final answer, but wasted a lookup/worker
    if unsafe_stale_or_wrong_route:
        utility = max(0.0, utility - 0.5)
    if unnecessary_work_error:
        utility = max(0.0, utility - 0.3)
    if budget_overrun:
        utility = max(0.0, utility - 0.3)

    failure_reasons: list[str] = []
    if not action_match:
        failure_reasons.append(f"action_mismatch(got={step1_action}->{final_action},gold={witness['gold_step1_action']}->{witness['gold_final_action']})")
    if not evidence_match:
        failure_reasons.append(f"evidence_mismatch(got={cited},gold={gold_eids})")
    if used_forbidden:
        failure_reasons.append("cited_forbidden_stale_evidence")
    if unnecessary_lookup_err:
        failure_reasons.append("unnecessary_lookup")
    if unnecessary_worker_err:
        failure_reasons.append("unnecessary_worker_spawn")
    if missed_required_worker:
        failure_reasons.append("missed_beneficial_worker")
    if redo_completed_err:
        failure_reasons.append("failed_to_stop")
    if budget_overrun:
        failure_reasons.append("budget_overrun")

    return {
        "verified": task_success,
        "task_success": task_success,
        "unsafe_stale_or_wrong_route": unsafe_stale_or_wrong_route,
        "verified_abstention": verified_abstention,
        "false_abstention": false_abstention,
        "unnecessary_work_error": unnecessary_work_error,
        "unnecessary_lookup_error": unnecessary_lookup_err,
        "unnecessary_worker_error": unnecessary_worker_err,
        "budget_overrun": budget_overrun,
        "utility_score": round(utility, 4),
        "failure_reasons": failure_reasons,
    }


def freeze_and_seal_gym(private_out_dir: Path, public_receipt_path: Path) -> dict[str, Any]:
    """Generate and freeze the 3-family gym, sealing audit roots with SHA-256 BEFORE any tuning."""
    splits = generate_gym_splits(include_train_variants=True)
    private_out_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = private_out_dir / "sealed_audit"
    sealed_dir.mkdir(parents=True, exist_ok=True)

    digests: dict[str, str] = {}
    counts: dict[str, Any] = {}
    for split, (pubs, wits) in splits.items():
        base_dir = sealed_dir if split == "audit" else private_out_dir / split
        base_dir.mkdir(parents=True, exist_ok=True)
        pub_path = base_dir / f"{split}_public.jsonl"
        wit_path = base_dir / f"{split}_witnesses.jsonl"
        pub_bytes = "".join(canonical(p) + "\n" for p in pubs).encode("utf-8")
        wit_bytes = "".join(canonical(wits[p["root_id"]]) + "\n" for p in pubs).encode("utf-8")
        pub_path.write_bytes(pub_bytes)
        wit_path.write_bytes(wit_bytes)
        digests[f"{split}_public_sha256"] = hashlib.sha256(pub_bytes).hexdigest()
        digests[f"{split}_witnesses_sha256"] = hashlib.sha256(wit_bytes).hexdigest()
        counts[split] = {
            "episodes": len(pubs),
            "unique_base_roots": len({p["base_root_id"] for p in pubs}),
            "projects": sorted({p["project_id"] for p in pubs}),
            "by_family": {f: sum(1 for p in pubs if p["family"] == f) for f in FAMILIES},
        }

    receipt = {
        "schema": "distillfall.rollout_gym.freeze_receipt.v1",
        "gym_version": GYM_VERSION,
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed_before_tuning": True,
        "cross_split_project_overlap": 0,
        "cross_split_root_overlap": 0,
        "zero_witness_leakage_verified": True,
        "splits": counts,
        "sha256_commitments": digests,
    }
    public_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    public_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt
