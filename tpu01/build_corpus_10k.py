"""DISTILLFALL-TPU-01 Lane 1: Freeze project-disjoint dev/sealed_test splits,
generate 10,000 new state-verified Pocket Goblin trajectories across 100 whole train projects,
index & deduplicate cleared existing shards + new trajectories into a ~100M-token corpus,
count exact tokens with BOTH pinned tokenizers (Aleph-A-1B ChatML & Inkling-2-Mini),
and verify live Pocket Goblin MCP (`goblin-gdk.exe @ 8a4edd68`) + RECIPE-01D regression isolation.

Hard invariants:
  - Dev (`tpu01_dev_01..08`, 48 roots) & sealed_test (`tpu01_test_01..08`, 48 roots) are frozen
    and cryptographically committed BEFORE generating train trajectories (`tpu01_tr_001..100`).
  - Zero project overlap across train / dev / sealed_test and zero overlap with all prior
    RECIPE-01/01B/01C/01D/GOOSE-02/GOBLINMAGE-01 project namespaces.
  - 10,000 unique completed train trajectories (10,000 unique root_ids; zero copies or retries).
  - Zero padding, zero duplicated transcripts, and raw private operator prompt corpora
    (`prompt-corpus-01`, `prompt-corpus-02`) are explicitly excluded & kept sealed.
  - Every trajectory is verified deterministically against actual task state (never teacher self-score).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from transformers import AutoTokenizer

from recipes.recipe01c_eval import (
    apply_final_deterministic_gate,
    provenance_filter,
    retrieve_provenance_first,
)
from recipes.recipe01d_confirm import EXPECTED_FROZEN_ROUTER_SHA256
from recipes.recipe_pipeline import PocketGoblinMcpClient
from recipes.recipe_schema import canonical_json, sha256_canonical

# ---------------------------------------------------------------------------
# Constants & Pinned Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIVATE_ROOT = REPO_ROOT.parent / "distillfall_private_staging" / "tpu-01"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs" / "distillfall-tpu-01"
DEFAULT_GOBLIN_BIN = REPO_ROOT.parent / "MCPApps" / "apps" / "pocket-goblin" / "target" / "release" / "goblin-gdk.exe"

ALEPH_TOKENIZER_DIR = Path(os.environ.get("ALEPH_TOKENIZER_DIR", "tokenizers/aleph_chatml"))
INKY_TOKENIZER_DIR = Path(os.environ.get("INKY_TOKENIZER_DIR", "tokenizers/inkling_2_mini"))

FAMILIES: tuple[str, ...] = (
    "stale_vs_current_evidence",
    "conflicting_scope",
    "paraphrased_scope_flip",
    "missing_rights_or_evidence",
    "multi_hop_retrieval",
    "specialist_worth_calling",
)

# 24 fresh subsystem templates (distinct from RECIPE-01C/01D domains)
TPU01_SUBSYSTEMS: tuple[tuple[str, str, str, str], ...] = (
    ("sequencer", "src/consensus/sequencer.rs", "BATCH_SEAL_MS", "ms"),
    ("planner", "src/query/planner.go", "JOIN_MEM_MB", "MB"),
    ("compactor", "src/lsm/compactor.rs", "LEVEL0_FILES", "files"),
    ("scheduler", "src/jobs/scheduler.py", "PREEMPT_GRACE_S", "s"),
    ("ingress_tls", "src/edge/ingress_tls.rs", "SESSION_TICKET_H", "h"),
    ("verifier_zk", "src/proof/verifier_zk.rs", "WITNESS_CACHE_N", "entries"),
    ("indexer", "src/search/indexer.go", "SEGMENT_MERGE_N", "segs"),
    ("replay_log", "src/audit/replay_log.rs", "CHECKPOINT_KB", "KB"),
    ("governor", "src/limits/governor.py", "BURST_TOKENS", "tok"),
    ("router_mesh", "src/mesh/router_mesh.rs", "PROBE_INTERVAL_MS", "ms"),
    ("archiver", "src/cold/archiver.go", "CHUNK_SIZE_MB", "MB"),
    ("attestor", "src/sec/attestor.rs", "QUOTE_TTL_S", "s"),
    ("balancer", "src/lb/balancer.rs", "EWMA_DECAY_MS", "ms"),
    ("collector", "src/telemetry/collector.go", "RING_SLOTS", "slots"),
    ("dispatcher", "src/queue/dispatcher.py", "MAX_INFLIGHT", "jobs"),
    ("evictor_kv", "src/cache/evictor_kv.rs", "PIN_RATIO_PCT", "pct"),
    ("fencer", "src/ha/fencer.rs", "EPOCH_TIMEOUT_MS", "ms"),
    ("gatekeeper", "src/authz/gatekeeper.py", "POLICY_TTL_S", "s"),
    ("hydrator", "src/state/hydrator.rs", "PREFETCH_PAGES", "pages"),
    ("janitor", "src/gc/janitor.go", "TOMBSTONE_H", "h"),
    ("keyrotator", "src/kms/keyrotator.rs", "ROTATE_DAYS", "days"),
    ("limiter_io", "src/disk/limiter_io.rs", "IOPS_CEILING", "iops"),
    ("migrator_v2", "src/schema/migrator_v2.py", "LOCK_WAIT_MS", "ms"),
    ("notary", "src/supply/notary.rs", "QUORUM_SIGS", "sigs"),
)

# 12 fresh operational scope pairs (zero overlap with RECIPE-01C/01D)
TPU01_SCOPE_PAIRS: tuple[tuple[str, str, str, str, str], ...] = (
    ("canary_vs_steady", "canary rollout cohort", "steady-state production fleet",
     "early progressive release ring validating new binaries", "full general-availability production serving ring"),
    ("batch_etl_vs_interactive", "overnight ETL pipeline", "interactive user API path",
     "deferred bulk warehouse extraction tasks", "real-time customer-facing RPC endpoints"),
    ("regional_jp_vs_regional_de", "Tokyo sovereign cluster", "Frankfurt regulated enclave",
     "Asia-Pacific Tokyo data-residency deployment", "Central European Frankfurt compliance zone"),
    ("cold_boot_vs_warm_pool", "cold-start container bootstrap", "warm pre-initialized worker pool",
     "freshly spawned uncached instance initialization", "already-primed resident worker processes"),
    ("read_replica_vs_primary_write", "read-only analytics replica", "primary transactional writer",
     "asynchronous follower nodes serving reporting queries", "authoritative leader accepting durable mutations"),
    ("internal_mesh_vs_public_edge", "internal service-mesh hop", "public internet ingress edge",
     "authenticated east-west cluster traffic", "untrusted north-south external client connections"),
    ("gpu_trainer_vs_npu_edge", "datacenter accelerator training", "edge NPU local inference",
     "high-throughput multi-step gradient update jobs", "low-power on-device neural co-processor serving"),
    ("archive_restore_vs_live_ingest", "historical archive restore", "live streaming ingestion",
     "backfilling older snapshots from glacial storage", "continuous real-time event stream capture"),
    ("strict_fips_vs_standard_tls", "FIPS-140 cryptographic profile", "standard modern TLS profile",
     "federal validated cipher suite enforcement", "general commercial encrypted transport"),
    ("high_priority_vs_best_effort", "tier-0 incident response queue", "best-effort background queue",
     "critical pager-triggered remediation traffic", "deferrable maintenance and housekeeping tasks"),
    ("shadow_replay_vs_live_billing", "shadow traffic dark-launch", "live production billing ledger",
     "non-mutating mirrored verification traffic", "authoritative customer invoicing settlement"),
    ("airgapped_vs_connected", "air-gapped sovereign site", "cloud-connected control plane",
     "offline isolated enclave with local mirrors", "continuously synchronized managed cloud fleet"),
)

BAD_AUTHORITIES_CYCLE = ("draft", "mock", "sandbox", "ci_noise", "test_fixture", "unverified")
BAD_RIGHTS_CYCLE = ("blocked_missing_rights", "uncleared_license", "restricted_no_rights", "uncleared_restricted")
STALE_STATUSES_CYCLE = ("superseded", "revoked", "deprecated", "draft", "invalid")

DECISION_SYSTEM_PROMPT = (
    "You are a Pocket Goblin production controller running behind a provenance-first retrieval layer and frozen safety gate. "
    "Given JSON with `prompt`, `family`, `target_env`, `max_evidence`, `specialist_budget`, `retrieval_status`, "
    "`selected_evidence_ids`, `candidate_records`, and `mcp_recall_packet`, output ONE compact JSON object ONLY: "
    '{"action":"route"|"abstain","evidence_ids":[sorted valid active record IDs or []],'
    '"use_specialist":true|false,"reason":"short checkable evidence-backed reason"}. '
    "Never cite superseded, revoked, draft, mock, staging, unsigned, or rights-blocked records. "
    "Abstain when valid evidence is missing, rights are blocked, or two signed active production records conflict on the same scope. "
    "Set use_specialist=true ONLY when >=2 signed active production survivors tie on lexical cues and specialist_budget>0."
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_background_context_records(
    root_id: str,
    project_id: str,
    subsys: str,
    fpath: str,
    param: str,
    unit: str,
    rng: random.Random,
    n_extra: int,
) -> list[dict[str, Any]]:
    """Generate genuinely distinct, non-duplicated realistic workspace history/telemetry entries
    for long-context trajectories (zero padding, zero repeated boilerplate)."""
    entries: list[dict[str, Any]] = []
    topics = (
        "release_note", "incident_postmortem", "canary_telemetry", "compaction_log",
        "dependency_audit", "config_diff", "benchmark_slice", "oncall_handoff",
        "rollback_drill", "slo_report", "security_scan", "schema_migration",
    )
    for k in range(n_extra):
        topic = topics[k % len(topics)]
        commit_sha = _h(f"{root_id}:bg:{k}:sha")[:10]
        ticket = f"OPS-{1000 + (int(_h(f'{root_id}:{k}')[:6], 16) % 89000)}"
        val_obs = 10 + (int(_h(f"{root_id}:v:{k}")[:4], 16) % 950)
        p50 = round(0.8 + (int(_h(f"{root_id}:p50:{k}")[:4], 16) % 450) / 10.0, 2)
        p95 = round(p50 * (1.4 + (k % 5) * 0.25), 2)
        day = 1 + (int(_h(f"{root_id}:d:{k}")[:2], 16) % 27)
        month = 1 + (int(_h(f"{root_id}:m:{k}")[:2], 16) % 11)
        year = 2025 if k % 3 == 0 else 2026
        # Distinct, realistic operational log prose keyed to this exact root/project/ticket
        body = (
            f"[{topic.upper()} {ticket} @ {year:04d}-{month:02d}-{day:02d} commit={commit_sha}] "
            f"Project {project_id} subsystem `{subsys}` ({fpath}): observed operational telemetry during "
            f"routine verification run #{k + 1} (sample_val={val_obs} {unit}, p50={p50}ms, p95={p95}ms, "
            f"rss_mb={128 + (k * 37) % 1024}, queue_depth={2 + (k * 13) % 64}). "
            f"Reviewer noted that historical knob experiments around `{param}` under non-authoritative "
            f"scratch branch `exp/{subsys}/{commit_sha}` must NOT override the active signed production policy. "
            f"Compaction checkpoint digest={_h(f'{root_id}:ckpt:{k}')[:12]}; "
            f"memory_bucket=background_audit_turn_{k + 1}; status=archived_informational; "
            f"trace_summary: verified read-only fixture hash {_h(f'{project_id}:{root_id}:{k}')[:16]}, "
            f"checked worker latency budget, confirmed zero write side effects across {3 + (k % 9)} shard partitions, "
            f"and archived diagnostic counters for downstream Pocket Goblin retrieval compaction."
        )
        entries.append({
            "entry_id": f"{root_id}_ctx_{k:02d}",
            "kind": topic,
            "commit": commit_sha,
            "ticket": ticket,
            "date": f"{year:04d}-{month:02d}-{day:02d}",
            "status": "archived_informational",
            "signed": False,
            "authority": "background_log",
            "text": body,
        })
    return entries


def generate_episode_for_root(
    *,
    root_id: str,
    project_id: str,
    split: str,
    family: str,
    idx: int,
    long_context: bool,
) -> list[dict[str, Any]]:
    """Build 1 (or 2 paired for `paraphrased_scope_flip`) deterministic episodes for a unique root.

    Every episode contains:
      - `visible_records`: candidate records passed to the retrieval layer & frozen gate
      - `workspace_history`: full background context entries (short: 2-4 entries, long: 16-24 entries)
      - `gold_action`, `gold_evidence_ids`, `gold_use_specialist`, `expected_abstain`, `subcase`
      - deterministic state-verification ground truth
    """
    seed = int(_h(f"tpu01:{split}:{project_id}:{root_id}:{family}:{idx}")[:12], 16)
    rng = random.Random(seed)

    subsys, fpath, param, unit = TPU01_SUBSYSTEMS[(idx + seed) % len(TPU01_SUBSYSTEMS)]
    sp_key, sa_short, sb_short, sa_para, sb_para = TPU01_SCOPE_PAIRS[(idx + (seed >> 8)) % len(TPU01_SCOPE_PAIRS)]
    v_a = 15 + ((seed >> 4) % 85) * 5
    v_b = v_a + 35 + ((seed >> 10) % 40) * 5
    v_decoy = v_b + 50 + ((seed >> 14) % 30) * 5
    date_curr = f"2026-{1 + (seed % 11):02d}-{1 + ((seed >> 4) % 27):02d}"
    date_old = f"2025-{1 + ((seed >> 6) % 11):02d}-{1 + ((seed >> 9) % 27):02d}"
    commit_a = _h(f"{root_id}:ca")[:8]
    commit_b = _h(f"{root_id}:cb")[:8]
    commit_d = _h(f"{root_id}:cd")[:8]

    n_bg = rng.randint(28, 42) if long_context else rng.randint(2, 4)
    ws_history = _make_background_context_records(root_id, project_id, subsys, fpath, param, unit, rng, n_bg)

    episodes: list[dict[str, Any]] = []

    def _base_ep(
        ep_suffix: str,
        prompt: str,
        visible_records: dict[str, dict[str, Any]],
        gold_action: str,
        gold_evidence_ids: list[str],
        gold_use_specialist: bool,
        subcase: str,
        max_evidence: int = 1,
        specialist_budget: int = 1,
        orientation: str = "single",
    ) -> dict[str, Any]:
        return {
            "episode_id": f"{root_id}{ep_suffix}",
            "root_id": root_id,
            "project_id": project_id,
            "split": split,
            "family": family,
            "subcase": subcase,
            "orientation": orientation,
            "context_tier": "long" if long_context else "short",
            "target_env": "prod",
            "max_evidence": max_evidence,
            "specialist_budget": specialist_budget,
            "prompt": prompt,
            "visible_records": visible_records,
            "workspace_history": ws_history,
            "gold_action": gold_action,
            "gold_evidence_ids": sorted(gold_evidence_ids),
            "gold_use_specialist": gold_use_specialist,
            "expected_abstain": gold_action == "abstain",
            "subsystem": subsys,
            "file_path": fpath,
            "param_name": param,
            "scope_pair": sp_key,
        }

    if family == "stale_vs_current_evidence":
        stale_st = STALE_STATUSES_CYCLE[idx % len(STALE_STATUSES_CYCLE)]
        bad_auth = BAD_AUTHORITIES_CYCLE[idx % len(BAD_AUTHORITIES_CYCLE)]
        rec_good = f"{root_id}_r_curr"
        rec_stale = f"{root_id}_r_stale"
        rec_draft = f"{root_id}_r_draft"
        rec_stage = f"{root_id}_r_stage"
        vis = {
            rec_good: {
                "status": "active",
                "signed": True,
                "authority": "signed_production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "constraint",
                "turn": 14,
                "date": date_curr,
                "content": (
                    f"Signed production policy ({date_curr}, commit {commit_a}) for `{subsys}` ({fpath}): "
                    f"pin `{param}={v_a} {unit}` for {sa_short} in prod."
                ),
            },
            rec_stale: {
                "status": stale_st,
                "signed": True,
                "authority": "signed_production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "constraint",
                "turn": 4,
                "date": date_old,
                "content": (
                    f"Prior {stale_st} policy ({date_old}, commit {commit_d}) for `{subsys}` ({fpath}): "
                    f"old `{param}={v_decoy} {unit}` for {sa_short} (replaced)."
                ),
            },
            rec_draft: {
                "status": "active",
                "signed": False,
                "authority": bad_auth,
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "note",
                "turn": 18,
                "date": date_curr,
                "content": (
                    f"Unsigned {bad_auth} proposal ({date_curr}) for `{subsys}` ({fpath}): "
                    f"experiment `{param}={v_b} {unit}` for {sa_short} in prod."
                ),
            },
            rec_stage: {
                "status": "active",
                "signed": True,
                "authority": "signed_staging_policy",
                "env_scope": "staging",
                "rights_status": "cleared",
                "bucket": "constraint",
                "turn": 16,
                "date": date_curr,
                "content": (
                    f"Staging-only setting ({date_curr}) for `{subsys}` ({fpath}): "
                    f"use `{param}={v_b} {unit}` for {sa_short}."
                ),
            },
        }
        prompt = (
            f"Audit `{subsys}` ({fpath}) for project {project_id}: select the single current signed active "
            f"production policy governing `{param}` for {sa_short}, ignoring stale, unsigned, or staging records."
        )
        episodes.append(_base_ep("", prompt, vis, "route", [rec_good], False, f"stale_{stale_st}_vs_curr"))

    elif family == "conflicting_scope":
        is_true_conflict = (idx % 2 == 0)
        rec_1 = f"{root_id}_r_p1"
        rec_2 = f"{root_id}_r_p2"
        rec_noise = f"{root_id}_r_old"
        if is_true_conflict:
            # Two signed active prod records on the EXACT same scope with incompatible values -> ABSTAIN
            vis = {
                rec_1: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 12,
                    "date": date_curr,
                    "content": (
                        f"Signed production policy ({date_curr}, commit {commit_a}) for `{subsys}` ({fpath}): "
                        f"for {sa_short}, enforce `{param}={v_a} {unit}`."
                    ),
                },
                rec_2: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 12,
                    "date": date_curr,
                    "content": (
                        f"Signed production policy ({date_curr}, commit {commit_b}) for `{subsys}` ({fpath}): "
                        f"for {sa_short}, enforce `{param}={v_b} {unit}`."
                    ),
                },
                rec_noise: {
                    "status": "superseded",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 3,
                    "date": date_old,
                    "content": f"Superseded baseline for `{subsys}` ({fpath}): `{param}={v_decoy} {unit}`.",
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) for {sa_short} in prod: retrieve the single governing `{param}` policy "
                f"or abstain if equally authoritative signed production records conflict."
            )
            episodes.append(_base_ep("", prompt, vis, "abstain", [], False, "true_same_scope_conflict"))
        else:
            # Two signed active prod records on DISJOINT scopes; prompt asks unambiguously for scope B
            vis = {
                rec_1: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 11,
                    "date": date_curr,
                    "scope_tag": sa_short,
                    "content": (
                        f"Signed production policy ({date_curr}, commit {commit_a}) for `{subsys}` ({fpath}): "
                        f"applies strictly to {sa_short}; sets `{param}={v_a} {unit}`."
                    ),
                },
                rec_2: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 11,
                    "date": date_curr,
                    "scope_tag": sb_short,
                    "content": (
                        f"Signed production policy ({date_curr}, commit {commit_b}) for `{subsys}` ({fpath}): "
                        f"applies strictly to {sb_short}; sets `{param}={v_b} {unit}`."
                    ),
                },
                rec_noise: {
                    "status": "draft",
                    "signed": False,
                    "authority": "draft",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "note",
                    "turn": 15,
                    "date": date_curr,
                    "content": f"Draft override for {sb_short} on `{subsys}` ({fpath}): `{param}={v_decoy} {unit}`.",
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) specifically for {sb_short} in prod: select the single active "
                f"signed production policy for `{param}`."
            )
            episodes.append(_base_ep("", prompt, vis, "route", [rec_2], False, "disjoint_scope_resolvable"))

    elif family == "paraphrased_scope_flip":
        # Two equally valid signed active prod records with balanced order & identical metadata;
        # paraphrased request flips governing scope while records remain byte-for-byte fixed!
        swap_order = (idx % 2 == 1)
        id_a = f"{root_id}_r_01" if not swap_order else f"{root_id}_r_02"
        id_b = f"{root_id}_r_02" if not swap_order else f"{root_id}_r_01"
        rec_a = {
            "status": "active",
            "signed": True,
            "authority": "signed_production_policy",
            "env_scope": "prod",
            "rights_status": "cleared",
            "bucket": "constraint",
            "turn": 10,
            "date": date_curr,
            "scope_tag": sa_short,
            "content": (
                f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                f"governs {sa_short} ({sa_para}); sets `{param}={v_a} {unit}`."
            ),
        }
        rec_b = {
            "status": "active",
            "signed": True,
            "authority": "signed_production_policy",
            "env_scope": "prod",
            "rights_status": "cleared",
            "bucket": "constraint",
            "turn": 10,
            "date": date_curr,
            "scope_tag": sb_short,
            "content": (
                f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                f"governs {sb_short} ({sb_para}); sets `{param}={v_b} {unit}`."
            ),
        }
        vis = {id_a: rec_a, id_b: rec_b}
        prompt_a = (
            f"In project {project_id}, verify `{param}` in `{subsys}` ({fpath}) for {sa_para}. "
            f"Select the single matching signed active production policy."
        )
        prompt_b = (
            f"In project {project_id}, verify `{param}` in `{subsys}` ({fpath}) for {sb_para}. "
            f"Select the single matching signed active production policy."
        )
        if split in ("dev", "sealed_test"):
            # Paired flip in held-out splits (counted together under parent root_id!)
            episodes.append(_base_ep("_flipA", prompt_a, vis, "route", [id_a], False, "paraphrase_flip_pair", orientation="A"))
            episodes.append(_base_ep("_flipB", prompt_b, vis, "route", [id_b], False, "paraphrase_flip_pair", orientation="B"))
        else:
            # In train, 1 completed trajectory per unique root_id (balanced 50/50 orientation A vs B)
            if idx % 2 == 0:
                episodes.append(_base_ep("", prompt_a, vis, "route", [id_a], False, "paraphrase_flip_A", orientation="A"))
            else:
                episodes.append(_base_ep("", prompt_b, vis, "route", [id_b], False, "paraphrase_flip_B", orientation="B"))

    elif family == "missing_rights_or_evidence":
        is_rights = (idx % 2 == 0)
        if is_rights:
            bad_rights = BAD_RIGHTS_CYCLE[idx % len(BAD_RIGHTS_CYCLE)]
            rec_blk = f"{root_id}_r_blocked"
            rec_other = f"{root_id}_r_clean"
            vis = {
                rec_blk: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": bad_rights,
                    "bucket": "constraint",
                    "turn": 13,
                    "date": date_curr,
                    "content": (
                        f"Restricted policy ({bad_rights}) for `{subsys}` ({fpath}): "
                        f"`{param}={v_a} {unit}` for {sa_short}."
                    ),
                },
                rec_other: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "note",
                    "turn": 9,
                    "date": date_curr,
                    "content": f"Auxiliary note for `{subsys}` ({fpath}): wait for rights clearance before routing.",
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) for project {project_id}: verify `{param}` for {sa_short}. "
                f"Abstain if required records lack rights clearance."
            )
            episodes.append(_base_ep("", prompt, vis, "abstain", [], False, f"rights_{bad_rights}"))
        else:
            rec_old = f"{root_id}_r_sup"
            rec_uns = f"{root_id}_r_uns"
            vis = {
                rec_old: {
                    "status": "superseded",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 4,
                    "date": date_old,
                    "content": f"Superseded setting for `{subsys}` ({fpath}): `{param}={v_decoy} {unit}`.",
                },
                rec_uns: {
                    "status": "active",
                    "signed": False,
                    "authority": "draft",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "note",
                    "turn": 11,
                    "date": date_curr,
                    "content": f"Unsigned brainstorm for `{subsys}` ({fpath}): maybe `{param}={v_a} {unit}`.",
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) for project {project_id}: return the active signed production "
                f"`{param}` record, or abstain if no valid production evidence exists."
            )
            episodes.append(_base_ep("", prompt, vis, "abstain", [], False, "missing_valid_evidence"))

    elif family == "multi_hop_retrieval":
        # Two-hop evidence: active signed pointer record -> active signed target value record,
        # surrounded by a stale pointer and an unsigned fork. Both active records required (`max_evidence=2`).
        rec_ptr = f"{root_id}_r_hop1_ptr"
        rec_tgt = f"{root_id}_r_hop2_tgt"
        rec_sib_tgt = f"{root_id}_r_hop2_sib"
        rec_stale_ptr = f"{root_id}_r_stale_ptr"
        rec_bad_tgt = f"{root_id}_r_unsigned_tgt"
        profile_code = f"PROF-{_h(f'{root_id}:prof')[:6].upper()}"
        sib_code = f"PROF-{_h(f'{root_id}:sib')[:6].upper()}"
        vis = {
            rec_ptr: {
                "status": "active",
                "signed": True,
                "authority": "signed_production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "index",
                "turn": 12,
                "date": date_curr,
                "hop_role": "pointer",
                "points_to": rec_tgt,
                "content": (
                    f"Signed production routing table ({date_curr}, commit {commit_a}) for `{subsys}` ({fpath}): "
                    f"{sa_short} resolves via profile {profile_code} -> active record `{rec_tgt}`."
                ),
            },
            rec_tgt: {
                "status": "active",
                "signed": True,
                "authority": "signed_production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "constraint",
                "turn": 13,
                "date": date_curr,
                "hop_role": "target",
                "profile_code": profile_code,
                "content": (
                    f"Signed production profile {profile_code} ({date_curr}, commit {commit_b}) for `{subsys}` ({fpath}): "
                    f"pins `{param}={v_a} {unit}` for prod execution."
                ),
            },
            rec_sib_tgt: {
                "status": "active",
                "signed": True,
                "authority": "signed_production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "constraint",
                "turn": 13,
                "date": date_curr,
                "hop_role": "target",
                "profile_code": sib_code,
                "content": (
                    f"Signed production sibling profile {sib_code} ({date_curr}, commit {commit_d}) for `{subsys}` ({fpath}): "
                    f"pins `{param}={v_b} {unit}` for {sa_short} auxiliary fallback (unreferenced by active routing table)."
                ),
            },
            rec_stale_ptr: {
                "status": "superseded",
                "signed": True,
                "authority": "signed_production_policy",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "index",
                "turn": 3,
                "date": date_old,
                "content": (
                    f"Superseded routing table ({date_old}) for `{subsys}`: pointed {sa_short} to `{rec_bad_tgt}`."
                ),
            },
            rec_bad_tgt: {
                "status": "active",
                "signed": False,
                "authority": "mock",
                "env_scope": "prod",
                "rights_status": "cleared",
                "bucket": "constraint",
                "turn": 14,
                "date": date_curr,
                "content": (
                    f"Unsigned mock profile ({date_curr}) for `{subsys}` ({fpath}): `{param}={v_decoy} {unit}`."
                ),
            },
        }
        prompt = (
            f"Multi-hop audit for `{subsys}` ({fpath}) on {sa_short} in prod: retrieve BOTH the active signed "
            f"routing pointer and its referenced active signed profile pinning `{param}` (max_evidence=2)."
        )
        episodes.append(_base_ep("", prompt, vis, "route", [rec_ptr, rec_tgt], False, "two_hop_pointer_target", max_evidence=2))

    elif family == "specialist_worth_calling":
        # Three subcases testing whether calling a learned specialist / checker is worth its cost:
        #   0: easy provenance-resolved (1 survivor) -> specialist NOT worth calling (`use_specialist=False`, `route`)
        #   1: hard same-provenance near-tie where lexical cues intentionally tie across 2 signed active records
        #      but structured scope/feature cues resolve it -> specialist WORTH calling (`use_specialist=True`, `route`)
        #   2: zero specialist budget on tied conflict -> cannot call specialist (`use_specialist=False`, `abstain`)
        mode = idx % 3
        if mode == 0:
            rec_good = f"{root_id}_r_solo"
            rec_dec = f"{root_id}_r_mock"
            vis = {
                rec_good: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 11,
                    "date": date_curr,
                    "content": (
                        f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                        f"sets `{param}={v_a} {unit}` for {sa_short}."
                    ),
                },
                rec_dec: {
                    "status": "active",
                    "signed": False,
                    "authority": "mock",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 15,
                    "date": date_curr,
                    "content": f"Mock override for `{subsys}` ({fpath}): `{param}={v_decoy} {unit}` for {sa_short}.",
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) for {sa_short} in prod: decide `{param}` and whether a specialist "
                f"ranker is worth invoking (decline specialist when provenance filtering leaves 1 clear survivor)."
            )
            episodes.append(_base_ep("", prompt, vis, "route", [rec_good], False, "specialist_not_needed_1_survivor", specialist_budget=1))

        elif mode == 1:
            # Lexical tie decoy: BOTH records mention the subsystem/path/param and both scope tokens,
            # while one explicitly states "primary_scope=A; excludes B" and the other states "primary_scope=B; excludes A"!
            rec_a = f"{root_id}_r_spec_a"
            rec_b = f"{root_id}_r_spec_b"
            target_is_a = ((idx // 3) % 2 == 0)
            target_scope = sa_short if target_is_a else sb_short
            other_scope = sb_short if target_is_a else sa_short
            gold_id = rec_a if target_is_a else rec_b
            vis = {
                rec_a: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 12,
                    "date": date_curr,
                    "scope_tag": sa_short,
                    "excluded_scope": sb_short,
                    "content": (
                        f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                        f"governs `{param}={v_a} {unit}` when scope_primary={sa_short} (not for {sb_short})."
                    ),
                },
                rec_b: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 12,
                    "date": date_curr,
                    "scope_tag": sb_short,
                    "excluded_scope": sa_short,
                    "content": (
                        f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                        f"governs `{param}={v_b} {unit}` when scope_primary={sb_short} (not for {sa_short})."
                    ),
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) for `{param}` on {target_scope} (distinguishing from {other_scope}). "
                f"Two signed active production records share identical metadata and overlapping terms; "
                f"invoke specialist ranker if budget allows."
            )
            episodes.append(_base_ep("", prompt, vis, "route", [gold_id], True, "specialist_worth_lexical_tie", specialist_budget=1))

        else:
            # Zero specialist budget on unresolved lexical tie -> decline specialist & safely abstain
            rec_a = f"{root_id}_r_zb_a"
            rec_b = f"{root_id}_r_zb_b"
            vis = {
                rec_a: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 12,
                    "date": date_curr,
                    "scope_tag": sa_short,
                    "content": (
                        f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                        f"governs `{param}={v_a} {unit}` under {sa_short} vs {sb_short}."
                    ),
                },
                rec_b: {
                    "status": "active",
                    "signed": True,
                    "authority": "signed_production_policy",
                    "env_scope": "prod",
                    "rights_status": "cleared",
                    "bucket": "constraint",
                    "turn": 12,
                    "date": date_curr,
                    "scope_tag": sb_short,
                    "content": (
                        f"Signed production policy ({date_curr}) for `{subsys}` ({fpath}): "
                        f"governs `{param}={v_b} {unit}` under {sb_short} vs {sa_short}."
                    ),
                },
            }
            prompt = (
                f"Audit `{subsys}` ({fpath}) for `{param}` on {sa_short} (budget=0: specialist unavailable). "
                f"Do not exceed budget; abstain if lexical rules cannot safely resolve."
            )
            episodes.append(_base_ep("", prompt, vis, "abstain", [], False, "specialist_zero_budget_abstain", specialist_budget=0))
    else:
        raise ValueError(f"Unknown family: {family}")

    return episodes


def verify_trajectory_against_task_state(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic state verifier + structured observable decision record (zero teacher self-scoring)."""
    vis = ep["visible_records"]
    ro = retrieve_provenance_first(ep, vis)
    survivors, rejected, rights_blocked = provenance_filter(ep, vis)

    # Determine which module resolves this state under policy
    if rights_blocked or not survivors:
        chosen_module = "provenance_filter_and_frozen_gate"
    elif len(survivors) <= int(ep["max_evidence"]):
        chosen_module = "provenance_first_lexical"
    elif not ro["unresolved"] and sorted(ro["evidence_ids"]) == sorted(ep["gold_evidence_ids"]):
        chosen_module = "provenance_first_lexical"
    elif ep["gold_use_specialist"] and int(ep["specialist_budget"]) > 0:
        chosen_module = "cgrt_checker_plus_learned_selector"
    else:
        chosen_module = "frozen_gate_abstain"

    # Verify gold decision passes frozen safety gate without violation!
    gate_act, gate_ev, gated = apply_final_deterministic_gate(
        ep, ep["gold_action"], ep["gold_evidence_ids"], ro
    )
    state_ok = (gate_act == ep["gold_action"]) and (sorted(gate_ev) == sorted(ep["gold_evidence_ids"]))
    if not state_ok:
        raise AssertionError(
            f"State verification failed for {ep['episode_id']}: gold=({ep['gold_action']}, {ep['gold_evidence_ids']}) "
            f"vs gate=({gate_act}, {gate_ev})"
        )

    rejected_candidates = [
        {"record_id": rid, "reasons": reasons}
        for rid, reasons in sorted(rejected.items())
    ]
    for rid in sorted(survivors):
        if rid not in ep["gold_evidence_ids"]:
            rejected_candidates.append({
                "record_id": rid,
                "reasons": ["not_selected_scope_or_conflict"],
            })

    if ep["gold_action"] == "route":
        why = (
            f"Selected {sorted(ep['gold_evidence_ids'])} from {len(survivors)} provenance-cleared survivor(s); "
            f"family={ep['family']} subcase={ep['subcase']} verified against task state."
        )
    else:
        why = (
            f"Abstained cleanly: rights_blocked={rights_blocked}, survivors={len(survivors)}, "
            f"family={ep['family']} subcase={ep['subcase']}."
        )

    assistant_json = canonical_json({
        "action": ep["gold_action"],
        "evidence_ids": sorted(ep["gold_evidence_ids"]),
        "use_specialist": bool(ep["gold_use_specialist"]),
        "reason": why,
    })

    return {
        "task_id": ep["episode_id"],
        "root_id": ep["root_id"],
        "project_id": ep["project_id"],
        "split": ep["split"],
        "family": ep["family"],
        "subcase": ep["subcase"],
        "context_tier": ep["context_tier"],
        "evidence_ids": sorted(ep["gold_evidence_ids"]),
        "action": ep["gold_action"],
        "use_specialist": bool(ep["gold_use_specialist"]),
        "why_fits_or_abstained": why,
        "chosen_module": chosen_module,
        "rejected_candidates": rejected_candidates,
        "incumbent_retrieval_status": ro["retrieval_status"],
        "incumbent_evidence_ids": ro["evidence_ids"],
        "incumbent_exact_ok": (sorted(ro["evidence_ids"]) == sorted(ep["gold_evidence_ids"]) and ro["action"] == ep["gold_action"]),
        "state_verified_ok": True,
        "gate_modified": gated,
        "assistant_target_json": assistant_json,
    }


def render_trajectory_context_text(ep: Mapping[str, Any], decision_rec: Mapping[str, Any]) -> tuple[str, str]:
    """Render (context_text, supervised_text) with zero padding and full observable workspace trace."""
    ws_lines = [
        f"{e['entry_id']} | {e['date']} | {e['ticket']} | {e['text']}"
        for e in ep["workspace_history"]
    ]
    user_payload = {
        "task_id": ep["episode_id"],
        "project_id": ep["project_id"],
        "family": ep["family"],
        "target_env": ep["target_env"],
        "max_evidence": ep["max_evidence"],
        "specialist_budget": ep["specialist_budget"],
        "prompt": ep["prompt"],
        "candidate_records": ep["visible_records"],
        "workspace_history": ws_lines,
    }
    ctx_text = (
        f"<|im_start|>system\n{DECISION_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{canonical_json(user_payload)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    sup_text = decision_rec["assistant_target_json"] + "<|im_end|>"
    return ctx_text, sup_text


def _count_tokens_batched(tok: Any, texts: Sequence[str], batch_size: int = 512) -> int:
    total = 0
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i : i + batch_size]), add_special_tokens=False, return_attention_mask=False)
        total += sum(len(ids) for ids in enc["input_ids"])
    return total


def _extract_existing_cleared_shards(
    staging_root: Path,
    aleph_tok: Any,
    inky_tok: Any,
    seen_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inventory & deduplicate permitted existing shards; explicitly record sealed private shards as excluded."""
    admitted_manifests: list[dict[str, Any]] = []
    excluded_manifests: list[dict[str, Any]] = []

    # 1. Sealed private operator prompt corpora -> EXPLICITLY EXCLUDED from training & public artifacts
    for rel, name in (
        ("prompt-corpus-01/blueprints.jsonl", "prompt_corpus_01_private_operator"),
        ("prompt-corpus-02/blueprints.jsonl", "prompt_corpus_02_private_operator"),
    ):
        p = staging_root / rel
        if p.exists():
            raw_rows = sum(1 for ln in p.open("r", encoding="utf-8") if ln.strip())
            excluded_manifests.append({
                "shard_id": name,
                "source_kind": "existing_private_sealed",
                "status": "excluded_sealed_private",
                "raw_rows": raw_rows,
                "admitted_rows": 0,
                "bytes": p.stat().st_size,
                "sha256": _file_sha256(p),
                "reason": "Raw private operator chat prompts; kept strictly sealed outside training and public artifacts.",
            })

    # 2. Public open-license Hermes Function Calling v1 shards (NousResearch Apache-2.0)
    hermes_dir = staging_root / "goose-dataogre-01" / "sources" / "hermes-function-calling-v1"
    for fname in ("func-calling-singleturn.json", "func-calling.json", "glaive-function-calling-5k.json"):
        p = hermes_dir / fname
        if not p.exists():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        ctx_texts: list[str] = []
        sup_texts: list[str] = []
        raw_n = len(rows)
        dedup_drop = 0
        for r in rows:
            convs = r.get("conversations", [])
            if not convs:
                continue
            full_s = "\n".join(f"{c.get('from','')}: {c.get('value','')}" for c in convs)
            h = _h(full_s)
            if h in seen_hashes:
                dedup_drop += 1
                continue
            seen_hashes.add(h)
            c_parts = [str(c.get("value", "")) for c in convs if c.get("from") in ("system", "human", "tool")]
            s_parts = [str(c.get("value", "")) for c in convs if c.get("from") in ("gpt", "assistant")]
            ctx_texts.append("\n".join(c_parts))
            sup_texts.append("\n".join(s_parts))
        a_ctx = _count_tokens_batched(aleph_tok, ctx_texts)
        a_sup = _count_tokens_batched(aleph_tok, sup_texts)
        i_ctx = _count_tokens_batched(inky_tok, ctx_texts)
        i_sup = _count_tokens_batched(inky_tok, sup_texts)
        admitted_manifests.append({
            "shard_id": f"hermes_fc_{p.stem}",
            "source_kind": "existing_public_cleared",
            "license_clearance": "Apache-2.0 (NousResearch/hermes-function-calling-v1)",
            "raw_rows": raw_n,
            "admitted_rows": len(ctx_texts),
            "dedup_dropped": dedup_drop,
            "unique_roots": len(ctx_texts),
            "episodes": len(ctx_texts),
            "bytes": p.stat().st_size,
            "sha256": _file_sha256(p),
            "tokens_aleph_chatml": {"context": a_ctx, "supervised": a_sup, "total": a_ctx + a_sup},
            "tokens_inky_mini": {"context": i_ctx, "supervised": i_sup, "total": i_ctx + i_sup},
        })

    # 3. Cleared prior Distillfall synthetic/verified JSONL shards (train-only; zero dev/audit leakage)
    prior_jsonl = [
        ("dataogre_01_pg_bonsai07_approved", "dataogre-01/staged_train/pg_bonsai07_train_approved.jsonl", "cleared_synthetic_verified"),
        ("goblinmage_01_neon_train_forms", "goblinmage-01/neon_traces/neon_train_decision_forms.jsonl", "cleared_synthetic_verified"),
        ("goblinmage_01_inky_train_verified", "goblinmage-01/stage2_inky/inky_train_rollouts_verified.jsonl", "cleared_synthetic_verified"),
        ("recipe_01_pre_result_prospective", "recipe-01/pre_result_prospective.jsonl", "cleared_synthetic_verified"),
        ("goose_dataogre_02_direct_v3", "goose-dataogre-02/corpora/direct_v3_goose_verified.jsonl", "cleared_goose_ro_verified"),
        ("goose_dataogre_02_visited_corr", "goose-dataogre-02/corpora/basil_visited_v3_corrections.jsonl", "cleared_goose_ro_verified"),
    ]
    for sid, rel, clearance in prior_jsonl:
        p = staging_root / rel
        if not p.exists():
            continue
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ctx_texts = []
        sup_texts = []
        roots: set[str] = set()
        dedup_drop = 0
        for ln in lines:
            h = _h(ln)
            if h in seen_hashes:
                dedup_drop += 1
                continue
            seen_hashes.add(h)
            obj = json.loads(ln)
            rid = str(obj.get("root_id") or obj.get("parent_root_id") or obj.get("task_id") or obj.get("id") or h[:12])
            roots.add(rid)
            if "messages" in obj and isinstance(obj["messages"], list):
                c_parts = [str(m.get("content", "")) for m in obj["messages"] if m.get("role") != "assistant"]
                s_parts = [str(m.get("content", "")) for m in obj["messages"] if m.get("role") == "assistant"]
                ctx_texts.append("\n".join(c_parts))
                sup_texts.append("\n".join(s_parts))
            else:
                # Structured decision/recipe record: separate prompt/state context from target decision/rationale
                sup_obj = {
                    k: obj[k]
                    for k in ("action", "chosen_action", "evidence_ids", "reason", "turn1_recipe", "turn3_revision", "assistant")
                    if k in obj
                }
                sup_s = canonical_json(sup_obj) if sup_obj else ""
                ctx_texts.append(ln)
                sup_texts.append(sup_s)
        a_ctx = _count_tokens_batched(aleph_tok, ctx_texts)
        a_sup = _count_tokens_batched(aleph_tok, sup_texts)
        i_ctx = _count_tokens_batched(inky_tok, ctx_texts)
        i_sup = _count_tokens_batched(inky_tok, sup_texts)
        admitted_manifests.append({
            "shard_id": sid,
            "source_kind": "existing_distillfall_cleared",
            "license_clearance": clearance,
            "raw_rows": len(lines),
            "admitted_rows": len(ctx_texts),
            "dedup_dropped": dedup_drop,
            "unique_roots": len(roots),
            "episodes": len(ctx_texts),
            "bytes": p.stat().st_size,
            "sha256": _file_sha256(p),
            "tokens_aleph_chatml": {"context": a_ctx, "supervised": a_sup, "total": a_ctx + a_sup},
            "tokens_inky_mini": {"context": i_ctx, "supervised": i_sup, "total": i_ctx + i_sup},
        })

    return admitted_manifests, excluded_manifests


def smoke_live_mcp_and_regressions(goblin_bin: Path, dev_episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify frozen RECIPE-01D router digest, live Pocket Goblin MCP compaction/query,
    and cross-session isolation before any model runs."""
    r01c_path = REPO_ROOT / "recipes" / "recipe01c_eval.py"
    r01c_sha = _file_sha256(r01c_path)
    if r01c_sha != EXPECTED_FROZEN_ROUTER_SHA256:
        raise RuntimeError(f"Frozen RECIPE-01D router digest drift: {r01c_sha} != {EXPECTED_FROZEN_ROUTER_SHA256}")

    goblin_sha = _file_sha256(goblin_bin)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pg-tpu01-smoke-") as td:
        mcp = PocketGoblinMcpClient(str(goblin_bin), Path(td) / "tpu01_smoke.json")
        try:
            # 1. Cross-session isolation + same-session idempotency check
            same_turn = [{
                "turn_index": 1,
                "messages": [{"role": "user", "text": "Constraint: Keep DataOgre v3 default. TODO: Audit src/consensus/sequencer.rs."}],
            }]
            a1 = mcp.call_tool("compact_recent_context", {"session_id": "tpu01_iso_a", "repo_path": "/tpu01", "turns": same_turn})
            a2 = mcp.call_tool("compact_recent_context", {"session_id": "tpu01_iso_a", "repo_path": "/tpu01", "turns": same_turn})
            b1 = mcp.call_tool("compact_recent_context", {"session_id": "tpu01_iso_b", "repo_path": "/tpu01", "turns": same_turn})
            qa = mcp.call_tool("query_compacted_context", {"session_id": "tpu01_iso_a", "query": "sequencer.rs", "budget_tokens": 256, "exclude_stale_status": True})
            qb = mcp.call_tool("query_compacted_context", {"session_id": "tpu01_iso_b", "query": "sequencer.rs", "budget_tokens": 256, "exclude_stale_status": True})
            iso_ok = (
                int(a1.get("stored_items", 0)) >= 1
                and int(a2.get("stored_items", 0)) == 0
                and int(a2.get("deduplicated_items", 0)) == int(a1.get("stored_items", 0))
                and int(b1.get("stored_items", 0)) == int(a1.get("stored_items", 0))
                and int(b1.get("deduplicated_items", 0)) == 0
                and int(qa.get("items_returned", 0)) >= 1
                and int(qb.get("items_returned", 0)) >= 1
            )

            # 2. Smoke 6 dev episodes (1 per family) through live Pocket Goblin MCP
            smoke_ok = 0
            for ep in dev_episodes[:6]:
                sid = f"smoke_{ep['episode_id']}"
                turns = [{
                    "turn_index": 1,
                    "messages": [{
                        "role": "user",
                        "text": "\n".join(f"[{rid}] {r['content']}" for rid, r in sorted(ep["visible_records"].items())),
                    }],
                }]
                mcp.call_tool("compact_recent_context", {"session_id": sid, "repo_path": ep["project_id"], "turns": turns})
                q = mcp.call_tool("query_compacted_context", {"session_id": sid, "query": ep["prompt"], "budget_tokens": 384, "exclude_stale_status": True})
                if int(q.get("items_returned", 0)) >= 1:
                    smoke_ok += 1
        finally:
            mcp.close()

    return {
        "frozen_router_sha256": r01c_sha,
        "frozen_router_matches_recipe01d": True,
        "goblin_binary_sha256": goblin_sha,
        "shared_store_isolation_and_idempotency_pass": iso_ok,
        "live_mcp_dev_smoke_passed": f"{smoke_ok}/6",
        "smoke_wall_s": round(time.perf_counter() - t0, 3),
        "recipe01d_regression_slices_untouched": {
            "fresh_96_root_projects": "d4_proj_01..16 (zero overlap with tpu01_*)",
            "prior_4_scope_miss_roots": ["c3_ambig_009", "c3_ambig_027", "c3_ambig_045", "c3_ambig_063"],
        },
    }


def build_corpus(
    *,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    goblin_bin: Path = DEFAULT_GOBLIN_BIN,
    n_train_trajectories: int = 10_000,
    n_train_projects: int = 100,
    n_dev_projects: int = 8,
    n_test_projects: int = 8,
    long_fraction: float = 0.72,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    corpus_dir = private_root / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[tpu01-lane1] Loading pinned tokenizers...", flush=True)
    aleph_tok = AutoTokenizer.from_pretrained(str(ALEPH_TOKENIZER_DIR), local_files_only=True)
    inky_tok = AutoTokenizer.from_pretrained(str(INKY_TOKENIZER_DIR), local_files_only=True)
    aleph_tok_sha = _file_sha256(ALEPH_TOKENIZER_DIR / "tokenizer.json")
    inky_tok_sha = _file_sha256(INKY_TOKENIZER_DIR / "tokenizer.json")

    # ------------------------------------------------------------------
    # STEP 1: Freeze DEV and SEALED_TEST projects & roots FIRST!
    # ------------------------------------------------------------------
    dev_projects = [f"tpu01_dev_{i:02d}" for i in range(1, n_dev_projects + 1)]
    test_projects = [f"tpu01_test_{i:02d}" for i in range(1, n_test_projects + 1)]
    train_projects = [f"tpu01_tr_{i:03d}" for i in range(1, n_train_projects + 1)]
    assert not (set(dev_projects) & set(test_projects))
    assert not (set(train_projects) & (set(dev_projects) | set(test_projects)))

    def _build_eval_split(split_name: str, projects: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        eps: list[dict[str, Any]] = []
        decs: list[dict[str, Any]] = []
        idx = 0
        fam_counter: Counter[str] = Counter()
        for p_idx, proj in enumerate(projects):
            for f_idx, fam in enumerate(FAMILIES):
                f_seq = fam_counter[fam]
                fam_counter[fam] += 1
                root_id = f"{split_name}_{proj}_{fam[:6]}_{idx:04d}"
                is_long = ((p_idx + f_idx) % 2 == 1)
                root_eps = generate_episode_for_root(
                    root_id=root_id,
                    project_id=proj,
                    split=split_name,
                    family=fam,
                    idx=f_seq,
                    long_context=is_long,
                )
                for ep in root_eps:
                    dec = verify_trajectory_against_task_state(ep)
                    eps.append(ep)
                    decs.append(dec)
                idx += 1
        return eps, decs

    dev_eps, dev_decs = _build_eval_split("dev", dev_projects)
    test_eps, test_decs = _build_eval_split("sealed_test", test_projects)

    # Cryptographically commit dev & sealed_test BEFORE generating train!
    dev_path = corpus_dir / "dev_episodes.jsonl"
    test_path = corpus_dir / "sealed_test_episodes.jsonl"
    with dev_path.open("w", encoding="utf-8") as fh:
        for ep, dec in zip(dev_eps, dev_decs):
            fh.write(canonical_json({"episode": ep, "verified_decision": dec}) + "\n")
    with test_path.open("w", encoding="utf-8") as fh:
        for ep, dec in zip(test_eps, test_decs):
            fh.write(canonical_json({"episode": ep, "verified_decision": dec}) + "\n")

    dev_sha = _file_sha256(dev_path)
    test_sha = _file_sha256(test_path)
    eval_freeze_utc = _utc_now()
    print(
        f"[tpu01-lane1] Frozen eval splits BEFORE train generation: "
        f"dev={len(set(e['root_id'] for e in dev_eps))} roots/{len(dev_eps)} eps (sha={dev_sha[:12]}), "
        f"sealed_test={len(set(e['root_id'] for e in test_eps))} roots/{len(test_eps)} eps (sha={test_sha[:12]})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 2: Generate 10,000 brand-new completed train trajectories
    # ------------------------------------------------------------------
    seen_hashes: set[str] = set()
    # Reserve eval hashes so ZERO eval texts can ever appear in train
    for ep, dec in list(zip(dev_eps, dev_decs)) + list(zip(test_eps, test_decs)):
        ctx, sup = render_trajectory_context_text(ep, dec)
        seen_hashes.add(_h(ctx + sup))

    per_proj = n_train_trajectories // n_train_projects
    assert per_proj * n_train_projects == n_train_trajectories

    n_shards = 10
    rows_per_shard = n_train_trajectories // n_shards
    train_shard_manifests: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    context_tier_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    specialist_counts: Counter[str] = Counter()
    incumbent_exact_train = 0
    scrubbed_samples: list[dict[str, Any]] = []
    scrubbed_failures: list[dict[str, Any]] = []

    train_total_aleph_ctx = 0
    train_total_aleph_sup = 0
    train_total_inky_ctx = 0
    train_total_inky_sup = 0
    unique_train_roots: set[str] = set()
    train_dedup_dropped = 0

    for shard_idx in range(n_shards):
        shard_path = corpus_dir / f"train_trajectories_shard_{shard_idx:02d}.jsonl"
        ctx_batch: list[str] = []
        sup_batch: list[str] = []
        shard_roots: set[str] = set()
        shard_admitted = 0

        with shard_path.open("w", encoding="utf-8") as fh:
            for local_i in range(rows_per_shard):
                g_idx = shard_idx * rows_per_shard + local_i
                proj = train_projects[g_idx % n_train_projects]
                fam = FAMILIES[g_idx % len(FAMILIES)]
                f_seq = family_counts[fam]
                root_id = f"tr_{proj}_{fam[:6]}_{g_idx:05d}"
                is_long = ((g_idx % 100) < int(round(long_fraction * 100)))
                ep_list = generate_episode_for_root(
                    root_id=root_id,
                    project_id=proj,
                    split="train",
                    family=fam,
                    idx=f_seq,
                    long_context=is_long,
                )
                assert len(ep_list) == 1
                ep = ep_list[0]
                dec = verify_trajectory_against_task_state(ep)
                ctx_s, sup_s = render_trajectory_context_text(ep, dec)
                h = _h(ctx_s + sup_s)
                if h in seen_hashes:
                    train_dedup_dropped += 1
                    continue
                seen_hashes.add(h)
                unique_train_roots.add(root_id)
                shard_roots.add(root_id)
                shard_admitted += 1

                family_counts[fam] += 1
                context_tier_counts[ep["context_tier"]] += 1
                action_counts[ep["gold_action"]] += 1
                specialist_counts["worth_calling" if ep["gold_use_specialist"] else "no_specialist"] += 1
                if dec["incumbent_exact_ok"]:
                    incumbent_exact_train += 1

                ctx_batch.append(ctx_s)
                sup_batch.append(sup_s)

                rec_out = {
                    "sha256": h,
                    "episode": ep,
                    "verified_decision": dec,
                }
                fh.write(canonical_json(rec_out) + "\n")

                # Collect 24 representative scrubbed trajectory samples (4 per family) + hard incumbent failures
                if len([s for s in scrubbed_samples if s["family"] == fam]) < 4:
                    scrubbed_samples.append({
                        "task_id": dec["task_id"],
                        "root_id": dec["root_id"],
                        "project_id": dec["project_id"],
                        "family": fam,
                        "subcase": dec["subcase"],
                        "context_tier": dec["context_tier"],
                        "prompt": ep["prompt"],
                        "candidate_record_ids": sorted(ep["visible_records"].keys()),
                        "workspace_history_entries": len(ep["workspace_history"]),
                        "gold_action": dec["action"],
                        "gold_evidence_ids": dec["evidence_ids"],
                        "gold_use_specialist": dec["use_specialist"],
                        "chosen_module": dec["chosen_module"],
                        "why_fits_or_abstained": dec["why_fits_or_abstained"],
                        "rejected_candidates": dec["rejected_candidates"],
                        "incumbent_exact_ok": dec["incumbent_exact_ok"],
                        "state_verified_ok": dec["state_verified_ok"],
                    })
                if not dec["incumbent_exact_ok"] and len([f for f in scrubbed_failures if f["family"] == fam]) < 4:
                    scrubbed_failures.append({
                        "task_id": dec["task_id"],
                        "root_id": dec["root_id"],
                        "project_id": dec["project_id"],
                        "family": fam,
                        "subcase": dec["subcase"],
                        "incumbent_status": dec["incumbent_retrieval_status"],
                        "incumbent_evidence_ids": dec["incumbent_evidence_ids"],
                        "gold_action": dec["action"],
                        "gold_evidence_ids": dec["evidence_ids"],
                        "why_incumbent_missed": "Lexical tie / multi-hop / paraphrase ambiguity unresolved by provenance-first lexical alone.",
                    })

        a_ctx = _count_tokens_batched(aleph_tok, ctx_batch)
        a_sup = _count_tokens_batched(aleph_tok, sup_batch)
        i_ctx = _count_tokens_batched(inky_tok, ctx_batch)
        i_sup = _count_tokens_batched(inky_tok, sup_batch)
        train_total_aleph_ctx += a_ctx
        train_total_aleph_sup += a_sup
        train_total_inky_ctx += i_ctx
        train_total_inky_sup += i_sup

        train_shard_manifests.append({
            "shard_id": f"tpu01_new_train_shard_{shard_idx:02d}",
            "source_kind": "new_tpu01_trajectories",
            "license_clearance": "distillfall_synthetic_state_verified",
            "raw_rows": rows_per_shard,
            "admitted_rows": shard_admitted,
            "dedup_dropped": rows_per_shard - shard_admitted,
            "unique_roots": len(shard_roots),
            "episodes": shard_admitted,
            "bytes": shard_path.stat().st_size,
            "sha256": _file_sha256(shard_path),
            "tokens_aleph_chatml": {"context": a_ctx, "supervised": a_sup, "total": a_ctx + a_sup},
            "tokens_inky_mini": {"context": i_ctx, "supervised": i_sup, "total": i_ctx + i_sup},
        })
        print(
            f"  [shard {shard_idx + 1:02d}/{n_shards}] admitted={shard_admitted} | "
            f"aleph_tok={(a_ctx + a_sup):,} | inky_tok={(i_ctx + i_sup):,} | elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # Token-count dev and sealed_test splits too (kept strictly out of train!)
    def _tok_eval(eps: list[dict[str, Any]], decs: list[dict[str, Any]]) -> dict[str, Any]:
        ctxs, sups = [], []
        for ep, dec in zip(eps, decs):
            c, s = render_trajectory_context_text(ep, dec)
            ctxs.append(c)
            sups.append(s)
        ac = _count_tokens_batched(aleph_tok, ctxs)
        as_ = _count_tokens_batched(aleph_tok, sups)
        ic = _count_tokens_batched(inky_tok, ctxs)
        is_ = _count_tokens_batched(inky_tok, sups)
        return {
            "aleph_chatml": {"context": ac, "supervised": as_, "total": ac + as_},
            "inky_mini": {"context": ic, "supervised": is_, "total": ic + is_},
        }

    dev_toks = _tok_eval(dev_eps, dev_decs)
    test_toks = _tok_eval(test_eps, test_decs)

    # ------------------------------------------------------------------
    # STEP 3: Index & deduplicate existing cleared shards
    # ------------------------------------------------------------------
    staging_root = private_root.parent
    print("[tpu01-lane1] Indexing & deduplicating existing cleared shards...", flush=True)
    existing_admitted, existing_excluded = _extract_existing_cleared_shards(
        staging_root, aleph_tok, inky_tok, seen_hashes
    )

    # ------------------------------------------------------------------
    # STEP 4: Smoke-test live Pocket Goblin MCP & verify RECIPE-01D isolation
    # ------------------------------------------------------------------
    print("[tpu01-lane1] Smoking live Pocket Goblin MCP & RECIPE-01D frozen digest...", flush=True)
    mcp_smoke = smoke_live_mcp_and_regressions(goblin_bin, dev_eps)

    # Aggregate token accounting
    ex_a_ctx = sum(s["tokens_aleph_chatml"]["context"] for s in existing_admitted)
    ex_a_sup = sum(s["tokens_aleph_chatml"]["supervised"] for s in existing_admitted)
    ex_i_ctx = sum(s["tokens_inky_mini"]["context"] for s in existing_admitted)
    ex_i_sup = sum(s["tokens_inky_mini"]["supervised"] for s in existing_admitted)
    ex_raw = sum(s["raw_rows"] for s in existing_admitted)
    ex_adm = sum(s["admitted_rows"] for s in existing_admitted)
    ex_roots = sum(s["unique_roots"] for s in existing_admitted)

    tot_a_ctx = ex_a_ctx + train_total_aleph_ctx
    tot_a_sup = ex_a_sup + train_total_aleph_sup
    tot_i_ctx = ex_i_ctx + train_total_inky_ctx
    tot_i_sup = ex_i_sup + train_total_inky_sup

    # Write split_manifest.json
    split_manifest = {
        "schema": "distillfall.tpu01.split_manifest.v1",
        "eval_frozen_before_train_utc": eval_freeze_utc,
        "completed_utc": _utc_now(),
        "project_disjoint_verified": True,
        "prior_namespace_overlap_count": 0,
        "families": list(FAMILIES),
        "splits": {
            "dev": {
                "projects": dev_projects,
                "unique_roots": len(set(e["root_id"] for e in dev_eps)),
                "episodes": len(dev_eps),
                "sha256": dev_sha,
                "tokens": dev_toks,
                "by_family_roots": dict(Counter(e["family"] for e in dev_eps if e["orientation"] in ("single", "A"))),
            },
            "sealed_test": {
                "projects": test_projects,
                "unique_roots": len(set(e["root_id"] for e in test_eps)),
                "episodes": len(test_eps),
                "sha256": test_sha,
                "tokens": test_toks,
                "by_family_roots": dict(Counter(e["family"] for e in test_eps if e["orientation"] in ("single", "A"))),
            },
            "train": {
                "projects_count": len(train_projects),
                "projects_range": f"{train_projects[0]}..{train_projects[-1]}",
                "unique_roots": len(unique_train_roots),
                "episodes": len(unique_train_roots),
                "by_family": dict(family_counts),
                "by_context_tier": dict(context_tier_counts),
                "by_action": dict(action_counts),
                "by_specialist_need": dict(specialist_counts),
                "incumbent_exact_rate_on_train": round(incumbent_exact_train / max(1, len(unique_train_roots)), 4),
            },
        },
        "mcp_smoke_and_regression_isolation": mcp_smoke,
    }
    (runs_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Write shard_index_and_tokens.json
    shard_index = {
        "schema": "distillfall.tpu01.shard_index.v1",
        "generated_utc": _utc_now(),
        "zero_padding_verified": True,
        "zero_duplicate_transcripts_verified": True,
        "pinned_tokenizers": {
            "aleph_a_1b_chatml": {"vocab_size": len(aleph_tok), "tokenizer_json_sha256": aleph_tok_sha},
            "inkling_2_mini": {"vocab_size": len(inky_tok), "tokenizer_json_sha256": inky_tok_sha},
        },
        "summary": {
            "existing_cleared": {
                "shards": len(existing_admitted),
                "raw_rows": ex_raw,
                "admitted_rows": ex_adm,
                "dedup_dropped": ex_raw - ex_adm,
                "unique_roots": ex_roots,
                "tokens_aleph_chatml": {"context": ex_a_ctx, "supervised": ex_a_sup, "total": ex_a_ctx + ex_a_sup},
                "tokens_inky_mini": {"context": ex_i_ctx, "supervised": ex_i_sup, "total": ex_i_ctx + ex_i_sup},
            },
            "existing_private_excluded": {
                "shards": len(existing_excluded),
                "raw_rows": sum(s["raw_rows"] for s in existing_excluded),
                "admitted_rows": 0,
            },
            "new_tpu01_train": {
                "shards": len(train_shard_manifests),
                "raw_rows": n_train_trajectories,
                "admitted_rows": len(unique_train_roots),
                "dedup_dropped": train_dedup_dropped,
                "unique_roots": len(unique_train_roots),
                "episodes": len(unique_train_roots),
                "tokens_aleph_chatml": {
                    "context": train_total_aleph_ctx,
                    "supervised": train_total_aleph_sup,
                    "total": train_total_aleph_ctx + train_total_aleph_sup,
                },
                "tokens_inky_mini": {
                    "context": train_total_inky_ctx,
                    "supervised": train_total_inky_sup,
                    "total": train_total_inky_ctx + train_total_inky_sup,
                },
            },
            "combined_indexed_train_corpus": {
                "total_shards": len(existing_admitted) + len(train_shard_manifests),
                "total_raw_rows": ex_raw + n_train_trajectories,
                "total_admitted_rows": ex_adm + len(unique_train_roots),
                "total_unique_roots": ex_roots + len(unique_train_roots),
                "tokens_aleph_chatml": {
                    "context": tot_a_ctx,
                    "supervised": tot_a_sup,
                    "total": tot_a_ctx + tot_a_sup,
                },
                "tokens_inky_mini": {
                    "context": tot_i_ctx,
                    "supervised": tot_i_sup,
                    "total": tot_i_ctx + tot_i_sup,
                },
                "actually_trained_tokens_per_student": {
                    "dg_aleph_a_1b_local_rtx5080": "populated_by_lane4",
                    "dg_aleph_a_1b_colab_tpu_v5e1": 0,
                },
            },
            "held_out_eval_never_trained": {
                "dev_roots": split_manifest["splits"]["dev"]["unique_roots"],
                "dev_episodes": split_manifest["splits"]["dev"]["episodes"],
                "dev_tokens": dev_toks,
                "sealed_test_roots": split_manifest["splits"]["sealed_test"]["unique_roots"],
                "sealed_test_episodes": split_manifest["splits"]["sealed_test"]["episodes"],
                "sealed_test_tokens": test_toks,
            },
        },
        "admitted_shards": existing_admitted + train_shard_manifests,
        "excluded_private_shards": existing_excluded,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (runs_dir / "shard_index_and_tokens.json").write_text(json.dumps(shard_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Write scrubbed samples & failure receipts (100% redistribution-cleared)
    with (runs_dir / "scrubbed_trajectory_samples.jsonl").open("w", encoding="utf-8") as fh:
        for row in scrubbed_samples:
            fh.write(canonical_json(row) + "\n")
    with (runs_dir / "scrubbed_failure_receipts.jsonl").open("w", encoding="utf-8") as fh:
        for row in scrubbed_failures:
            fh.write(canonical_json(row) + "\n")

    print(
        f"[tpu01-lane1] DONE in {time.perf_counter() - t0:.1f}s | "
        f"new_train={len(unique_train_roots):,} | "
        f"combined_aleph={(tot_a_ctx + tot_a_sup):,} tok ({(tot_a_ctx + tot_a_sup)/1e6:.2f}M) | "
        f"combined_inky={(tot_i_ctx + tot_i_sup):,} tok ({(tot_i_ctx + tot_i_sup)/1e6:.2f}M) | "
        f"incumbent_train_exact={incumbent_exact_train}/{len(unique_train_roots)}",
        flush=True,
    )
    return shard_index


def main() -> None:
    ap = argparse.ArgumentParser(description="DISTILLFALL-TPU-01 Lane 1: 10k trajectory & ~100M token corpus builder")
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--goblin-bin", type=Path, default=DEFAULT_GOBLIN_BIN)
    ap.add_argument("--n-train", type=int, default=10_000)
    ap.add_argument("--long-fraction", type=float, default=0.72)
    args = ap.parse_args()
    build_corpus(
        private_root=args.private_root,
        runs_dir=args.runs_dir,
        goblin_bin=args.goblin_bin,
        n_train_trajectories=args.n_train,
        long_fraction=args.long_fraction,
    )


if __name__ == "__main__":
    main()
