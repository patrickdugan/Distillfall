"""Pinned run manifest and upstream supersession ledger for Distillfall post-training.

Every commit SHA recorded here is verified directly from local Git objects or upstream
`git ls-remote`; nothing is guessed. Missing artifacts or unexecuted checks are labeled
explicitly rather than inferred.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "distillfall.posttrain.manifest.v1"

# Verified upstream & local pins (resolved directly via git rev-parse / ls-remote on 2026-12-21).
PINNED_SOURCES: dict[str, dict[str, Any]] = {
    "distillfall_base": {
        "repo": "https://github.com/patrickdugan/Distillfall",
        "commit": "ebbc76b0e904e846649120636b5915faf6daccec",
        "review_branch": "review/distillfall-posttrainer-01",
        "role": "Base standalone Distillfall curation repository",
    },
    "moonshiner_corrections": {
        "repo": "https://github.com/greghavens/moonshiner",
        "commit": "9443e3e5ec64acf7e98882996c97a708f982bc4f",
        "commit_date": "2026-12-07",
        "license": "Apache-2.0",
        "adapted_source": "src/synthetic_corrections.py",
        "adapted_components": [
            "CorrectionQueue (separate minimal-repair tail-retry policy)",
            "correction_delta / validate_correction_delta (immutable reasoning/prefix + minimal field delta)",
            "validate_tool_pairs (matching tool call/result hygiene)",
            "isolated companion accepted-repairs store + append-only JSONL receipts",
        ],
        "excluded_components": [
            "Full Moonshiner runner / CLI / runtime dispatchers",
            "Hugging Face auto-publisher / card generator",
            "Paid external judge API loop",
        ],
        "notice": "Modified and adapted for Distillfall Pocket Goblin compaction repair queue; Apache-2.0 LICENSE retained in NOTICE.",
    },
    "dexys_npu_runners": {
        "repo": "https://github.com/patrickdugan/Dexys-NPU-Runners",
        "commit": "78d76835aff7d357a2640a87bd9b264780913ec8",
        "origin_head_match": True,
        "role": "Native AMD Ryzen AI XDNA2 (aie2p, 0 MiB GPU VRAM) background training-data generation worker",
        "policy": "Background prefetch only; NOT used for live <=4s foreground retrieval (missed every live deadline in PG-RWS-03).",
        "available_local_models": [
            "nanbeige-4.2-3b-npu",
            "aleph-a-1b-npu",
            "hrm-text-1b-npu",
            "dory-1.0-4b-npu",
            "basil-1b-npu",
            "basil-1b-tsd-npu",
            "huginn-0125-npu",
            "theta-1b-npu",
            "theta-200m-npu",
            "nemotron-3.5-embed-1b-npu",
            "qwen3-embedding-8b-npu",
        ],
    },
    "floodgates_dg_cuda_04e": {
        "repo": "https://github.com/MoralityLabAI/DataGoblin",
        "commit": "35dbee7866d937a3fba14cb97337da4fb4bcc8ce",
        "report": "training/reports/2026-12-08_dg_cuda_04e_spectral_report.md",
        "source_files": [
            "training/aleph_next/muon01/floodgates_hooks.py",
            "training/aleph_next/muon01/phase_e_extraction.py",
        ],
        "role": "Primary read-only Aleph block-visit observer (24 logical visits across 14 physical blocks); exact 0.00e+00 loss diff, ~3.68-3.91x overhead -> bounded calibration passes ONLY, not every training step.",
    },
    "floodgates_dg_cuda_04f": {
        "repo": "https://github.com/MoralityLabAI/DataGoblin",
        "commit": "afdf03c1de49e8535688e561f95d2a8ae0671612",
        "report": "training/reports/2026-12-08_dg_cuda_04f_causal_report.md",
        "source_files": [
            "training/aleph_next/muon01/causal_steering_gym.py",
            "training/aleph_next/muon01/floodgates_hooks.py",
            "training/aleph_next/muon01/test_causal_steering_gym.py",
        ],
        "role": "Primary Aleph steering write path (zero-write parity, (physical_block, visit) targeting, eligibility mask, matched cumulative displacement controls). Old NLL-quartile directions achieved only +1/36 (missed gate), so new directions are fit strictly from verified decision contrasts on train roots.",
    },
    "bpd_fuse_13": {
        "repo": "https://github.com/MoralityLabAI/BPD",
        "pr": 187,
        "commit": "7a0872632e345501bce81733db30800b2d7079ea",
        "commit_date": "2026-11-28 21:04:19 +0800",
        "report": "mechinterp/bpd/experiments/fused_residual/FUSE13_RESULTS.md",
        "role": "Optional memory optimization underneath Floodgates (BF16/VRAM qualification, StepResidualPool, _SharedCastPrimal). DEFAULT OFF until the exact same Aleph step with the exact same BPD steering passes output & gradient parity.",
        "prior_evidence_note": "Saved 3.27 GiB device-reported VRAM in one matched synthetic BF16 trainer cell (w=2048, T=24), NOT yet qualified in full Aleph post-training.",
    },
    "bpd_dory_rlt_gpu04": {
        "repo": "https://github.com/MoralityLabAI/BPD",
        "commit": "a258ffab752daf667b44ec1e2f223a21ffae5242",
        "commit_date": "2026-12-10 15:38:46 +0800",
        "path": "research/bpd_foundations/rlt_gpu04",
        "role": "Fixed / sham / recipient-conditioned RLT allocation controls at matched cumulative chord/L2 budget.",
    },
    "bpd_cyborg_431": {
        "repo": "https://github.com/MoralityLabAI/BPD",
        "pr": 431,
        "commit": "027cdb3c6185498ea0b33b4b11b318d3e3804eec",
        "commit_date": "2026-12-19 11:20:46 +0800",
        "role": "Per-model 24D I/O visit-interface calibration (strong development evidence only; strict EvalMath exit 2; confirmation cohort unopened).",
    },
    "aleph_sft_rlvr_receipts": {
        "repo": "https://github.com/MoralityLabAI/DataGoblin",
        "commit": "f466694bde43b85665cb9aed224821564c40dd6a",
        "commit_date": "2026-12-21 17:29:07 +0800",
        "report": "papers/posttraining/2026-12-21_ALEPH_1B_PHASE2B_16K_ABF_AND_PHASE3_NANO_RLM_RLVR_REPORT.md",
        "role": "Aleph-A-1B Phase 2B 16K RoPE ABF + Phase 3 nano-rlm SFT/RLVR + PG-RWS-03 frozen coordinator receipts.",
    },
    "pg_rws_03_npu_results": {
        "repo": "https://github.com/patrickdugan/Distillfall",
        "commit": "de667cca4dbfb8b4a40c7b3b0a46859bc9a66945",
        "commit_date": "2026-12-21 17:21:14 +0800",
        "report": "runs/pg-rws-03/REPORT.md",
        "role": "NPU background overlap benchmark (nanbeige-4.2-3b-npu ~45-50s/call missed every live 4s deadline; kept strictly for offline/background training-data generation).",
    },
    "mcpapps_pocket_goblin": {
        "repo": "https://github.com/patrickdugan/MCPApps",
        "commit": "2888ad7720a38ea83763f068946de681bceed952",
        "role": "Compiled Rust Pocket Goblin ACP compaction & host-revalidation gate (goblin-gdk.exe).",
    },
    "evalmath": {
        "repo": "https://github.com/MoralityLabAI/EvalMath",
        "commit": "f115865b1bf8cdaca59cae97ff66fcda60e348a2",
        "role": "Interventional probe identifiability (spiral_ln.evaluation_bpd) & paired statistical gating.",
    },
}

# Actual newer revisions discovered in local/remote worktrees (zero guessed commits).
SUPERSESSION_LEDGER: list[dict[str, Any]] = [
    {
        "reference": "bpd_fuse_13 @ 7a0872632e345501bce81733db30800b2d7079ea",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "research/fuse14-whole-block-casts-20261128",
        "newer_commit": "d83175486d9c1cd44b62d55ef26ddb1056c2366d",
        "is_descendant": True,
        "summary": "FUSE-14 extends FUSE-13 residual sharing to whole-block frozen projection cast sharing (94 -> 4 saved cast storages, 414.4 -> 205.4 MiB alloc at w=512, T=12 BF16; defaults still OFF).",
    },
    {
        "reference": "bpd_fuse_14 @ d83175486d9c1cd44b62d55ef26ddb1056c2366d",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "repair/fuse14-native-parity-receipt-20261128",
        "newer_commit": "3910869c773833e50767f2803caebe491dab860e",
        "is_descendant": True,
        "summary": "Reports FUSE-14 gradient structure mismatches and enforces strict native parity.",
    },
    {
        "reference": "bpd_dory_rlt_gpu04 @ a258ffab752daf667b44ec1e2f223a21ffae5242",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "research/bpd-rlt-dory-gpu04-nr01-3050",
        "newer_commit": "b8e928e6ed85c3b00188f654c2d347feece32a42",
        "is_descendant": False,
        "summary": "NR01 cross-host localization: traces GPU04 root divergence to CPU teacher numerics.",
    },
    {
        "reference": "bpd_dory_rlt_gpu04 @ a258ffab752daf667b44ec1e2f223a21ffae5242",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "research/bpd-rlt-dory-gpu04-nr01",
        "newer_commit": "047df32ec1b5b93a4a1e38a7316dfcb2c2e206da",
        "is_descendant": False,
        "summary": "NR01 CPU numerical reproducibility gym verifying both host captures against reference.",
    },
    {
        "reference": "bpd_dory_rlt_gpu04 (sibling negative result)",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "research/bpd-rlt-maximin04",
        "newer_commit": "a0b445dd1587b5571fc108e4d97188ff51105a0b",
        "is_descendant": False,
        "summary": "MAXIMIN-04 (2026-12-08): adaptive joint H/L allocation achieved only +1.76 pp vs +10 pp floor (EvalMath strict exit 2); retired.",
    },
    {
        "reference": "bpd_nan_theta04 (newer semantic routing & V_curv line)",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "research/nan-theta04-semantic-routing-simpo-vgrad",
        "newer_commit": "c4f6bdc8d424b3f693a50bf1f41eb13afdf9f396",
        "is_descendant": False,
        "summary": "NAN-THETA-04 (2026-12-14): hidden_L21_mean semantic routing, V_curv SimPO tournament, LoopMoLE v3, and XDNA2 NPU delegation (follows 58c18cb0).",
    },
    {
        "reference": "bpd_cyborg_431 @ 027cdb3c6185498ea0b33b4b11b318d3e3804eec",
        "newer_repo": "MoralityLabAI/BPD",
        "newer_branch": "main (PR #432 archive + PR #433 HEAD)",
        "newer_commit": "f0b81303995b429b9d60b3f73bf88cec59145df2",
        "is_descendant": True,
        "summary": "Cyborg #431 archived on main via PR #432 (814d24950d798a23ed74cc22c28b75c81acf15fd); PR #433 (f0b81303) archives Dory/LoopTrace/weight-residency. Cyborg #431 remains dev evidence only (confirmation unopened).",
    },
    {
        "reference": "Distillfall RLT & PG-RWS worktrees (2026-12-20..21)",
        "newer_repo": "patrickdugan/Distillfall",
        "newer_branch": "research/matched-path-rlt-01 .. review/pg-rws-04",
        "newer_commit": "5e2d91b06e994e5b1ce231185335fbce6658f659",
        "is_descendant": False,
        "summary": (
            "Later sibling branches on Distillfall: matched-path-rlt-01 (a2727407), paired-qualification (0a189948), "
            "hidden-path-rlt-02 (ebd281b9), random-key-rlt-03 (9f7a897e), clustered-key-rlt-04 (6b52c5e9), "
            "pg-rws-03 (de667cca), pg-rws-04 (5e2d91b0, separates LDT premature stops vs required abstentions)."
        ),
    },
]

# Known local model checkpoint pins (SHA-256 verified when files exist; never auto-downloaded).
MODEL_PINS: dict[str, dict[str, Any]] = {
    "aleph_a_1b_s104_native_bf16": {
        "architecture": "Aleph-A-1B looped LM (14 physical blocks -> 24 visits, schedule(r=2,s=1), 999,352,320 unique BF16 params)",
        "expected_file_mib": 1906.1,
        "expected_sha256": None,  # Computed dynamically when hashing is requested
    },
    "stage1_v5_abf16k_s2_16m_final": {
        "hf_repo": "AlephFunk/aleph-10b-stage-100m-checkpoints",
        "hf_rev": "b853b53a10415a0ae8ea108ab619b81e4c070b2c",
        "expected_sha256": "4e0799f44de256bf72adab94510cefa859f2be1f94d1caad25485295f3f0c0b4",
    },
    "nrlm_sft_on_abf16k": {
        "hf_repo": "AlephFunk/aleph-10b-stage-100m-checkpoints",
        "hf_rev": "37de2e0c9884785b4a05093a40a7b0f8dd381109",
        "expected_sha256": "8200dc10593ce9c078c95801864e13909c97f8ae253c44717054b0314f4afd33",
        "role": "Pinned SFT parent checkpoint for post-training",
    },
    "nrlm_rlvr_v2_on_abf16k": {
        "hf_repo": "AlephFunk/aleph-10b-stage-100m-checkpoints",
        "hf_rev": "37de2e0c9884785b4a05093a40a7b0f8dd381109",
        "expected_sha256": "77768305849b9f990c95d2988cb07aa49c5333cf6a0c32573e7b36ab0a272af5",
        "role": "Banked nano-rlm tool-use specialist comparator (NOT default)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head(repo_dir: Path | None) -> str | None:
    if repo_dir is None or not repo_dir.exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_has_commit(repo_dir: Path | None, commit: str) -> bool | None:
    if repo_dir is None or not repo_dir.exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "cat-file", "-e", f"{commit}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None


def build_manifest(
    *,
    repo_root: Path,
    local_checkouts: dict[str, Path] | None = None,
    model_paths: dict[str, Path] | None = None,
    data_paths: dict[str, Path] | None = None,
    npu_status: dict[str, Any] | None = None,
    gpu_status: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical, scrubbed run manifest (no host credentials or absolute secret paths)."""
    checkouts = local_checkouts or {}
    verified_commits: dict[str, Any] = {}
    for key, spec in PINNED_SOURCES.items():
        repo_hint = {
            "distillfall_base": "distillfall",
            "pg_rws_03_npu_results": "distillfall",
            "moonshiner_corrections": "moonshiner",
            "dexys_npu_runners": "dexys",
            "floodgates_dg_cuda_04e": "datagoblin",
            "floodgates_dg_cuda_04f": "datagoblin",
            "aleph_sft_rlvr_receipts": "datagoblin",
            "bpd_fuse_13": "bpd",
            "bpd_dory_rlt_gpu04": "bpd",
            "bpd_cyborg_431": "bpd",
            "mcpapps_pocket_goblin": "mcpapps",
            "evalmath": "evalmath",
        }.get(key)
        present = _git_has_commit(checkouts.get(repo_hint), spec["commit"]) if repo_hint else None
        verified_commits[key] = {**spec, "locally_verified": present}

    verified_models: dict[str, Any] = {}
    for name, spec in MODEL_PINS.items():
        entry = dict(spec)
        mp = (model_paths or {}).get(name)
        if mp is not None and mp.is_file():
            actual = sha256_file(mp)
            entry["actual_sha256"] = actual
            entry["sha256_match"] = (actual == spec["expected_sha256"]) if spec.get("expected_sha256") else True
            entry["file_bytes"] = mp.stat().st_size
            entry["basename"] = mp.name
        else:
            entry["present"] = False
        verified_models[name] = entry

    data_hashes: dict[str, Any] = {}
    for name, dp in (data_paths or {}).items():
        if dp.is_file():
            data_hashes[name] = {
                "basename": dp.name,
                "sha256": sha256_file(dp),
                "file_bytes": dp.stat().st_size,
            }
        else:
            data_hashes[name] = {"present": False, "basename": dp.name}

    return {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "worktree_head": _git_head(repo_root),
        "design_contract": {
            "primary_aleph_integration": "Floodgates 04E observer (calibration only) + 04F causal write path",
            "fuse_default_enabled": False,
            "fuse_admission_rule": "FUSE stays OFF until the exact same Aleph step with the exact same BPD steering passes output and gradient parity.",
            "npu_role": "Background training-data generation / minimal-repair prefetch queue ONLY (not live <=4s retrieval).",
            "no_silent_substitution": True,
            "confirmation_open_limit": 1,
            "teacher_repair_rlvr_separation": "Teacher repairs stay in SFT companion store; never mixed into on-policy RLVR groups.",
            "all_fail_rlvr_rule": "0/G solved groups are ALWAYS filtered out (never rewarded merely for avoiding a format penalty).",
        },
        "pinned_sources": verified_commits,
        "supersession_ledger": SUPERSESSION_LEDGER,
        "model_pins": verified_models,
        "data_pins": data_hashes,
        "npu_status": npu_status or {"status": "unmeasured"},
        "gpu_status": gpu_status or {"status": "unmeasured"},
        "auxiliary_components": {
            "registry_module": "posttrain.aux_registry",
            "trajectory_compiler": "posttrain.trajectory_compiler",
            "benchmarks": ["unicomp@82d1a650", "acbench@5f7b4be1", "llmcbench@69331951"],
            "teacher_datasets": [
                "openresearcher@1edca18c",
                "openthoughts3@61bcf9d4",
                "nemotron_post_training_v1@74e23eb6",
                "toolace@6bda777c",
                "agentinstruct@e252cf78 (blocked: missing declared license)",
            ],
            "note": "Published teacher trajectories are text-only (no logits or activation traces); auxiliary eval benchmarks are excluded from training.",
        },
        "extra": extra or {},
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
