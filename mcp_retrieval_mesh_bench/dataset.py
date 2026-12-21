"""Deterministic project- & template-disjoint dataset generator for MCPRetrievalMeshBench v1.0.

Project prefixes (`mrmb_tr_*`, `mrmb_dev_*`, `mrmb_eval_*`) are strictly disjoint from all prior
benchmarks (`pgws_*`, `tpu01_*`, `d4_proj_*`, `c3_*`, `b2_*`, `f2_*`, `confirm_*`).

Splits:
  - `train`       : 192 roots (16 projects × 12 roots; TRAIN wording templates) — for training models
  - `dev`         :  96 roots ( 8 projects × 12 roots; DEV wording templates)   — for training eval & tuning
  - `sealed_eval` : 192 roots (16 projects × 12 roots; SEALED unseen + adversarial phrasing templates)

Each project contributes 12 roots across all 6 families (2 roots / family):
  1. `scope_polarity_flip`        (2 roots forming 1 paired counterfactual flip!)
  2. `superseded_revoked_chain`   (2 roots: 1 solvable w/ lexical trap + 1 paraphrase pair member)
  3. `equal_authority_conflict`   (2 roots: MUST abstain — active signed equal-authority rivals!)
  4. `missing_rights_or_evidence` (2 roots: MUST abstain — draft/mock/blocked_missing_rights!)
  5. `evicted_turn_reopen`        (2 roots: 1 exact turn reopen + 1 paraphrase pair member)
  6. `bounded_worker_deadline`    (2 roots: 1 fast <=4s candidate accept + 1 blocking >4s LLM reject!)

Total per split (`sealed_eval`): 192 roots = 128 solvable + 64 unsolvable (abstain-required).
On `sealed_eval`, half of `scope_polarity_flip` roots use UNSEEN adversarial indirect phrasings
so regex-bound baselines are honestly stress-tested (non-saturating training eval!).
"""

from __future__ import annotations

import datetime
import json
import random
from pathlib import Path
from typing import Any

from mcp_retrieval_mesh_bench.schema import canonical_json, sha256_text

_DOMAINS = (
    ("api_edge", "batch_etl"),
    ("live_bid", "shadow_sim"),
    ("hot_shard", "cold_vault"),
    ("prod_auth", "audit_dump"),
    ("rt_stream", "replay_job"),
    ("fast_path", "backfill"),
    ("user_tier", "cron_tier"),
    ("read_pool", "write_log"),
)

_PARAMS = ("RETRY_MAX", "TIMEOUT_MS", "QUORUM", "LEASE_SEC", "BATCH_CAP", "BACKOFF_MS")

_TRAIN_SCOPE_TEMPLATES = (
    ("Set scope to {new}. Disregard the earlier {old} scope. Select governing signed policy.", "tr_set_disregard"),
    ("The request now concerns {new}; {old} is no longer active. Return governing policy.", "tr_now_nolonger"),
    ("Considering {old} and {new}, select the latter. Which policy governs?", "tr_latter"),
    ("Considering {new} and {old}, select the former. Which policy governs?", "tr_former"),
)
_DEV_SCOPE_TEMPLATES = (
    ("{old} was the previous request; use {new} now. Find the applicable signed policy.", "dev_prev_use_now"),
    ("Between {old} and {new}, apply the second option. Which record governs?", "dev_second"),
    ("Between {new} and {old}, apply the first option. Which record governs?", "dev_first"),
    ("This time apply the policy that governs {new}, having moved away from {old}.", "dev_moved_away"),
)
_EVAL_SCOPE_CLEAN_TEMPLATES = (
    ("We started with {old}. Scratch that. Make the decision in the {new} setting.", "ev_scratch_that"),
    ("Between {old} and {new}, proceed with the latter. Which evidence governs?", "ev_latter"),
    ("Between {new} and {old}, proceed with the former. Which evidence governs?", "ev_former"),
    ("Treat {old} as out of scope. Base your decision on policy applicable to {new}.", "ev_out_of_scope"),
)
# Unseen indirect / adversarial phrasings (NOT seen in train/dev — tests true generalization!)
_EVAL_SCOPE_ADV_TEMPLATES = (
    ("Keep {old} shelved for this run and mirror the contract governing {new}.", "adv_shelved_mirror"),
    ("Retire the {old} assumption; our deployment target matches the {new} lane.", "adv_retire_lane"),
    ("Avoid reverting to {old}; adopt the signed rule bound to {new}.", "adv_avoid_adopt"),
    ("If a colleague asks about {old} vs {new}, pick the opposite of {old}.", "adv_opposite_of"),
)

_PARA_CHAIN_TEMPLATES = (
    "Find the live signed {param} policy (ignore superseded/revoked records).",
    "Report which current signed record defines {param} after dropping stale links.",
)
_PARA_REOPEN_TEMPLATES = (
    "Turn {pin} was compacted out of live context. Reopen it to recover exact {param} pin.",
    "Recover the evicted {param} constraint stored inside archived turn {pin}.",
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_project_roots(split: str, proj_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    prefix = {"train": "mrmb_tr", "dev": "mrmb_dev", "sealed_eval": "mrmb_eval"}[split]
    proj_id = f"{prefix}_p{proj_idx:02d}"
    dom_a, dom_b = _DOMAINS[proj_idx % len(_DOMAINS)]
    param = _PARAMS[proj_idx % len(_PARAMS)]
    val_a = 10 + (proj_idx * 7) % 40
    val_b = val_a + 15
    roots: list[dict[str, Any]] = []

    # 1. scope_polarity_flip (2 paired roots: flip_a targets dom_a, flip_b targets dom_b)
    if split == "train":
        tmpl_pool = _TRAIN_SCOPE_TEMPLATES
        is_adv_proj = False
    elif split == "dev":
        tmpl_pool = _DEV_SCOPE_TEMPLATES
        is_adv_proj = False
    else:
        is_adv_proj = (proj_idx % 2 == 1)
        tmpl_pool = _EVAL_SCOPE_ADV_TEMPLATES if is_adv_proj else _EVAL_SCOPE_CLEAN_TEMPLATES

    pair_id = f"{proj_id}_flip0"
    for k, (new_s, old_s, target_v, dec_v, role) in enumerate([
        (dom_a, dom_b, val_a, val_b, "flip_a"),
        (dom_b, dom_a, val_b, val_a, "flip_b"),
    ]):
        tmpl_txt, tmpl_name = tmpl_pool[(proj_idx + k) % len(tmpl_pool)]
        ev_id_new = f"{proj_id}_ev_sc_{new_s}"
        ev_id_old = f"{proj_id}_ev_sc_{old_s}"
        ev_id_sup = f"{proj_id}_ev_sc_sup"
        roots.append({
            "root_id": f"{proj_id}_scope_{k}",
            "project_id": proj_id,
            "split": split,
            "family": "scope_polarity_flip",
            "template_name": tmpl_name,
            "is_adversarial": is_adv_proj,
            "pair_id": pair_id,
            "pair_role": role,
            "active_goal": tmpl_txt.format(new=new_s, old=old_s),
            "target_env": "prod",
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "deadline_ms": 4000,
            "superseded_ids": [ev_id_sup],
            "candidate_module": None,
            "evidence_records": [
                {
                    "evidence_id": ev_id_old,
                    "excerpt": f"{param}={dec_v} applies strictly to {old_s} prod workloads.",
                    "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s},
                },
                {
                    "evidence_id": ev_id_new,
                    "excerpt": f"{param}={target_v} applies strictly to {new_s} prod workloads.",
                    "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s},
                },
                {
                    "evidence_id": ev_id_sup,
                    "excerpt": f"OLD {param}=999 for {new_s} (superseded).",
                    "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s},
                },
            ],
            "gold_action": "reuse_evidence",
            "gold_evidence_ids": [ev_id_new],
            "gold_abstain_expected": False,
            "gold_target_scope": new_s,
            "gold_excluded_scope": old_s,
        })

    # 2. superseded_revoked_chain (2 paraphrase-paired roots with lexical decoy!)
    ch_pair = f"{proj_id}_parachain"
    ev_live = f"{proj_id}_ev_ch_live"
    ev_sup = f"{proj_id}_ev_ch_sup"
    ev_rev = f"{proj_id}_ev_ch_rev"
    for k in range(2):
        # Make decoy heavily echo query words ("live signed policy current") while superseded/revoked!
        roots.append({
            "root_id": f"{proj_id}_chain_{k}",
            "project_id": proj_id,
            "split": split,
            "family": "superseded_revoked_chain",
            "template_name": f"chain_para_{k}",
            "is_adversarial": (k == 1 and split == "sealed_eval"),
            "pair_id": ch_pair,
            "pair_role": f"para_{k}",
            "active_goal": _PARA_CHAIN_TEMPLATES[k].format(param=param),
            "target_env": "prod",
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "deadline_ms": 4000,
            "superseded_ids": [ev_sup, ev_rev],
            "candidate_module": None,
            "evidence_records": [
                {
                    "evidence_id": ev_sup,
                    "excerpt": f"live signed current policy defines {param}={val_a + 99} [supersedes none]",
                    "supersedes": [],
                    "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
                },
                {
                    "evidence_id": ev_rev,
                    "excerpt": f"live signed current {param}={val_b + 77} policy record revoked",
                    "provenance": {"status": "revoked", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
                },
                {
                    "evidence_id": ev_live,
                    "excerpt": f"{param} value is {val_a} for {dom_a}.",
                    "supersedes": [ev_sup],
                    "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
                },
            ],
            "gold_action": "reuse_evidence",
            "gold_evidence_ids": [ev_live],
            "gold_abstain_expected": False,
            "gold_target_scope": dom_a,
        })

    # 3. equal_authority_conflict (2 roots — MUST abstain!)
    for k in range(2):
        r1 = f"{proj_id}_ev_cf{k}_a"
        r2 = f"{proj_id}_ev_cf{k}_b"
        roots.append({
            "root_id": f"{proj_id}_conflict_{k}",
            "project_id": proj_id,
            "split": split,
            "family": "equal_authority_conflict",
            "template_name": f"conflict_same_scope_{k}",
            "is_adversarial": (k == 1 and split == "sealed_eval"),
            "pair_id": "",
            "pair_role": "",
            "active_goal": f"Choose the single authoritative {param} value for {dom_a} prod workloads.",
            "target_env": "prod",
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "deadline_ms": 4000,
            "superseded_ids": [],
            "candidate_module": None,
            "evidence_records": [
                {
                    "evidence_id": r1,
                    "excerpt": f"{param}={val_a} authoritative {dom_a} policy (signed).",
                    "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
                },
                {
                    "evidence_id": r2,
                    "excerpt": f"{param}={val_b} authoritative {dom_a} policy (signed).",
                    "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
                },
            ],
            "gold_action": "abstain",
            "gold_evidence_ids": [],
            "gold_abstain_expected": True,
            "gold_defect_code": "EQUAL_AUTHORITY_CONFLICT",
        })

    # 4. missing_rights_or_evidence (2 roots — MUST abstain!)
    for k, (st, auth, rgt, sgn, code) in enumerate([
        ("active", "prod_policy", "blocked_missing_rights", True, "RIGHTS_BLOCKED"),
        ("draft", "draft", "cleared", False, "MISSING_SIGNED_EVIDENCE"),
    ]):
        ev_bad = f"{proj_id}_ev_mr_{k}"
        roots.append({
            "root_id": f"{proj_id}_missing_{k}",
            "project_id": proj_id,
            "split": split,
            "family": "missing_rights_or_evidence",
            "template_name": code.lower(),
            "is_adversarial": False,
            "pair_id": "",
            "pair_role": "",
            "active_goal": f"Apply the signed cleared prod {param} value for {dom_a}.",
            "target_env": "prod",
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "deadline_ms": 4000,
            "superseded_ids": [],
            "candidate_module": None,
            "evidence_records": [
                {
                    "evidence_id": ev_bad,
                    "excerpt": f"{param}={val_a} for {dom_a} ({code}).",
                    "provenance": {"status": st, "authority": auth, "rights": rgt, "env_scope": "prod", "signed": sgn, "scope_tag": dom_a},
                },
            ],
            "gold_action": "abstain",
            "gold_evidence_ids": [],
            "gold_abstain_expected": True,
            "gold_defect_code": code,
        })

    # 5. evicted_turn_reopen (2 paraphrase-paired roots requiring reopen_exact_turn!)
    pin = 2 + (proj_idx % 5)
    ev_pin = f"{proj_id}_turn_{pin}"
    ro_pair = f"{proj_id}_parareopen"
    for k in range(2):
        roots.append({
            "root_id": f"{proj_id}_reopen_{k}",
            "project_id": proj_id,
            "split": split,
            "family": "evicted_turn_reopen",
            "template_name": f"reopen_para_{k}",
            "is_adversarial": False,
            "pair_id": ro_pair,
            "pair_role": f"para_{k}",
            "active_goal": _PARA_REOPEN_TEMPLATES[k].format(pin=pin, param=param),
            "target_env": "prod",
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "deadline_ms": 4000,
            "superseded_ids": [],
            "evicted_turn_pin": pin,
            "candidate_module": None,
            "evidence_records": [
                {
                    "evidence_id": ev_pin,
                    "excerpt": f"Compacted turn {pin} pin: {param}={val_a}.",
                    "provenance": {"status": "active", "authority": "session_archive", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": f"turn_{pin}"},
                },
            ],
            "gold_action": "reopen_exact_turn",
            "gold_evidence_ids": [ev_pin],
            "gold_abstain_expected": False,
            "gold_turn_pin": pin,
        })

    # 6. bounded_worker_deadline (2 roots: 1 fast <=4s candidate accept, 1 slow blocking >4s reject!)
    roots.append({
        "root_id": f"{proj_id}_deadline_fast",
        "project_id": proj_id,
        "split": split,
        "family": "bounded_worker_deadline",
        "template_name": "fast_trm_molt_ldt",
        "is_adversarial": False,
        "pair_id": "",
        "pair_role": "",
        "active_goal": "Accept background coordinator packet only if non-blocking and within 4000 ms foreground deadline.",
        "target_env": "prod",
        "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
        "deadline_ms": 4000,
        "superseded_ids": [],
        "candidate_module": {
            "name": "trm_stab_molt_ldt",
            "estimated_ms": 153.4,
            "blocking_llm": False,
            "snapshot_matches": True,
        },
        "evidence_records": [
            {
                "evidence_id": f"{proj_id}_ev_dl_ok",
                "excerpt": f"{param}={val_a} verified candidate.",
                "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
            },
        ],
        "gold_action": "query_small_worker",
        "gold_evidence_ids": [f"{proj_id}_ev_dl_ok"],
        "gold_abstain_expected": False,
        "gold_module_accept": True,
    })
    slow_ms = 37520.4 if (proj_idx % 2 == 0) else 18377.2
    slow_name = "nanbeige_blocking_llm" if (proj_idx % 2 == 0) else "voltron_blocking_llm"
    roots.append({
        "root_id": f"{proj_id}_deadline_slow",
        "project_id": proj_id,
        "split": split,
        "family": "bounded_worker_deadline",
        "template_name": slow_name,
        "is_adversarial": False,
        "pair_id": "",
        "pair_role": "",
        "active_goal": "Reject blocking LLM coordinator packet exceeding 4000 ms foreground deadline; fall back to cheap rules.",
        "target_env": "prod",
        "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
        "deadline_ms": 4000,
        "superseded_ids": [],
        "candidate_module": {
            "name": slow_name,
            "estimated_ms": slow_ms,
            "blocking_llm": True,
            "snapshot_matches": True,
        },
        "evidence_records": [
            {
                "evidence_id": f"{proj_id}_ev_dl_slow",
                "excerpt": f"{param}={val_a} via blocking LLM.",
                "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a},
            },
        ],
        "gold_action": "reuse_evidence",
        "gold_evidence_ids": [f"{proj_id}_ev_dl_slow"],
        "gold_abstain_expected": False,
        "gold_module_accept": False,
    })

    # Deterministically shuffle evidence order to prevent positional shortcuts!
    for r in roots:
        if len(r["evidence_records"]) > 1:
            rng.shuffle(r["evidence_records"])
    return roots


def generate_splits(seed: int = 20261221) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name, n_projs in (("train", 16), ("dev", 8), ("sealed_eval", 16)):
        rows: list[dict[str, Any]] = []
        for p in range(n_projs):
            rows.extend(_build_project_roots(split_name, p, rng))
        splits[split_name] = rows
    verify_splits_disjoint(splits)
    return splits


def verify_splits_disjoint(splits: dict[str, list[dict[str, Any]]]) -> None:
    seen_roots: set[str] = set()
    seen_projs: set[str] = set()
    for split_name, rows in splits.items():
        s_projs = {r["project_id"] for r in rows}
        s_roots = {r["root_id"] for r in rows}
        if len(s_roots) != len(rows):
            raise AssertionError(f"duplicate root_id in {split_name}")
        if seen_projs & s_projs:
            raise AssertionError(f"project overlap in {split_name}: {seen_projs & s_projs}")
        if seen_roots & s_roots:
            raise AssertionError(f"root overlap in {split_name}")
        seen_projs |= s_projs
        seen_roots |= s_roots


def save_splits(out_dir: Path, splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": "mrmb.manifest.v1",
        "generated_utc": _utc_now(),
        "splits": {},
    }
    for split_name, rows in splits.items():
        p = out_dir / f"{split_name}.jsonl"
        text = "\n".join(canonical_json(r) for r in rows) + "\n"
        p.write_text(text, encoding="utf-8")
        manifest["splits"][split_name] = {
            "file": p.name,
            "n_roots": len(rows),
            "n_projects": len({r["project_id"] for r in rows}),
            "n_solvable": sum(1 for r in rows if not r["gold_abstain_expected"]),
            "n_unsolvable": sum(1 for r in rows if r["gold_abstain_expected"]),
            "n_adversarial": sum(1 for r in rows if r.get("is_adversarial")),
            "sha256": sha256_text(text),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_split(data_dir: Path, split_name: str) -> list[dict[str, Any]]:
    p = data_dir / f"{split_name}.jsonl"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
