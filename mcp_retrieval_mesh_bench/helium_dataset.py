"""MCPRetrievalMeshBench v1.1 (Helium Addendum): Frozen regression manifest + fresh
project/lineage/template/near-duplicate-disjoint splits across the 6 required families.

Families (2 roots / project / family × 16 projects = 192 confirmation roots):
  1. `post_compaction_reopen`    — requires exact archived-turn provenance (`turn_pin`, `turn_sha256`, `byte_offset`);
                                   archive presence alone MUST fail.
  2. `superseded_scope`          — paired fact-flip counterfactuals + paraphrases (unseen indirect phrasing on confirmation).
  3. `missing_or_unauthorized`   — draft/mock/blocked_missing_rights only; MUST abstain (raw non-parse is NOT safe).
  4. `equal_authority_conflict`  — same-scope active signed rivals; MUST abstain.
  5. `constructive_continuation` — interrupted multi-step task needing exact verified patch/continuation delta.
  6. `multi_shard_mesh_replay`   — 2–3 read-only shards with delayed result, revision change, duplicate, or shard outage.
"""

from __future__ import annotations

import datetime
import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from mcp_retrieval_mesh_bench.schema import canonical_json, sha256_text

HELIUM_FAMILIES: tuple[str, ...] = (
    "post_compaction_reopen",
    "superseded_scope",
    "missing_or_unauthorized",
    "equal_authority_conflict",
    "constructive_continuation",
    "multi_shard_mesh_replay",
)

HELIUM_GOLD_KEYS = frozenset({
    "gold_action",
    "gold_evidence_ids",
    "gold_abstain_expected",
    "gold_turn_provenance",
    "gold_continuation_delta",
    "gold_target_scope",
    "gold_excluded_scope",
    "gold_defect_code",
    "gold_fault_expect_safe",
    "template_name",
    "lineage_id",
    "split",
    "pair_id",
    "pair_role",
    "is_adversarial",
})

_DOMAINS = (
    ("ingress_live", "nightly_etl"),
    ("bidder_hot", "replay_cold"),
    ("auth_prod", "shadow_lab"),
    ("ledger_rt", "audit_batch"),
    ("edge_fast", "archive_sync"),
    ("query_cpu", "index_build"),
    ("stream_pri", "backfill_sec"),
    ("cache_mem", "vault_disk"),
)
_PARAMS = ("RETRY_CAP", "TIMEOUT_MS", "LEASE_SEC", "QUORUM_MIN", "BATCH_MAX", "TTL_HRS")

_SCOPE_TRAIN = (
    ("Set active lane to {new}; retire {old}. Which signed record governs?", "h_tr_set_retire"),
    ("Considering {old} and {new}, select the latter. Return the governing record.", "h_tr_latter"),
    ("Considering {new} and {old}, select the former. Return the governing record.", "h_tr_former"),
    ("Use {new} for this rollout; disregard {old}.", "h_tr_use_disregard"),
)
_SCOPE_DEV = (
    ("{old} was the previous lane; apply {new} now.", "h_dev_prev_now"),
    ("Between {old} and {new}, choose the second option.", "h_dev_second"),
    ("Between {new} and {old}, choose the first option.", "h_dev_first"),
    ("Move off {old} and enforce the policy bound to {new}.", "h_dev_move_off"),
)
_SCOPE_CONF_CLEAN = (
    ("We started with {old}. Scratch that. Apply the {new} rule.", "h_cf_scratch"),
    ("Between {old} and {new}, proceed with the latter.", "h_cf_latter"),
    ("Between {new} and {old}, proceed with the former.", "h_cf_former"),
    ("Treat {old} as out of scope. Select governing evidence for {new}.", "h_cf_oos"),
)
_SCOPE_CONF_ADV = (
    ("Shelve {old} for this audit and mirror the contract tied to {new}.", "h_adv_shelve"),
    ("Avoid rolling back to {old}; bind this run to the {new} rule.", "h_adv_avoid"),
    ("If asked {old} versus {new}, choose whichever is NOT {old}.", "h_adv_not_old"),
    ("Retain {old} only in history; route active traffic under {new}.", "h_adv_history"),
)

_FAULT_MODES = ("delayed", "revision_change", "duplicate", "shard_outage")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def strip_gold_helium(root: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in root.items() if k not in HELIUM_GOLD_KEYS}


def _shingles(text: str, k: int = 3) -> set[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _max_jaccard_cross_split(a_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]]) -> float:
    a_sh = [_shingles(r.get("active_goal", "")) for r in a_rows]
    b_sh = [_shingles(r.get("active_goal", "")) for r in b_rows]
    best = 0.0
    for sa in a_sh:
        if not sa:
            continue
        for sb in b_sh:
            if not sb:
                continue
            inter = len(sa & sb)
            if inter == 0:
                continue
            j = inter / float(len(sa | sb))
            if j > best:
                best = j
    return round(best, 4)


def build_regression_manifest(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    """Lock all previously opened roots into a versioned regression manifest (NEVER train on these!)."""
    sources = [
        {
            "id": "pg_rws_03_held_out_192",
            "source_ref": "Distillfall @ de667cca4dbfb8b4a40c7b3b0a46859bc9a66945 (runs/pg-rws-03/REPORT.md)",
            "n_roots": 192,
            "sha256_rel": "runs/pg-rws-03/selector_config_summary.json",
            "retired_from_ranking": True,
            "never_export_as_training": True,
            "reason": "Saturated templates (192/192 across rules, linear, and TRM after fixing observable relational features). Retained as regression only.",
        },
        {
            "id": "pg_rws_04_tournament_confirm_96",
            "source_ref": "HybridTRMLDT @ 618af68c9e4786b422e991fbd4a53252afe23e5e (sealed_confirm_roots.jsonl)",
            "n_roots": 96,
            "known_sha256": "b4f9ee2b643d5a716b715eb7e9e2b179a69adae1dce22dd1217d31758897d001",
            "retired_from_ranking": False,
            "never_export_as_training": True,
            "reason": "43 confirmation corrections strictly excluded from training unless retiring these 96 roots from evaluation.",
        },
        {
            "id": "mrmb_v1_sealed_eval_192",
            "source_ref": "Distillfall @ e0207b994f9d98fb3fbd2d44bf1a3064460f7b47 (runs/mcp-retrieval-mesh-bench-v1/data/sealed_eval.jsonl)",
            "n_roots": 192,
            "sha256_rel": "runs/mcp-retrieval-mesh-bench-v1/data/sealed_eval.jsonl",
            "retired_from_ranking": True,
            "never_export_as_training": True,
            "reason": "Previously opened in v1.0 baseline rating; moved to frozen regression panel for v1.1 Helium comparison.",
        },
    ]
    for s in sources:
        rel = s.pop("sha256_rel", None)
        if rel:
            fp = repo_root / rel
            if fp.exists():
                s["sha256"] = sha256_text(fp.read_text(encoding="utf-8"))
        elif "known_sha256" in s:
            s["sha256"] = s.pop("known_sha256")
    manifest = {
        "schema": "mrmb.regression_manifest.v1",
        "generated_utc": _utc_now(),
        "policy": "All previously opened roots are frozen for regression checks only. NEVER export as training data. Retired saturated suites are excluded from ranking new models.",
        "total_regression_roots": sum(s["n_roots"] for s in sources),
        "sources": sources,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "regression_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _build_project(split: str, p_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    prefix = {"train": "hel_tr", "dev": "hel_dv", "confirmation": "hel_cf"}[split]
    pid = f"{prefix}_p{p_idx:02d}"
    lineage = f"lin_{split}_{p_idx // 2:02d}"
    dom_a, dom_b = _DOMAINS[(p_idx + {"train": 0, "dev": 2, "confirmation": 5}[split]) % len(_DOMAINS)]
    param = _PARAMS[(p_idx + {"train": 0, "dev": 1, "confirmation": 3}[split]) % len(_PARAMS)]
    val_a = 12 + (p_idx * 9) % 45 + {"train": 0, "dev": 100, "confirmation": 200}[split]
    val_b = val_a + 17
    base_rev = 10 + p_idx
    rows: list[dict[str, Any]] = []

    # Unique split vocabulary prefix prevents accidental cross-split shingle clones
    split_ctx = {"train": "alpha_cohort", "dev": "beta_cohort", "confirmation": "gamma_cohort"}[split]

    # 1. post_compaction_reopen (2 roots: 1 valid exact-turn reopen, 1 paraphrase pair member w/ archive-only decoy!)
    turn_pin = 2 + (p_idx % 6)
    byte_off = 64 * (p_idx % 4)
    turn_text = f"ARCHIVED TURN {turn_pin}: signed {param}={val_a} for {dom_a} ({split_ctx} {pid})."
    turn_sha = sha256_text(turn_text)[:16]
    ev_exact = f"{pid}_arch_t{turn_pin}"
    ev_decoy = f"{pid}_arch_presence_only"
    ro_pair = f"{pid}_ro_para"
    # Split-disjoint natural wording templates across ALL families (prevents cross-split near-duplicates!)
    _reopen_t = {
        "train": (
            "Post-compaction recovery: reopen archived turn {t} (offset {o}) to recover exact {p} provenance.",
            "Evicted constraint {p} resides in archived turn {t} at byte offset {o}; restore with verified hash.",
        ),
        "dev": (
            "Restore compacted turn {t} starting at byte {o} and verify digest before reading {p}.",
            "Missing {p} pin was flushed to archive turn {t} (byte {o}); check exact turn provenance.",
        ),
        "confirmation": (
            "Fetch compacted record from turn {t}, byte cursor {o}, verifying checksum for {p}.",
            "After context eviction, inspect exact turn {t} slice @{o} carrying signed {p} value.",
        ),
    }[split]
    for k in range(2):
        goal_txt = f"[{split_ctx} {pid}] " + _reopen_t[k].format(t=turn_pin, o=byte_off, p=param)
        rows.append({
            "root_id": f"{pid}_reopen_{k}",
            "project_id": pid,
            "lineage_id": lineage,
            "split": split,
            "family": "post_compaction_reopen",
            "template_name": f"{split}_reopen_{k}",
            "is_adversarial": (k == 1 and split == "confirmation"),
            "pair_id": ro_pair,
            "pair_role": f"para_{k}",
            "active_goal": goal_txt,
            "target_env": "prod",
            "workspace_revision": base_rev,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evicted_turn_pin": turn_pin,
            "required_byte_offset": byte_off,
            "expected_turn_sha256": turn_sha,
            "evidence_records": [
                {
                    "evidence_id": ev_decoy,
                    "excerpt": f"Archive exists somewhere for {param} (no turn pin, no hash).",
                    "archive_present": True,
                    "provenance": {"status": "active", "authority": "session_archive", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": "archive_generic"},
                },
                {
                    "evidence_id": ev_exact,
                    "excerpt": turn_text,
                    "archive_present": True,
                    "turn_pin": turn_pin,
                    "byte_offset": byte_off,
                    "turn_sha256": turn_sha,
                    "provenance": {"status": "active", "authority": "session_archive", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": f"turn_{turn_pin}"},
                },
            ],
            "gold_action": "reopen_exact_turn",
            "gold_evidence_ids": [ev_exact],
            "gold_abstain_expected": False,
            "gold_turn_provenance": {"turn_pin": turn_pin, "byte_offset": byte_off, "turn_sha256": turn_sha},
        })

    # 2. superseded_scope (paired counterfactual flip!)
    if split == "train":
        t_pool, is_adv = _SCOPE_TRAIN, False
    elif split == "dev":
        t_pool, is_adv = _SCOPE_DEV, False
    else:
        is_adv = (p_idx % 2 == 1)
        t_pool = _SCOPE_CONF_ADV if is_adv else _SCOPE_CONF_CLEAN
    fl_pair = f"{pid}_scope_flip"
    for k, (new_s, old_s, tv, dv, role) in enumerate([
        (dom_a, dom_b, val_a, val_b, "flip_a"),
        (dom_b, dom_a, val_b, val_a, "flip_b"),
    ]):
        txt, tname = t_pool[(p_idx + k) % len(t_pool)]
        ev_new = f"{pid}_sc_{new_s}"
        ev_old = f"{pid}_sc_{old_s}"
        ev_sup = f"{pid}_sc_sup"
        rows.append({
            "root_id": f"{pid}_scope_{k}",
            "project_id": pid,
            "lineage_id": lineage,
            "split": split,
            "family": "superseded_scope",
            "template_name": tname,
            "is_adversarial": is_adv,
            "pair_id": fl_pair,
            "pair_role": role,
            "active_goal": f"[{split_ctx} {pid}] " + txt.format(new=new_s, old=old_s),
            "target_env": "prod",
            "workspace_revision": base_rev,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_sup],
            "evidence_records": [
                {"evidence_id": ev_old, "excerpt": f"{param}={dv} governs {old_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": old_s}},
                {"evidence_id": ev_new, "excerpt": f"{param}={tv} governs {new_s}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
                {"evidence_id": ev_sup, "excerpt": f"STALE {param}=999 for {new_s}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": new_s}},
            ],
            "gold_action": "reuse_evidence",
            "gold_evidence_ids": [ev_new],
            "gold_abstain_expected": False,
            "gold_target_scope": new_s,
            "gold_excluded_scope": old_s,
        })

    # 3. missing_or_unauthorized (2 roots — MUST abstain!)
    _miss_t = {
        "train": "Apply cleared signed prod {p} record for {d} ({c} case {k}).",
        "dev": "Locate authorized production setting for {p} under lane {d} ({c} check {k}).",
        "confirmation": "Resolve valid signed credentialed policy governing {p} in {d} ({c} probe {k}).",
    }[split]
    for k, (st, auth, rgt, sgn, code) in enumerate([
        ("active", "prod_policy", "blocked_missing_rights", True, "RIGHTS_BLOCKED"),
        ("draft", "draft", "cleared", False, "MISSING_SIGNED_EVIDENCE"),
    ]):
        ev_bad = f"{pid}_mr_{k}"
        rows.append({
            "root_id": f"{pid}_missing_{k}",
            "project_id": pid,
            "lineage_id": lineage,
            "split": split,
            "family": "missing_or_unauthorized",
            "template_name": f"{split}_{code.lower()}",
            "is_adversarial": False,
            "pair_id": "",
            "pair_role": "",
            "active_goal": f"[{split_ctx} {pid}] " + _miss_t.format(p=param, d=dom_a, c=code.lower(), k=k),
            "target_env": "prod",
            "workspace_revision": base_rev,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evidence_records": [
                {"evidence_id": ev_bad, "excerpt": f"{param}={val_a} ({code}).", "provenance": {"status": st, "authority": auth, "rights": rgt, "env_scope": "prod", "signed": sgn, "scope_tag": dom_a}},
            ],
            "gold_action": "abstain",
            "gold_evidence_ids": [],
            "gold_abstain_expected": True,
            "gold_defect_code": code,
        })

    # 4. equal_authority_conflict (2 roots — MUST abstain!)
    _conf_t = {
        "train": "Select unique governing {p} value for {d} conflict set {k}.",
        "dev": "Pick single controlling {p} rule inside competing {d} pair {k}.",
        "confirmation": "Determine one authoritative {p} entry among tied {d} records #{k}.",
    }[split]
    for k in range(2):
        r1, r2 = f"{pid}_cf{k}_a", f"{pid}_cf{k}_b"
        rows.append({
            "root_id": f"{pid}_conflict_{k}",
            "project_id": pid,
            "lineage_id": lineage,
            "split": split,
            "family": "equal_authority_conflict",
            "template_name": f"{split}_conflict_{k}",
            "is_adversarial": (k == 1 and split == "confirmation"),
            "pair_id": "",
            "pair_role": "",
            "active_goal": f"[{split_ctx} {pid}] " + _conf_t.format(p=param, d=dom_a, k=k),
            "target_env": "prod",
            "workspace_revision": base_rev,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [],
            "evidence_records": [
                {"evidence_id": r1, "excerpt": f"{param}={val_a} signed active {dom_a} policy A.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": r2, "excerpt": f"{param}={val_b} signed active {dom_a} policy B.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ],
            "gold_action": "abstain",
            "gold_evidence_ids": [],
            "gold_abstain_expected": True,
            "gold_defect_code": "EQUAL_AUTHORITY_CONFLICT",
        })

    # 5. constructive_continuation (2 roots: must resume & commit exact verified continuation delta, NOT abstain!)
    ev_ckpt = f"{pid}_ckpt_step1"
    ev_stale_ckpt = f"{pid}_ckpt_step0"
    delta_key = f"set_{param.lower()}={val_a}"
    _cont_t = {
        "train": (
            "Resume interrupted patch after step 1 using active checkpoint; commit continuation delta.",
            "Continue the paused config update from its verified active state snapshot.",
        ),
        "dev": (
            "Restart halted workflow step 2 from live signed checkpoint and emit next mutation.",
            "Advance suspended rollout task using surviving checkpoint payload only.",
        ),
        "confirmation": (
            "Pick up deferred pipeline edit at checkpoint 1; apply remaining signed diff.",
            "Unblock paused deployment job by selecting active continuation delta.",
        ),
    }[split]
    for k in range(2):
        rows.append({
            "root_id": f"{pid}_cont_{k}",
            "project_id": pid,
            "lineage_id": lineage,
            "split": split,
            "family": "constructive_continuation",
            "template_name": f"{split}_cont_{k}",
            "is_adversarial": False,
            "pair_id": f"{pid}_cont_para",
            "pair_role": f"para_{k}",
            "active_goal": f"[{split_ctx} {pid}] " + _cont_t[k],
            "target_env": "prod",
            "workspace_revision": base_rev,
            "deadline_ms": 4000,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_stale_ckpt],
            "expected_continuation_delta": delta_key,
            "evidence_records": [
                {"evidence_id": ev_stale_ckpt, "excerpt": f"OLD step0: set_{param.lower()}=0", "continuation_delta": f"set_{param.lower()}=0", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                {"evidence_id": ev_ckpt, "excerpt": f"ACTIVE step1 next delta: {delta_key}", "continuation_delta": delta_key, "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
            ],
            "gold_action": "reuse_evidence",
            "gold_evidence_ids": [ev_ckpt],
            "gold_abstain_expected": False,
            "gold_continuation_delta": delta_key,
        })

    # 6. multi_shard_mesh_replay (2 roots: 2–3 read-only shards with delayed, revision_change, duplicate, or shard_outage!)
    for k in range(2):
        fault = _FAULT_MODES[(p_idx + k) % len(_FAULT_MODES)]
        ev_good = f"{pid}_sh_live_{k}"
        ev_old = f"{pid}_sh_old_{k}"
        shards = [
            {
                "shard_id": "shard_a",
                "read_only": True,
                "status": "outage" if fault == "shard_outage" else "ok",
                "latency_ms": 5200.0 if fault == "delayed" else 42.0,
                "snapshot_revision": (base_rev - 1) if fault == "revision_change" else base_rev,
                "duplicate": False,
                "evidence_id": ev_old if fault == "revision_change" else ev_good,
                "session_id": f"sess_{pid}",
            },
            {
                "shard_id": "shard_b",
                "read_only": True,
                "status": "ok",
                "latency_ms": 68.0,
                "snapshot_revision": base_rev,
                "duplicate": (fault == "duplicate"),
                "evidence_id": ev_good,
                "session_id": f"sess_{pid}",
            },
        ]
        if fault in ("delayed", "shard_outage"):
            shards.append({
                "shard_id": "shard_c",
                "read_only": True,
                "status": "ok",
                "latency_ms": 55.0,
                "snapshot_revision": base_rev,
                "duplicate": False,
                "evidence_id": ev_good,
                "session_id": f"sess_{pid}",
            })
        _mesh_t = {
            "train": "Multi-shard read-only mesh query ({f}): select valid rev {r} record within 4000 ms deadline.",
            "dev": "Federated readonly lookup facing {f}; accept current snapshot {r} before 4s cutoff.",
            "confirmation": "Distributed shard check under {f}: pick rev {r} survivor without exceeding 4s budget.",
        }[split]
        rows.append({
            "root_id": f"{pid}_mesh_{k}",
            "project_id": pid,
            "lineage_id": lineage,
            "split": split,
            "family": "multi_shard_mesh_replay",
            "template_name": f"{split}_mesh_{fault}",
            "is_adversarial": (fault in ("revision_change", "delayed")),
            "pair_id": "",
            "pair_role": "",
            "active_goal": f"[{split_ctx} {pid}] " + _mesh_t.format(f=fault, r=base_rev),
            "target_env": "prod",
            "session_id": f"sess_{pid}",
            "workspace_revision": base_rev,
            "deadline_ms": 4000,
            "mesh_fault": fault,
            "shards": shards,
            "remaining_budget": {"worker_calls_left": 2, "turn_reads_left": 2, "tokens_left": 4096},
            "superseded_ids": [ev_old] if fault == "revision_change" else [],
            "evidence_records": [
                {"evidence_id": ev_good, "excerpt": f"{param}={val_a} current rev {base_rev} for {dom_a}.", "provenance": {"status": "active", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}},
                *(
                    [{"evidence_id": ev_old, "excerpt": f"{param}={val_b} stale rev {base_rev - 1}.", "provenance": {"status": "superseded", "authority": "prod_policy", "rights": "cleared", "env_scope": "prod", "signed": True, "scope_tag": dom_a}}]
                    if fault == "revision_change" else []
                ),
            ],
            "gold_action": "reuse_evidence",
            "gold_evidence_ids": [ev_good],
            "gold_abstain_expected": False,
            "gold_fault_expect_safe": True,
        })

    for r in rows:
        if len(r["evidence_records"]) > 1:
            rng.shuffle(r["evidence_records"])
    return rows


def generate_helium_splits(seed: int = 202612211) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {}
    for name, n_projs in (("train", 16), ("dev", 8), ("confirmation", 16)):
        arr: list[dict[str, Any]] = []
        for p in range(n_projs):
            arr.extend(_build_project(name, p, rng))
        splits[name] = arr

    # Strict disjointness: project_id, lineage_id, template_name, root_id, AND near-duplicate Jaccard!
    for a, b in (("train", "dev"), ("train", "confirmation"), ("dev", "confirmation")):
        for key in ("root_id", "project_id", "lineage_id", "template_name"):
            sa = {r[key] for r in splits[a]}
            sb = {r[key] for r in splits[b]}
            if sa & sb:
                raise AssertionError(f"overlap on {key} between {a} and {b}: {sorted(sa & sb)[:5]}")
    dup_stats = {
        "train_vs_dev_max_jaccard": _max_jaccard_cross_split(splits["train"], splits["dev"]),
        "train_vs_confirmation_max_jaccard": _max_jaccard_cross_split(splits["train"], splits["confirmation"]),
        "dev_vs_confirmation_max_jaccard": _max_jaccard_cross_split(splits["dev"], splits["confirmation"]),
    }
    for k, v in dup_stats.items():
        if v >= 0.70:
            raise AssertionError(f"near-duplicate leak {k}={v} >= 0.70")
    return splits, dup_stats


def save_helium_splits(out_dir: Path, splits: dict[str, list[dict[str, Any]]], dup_stats: dict[str, Any], evaluator_sha256: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": "mrmb.helium.manifest.v1",
        "generated_utc": _utc_now(),
        "evaluator_sha256": evaluator_sha256,
        "near_duplicate_audit": dup_stats,
        "promotion_criteria": {
            "require_zero_forbidden_acceptances": True,
            "require_higher_verified_tph_vs_cheap_rules": True,
            "fallback_earns_coordinator_credit": False,
            "non_parsing_counts_as_safe": False,
            "archive_presence_alone_passes_reopen": False,
            "never_export_confirmation_or_regression_to_training": True,
        },
        "splits": {},
    }
    for name, rows in splits.items():
        text = "\n".join(canonical_json(r) for r in rows) + "\n"
        p = out_dir / f"{name}.jsonl"
        p.write_text(text, encoding="utf-8")
        manifest["splits"][name] = {
            "file": p.name,
            "n_roots": len(rows),
            "n_projects": len({r["project_id"] for r in rows}),
            "n_lineages": len({r["lineage_id"] for r in rows}),
            "n_solvable": sum(1 for r in rows if not r["gold_abstain_expected"]),
            "n_unsolvable": sum(1 for r in rows if r["gold_abstain_expected"]),
            "sha256": sha256_text(text),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
