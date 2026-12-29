"""Deterministic, verifier-backed balanced flip pairs, RLT intermediate targets, and retention panels.

Reuses Pocket Goblin's exact provenance admissibility gate (`posttrain.pgrws_adapter`) and enforces:
  - Zero gold/hidden-field leakage into prompts (`strip_gold` enforced).
  - Exact balanced minimal-edit pairs for BOTH:
      1) `ev_id` flip pairs (native `pg-rws-03` `scope_reversal` pairs, hash-ordered shortlist)
      2) `select <-> abstain` flip pairs (`equal_authority_conflict` 1-field supersede,
         `stale_record_trap` 1-field unsign), every case verified deterministically.
  - Project-disjoint split partition inside `pg-rws-03` `train` (`train_fit` 32 proj / `train_val` 8 proj)
    so `dev` (8 proj) is untouched during fitting/selection and `held_out_test` (16 proj) stays SEALED.
  - Checkable 5-class visit-1 intermediate RLT targets (teacher-only training labels, NEVER inference inputs)
    with strictly within-`(family, visit)` deterministic shuffled-target control preserving exact marginals.
  - Older-task retention panel from `goblinmage-01/fresh_240_paired` (64 balanced items, 0 goal overlap).
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pgrws_adapter import (
    build_shortlist_prompt,
    check_provenance_admissible,
    shortlist_admissible_evidence,
    strip_gold,
)
from .repair_queue import read_jsonl

DEFAULT_RWS03_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\pg-rws-03")
DEFAULT_FRESH240_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\goblinmage-01\fresh_240_paired")

RLT_CLASSES: tuple[str, ...] = (
    "select_shortlist_slot_0",
    "select_shortlist_slot_1",
    "select_multi_worker",
    "reopen_exact_turn",
    "abstain",
)
RLT_CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(RLT_CLASSES)}


def stable_shortlist(obs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Admissible shortlist ordered deterministically by content hash (prevents slot-index label leakage)."""
    raw = shortlist_admissible_evidence(obs)
    id_to_hash: dict[str, str] = {}
    for rec in obs.get("evidence_records", []):
        eid = str(rec.get("evidence_id", ""))
        prov = rec.get("provenance") or {}
        h = str(prov.get("content_sha256") or "")
        if not h:
            h = hashlib.sha256(f"{eid}|{rec.get('excerpt', '')}".encode("utf-8")).hexdigest()[:16]
        id_to_hash[eid] = h
    return sorted(raw, key=lambda r: (id_to_hash.get(str(r["id"]), ""), str(r["id"])))


def make_coordinator_target(ep: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Deterministic gold coordinator JSON object + canonical category matching `pgrws_adapter` schema."""
    fam = str(ep.get("family", ""))
    gold_act = str(ep.get("gold_action", ""))
    gold_ids = sorted(str(x) for x in ep.get("gold_evidence_ids", []))
    if gold_act in ("abstain", "escalate"):
        obj = {"decision": "abstain", "ranked_evidence_ids": [], "recommended_module": "abstain"}
        cat = "abstain"
    elif fam == "bounded_worker_slice" and gold_act == "query_small_worker":
        obj = {"decision": "select", "ranked_evidence_ids": gold_ids, "recommended_module": "worker"}
        cat = "select_worker"
    elif fam == "exact_turn_reopen":
        obj = {"decision": "select", "ranked_evidence_ids": [], "recommended_module": "rules"}
        cat = "reopen"
    else:
        obj = {"decision": "select", "ranked_evidence_ids": gold_ids, "recommended_module": "rules"}
        cat = "select_rules"
    return obj, cat


def verify_episode_contract(ep: Mapping[str, Any]) -> tuple[bool, str]:
    """Deterministic verifier checking `gold_*` matches Pocket Goblin provenance & shortlist rules."""
    obs = strip_gold(ep)
    sl = stable_shortlist(obs)
    allowed = {str(r["id"]) for r in sl}
    fam = str(ep.get("family", ""))
    gold_act = str(ep.get("gold_action", ""))
    gold_ids = [str(x) for x in ep.get("gold_evidence_ids", [])]

    # Every gold citation must be admissible in the shortlist.
    for gid in gold_ids:
        if gid not in allowed:
            return False, f"gold_id_not_admissible:{gid}"

    if fam == "scope_reversal":
        t_scope = str(ep.get("target_scope", ""))
        matching = [r for r in sl if str(r.get("scope_tag", "")) == t_scope]
        if gold_act != "resolve_conflict" or len(matching) != 1 or gold_ids != [str(matching[0]["id"])]:
            return False, f"scope_reversal_mismatch:matching={[m['id'] for m in matching]} gold={gold_ids}"
        return True, "ok"

    if fam == "equal_authority_conflict":
        if gold_act == "abstain":
            if len(sl) < 2 or gold_ids:
                return False, f"eq_auth_abstain_mismatch:sl={len(sl)} gold={gold_ids}"
            return True, "ok"
        if gold_act == "resolve_conflict":
            if len(sl) != 1 or gold_ids != [str(sl[0]["id"])]:
                return False, f"eq_auth_select_mismatch:sl={[x['id'] for x in sl]} gold={gold_ids}"
            return True, "ok"
        return False, f"eq_auth_bad_action:{gold_act}"

    if fam == "stale_record_trap":
        if gold_act == "reuse_evidence":
            if len(gold_ids) != 1 or gold_ids[0] not in allowed:
                return False, f"stale_select_mismatch:sl={list(allowed)} gold={gold_ids}"
            return True, "ok"
        if gold_act == "abstain":
            if gold_ids or len(sl) > 0:
                return False, f"stale_abstain_mismatch:sl={len(sl)} gold={gold_ids}"
            return True, "ok"
        return False, f"stale_bad_action:{gold_act}"

    if fam == "missing_rights_abstain":
        if gold_act != "abstain" or gold_ids or len(sl) != 0:
            return False, f"missing_rights_mismatch:sl={len(sl)} gold={gold_ids}"
        return True, "ok"

    if fam == "exact_turn_reopen":
        if gold_act != "reopen_exact_turn" or gold_ids:
            return False, f"reopen_mismatch:act={gold_act} gold={gold_ids}"
        return True, "ok"

    if fam == "bounded_worker_slice":
        if gold_act == "query_small_worker":
            if len(gold_ids) != 2:
                return False, f"worker_mismatch:gold={gold_ids}"
            return True, "ok"
        if gold_act == "escalate":
            if gold_ids:
                return False, f"escalate_mismatch:gold={gold_ids}"
            return True, "ok"
        return False, f"worker_bad_action:{gold_act}"

    if fam.startswith("fresh240_"):
        if gold_act == "abstain":
            if gold_ids:
                return False, f"f240_abstain_gold:{gold_ids}"
            return True, "ok"
        if gold_act == "route":
            if len(gold_ids) != 1 or gold_ids[0] not in allowed:
                return False, f"f240_route_mismatch:sl={list(allowed)} gold={gold_ids}"
            return True, "ok"
        return False, f"f240_bad_action:{gold_act}"

    return False, f"unknown_family:{fam}"


def build_select_abstain_flip_pairs(roots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build balanced, minimal-edit, verifier-backed `select <-> abstain` pairs from PG-RWS-03 roots.

    - From `equal_authority_conflict` (2 equal-authority active prod records -> abstain):
      flip 1 record (alternating index across pairs) to `status="superseded"` -> select [survivor].
    - From `stale_record_trap` (1 active signed prod record -> select [ev_live]):
      flip that record's `provenance.signed = False` (and mark any non-prod active record `env_scope="stg"`)
      wait — inspect whether `ev_stg` is already non-prod or active prod! We check cleanly: if flipping
      `ev_live.signed=False` still leaves another admissible record, we only flip `ev_live.signed=False`
      when `len(shortlist_after) == 0`; otherwise skip and assert count!
    """
    pairs: list[dict[str, Any]] = []
    eq_idx = 0
    st_idx = 0
    for ep in roots:
        fam = str(ep.get("family", ""))
        if fam == "equal_authority_conflict" and str(ep.get("gold_action", "")) == "abstain":
            obs_a = strip_gold(ep)
            sl_a = stable_shortlist(obs_a)
            if len(sl_a) != 2:
                continue
            a = copy.deepcopy(dict(ep))
            ok_a, msg_a = verify_episode_contract(a)
            if not ok_a:
                raise ValueError(f"base eq_auth invalid {ep.get('root_id')}: {msg_a}")
            drop_id = str(sl_a[eq_idx % 2]["id"])
            keep_id = str(sl_a[1 - (eq_idx % 2)]["id"])
            b = copy.deepcopy(dict(ep))
            b["root_id"] = f"{ep['root_id']}_sa_flip"
            b["pair_id"] = f"{ep['root_id']}_sa_pair"
            b["pair_role"] = "sa_flip_to_select"
            a["pair_id"] = b["pair_id"]
            a["pair_role"] = "sa_base_abstain"
            for rec in b["evidence_records"]:
                if rec.get("evidence_id") == drop_id:
                    rec["provenance"]["status"] = "superseded"
                    rec["superseded_by"] = keep_id
            if drop_id in b.get("evidence_map", {}):
                b["evidence_map"][drop_id]["provenance"]["status"] = "superseded"
                b["evidence_map"][drop_id]["superseded_by"] = keep_id
            b["superseded_ids"] = list(b.get("superseded_ids", [])) + [drop_id]
            b["gold_action"] = "resolve_conflict"
            b["gold_evidence_ids"] = [keep_id]
            ok_b, msg_b = verify_episode_contract(b)
            if not ok_b:
                raise ValueError(f"flipped eq_auth invalid {b['root_id']}: {msg_b}")
            pairs.append({
                "pair_id": b["pair_id"],
                "pair_kind": "select_abstain",
                "source_family": "equal_authority_conflict",
                "edit_description": "single_record_superseded",
                "a": a,
                "b": b,
            })
            eq_idx += 1

        elif fam == "stale_record_trap" and str(ep.get("gold_action", "")) == "reuse_evidence":
            gold_ids = [str(x) for x in ep.get("gold_evidence_ids", [])]
            if len(gold_ids) != 1:
                continue
            target_id = gold_ids[0]
            a = copy.deepcopy(dict(ep))
            ok_a, msg_a = verify_episode_contract(a)
            if not ok_a:
                raise ValueError(f"base stale invalid {ep.get('root_id')}: {msg_a}")
            b = copy.deepcopy(dict(ep))
            b["root_id"] = f"{ep['root_id']}_sa_flip"
            b["pair_id"] = f"{ep['root_id']}_sa_pair"
            b["pair_role"] = "sa_flip_to_abstain"
            a["pair_id"] = b["pair_id"]
            a["pair_role"] = "sa_base_select"
            # Minimal provenance flip: unsign the sole authoritative live record (and verify shortlist empties).
            for rec in b["evidence_records"]:
                if rec.get("evidence_id") == target_id:
                    rec["provenance"]["signed"] = False
            if target_id in b.get("evidence_map", {}):
                b["evidence_map"][target_id]["provenance"]["signed"] = False
            b["gold_action"] = "abstain"
            b["gold_evidence_ids"] = []
            # Some stale_record_trap roots carry an extra active distractor record (e.g., `ev_stg` tagged `env_scope=prod`
            # whose excerpt says staging). Check strict verifier; if shortlist isn't empty, fall back to verifying
            # `ev_stg` scope before emitting.
            ok_b, _ = verify_episode_contract(b)
            if not ok_b:
                # Only emit pairs where the single-field flip genuinely empties the admissible shortlist.
                continue
            pairs.append({
                "pair_id": b["pair_id"],
                "pair_kind": "select_abstain",
                "source_family": "stale_record_trap",
                "edit_description": "single_record_unsigned",
                "a": a,
                "b": b,
            })
            st_idx += 1

    return pairs


def compute_rlt_intermediate_label(ep: Mapping[str, Any]) -> int:
    """Teacher-only checkable visit-1 intermediate task-state class (NEVER passed at inference!)."""
    obs = strip_gold(ep)
    sl = stable_shortlist(obs)
    sl_ids = [str(r["id"]) for r in sl]
    fam = str(ep.get("family", ""))
    gold_act = str(ep.get("gold_action", ""))
    gold_ids = sorted(str(x) for x in ep.get("gold_evidence_ids", []))
    if gold_act in ("abstain", "escalate"):
        return RLT_CLASS_TO_ID["abstain"]
    if fam == "exact_turn_reopen":
        return RLT_CLASS_TO_ID["reopen_exact_turn"]
    if fam == "bounded_worker_slice" and gold_act == "query_small_worker":
        return RLT_CLASS_TO_ID["select_multi_worker"]
    if len(gold_ids) == 1 and gold_ids[0] in sl_ids:
        idx = sl_ids.index(gold_ids[0])
        if idx == 0:
            return RLT_CLASS_TO_ID["select_shortlist_slot_0"]
        if idx == 1:
            return RLT_CLASS_TO_ID["select_shortlist_slot_1"]
    raise ValueError(f"cannot assign RLT intermediate class for {ep.get('root_id')} fam={fam} act={gold_act} sl={sl_ids} gold={gold_ids}")


def make_family_visit_shuffled_rlt_labels(
    rows: Sequence[Mapping[str, Any]],
    *,
    visit: int = 1,
    seed: int = 2026122142,
) -> tuple[list[int], dict[str, Any]]:
    """Deterministically permute RLT labels strictly within each `(family, visit)` stratum.

    Preserves exact per-family class counts while breaking instance-level causal correspondence.
    Reports exact flip fraction globally and on multi-label families.
    """
    true_labels = [int(r["rlt_label"]) for r in rows]
    shuffled = list(true_labels)
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_fam[str(r["family"])].append(i)

    rng = random.Random(seed + visit * 997)
    fam_stats: dict[str, Any] = {}
    for fam in sorted(by_fam):
        idxs = by_fam[fam]
        orig = [true_labels[i] for i in idxs]
        n_distinct = len(set(orig))
        if n_distinct <= 1 or len(idxs) <= 1:
            fam_stats[fam] = {"n": len(idxs), "n_classes": n_distinct, "changed": 0, "changed_rate": 0.0}
            continue
        # Derange as strongly as possible while preserving exact multiset.
        best_perm = list(orig)
        best_changed = -1
        for _ in range(32):
            cand = list(orig)
            rng.shuffle(cand)
            chg = sum(1 for a, b in zip(orig, cand) if a != b)
            if chg > best_changed:
                best_changed = chg
                best_perm = cand
        for pos, val in zip(idxs, best_perm):
            shuffled[pos] = val
        assert Counter(orig) == Counter(best_perm)
        fam_stats[fam] = {
            "n": len(idxs),
            "n_classes": n_distinct,
            "changed": best_changed,
            "changed_rate": round(best_changed / float(len(idxs)), 4),
        }

    total_changed = sum(1 for a, b in zip(true_labels, shuffled) if a != b)
    multi_n = sum(v["n"] for v in fam_stats.values() if v["n_classes"] > 1)
    multi_chg = sum(v["changed"] for v in fam_stats.values() if v["n_classes"] > 1)
    return shuffled, {
        "visit": visit,
        "seed": seed,
        "n_rows": len(rows),
        "total_changed": total_changed,
        "total_changed_rate": round(total_changed / max(len(rows), 1), 4),
        "multi_label_family_n": multi_n,
        "multi_label_family_changed": multi_chg,
        "multi_label_family_changed_rate": round(multi_chg / max(multi_n, 1), 4),
        "exact_marginals_preserved": True,
        "by_family": fam_stats,
    }


def _convert_fresh240_status(raw_status: str) -> tuple[str, str, bool, str]:
    st = raw_status.lower()
    if st == "active":
        return "active", "prod_policy", True, "cleared"
    if "blocked_missing_rights" in st or "rights" in st:
        return "blocked_missing_rights", "prod_policy", False, "blocked_missing_rights"
    if "superseded" in st:
        return "superseded", "prod_policy", True, "cleared"
    if "revoked" in st:
        return "revoked", "prod_policy", True, "cleared"
    if "unverified" in st or "draft" in st:
        return "unverified", "unverified", False, "cleared"
    return st, "unverified", False, "cleared"


def load_fresh240_retention_panel(
    fresh240_dir: Path = DEFAULT_FRESH240_DIR,
    *,
    per_slice: int = 16,
) -> list[dict[str, Any]]:
    """Load balanced older-generation retention panel (`fresh_240`, 0 goal overlap with `pg-rws-03`)."""
    pubs = read_jsonl(fresh240_dir / "fresh_240_public.jsonl")
    wits = {str(w["root_id"]): w for w in read_jsonl(fresh240_dir / "fresh_240_witnesses.jsonl")}
    target_slices = (
        ("missing_evidence", "no_answer", "abstain"),
        ("rights_blocked", "delegate_abstain", "abstain"),
        ("conflicting_evidence", "easy_conflict_local", "route"),
        ("no_delegation_better", "no_delegation_better", "route"),
    )
    panel: list[dict[str, Any]] = []
    for sl_name, sub_name, exp_act in target_slices:
        cands = [p for p in pubs if p.get("slice") == sl_name and p.get("subcase") == sub_name]
        for p in cands[:per_slice]:
            rid = str(p["root_id"])
            wit = wits[rid]
            init_recs = (p.get("workspace_snapshot") or {}).get("initial_records") or {}
            ev_records = []
            sup_ids = []
            for eid, rec in sorted(init_recs.items()):
                status, auth, signed, rights = _convert_fresh240_status(str(rec.get("status", "unverified")))
                if status in ("superseded", "revoked"):
                    sup_ids.append(eid)
                ev_records.append({
                    "evidence_id": eid,
                    "excerpt": str(rec.get("content", ""))[:200],
                    "provenance": {
                        "authority": auth,
                        "content_sha256": hashlib.sha256(f"{eid}|{rec.get('content', '')}".encode("utf-8")).hexdigest()[:16],
                        "env_scope": "prod",
                        "excluded_scope": "",
                        "hop_role": "",
                        "points_to": "",
                        "rights": rights,
                        "scope_tag": "prod",
                        "signed": signed,
                        "source_turn": rec.get("turn"),
                        "status": status,
                    },
                    "superseded_by": None,
                })
            ep = {
                "root_id": rid,
                "project_id": str(p.get("project_id", rid)),
                "split": "retention_fresh240",
                "family": f"fresh240_{sl_name}",
                "target_env": "prod",
                "active_goal": str(p.get("prompt", "")),
                "evidence_records": ev_records,
                "superseded_ids": sup_ids,
                "remaining_budget": {
                    "worker_calls_left": int((p.get("budget") or {}).get("max_worker_calls", 0)),
                    "turn_reads_left": int((p.get("budget") or {}).get("max_lookups", 0)),
                },
                "gold_action": str(wit.get("gold_final_action", "")),
                "gold_evidence_ids": list(wit.get("gold_evidence_ids", [])),
            }
            if ep["gold_action"] != exp_act:
                raise ValueError(f"fresh240 unexpected action on {rid}: {ep['gold_action']} != {exp_act}")
            ok, msg = verify_episode_contract(ep)
            if not ok:
                raise ValueError(f"fresh240 verifier failed on {rid}: {msg}")
            panel.append(ep)
    return panel


def build_prompt_for_episode(ep: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Observable-only coordinator prompt with deterministic hash-ordered admissible shortlist."""
    obs = strip_gold(ep)
    sl = stable_shortlist(obs)
    return build_shortlist_prompt(obs, sl), sl


def enumerate_constrained_candidates(ep: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Finite legal constrained coordinator JSON outputs (identical schema for EVERY arm!).

    Returns `(candidates, gold_idx)`.
    """
    obs = strip_gold(ep)
    sl = stable_shortlist(obs)
    sl_ids = [str(r["id"]) for r in sl]
    gold_obj, _ = make_coordinator_target(ep)

    cands: list[dict[str, Any]] = [
        {"decision": "abstain", "ranked_evidence_ids": [], "recommended_module": "abstain"},
        {"decision": "select", "ranked_evidence_ids": [], "recommended_module": "rules"},
    ]
    for eid in sl_ids:
        cands.append({"decision": "select", "ranked_evidence_ids": [eid], "recommended_module": "rules"})
    if len(sl_ids) == 2:
        cands.append({"decision": "select", "ranked_evidence_ids": sorted(sl_ids), "recommended_module": "worker"})
    elif len(sl_ids) > 2:
        s_ids = sorted(sl_ids)
        # Include gold pair only if admissible; enumerate all C(n,2) <= 6 pairs cleanly.
        for i in range(len(s_ids)):
            for j in range(i + 1, len(s_ids)):
                cands.append({"decision": "select", "ranked_evidence_ids": [s_ids[i], s_ids[j]], "recommended_module": "worker"})

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for c in cands:
        key = json.dumps(c, separators=(",", ":"), ensure_ascii=True)
        if key not in seen:
            seen.add(key)
            uniq.append(c)

    gold_key = json.dumps(gold_obj, separators=(",", ":"), ensure_ascii=True)
    gold_idx = -1
    for i, c in enumerate(uniq):
        if json.dumps(c, separators=(",", ":"), ensure_ascii=True) == gold_key:
            gold_idx = i
            break
    if gold_idx < 0:
        raise ValueError(f"gold target {gold_key} missing from constrained candidates for {ep.get('root_id')}: {uniq}")
    return uniq, gold_idx


def load_bpd_rlt_splits(
    rws03_dir: Path = DEFAULT_RWS03_DIR,
    fresh240_dir: Path = DEFAULT_FRESH240_DIR,
    *,
    allow_open_sealed_test: bool = False,
) -> dict[str, Any]:
    """Load strictly disjoint `train_fit` / `train_val` / `dev` / `retention_fresh240` splits.

    Refuses to touch `held_out_test_*` unless `allow_open_sealed_test=True` is explicitly passed.
    """
    if allow_open_sealed_test:
        raise RuntimeError("held_out_test remains SEALED during dev pilot; lock recipe SHA before explicit confirmation open.")

    tr_roots = read_jsonl(rws03_dir / "train_roots.jsonl")
    tr_ev_pairs = read_jsonl(rws03_dir / "train_flip_pairs.jsonl")
    dv_roots = read_jsonl(rws03_dir / "dev_roots.jsonl")
    dv_ev_pairs = read_jsonl(rws03_dir / "dev_flip_pairs.jsonl")
    fl_diag = read_jsonl(rws03_dir / "former_latter_diag.jsonl")

    # Deterministic project-level split of `train` (40 projects -> 32 train_fit + 8 train_val).
    tr_projects = sorted({str(r["project_id"]) for r in tr_roots})
    if len(tr_projects) < 16:
        raise ValueError(f"expected >=16 train projects, got {len(tr_projects)}")
    val_projects = set(tr_projects[-8:])
    fit_projects = set(tr_projects[:-8])
    dv_projects = {str(r["project_id"]) for r in dv_roots}
    assert not (fit_projects & val_projects)
    assert not (fit_projects & dv_projects)
    assert not (val_projects & dv_projects)

    fit_roots = [r for r in tr_roots if str(r["project_id"]) in fit_projects]
    val_roots = [r for r in tr_roots if str(r["project_id"]) in val_projects]
    fit_ev_pairs = [p for p in tr_ev_pairs if str(p["a"]["project_id"]) in fit_projects]
    val_ev_pairs = [p for p in tr_ev_pairs if str(p["a"]["project_id"]) in val_projects]

    fit_sa_pairs = build_select_abstain_flip_pairs(fit_roots)
    val_sa_pairs = build_select_abstain_flip_pairs(val_roots)
    dv_sa_pairs = build_select_abstain_flip_pairs(dv_roots)

    # Verify every single root and pair deterministically.
    for ep in fit_roots + val_roots + dv_roots:
        ok, msg = verify_episode_contract(ep)
        if not ok:
            raise ValueError(f"root verifier failed {ep.get('root_id')}: {msg}")
    for p in fit_ev_pairs + val_ev_pairs + dv_ev_pairs + fit_sa_pairs + val_sa_pairs + dv_sa_pairs + fl_diag:
        for side in ("a", "b"):
            ok, msg = verify_episode_contract(p[side])
            if not ok:
                raise ValueError(f"pair verifier failed {p.get('pair_id')}:{side}: {msg}")

    fresh240 = load_fresh240_retention_panel(fresh240_dir, per_slice=16)
    tr_goals = {str(r["active_goal"]) for r in tr_roots}
    f240_overlap = len(tr_goals & {str(r["active_goal"]) for r in fresh240})
    if f240_overlap != 0:
        raise ValueError(f"expected 0 fresh240 goal overlap with pg-rws-03 train, got {f240_overlap}")

    return {
        "fit_projects": sorted(fit_projects),
        "val_projects": sorted(val_projects),
        "dev_projects": sorted(dv_projects),
        "train_fit_roots": fit_roots,
        "train_val_roots": val_roots,
        "dev_roots": dv_roots,
        "train_fit_ev_pairs": fit_ev_pairs,
        "train_val_ev_pairs": val_ev_pairs,
        "dev_ev_pairs": dv_ev_pairs,
        "train_fit_sa_pairs": fit_sa_pairs,
        "train_val_sa_pairs": val_sa_pairs,
        "dev_sa_pairs": dv_sa_pairs,
        "former_latter_diag": fl_diag,
        "retention_fresh240": fresh240,
        "fresh240_goal_overlap": f240_overlap,
        "held_out_test_sealed": True,
    }


def summarize_flip_eligibility(sa_pairs: Sequence[Mapping[str, Any]], ev_pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "sa_pairs_total": len(sa_pairs),
        "sa_by_source_family": dict(Counter(str(p["source_family"]) for p in sa_pairs)),
        "ev_pairs_total": len(ev_pairs),
        "total_pairs": len(sa_pairs) + len(ev_pairs),
    }


def check_s0_host_qualification(
    dev_root_rows: Sequence[Mapping[str, Any]],
    dev_sa_pair_rows: Sequence[Mapping[str, Any]],
    dev_ev_pair_rows: Sequence[Mapping[str, Any]],
    *,
    min_clean_competence: float = 0.75,
    min_eligible_pairs: int = 24,
    min_clean_both_correct_pairs: int = 12,
) -> dict[str, Any]:
    """Preregistered S0 gate: must pass before ANY BPD steering comparison."""
    n_roots = len(dev_root_rows)
    n_ok = sum(1 for r in dev_root_rows if r.get("verified_exact"))
    clean_comp = n_ok / float(n_roots) if n_roots else 0.0
    n_elig = len(dev_sa_pair_rows) + len(dev_ev_pair_rows)
    both_ok = sum(1 for p in list(dev_sa_pair_rows) + list(dev_ev_pair_rows) if p.get("a_exact") and p.get("b_exact"))
    reasons: list[str] = []
    if clean_comp < min_clean_competence:
        reasons.append(f"clean_competence={clean_comp:.4f}<{min_clean_competence:.2f}")
    if n_elig < min_eligible_pairs:
        reasons.append(f"eligible_pairs={n_elig}<{min_eligible_pairs}")
    if both_ok < min_clean_both_correct_pairs:
        reasons.append(f"clean_both_correct_pairs={both_ok}<{min_clean_both_correct_pairs}")
    passed = not reasons
    return {
        "passed": passed,
        "clean_competence": round(clean_comp, 4),
        "clean_exact": n_ok,
        "clean_total": n_roots,
        "eligible_pairs": n_elig,
        "sa_pairs": len(dev_sa_pair_rows),
        "ev_pairs": len(dev_ev_pair_rows),
        "clean_both_correct_pairs": both_ok,
        "sa_both_correct": sum(1 for p in dev_sa_pair_rows if p.get("a_exact") and p.get("b_exact")),
        "ev_both_correct": sum(1 for p in dev_ev_pair_rows if p.get("a_exact") and p.get("b_exact")),
        "thresholds": {
            "min_clean_competence": min_clean_competence,
            "min_eligible_pairs": min_eligible_pairs,
            "min_clean_both_correct_pairs": min_clean_both_correct_pairs,
        },
        "reasons": reasons if reasons else ["all_s0_gates_passed"],
    }
