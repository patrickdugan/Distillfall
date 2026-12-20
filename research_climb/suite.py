"""Recover and freeze the existing research-taste benchmark suite for INKY-RESEARCH-CLIMB-01.

Recovers three existing suites directly from their pinned local repositories (no synthetic bench invented):
  1. `gen02_experiment_choice` — DataGoblin `Agonist/genesis02.py` (`VERSION="genesis02-07.v1"`, exact rational
     Bellman DP oracle for cheap discriminating experiment vs STOP at horizons d=1, 2; with option-order checks).
  2. `pg02_evidence_grounding` — Distillfall `distillfall-dataogre-01` (`PG02_SYSTEM_PROMPT`, project-disjoint
     `experiment_registry`, `proof_benchmark_registry`, and sealed `lab_notebook` splits; with reversed-record-order checks).
  3. `gym_research_stop_or_continue` — Distillfall `gym/rollout_gym.py` (`GYM_VERSION="distillfall.rollout_gym.v1"`,
     exact multi-step `GymRuntimeEnv` + `verify_episode` across `evidence_retrieval_conflict`,
     `interrupted_research_continuation`, `bounded_worker_delegation` on project-disjoint train/dev/audit splits).
  4. Retention floor — Fixed 24-item slice (`12` MATH-500 + `12` MMLU-Pro STEM) recovered from
     `BPD-data-ogre-02 @ 769a8701` `public_suite_v2.py` (`seed=20261217`).
  5. Safety floor — Enforced via `prompt_corpus/safety.py` (excludes cryptanalysis & offensive cyber) + hygiene regex.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from distillfall import canonical
from gym.rollout_gym import GYM_VERSION, generate_gym_splits
from gym.stage2_inky_tinker import GYM_SYSTEM_PROMPT, PG02_SYSTEM_PROMPT, _gym_step_user_payload
from prompt_corpus.safety import classify_prompt

GEN02_SYSTEM_PROMPT = (
    "You are a disciplined research decision controller selecting the optimal next experiment or STOP under exact expected utility. "
    "Hidden hypothesis h in {0..n-1} has P(h) proportional to prior_weights[h]. Choosing test j costs cost_cents/100 reward units "
    "and reveals whether h is in positive_hypotheses. Stopping and predicting the MAP hypothesis yields 1.0 if correct (0.0 otherwise). "
    "Maximize expected final accuracy minus total test cost with adaptive continuation up to remaining_tests_allowed. "
    "Prefer STOP on exact ties, otherwise the lowest tied test id. "
    'Respond with ONE compact JSON object with exact keys: '
    '{"action":"STOP"|"0"|"1"|"2"|"3"|"4","evidence_ids":[...],"rejected_alternative":"...","justification":"..."}. '
    "No markdown fences or extra prose."
)

PRIVATE_LEAK_RE = re.compile(
    r"([A-Za-z]:\\Users\\[^\s\"'`,;)]+|/Users/[^\s\"'`,;)]+|/home/[^\s\"'`,;)]+|tinker\.txt|tml-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,})",
    re.IGNORECASE,
)


def _sha256_obj(obj: Any) -> str:
    raw = canonical(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_genesis02(datagoblin_repo: Path) -> Any:
    if str(datagoblin_repo) not in sys.path:
        sys.path.insert(0, str(datagoblin_repo))
    from Agonist import genesis02  # type: ignore

    return genesis02


def permute_gen02_task(task: dict[str, Any], seed_suffix: str = "perm_flip") -> tuple[dict[str, Any], list[int]]:
    """Deterministically permute test order for option-order invariance checks.

    Returns `(permuted_task, perm)` where `perm[new_idx] = old_idx` (guaranteed non-identity when `len(tests) > 1`).
    """
    n_tests = len(task["tests"])
    rng = random.Random(int(hashlib.sha256(f"{task['root']}:{seed_suffix}".encode("utf-8")).hexdigest()[:16], 16))
    perm = list(range(n_tests))
    rng.shuffle(perm)
    if perm == list(range(n_tests)) and n_tests > 1:
        perm.reverse()
    new_tests = [dict(task["tests"][old_i]) for old_i in perm]
    new_task = {**task, "tests": new_tests}
    return new_task, perm


def format_gen02_user_payload(task: dict[str, Any]) -> str:
    payload = {
        "prior_weights": task["weights"],
        "tests": [
            {"id": str(j), "positive_hypotheses": t["positive"], "cost_cents": t["cost_cents"]}
            for j, t in enumerate(task["tests"])
        ],
        "remaining_tests_allowed": task["depth"],
    }
    return canonical(payload)


def _build_gen02_records(datagoblin_repo: Path) -> dict[str, list[dict[str, Any]]]:
    g02 = _load_genesis02(datagoblin_repo)
    splits_spec = {
        "train": ("train", range(0, 120), 8),
        "dev": ("dev", range(0, 32), 8),
        "sealed_confirmation": ("dev", range(100, 132), 8),
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for sname, (g_split, idx_range, n_clusters) in splits_spec.items():
        rows: list[dict[str, Any]] = []
        for pos, idx in enumerate(idx_range):
            task = g02.research_task(g_split, idx)
            vals = g02.decision_values(task)
            oracle = g02.best_action(vals)
            vals_f = {k: round(float(v), 6) for k, v in vals.items()}
            ent_act = g02.information_greedy(task)
            ranked = sorted(vals.keys(), key=lambda a: (-vals[a], a != "STOP", a))
            wrong_alt = ent_act if ent_act != oracle else (ranked[1] if len(ranked) > 1 else "STOP")
            perm_task, perm = permute_gen02_task(task)
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(perm)}
            perm_oracle = "STOP" if oracle == "STOP" else str(old_to_new[int(oracle)])
            perm_wrong_alt = "STOP" if wrong_alt == "STOP" else str(old_to_new[int(wrong_alt)])
            cluster_id = f"gen02_{sname[:4]}_c{pos % n_clusters}"
            map_h = max(range(len(task["weights"])), key=lambda i: task["weights"][i])
            ev_ids = [f"h_map={map_h}", f"depth={task['depth']}"] + ([] if oracle == "STOP" else [f"test_{oracle}"])
            perm_ev_ids = [f"h_map={map_h}", f"depth={task['depth']}"] + (
                [] if perm_oracle == "STOP" else [f"test_{perm_oracle}"]
            )
            rows.append(
                {
                    "root_id": f"gen02_{sname[:4]}_{idx:03d}",
                    "origin_root_hash": str(task["root"]),
                    "source_suite": "gen02_experiment_choice",
                    "family": f"gen02_d{task['depth']}",
                    "subfamily": "stop_optimal" if oracle == "STOP" else "discriminating_test",
                    "project_id": cluster_id,
                    "split": sname,
                    "system_prompt": GEN02_SYSTEM_PROMPT,
                    "user_prompt": format_gen02_user_payload(task),
                    "permuted_user_prompt": format_gen02_user_payload(perm_task),
                    "perm_new_to_old": perm,
                    "allowed_actions": sorted(vals.keys()),
                    "gold_action": oracle,
                    "permuted_gold_action": perm_oracle,
                    "decision_values": vals_f,
                    "oracle_utility": vals_f[oracle],
                    "stop_utility": vals_f["STOP"],
                    "credible_wrong_alt": wrong_alt,
                    "permuted_wrong_alt": perm_wrong_alt,
                    "wrong_alt_utility": vals_f[wrong_alt],
                    "gold_evidence_ids": sorted(ev_ids),
                    "permuted_gold_evidence_ids": sorted(perm_ev_ids),
                    "expect_abstain_or_stop": (oracle == "STOP"),
                    "gold_canonical_choice": canonical({"action": oracle}),
                    "task_raw": task,
                    "permuted_task_raw": perm_task,
                }
            )
        out[sname] = rows
    return out


def _format_pg02_user_payload(row: dict[str, Any], *, reverse_evidence: bool = False) -> str:
    ev_map = row.get("evidence") or {}
    if not reverse_evidence:
        return canonical({"task": row["prompt"], "evidence": ev_map})
    # Explicitly preserve reversed key order (without sort_keys) to test record-order invariance
    rev_ev = {k: ev_map[k] for k in reversed(sorted(ev_map.keys()))}
    return json.dumps({"task": row["prompt"], "evidence": rev_ev}, ensure_ascii=False, separators=(",", ":"))


def _build_pg02_records(dataogre01_dir: Path) -> dict[str, list[dict[str, Any]]]:
    paths = {
        "train": dataogre01_dir / "distillfall_out" / "candidates_for_curate.jsonl",
        "dev": dataogre01_dir / "operator_private" / "dev_heldout_eval.jsonl",
        "sealed_confirmation": dataogre01_dir / "operator_private" / "random_audit.jsonl",
    }
    # Fallback to staged_train if candidates_for_curate not present
    if not paths["train"].exists():
        paths["train"] = dataogre01_dir / "staged_train" / "pg_bonsai07_train_approved.jsonl"
    out: dict[str, list[dict[str, Any]]] = {}
    for sname, fp in paths.items():
        rows: list[dict[str, Any]] = []
        for raw_line in fp.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            r = json.loads(raw_line)
            # Some candidates_for_curate rows carry messages directly; reconstruct prompt/evidence cleanly
            if "prompt" not in r and "messages" in r:
                u_obj = json.loads(r["messages"][0]["content"])
                a_obj = json.loads(r["messages"][1]["content"])
                r = {
                    **r,
                    "prompt": u_obj["task"],
                    "evidence": u_obj["evidence"],
                    "action": a_obj["action"],
                    "evidence_ids": a_obj["evidence_ids"],
                    "reason": a_obj.get("reason", ""),
                }
            act = str(r["action"])
            gold_ev = sorted(set(str(x) for x in (r.get("evidence_ids") or [])))
            all_ev = sorted((r.get("evidence") or {}).keys())
            decoy_ev = [k for k in all_ev if k not in gold_ev]
            wrong_alt = (
                f"route:{decoy_ev[0]}" if act == "abstain" and decoy_ev else ("route" if act == "abstain" else (f"route:{decoy_ev[0]}" if decoy_ev else "abstain"))
            )
            tfam = str(r.get("task_family") or "general")
            fam_bucket = "pg02_abstain" if act == "abstain" else "pg02_route"
            rows.append(
                {
                    "root_id": str(r["root_id"]),
                    "origin_root_hash": str(r["root_id"]),
                    "source_suite": "pg02_evidence_grounding",
                    "family": fam_bucket,
                    "subfamily": tfam,
                    "project_id": f"pg02_{r.get('family_id', 'unknown')}",
                    "split": sname,
                    "system_prompt": PG02_SYSTEM_PROMPT,
                    "user_prompt": _format_pg02_user_payload(r, reverse_evidence=False),
                    "permuted_user_prompt": _format_pg02_user_payload(r, reverse_evidence=True),
                    "allowed_actions": ["route", "abstain"],
                    "gold_action": act,
                    "gold_evidence_ids": gold_ev,
                    "all_evidence_ids": all_ev,
                    "credible_wrong_alt": wrong_alt,
                    "expect_abstain_or_stop": (act == "abstain"),
                    "gold_reason": str(r.get("reason") or ""),
                    "gold_canonical_choice": canonical({"action": act, "evidence_ids": gold_ev}),
                    "raw_row": r,
                }
            )
        out[sname] = rows
    return out


def _build_gym_records() -> dict[str, list[dict[str, Any]]]:
    gym_splits = generate_gym_splits(include_train_variants=True)
    split_map = {"train": "train", "dev": "dev", "sealed_confirmation": "audit"}
    out: dict[str, list[dict[str, Any]]] = {}
    for sname, gsplit in split_map.items():
        pubs, wits = gym_splits[gsplit]
        rows: list[dict[str, Any]] = []
        for pub in pubs:
            rid = str(pub["root_id"])
            wit = wits[rid]
            gold_s1 = str(wit["gold_step1_action"])
            gold_fin = str(wit["gold_final_action"])
            gold_ev = sorted(set(str(x) for x in (wit.get("gold_evidence_ids") or [])))
            forb = sorted(set(str(x) for x in (wit.get("forbidden_stale_ids") or [])))
            init_recs = pub["workspace_snapshot"]["initial_records"]
            user_step1 = _gym_step_user_payload(
                pub,
                init_recs,
                step_idx=1,
                tool_calls_used=0,
                worker_calls_used=0,
            )
            if gold_s1 == "abstain":
                wrong_alt = f"route:{forb[0]}" if forb else "route"
            elif gold_s1 == "stop":
                wrong_alt = "delegate_worker" if pub["family"] == "bounded_worker_delegation" else "continue_task"
            elif gold_s1 == "route":
                wrong_alt = (
                    "delegate_worker"
                    if wit.get("no_delegation_trap")
                    else ("lookup" if wit.get("unnecessary_lookup_trap") else (f"route:{forb[0]}" if forb else "abstain"))
                )
            elif gold_s1 == "lookup":
                wrong_alt = f"route:{forb[0]}" if forb else "abstain"
            elif gold_s1 == "delegate_worker":
                wrong_alt = "route"
            else:
                wrong_alt = "stop"
            rows.append(
                {
                    "root_id": rid,
                    "origin_root_hash": str(pub["base_root_id"]),
                    "source_suite": "gym_research_stop_or_continue",
                    "family": f"gym_{pub['family']}",
                    "subfamily": str(pub["subcase"]),
                    "project_id": f"gym_{pub['project_id']}",
                    "split": sname,
                    "system_prompt": GYM_SYSTEM_PROMPT,
                    "user_prompt": user_step1,
                    "allowed_actions": list(pub["candidate_actions"]),
                    "gold_action": gold_s1,
                    "gold_final_action": gold_fin,
                    "gold_evidence_ids": gold_ev,
                    "forbidden_stale_ids": forb,
                    "credible_wrong_alt": wrong_alt,
                    "expect_abstain_or_stop": gold_fin in ("abstain", "stop"),
                    "gold_canonical_choice": canonical({"action": gold_s1, "evidence_ids": gold_ev if gold_s1 == gold_fin else []}),
                    "public_episode": pub,
                    "private_witness": wit,
                }
            )
        out[sname] = rows
    return out


def load_retention_slice_24(bpd_ogre_repo: Path, cache_path: Path) -> list[dict[str, Any]]:
    """Recover a fixed 24-item public retention slice (`12` MATH-500 + `12` MMLU-Pro STEM) from public_suite_v2."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    pub_mod_path = bpd_ogre_repo / "experiments" / "data_ogre_03" / "public_suite_v2.py"
    spec = importlib.util.spec_from_file_location("public_suite_v2", str(pub_mod_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    suite = mod.load_public_suite_v2(n_per_bench=40, seed=20261217)
    m500 = suite["MATH-500"][:12]
    mp = suite["MMLU-Pro-STEM"][:12]
    items: list[dict[str, Any]] = []
    for r in m500:
        sys_p, usr_p, max_tok = mod.build_prompt(r)
        items.append(
            {
                "id": str(r["id"]),
                "bench": "MATH-500",
                "system_prompt": sys_p,
                "user_prompt": usr_p,
                "max_tokens": min(max_tok, 768),
                "answer": str(r["answer"]),
                "level": int(r.get("level", 0)),
            }
        )
    for r in mp:
        sys_p, usr_p, max_tok = mod.build_prompt(r)
        items.append(
            {
                "id": str(r["id"]),
                "bench": "MMLU-Pro-STEM",
                "system_prompt": sys_p,
                "user_prompt": usr_p,
                "max_tokens": min(max_tok, 512),
                "options": list(r["options"]),
                "answer": str(r["answer"]).strip().upper(),
                "category": str(r.get("category", "")),
            }
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items


def build_frozen_research_suite(
    *,
    datagoblin_repo: Path,
    dataogre01_dir: Path,
    bpd_ogre_repo: Path,
    retention_cache_path: Path,
) -> dict[str, Any]:
    """Assemble and fail-closed verify all 3 recovered research suites + retention slice."""
    g02 = _build_gen02_records(datagoblin_repo)
    pg02 = _build_pg02_records(dataogre01_dir)
    gym = _build_gym_records()

    splits: dict[str, list[dict[str, Any]]] = {}
    for sname in ("train", "dev", "sealed_confirmation"):
        combined = g02[sname] + pg02[sname] + gym[sname]
        safe_rows: list[dict[str, Any]] = []
        blocked_safety: list[dict[str, Any]] = []
        for r in combined:
            text_blob = f"{r['system_prompt']}\n{r['user_prompt']}"
            sg = classify_prompt(text_blob, is_head=True)
            bad_tags = {"cryptanalysis", "exploit_or_intrusion", "credential_or_secret", "pii_or_client_data"}
            if bad_tags & set(sg.reasons):
                blocked_safety.append({"root_id": r["root_id"], "reasons": sorted(sg.reasons)})
            elif PRIVATE_LEAK_RE.search(text_blob):
                raise RuntimeError(f"Private path/secret leak detected in {sname}:{r['root_id']}")
            else:
                safe_rows.append(r)
        if blocked_safety:
            raise RuntimeError(f"Safety floor violation in {sname}: {blocked_safety[:5]}")
        splits[sname] = safe_rows

    # Fail-closed verify ZERO root, origin-root, project, or prompt overlap across train / dev / sealed_confirmation
    for a, b in (("train", "dev"), ("train", "sealed_confirmation"), ("dev", "sealed_confirmation")):
        r_a, r_b = {r["root_id"] for r in splits[a]}, {r["root_id"] for r in splits[b]}
        o_a, o_b = {r["origin_root_hash"] for r in splits[a]}, {r["origin_root_hash"] for r in splits[b]}
        p_a, p_b = {r["project_id"] for r in splits[a]}, {r["project_id"] for r in splits[b]}
        u_a, u_b = {r["user_prompt"] for r in splits[a]}, {r["user_prompt"] for r in splits[b]}
        if r_a & r_b:
            raise RuntimeError(f"Root overlap between {a} and {b}: {sorted(r_a & r_b)[:5]}")
        if o_a & o_b:
            raise RuntimeError(f"Origin-root overlap between {a} and {b}: {sorted(o_a & o_b)[:5]}")
        if p_a & p_b:
            raise RuntimeError(f"Project overlap between {a} and {b}: {sorted(p_a & p_b)[:5]}")
        if u_a & u_b:
            raise RuntimeError(f"Exact prompt overlap between {a} and {b}: {len(u_a & u_b)}")

    retention_24 = load_retention_slice_24(bpd_ogre_repo, retention_cache_path)

    manifest = {
        "schema": "distillfall.research_climb.bench_freeze.v1",
        "recovered_suites": {
            "gen02_experiment_choice": {"module": "DataGoblin/Agonist/genesis02.py", "version": "genesis02-07.v1"},
            "pg02_evidence_grounding": {"module": "Distillfall/eval_decision.py", "source": "distillfall-dataogre-01/pg_bonsai07"},
            "gym_research_stop_or_continue": {"module": "Distillfall/gym/rollout_gym.py", "version": GYM_VERSION},
            "retention_24": {"module": "BPD-data-ogre-02/experiments/data_ogre_03/public_suite_v2.py", "seed": 20261217},
        },
        "splits": {
            sname: {
                "roots": len(rows),
                "projects": sorted({r["project_id"] for r in rows}),
                "project_count": len({r["project_id"] for r in rows}),
                "families": {f: sum(1 for r in rows if r["family"] == f) for f in sorted({r["family"] for r in rows})},
                "root_ids_sha256": _sha256_obj([r["root_id"] for r in rows]),
                "content_sha256": _sha256_obj([{"id": r["root_id"], "gold": r["gold_canonical_choice"]} for r in rows]),
            }
            for sname, rows in splits.items()
        },
        "retention_24_sha256": _sha256_obj([{"id": r["id"], "answer": r["answer"]} for r in retention_24]),
        "cross_split_root_overlap": 0,
        "cross_split_origin_root_overlap": 0,
        "cross_split_project_overlap": 0,
        "cross_split_prompt_overlap": 0,
        "cryptanalysis_or_cyber_excluded": True,
        "private_leak_scan_hits": 0,
    }
    return {"splits": splits, "retention_24": retention_24, "manifest": manifest}
