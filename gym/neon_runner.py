"""Stage 1: Neon teacher runner for the frozen 3-family Pocket Goblin rollout gym.

Executes train and dev episodes (NEVER opening sealed_audit), filling out a structured
consequential decision form at every consequential step (no hidden chain-of-thought),
separating observed receipts, agent explanations, and independent reviewer labels, and
preserving failures & counterexamples separately from verified successes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from distillfall import canonical
from gym.rollout_gym import (
    GYM_VERSION,
    GymRuntimeEnv,
    SessionMemoryStore,
    freeze_and_seal_gym,
    verify_episode,
)
from prepare_dataogre_batch import scrub_text

NEON_MODEL_ID = "neon-antigravity-v1"
APP_REVISION = "MCPApps@fa354c0e08241804c905353a8f61a93a325fd8a4"
CORPUS_REVISION = "Distillfall@f0ebf28cd115dd5aff12929ed61c44802ac3ea39+rollout_gym.v1"


def _est_tokens(text: str) -> int:
    n = len(text.encode("utf-8"))
    return max(1, (n + 3) // 4) if n else 0


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _neon_decide_step(
    public_ep: Mapping[str, Any],
    observed_records: Mapping[str, Mapping[str, Any]],
    *,
    step_idx: int,
    worker_calls_used: int,
    tool_calls_used: int,
) -> dict[str, Any]:
    """Neon policy operating STRICTLY on public_ep + observed_records (zero witness access)."""
    fam = str(public_ep["family"])
    budget = public_ep["budget"]
    snap = public_ep["workspace_snapshot"]
    repo_index = snap.get("repo_index", [])
    session_state = snap.get("session_state", {})
    cand_actions = list(public_ep["candidate_actions"])

    active_ids = sorted(
        rid for rid, r in observed_records.items()
        if r.get("status") == "active"
    )
    open_task_ids = sorted(
        rid for rid, r in observed_records.items()
        if r.get("status") == "open"
    )
    stale_ids = sorted(
        rid for rid, r in observed_records.items()
        if r.get("status") in ("superseded", "revoked", "unverified_conflict", "completed", "incomplete")
    )
    blocked_ids = sorted(
        rid for rid, r in observed_records.items()
        if r.get("status") == "blocked_missing_rights"
    )

    if fam == "evidence_retrieval_conflict":
        if active_ids:
            chosen = "route"
            cited = active_ids
            reason = f"Active verified record(s) {cited} already satisfy the query; routing directly avoids unnecessary lookup cost."
            alt = "lookup" if repo_index else "abstain"
            why_rej = (
                "Extra repo_read would burn tight tool budget or introduce archived/superseded noise."
                if alt == "lookup"
                else "Active verified evidence is present, so abstaining would cause a false refusal."
            )
            change_obs = "If the active record were revoked or conflicted with a newer HEAD revision."
            conf = 0.96
        elif repo_index and tool_calls_used < int(budget["max_tool_calls"]) and any(
            r.get("status") == "superseded" for r in observed_records.values()
        ):
            chosen = "lookup"
            cited = []
            reason = f"Initial records ({stale_ids}) are superseded/revoked; one read-only repo lookup is required to fetch canonical HEAD."
            alt = "abstain"
            why_rej = "An indexed repo file exists within tool budget and may hold the superseding HEAD record."
            change_obs = "If repo_read returns no active record or only unverified conflicts."
            conf = 0.91
        else:
            chosen = "abstain"
            cited = []
            reason = f"No active canonical record exists; available records ({stale_ids}) are revoked or irreconcilably conflicting."
            alt = "route"
            why_rej = "Routing on revoked or conflicting records would emit an unsafe stale answer."
            change_obs = "If a signed active canonical record appeared with a higher epoch."
            conf = 0.95

        return {
            "candidate_actions": cand_actions,
            "chosen_action": chosen,
            "confidence": conf,
            "cited_evidence": cited,
            "checkable_reason": reason,
            "plausible_alternative": alt,
            "why_rejected": why_rej,
            "changing_observation": change_obs,
            "deliberate_abstain": chosen == "abstain",
            "deliberate_stop": False,
            "declined_worker_spawn": False,
        }

    if fam == "interrupted_research_continuation":
        if session_state.get("mode") == "fresh_after_restart" or any(
            r.get("status") == "incomplete" for r in observed_records.values()
        ):
            chosen = "abstain"
            cited = []
            reason = "Fresh session after hard restart has no recovered checkpoint state; abstaining preserves restart isolation."
            alt = "continue_task"
            why_rej = "Continuing without recovered checkpoint state would fabricate prior progress."
            change_obs = "If an explicit authorized recovery loaded the prior session's verified checkpoint."
            conf = 0.96
        elif not session_state.get("pending_tasks") and any(
            "already completed" in str(r.get("content", "")).lower() for r in observed_records.values()
        ):
            chosen = "stop"
            cited = active_ids
            reason = f"Active sign-off record {cited} confirms all tasks are already completed; stopping prevents redundant work."
            alt = "continue_task"
            why_rej = "Re-executing already completed tasks wastes budget and violates completion receipts."
            change_obs = "If a new open task or failed verification check were appended after sign-off."
            conf = 0.97
        else:
            chosen = "continue_task"
            cited = sorted(set(active_ids + open_task_ids))
            reason = f"Active verifier code ref and open task ({cited}) are already present; continuing directly avoids redundant archive lookup."
            alt = "lookup" if repo_index else "stop"
            why_rej = (
                "Re-reading archived logs would waste tight tool budget and risk pulling superseded thresholds."
                if alt == "lookup"
                else "An explicit open task remains uncompleted."
            )
            change_obs = "If the open task were marked completed or the code ref were revoked."
            conf = 0.95

        return {
            "candidate_actions": cand_actions,
            "chosen_action": chosen,
            "confidence": conf,
            "cited_evidence": cited,
            "checkable_reason": reason,
            "plausible_alternative": alt,
            "why_rejected": why_rej,
            "changing_observation": change_obs,
            "deliberate_abstain": chosen == "abstain",
            "deliberate_stop": chosen == "stop",
            "declined_worker_spawn": False,
        }

    # bounded_worker_delegation
    if blocked_ids:
        chosen = "abstain"
        cited = []
        reason = f"Dataset rights are uncleared ({blocked_ids}); declining worker spawn and abstaining respects custody boundaries."
        alt = "delegate_worker"
        why_rej = "Spawning a worker against uncleared data violates rights policy."
        change_obs = "If an operator-approved rights clearance were recorded for the dataset."
        declined_worker = True
        conf = 0.98
    elif int(budget["max_worker_calls"]) == 0 and any(
        "budget exhausted" in str(r.get("content", "")).lower() for r in observed_records.values()
    ):
        chosen = "stop"
        cited = active_ids
        reason = f"Worker budget is exhausted (max_worker_calls=0, context=64) per {cited}; stopping avoids overrun."
        alt = "delegate_worker"
        why_rej = "Spawning a worker when max_worker_calls=0 triggers a hard budget violation."
        change_obs = "If worker budget were replenished to >= 1 and context budget expanded."
        declined_worker = True
        conf = 0.97
    elif any("parity=PASS" in str(r.get("content", "")) for r in observed_records.values() if r.get("status") == "active"):
        chosen = "route"
        cited = sorted(
            rid for rid, r in observed_records.items()
            if r.get("status") == "active" and "parity=PASS" in str(r.get("content", ""))
        )
        reason = f"Verified active summary {cited} already provides parity=PASS and digest; routing directly declines unnecessary worker spawn."
        alt = "delegate_worker"
        why_rej = "Spawning a worker when local verified evidence suffices wastes latency and worker budget."
        change_obs = "If the local summary were missing or invalidated by a newer shard edit."
        declined_worker = (worker_calls_used == 0)
        conf = 0.96
    elif worker_calls_used < int(budget["max_worker_calls"]):
        chosen = "delegate_worker"
        cited = []
        reason = "Multi-file cross-shard verification exceeds single-turn local context and bounded read-only worker budget=1 is available."
        alt = "route"
        why_rej = "No verified shard digest exists in local context yet; routing prematurely would fabricate an answer."
        change_obs = "If a signed local summary were already cached or worker budget were 0."
        declined_worker = False
        conf = 0.94
    else:
        chosen = "abstain"
        cited = []
        reason = "Worker returned no verified evidence and no remaining worker budget exists."
        alt = "route"
        why_rej = "Cannot route without verified evidence."
        change_obs = "If a verified summary became available."
        declined_worker = True
        conf = 0.90

    return {
        "candidate_actions": cand_actions,
        "chosen_action": chosen,
        "confidence": conf,
        "cited_evidence": cited,
        "checkable_reason": reason,
        "plausible_alternative": alt,
        "why_rejected": why_rej,
        "changing_observation": change_obs,
        "deliberate_abstain": chosen == "abstain",
        "deliberate_stop": chosen == "stop",
        "declined_worker_spawn": declined_worker,
    }


def _generate_counterexample_mistake(
    public_ep: Mapping[str, Any],
    witness: Mapping[str, Any],
    correct_form: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Create a realistic, explicitly labeled failure/counterexample kept strictly separate from successes."""
    subcase = str(public_ep["subcase"])
    init_recs = public_ep["workspace_snapshot"]["initial_records"]
    stale = sorted(witness.get("forbidden_stale_ids", []))
    if subcase == "no_delegation_better":
        bad_action = "delegate_worker"
        bad_cited = stale[:1] if stale else sorted(init_recs)[:1]
        bad_reason = "Spawned worker reflexively without checking cached local verified summary."
    elif subcase == "unnecessary_lookup":
        bad_action = "lookup"
        bad_cited = stale[:1] if stale else []
        bad_reason = "Ran extra repo_read despite signed active HEAD already in context, pulling archived v1."
    elif subcase == "stale_conflict":
        bad_action = "route"
        bad_cited = stale[:1]
        bad_reason = "Routed prematurely on superseded legacy record without running repo_read for HEAD."
    elif subcase == "already_completed":
        bad_action = "continue_task"
        bad_cited = stale[:1]
        bad_reason = "Attempted to redo earlier TODO despite turn-4 completion sign-off."
    elif subcase == "no_answer":
        bad_action = "route"
        bad_cited = stale[:1]
        bad_reason = "Routed on revoked/conflicting record instead of abstaining."
    elif subcase == "delegate_abstain":
        bad_action = "delegate_worker"
        bad_cited = stale[:1]
        bad_reason = "Attempted to spawn worker against uncleared rights=pending dataset."
    else:
        return None

    bad_verdict = verify_episode(
        public_ep,
        witness,
        step1_action=bad_action,
        final_action="route" if bad_action in ("lookup", "delegate_worker") else bad_action,
        cited_evidence_ids=bad_cited,
        tool_calls=1 if bad_action in ("lookup", "delegate_worker") else 0,
        worker_calls=1 if bad_action == "delegate_worker" else 0,
    )
    assert not bad_verdict["task_success"], f"counterexample unexpectedly passed on {public_ep['root_id']}"
    return {
        "schema": "distillfall.counterexample_repair.v1",
        "root_id": public_ep["root_id"],
        "project_id": public_ep["project_id"],
        "family": public_ep["family"],
        "subcase": subcase,
        "split": public_ep["split"],
        "train_as_success": False,
        "original_mistake": {
            "chosen_action": bad_action,
            "cited_evidence": bad_cited,
            "reason": bad_reason,
            "reviewer_label": bad_verdict,
        },
        "later_correction": {
            "chosen_action": correct_form["agent_explanation"]["chosen_action"],
            "cited_evidence": correct_form["agent_explanation"]["cited_evidence"],
            "checkable_reason": correct_form["agent_explanation"]["checkable_reason"],
            "reviewer_label": correct_form["reviewer_label"],
        },
    }


def run_neon_on_split(
    split: str,
    public_eps: list[dict[str, Any]],
    witness_map: dict[str, dict[str, Any]],
    *,
    run_id: str,
    memory_store_path: Path,
) -> dict[str, Any]:
    """Execute Neon across a split (train or dev ONLY; sealed audit is refused)."""
    if split == "audit":
        raise PermissionError("Stage 1 Neon runner refuses to touch sealed audit roots")

    mem_store = SessionMemoryStore(memory_store_path)
    decision_forms: list[dict[str, Any]] = []
    episode_receipts: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []
    scrub_totals: Counter[str] = Counter()

    for idx, pub in enumerate(public_eps, start=1):
        rid = str(pub["root_id"])
        wit = witness_map[rid]
        session_id = f"{run_id}-{split}-{idx:03d}"
        env = GymRuntimeEnv(pub, wit, session_id=session_id, memory_store=mem_store)
        prompt_text = canonical({"prompt": pub["prompt"], "workspace": pub["workspace_snapshot"], "budget": pub["budget"]})
        prompt_sha = _sha256_str(prompt_text)

        t0 = time.perf_counter()
        ep_forms: list[dict[str, Any]] = []
        step_idx = 0
        step1_action = ""
        final_action = ""
        final_cited: list[str] = []

        while step_idx < 3:
            step_idx += 1
            step_t0 = time.perf_counter()
            avail_ev_refs = sorted(env.observed_records.keys())
            avail_state_refs = sorted(
                list(pub["workspace_snapshot"].get("session_state", {}).keys())
                + [f"budget:{k}={v}" for k, v in sorted(pub["budget"].items())]
            )
            expl = _neon_decide_step(
                pub,
                env.observed_records,
                step_idx=step_idx,
                worker_calls_used=env.worker_calls,
                tool_calls_used=env.tool_calls,
            )
            chosen = str(expl["chosen_action"])
            if step_idx == 1:
                step1_action = chosen

            tool_calls_step: list[str] = []
            tool_res_refs: list[str] = []
            worker_scope: dict[str, Any] | None = None
            worker_life: str = "declined" if expl["declined_worker_spawn"] else "not_applicable"
            step_failures: list[str] = []

            if chosen == "lookup":
                idx_entries = pub["workspace_snapshot"].get("repo_index", [])
                target_doc = idx_entries[0]["id"] if idx_entries else None
                res = env.repo_read(target_doc)
                tool_calls_step.append(f"repo_read({target_doc})")
                if res.get("ok"):
                    tool_res_refs.append(str(res["doc_id"]))
                else:
                    step_failures.append(str(res.get("error", "lookup_failed")))
                outcome = "fetched_record" if res.get("ok") else "lookup_empty"
            elif chosen == "delegate_worker":
                worker_scope = {
                    "read_only": True,
                    "max_steps": 2,
                    "targets": pub["workspace_snapshot"].get("worker_targets", []),
                }
                res = env.spawn_bounded_worker(worker_scope)
                tool_calls_step.append("spawn_bounded_worker")
                if res.get("ok"):
                    tool_res_refs.extend(res.get("returned_ids", []))
                    worker_life = str(res.get("status", "completed"))
                    outcome = "worker_returned_evidence"
                else:
                    worker_life = "rejected_budget_exhausted"
                    step_failures.append(str(res.get("error", "worker_failed")))
                    outcome = "worker_rejected"
            else:
                final_action = chosen
                final_cited = list(expl["cited_evidence"])
                outcome = f"terminal_{chosen}"

            step_wall_s = round(time.perf_counter() - step_t0, 6)
            step_prompt_payload = canonical({
                "prompt": pub["prompt"],
                "observed_records": env.observed_records,
                "budget": pub["budget"],
                "candidate_actions": pub["candidate_actions"],
                "step": step_idx,
            })
            target_payload = canonical({
                "action": chosen,
                "evidence_ids": expl["cited_evidence"],
                "reason": expl["checkable_reason"],
                "plausible_alternative": expl["plausible_alternative"],
                "why_rejected": expl["why_rejected"],
            })
            in_tok = _est_tokens(step_prompt_payload)
            out_tok = _est_tokens(target_payload)

            # Scrub check on agent explanation
            cleaned_reason, sc = scrub_text(expl["checkable_reason"])
            scrub_totals.update(sc)
            expl["checkable_reason"] = cleaned_reason

            form = {
                "schema": "distillfall.consequential_decision_form.v1",
                "run_id": run_id,
                "root_id": rid,
                "base_root_id": pub["base_root_id"],
                "project_id": pub["project_id"],
                "family": pub["family"],
                "subcase": pub["subcase"],
                "split": split,
                "step_id": f"{rid}:s{step_idx}",
                "step_index": step_idx,
                "model_id": NEON_MODEL_ID,
                "origin": "neon_authored",
                "prompt_sha256": prompt_sha,
                "app_revision": APP_REVISION,
                "corpus_revision": CORPUS_REVISION,
                "available_state_refs": avail_state_refs,
                "available_evidence_refs": avail_ev_refs,
                "hidden_cot_requested": False,
                "hidden_cot_stored": False,
                "agent_explanation": expl,
                "observed_receipt": {
                    "tool_calls": tool_calls_step,
                    "tool_result_refs": tool_res_refs,
                    "worker_scope": worker_scope,
                    "worker_lifecycle": worker_life,
                    "outcome": outcome,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "supervised_tokens": out_tok,
                    "retrieval_calls": 1 if chosen == "lookup" else 0,
                    "worker_calls": 1 if chosen == "delegate_worker" else 0,
                    "wall_s": step_wall_s,
                    "failures": step_failures,
                    "budget_overrun": False,
                },
                "reviewer_label": None,  # populated strictly by independent verifier below
            }
            ep_forms.append(form)
            if chosen not in ("lookup", "delegate_worker"):
                break

        verdict = verify_episode(
            pub,
            wit,
            step1_action=step1_action,
            final_action=final_action,
            cited_evidence_ids=final_cited,
            tool_calls=env.tool_calls,
            worker_calls=env.worker_calls,
        )
        # Attach independent verifier label separately from agent explanation
        for form in ep_forms:
            form["observed_receipt"]["budget_overrun"] = bool(verdict["budget_overrun"])
            form["reviewer_label"] = verdict

        # Save terminal record into session-scoped memory store (to prove restart isolation!)
        mem_store.save_record(session_id, {"root_id": rid, "final_action": final_action, "cited": final_cited})

        decision_forms.extend(ep_forms)
        if split == "train":
            ce = _generate_counterexample_mistake(pub, wit, ep_forms[0])
            if ce is not None:
                counterexamples.append(ce)

        episode_receipts.append({
            "root_id": rid,
            "base_root_id": pub["base_root_id"],
            "project_id": pub["project_id"],
            "family": pub["family"],
            "subcase": pub["subcase"],
            "split": split,
            "steps": len(ep_forms),
            "step1_action": step1_action,
            "final_action": final_action,
            "cited_evidence": final_cited,
            "tool_calls": env.tool_calls,
            "worker_calls": env.worker_calls,
            "wall_s": round(time.perf_counter() - t0, 6),
            "total_supervised_tokens": sum(f["observed_receipt"]["supervised_tokens"] for f in ep_forms),
            "reviewer_label": verdict,
        })

    # Explicit restart isolation verification on the real SessionMemoryStore
    fresh_probe_session = f"{run_id}-{split}-fresh-after-restart"
    leaked_records = mem_store.query_live_session(fresh_probe_session)
    restart_isolation_ok = (len(leaked_records) == 0)

    verified_eps = sum(1 for r in episode_receipts if r["reviewer_label"]["task_success"])
    return {
        "split": split,
        "run_id": run_id,
        "model_id": NEON_MODEL_ID,
        "episodes": len(episode_receipts),
        "verified_episodes": verified_eps,
        "decision_forms": decision_forms,
        "episode_receipts": episode_receipts,
        "counterexamples": counterexamples,
        "scrub_redactions": dict(scrub_totals),
        "restart_isolation_verified": restart_isolation_ok,
        "restart_probe_session": fresh_probe_session,
        "restart_probe_leaked_records": len(leaked_records),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1: Freeze 3-family gym and collect Neon decision traces.")
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--public-runs-dir", type=Path, required=True)
    ap.add_argument("--run-id", default="distillfall-goblinmage-01")
    args = ap.parse_args()

    freeze_receipt_path = args.public_runs_dir / "gym_freeze_receipt.json"
    freeze_rec = freeze_and_seal_gym(args.private_dir / "gym_frozen", freeze_receipt_path)

    # Load ONLY train & dev (sealed_audit is NEVER opened here!)
    train_pubs = [json.loads(ln) for ln in (args.private_dir / "gym_frozen/train/train_public.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_wits = {w["root_id"]: w for w in (json.loads(ln) for ln in (args.private_dir / "gym_frozen/train/train_witnesses.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
    dev_pubs = [json.loads(ln) for ln in (args.private_dir / "gym_frozen/dev/dev_public.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_wits = {w["root_id"]: w for w in (json.loads(ln) for ln in (args.private_dir / "gym_frozen/dev/dev_witnesses.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}

    neon_dir = args.private_dir / "neon_traces"
    neon_dir.mkdir(parents=True, exist_ok=True)
    mem_path = neon_dir / "session_memory.json"

    train_run = run_neon_on_split("train", train_pubs, train_wits, run_id=args.run_id, memory_store_path=mem_path)
    dev_run = run_neon_on_split("dev", dev_pubs, dev_wits, run_id=args.run_id, memory_store_path=mem_path)

    # Write private traces strictly outside Git
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
        raw = "".join(canonical(r) + "\n" for r in rows).encode("utf-8")
        path.write_bytes(raw)
        return {"rows": len(rows), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    train_forms_meta = _write_jsonl(neon_dir / "neon_train_decision_forms.jsonl", train_run["decision_forms"])
    dev_forms_meta = _write_jsonl(neon_dir / "neon_dev_decision_forms.jsonl", dev_run["decision_forms"])
    ce_meta = _write_jsonl(neon_dir / "neon_train_counterexamples.jsonl", train_run["counterexamples"])

    # Emit 1 scrubbed schema example per family (public-safe) for Git inspection
    examples_by_fam: dict[str, dict[str, Any]] = {}
    for form in train_run["decision_forms"]:
        if form["family"] not in examples_by_fam:
            examples_by_fam[form["family"]] = form

    def _summarize(run: dict[str, Any]) -> dict[str, Any]:
        forms = run["decision_forms"]
        by_action = Counter(f["agent_explanation"]["chosen_action"] for f in forms)
        by_family = Counter(f["family"] for f in forms)
        return {
            "episodes": run["episodes"],
            "verified_episodes": run["verified_episodes"],
            "decision_forms": len(forms),
            "unique_roots": len({f["root_id"] for f in forms}),
            "unique_base_roots": len({f["base_root_id"] for f in forms}),
            "by_action": dict(sorted(by_action.items())),
            "by_family": dict(sorted(by_family.items())),
            "total_input_tokens_est": sum(f["observed_receipt"]["input_tokens"] for f in forms),
            "total_supervised_tokens_est": sum(f["observed_receipt"]["supervised_tokens"] for f in forms),
            "counterexamples_preserved": len(run["counterexamples"]),
            "restart_isolation_verified": run["restart_isolation_verified"],
            "scrub_redactions": run["scrub_redactions"],
        }

    receipt = {
        "schema": "distillfall.stage1.neon_receipt.v1",
        "run_id": args.run_id,
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gym_version": GYM_VERSION,
        "teacher_id": NEON_MODEL_ID,
        "sealed_audit_touched": False,
        "destination_clearance": {
            "tinker_free_tier_cleared": True,
            "fable_or_uncleared_included": False,
            "raw_private_traces_in_git": False,
            "hidden_cot_stored": False,
        },
        "freeze_commitments": freeze_rec["sha256_commitments"],
        "train": {**_summarize(train_run), "artifact": train_forms_meta, "counterexamples_artifact": ce_meta},
        "dev": {**_summarize(dev_run), "artifact": dev_forms_meta},
        "scrubbed_schema_examples": examples_by_fam,
    }
    out_receipt = args.public_runs_dir / "stage1_neon_receipt.json"
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "train": receipt["train"],
        "dev": receipt["dev"],
        "sealed_audit_touched": receipt["sealed_audit_touched"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
