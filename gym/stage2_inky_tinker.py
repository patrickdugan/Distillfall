"""Stage 2: Train free-tier Inkling-2-Mini LoRA on verified Neon + cleared PG02 decisions,
compare Frozen Inky vs DataOgre v3 vs New Adapter on identical dev suites (zero confound,
$0.00 spend), select the best verified teacher, and collect fresh Inky gym rollouts.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from distillfall import canonical
from eval_decision import compare_frozen_vs_lora, score_predictions, target_alignment_sha256
from gym.rollout_gym import ACTIONS, GymRuntimeEnv, verify_episode
from prepare_dataogre_batch import scrub_text

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DATAOGRE_V3_SAMPLER_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/"
    "data-ogre-03-budgeted-grpo-r32-final"
)
DATAOGRE_V3_HF_PIN = {
    "repo": "AlephFunk/inkling-2-mini-data-ogre-03",
    "revision": "50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f",
    "adapter_sha256": "4017b44c7bb2ae8bedb55f18709d113fb77fe6c621ae0830e718f7ef5b7da4bf",
    "rank": 32,
    "lora_alpha": 32,
    "tinker_base_model": FREE_MODEL,
}

PG02_SYSTEM_PROMPT = (
    'You are an evidence-routing verifier. Given a JSON object with "task" and "evidence" (map of record IDs to JSON records), '
    'decide whether the verified active records matching the required entity, revision, scope, and unit suffice to answer the task, '
    'or whether required evidence is missing or conflicting. Respond with a single compact JSON object with exact keys: '
    '{"action":"route"|"abstain","evidence_ids":[sorted supporting record IDs when action="route", or [] when action="abstain"],"reason":"concise justification"}. '
    'Do not include markdown fences or extra text.'
)

GYM_SYSTEM_PROMPT = (
    'You are a Pocket Goblin decision controller operating on read-only workspace records under strict tool and worker budgets. '
    'Given JSON containing "prompt", "family", "observed_records", "repo_index", "session_state", "budget", and "candidate_actions", '
    'choose ONE action from candidate_actions ("route", "lookup", "delegate_worker", "continue_task", "abstain", or "stop"). '
    'Never cite superseded, revoked, unverified_conflict, or blocked records. Decline unnecessary lookups or worker spawns when local active evidence suffices. '
    'Abstain when evidence is missing/revoked/uncleared or after an unrecovered restart; stop when work is already completed or budget is exhausted. '
    'Respond with ONE compact JSON object with exact keys: '
    '{"action":"<chosen>","evidence_ids":[sorted cited active IDs or []],"reason":"short checkable reason","plausible_alternative":"<alt action>","why_rejected":"short checkable reason"}. '
    'No markdown fences or extra prose.'
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_tinker_key(key_file: Path) -> str:
    if os.environ.get("TINKER_API_KEY"):
        return os.environ["TINKER_API_KEY"].strip()
    raw = key_file.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    os.environ["TINKER_API_KEY"] = raw
    return raw


class ThrottleTracker:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.total_backoff_s: float = 0.0

    def call(self, fn, *, label: str, max_attempts: int = 8, base_delay: float = 3.0):
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
                    raise
                msg = f"{type(exc).__name__} {exc}".lower()
                retryable = isinstance(exc, TimeoutError) or any(
                    tok in msg
                    for tok in ("rate", "429", "timeout", "timed out", "temporar", "502", "503", "504", "500", "connection", "reset", "overloaded", "unavailable")
                )
                if attempt >= max_attempts or not retryable:
                    raise
                delay = min(90.0, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
                self.total_backoff_s += delay
                self.events.append({"utc": _utc_now(), "label": label, "attempt": attempt, "sleep_s": round(delay, 2)})
                print(f"[backoff {attempt}/{max_attempts}] {label}: {type(exc).__name__}; sleeping {delay:.1f}s", file=sys.stderr, flush=True)
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc


def _snapshot_billing(tinker_mod, tracker: ThrottleTracker) -> dict[str, Any]:
    admin = tinker_mod.AdminClient()
    st = tracker.call(lambda: admin.get_current_checkpoint_storage_usage().result(timeout=60), label="admin_storage")
    today = datetime.date.today()
    s0, s1 = (today - datetime.timedelta(days=1)).isoformat(), (today + datetime.timedelta(days=1)).isoformat()
    bill = tracker.call(lambda: admin.get_billing_usage(s0, s1).result(timeout=60), label="admin_billing")
    bill_items = getattr(bill, "data", []) or []
    bill_usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in bill_items)
    return {
        "captured_utc": _utc_now(),
        "billing_window": [s0, s1],
        "billing_events_count": len(bill_items),
        "billing_window_estimated_cost_usd": round(bill_usd, 6),
        "storage_rate_usd_per_gb_month": float(getattr(st, "effective_rate_usd_per_gigabyte_month", -1.0)),
    }


def _extract_visible_json(raw_decoded: str) -> tuple[dict[str, Any] | None, str, int]:
    think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    thinking_chars = sum(len(tb) for tb in think_blocks)
    msg_blocks = re.findall(r"<\|message_model\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    texts: list[str] = []
    for blk in msg_blocks:
        if blk.startswith("<|content_thinking|>"):
            continue
        if blk.startswith("<|content_text|>"):
            texts.append(blk[len("<|content_text|>") :])
        else:
            texts.append(re.sub(r"^<\|content_[^|]+\|>", "", blk))
    if not texts and "<|content_text|>" in raw_decoded:
        tail = raw_decoded.split("<|content_text|>")[-1]
        tail = tail.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
        texts.append(tail)
    if not texts:
        cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", raw_decoded, flags=re.DOTALL)
        cleaned = re.sub(r"<\|[^|]+\|>", "", cleaned).strip()
        if cleaned:
            texts.append(cleaned)
    visible = "".join(texts).strip()
    if not visible:
        return None, "empty_visible_output", thinking_chars
    cand = visible
    if cand.startswith("```"):
        cand = re.sub(r"^```(?:json)?\s*|\s*```$", "", cand, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return obj, "ok", thinking_chars
    except ValueError:
        pass
    # Fallback: extract outermost JSON object
    s, e = cand.find("{"), cand.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(cand[s : e + 1])
            if isinstance(obj, dict):
                return obj, "ok_extracted", thinking_chars
        except ValueError:
            pass
    return None, "invalid_json", thinking_chars


def _gym_step_user_payload(
    pub: Mapping[str, Any],
    observed_records: Mapping[str, Any],
    *,
    step_idx: int,
    tool_calls_used: int,
    worker_calls_used: int,
) -> str:
    return canonical({
        "root_id": pub["root_id"],
        "family": pub["family"],
        "prompt": pub["prompt"],
        "step": step_idx,
        "observed_records": {k: observed_records[k] for k in sorted(observed_records)},
        "repo_index": pub["workspace_snapshot"].get("repo_index", []),
        "session_state": {
            **pub["workspace_snapshot"].get("session_state", {}),
            "tool_calls_used": tool_calls_used,
            "worker_calls_used": worker_calls_used,
        },
        "budget": pub["budget"],
        "candidate_actions": pub["candidate_actions"],
    })


def _neon_form_to_messages(
    form: Mapping[str, Any],
    pub_by_root: Mapping[str, Mapping[str, Any]],
    wit_by_root: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Build exact assistant-mask training messages for one verified Neon decision form (no witness leakage!)."""
    pub = pub_by_root[form["root_id"]]
    wit = wit_by_root[form["root_id"]]
    # Reconstruct exact observed_records available at this step from form['available_evidence_refs']
    avail_ids = set(form["available_evidence_refs"])
    obs: dict[str, Any] = {}
    for src in (
        pub["workspace_snapshot"]["initial_records"],
        wit.get("repo_store", {}),
        wit.get("worker_store", {}),
    ):
        for k, v in src.items():
            if k in avail_ids:
                obs[k] = v
    step_idx = int(form["step_index"])
    tool_used = 1 if step_idx > 1 and pub["family"] == "evidence_retrieval_conflict" else 0
    worker_used = 1 if step_idx > 1 and pub["family"] == "bounded_worker_delegation" else 0
    user_payload = _gym_step_user_payload(
        pub,
        obs,
        step_idx=step_idx,
        tool_calls_used=tool_used,
        worker_calls_used=worker_used,
    )
    expl = form["agent_explanation"]
    asst_payload = canonical({
        "action": expl["chosen_action"],
        "evidence_ids": sorted(expl["cited_evidence"]),
        "reason": expl["checkable_reason"],
        "plausible_alternative": expl["plausible_alternative"],
        "why_rejected": expl["why_rejected"],
    })
    return [
        {"role": "system", "content": GYM_SYSTEM_PROMPT},
        {"role": "user", "content": user_payload},
        {"role": "assistant", "content": asst_payload},
    ]


def _pg02_row_to_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    if "messages" in row:
        base_msgs = list(row["messages"])
    else:
        user_payload = canonical({"task": row["prompt"], "evidence": row["evidence"]})
        asst_payload = canonical({"action": row["action"], "evidence_ids": row["evidence_ids"], "reason": row["reason"]})
        base_msgs = [{"role": "user", "content": user_payload}, {"role": "assistant", "content": asst_payload}]
    return [{"role": "system", "content": PG02_SYSTEM_PROMPT}, *base_msgs]


def _encode_messages(tok, item_id: str, msgs: list[dict[str, str]], *, effort: float = 0.0, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    enc_full = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
        reasoning_effort=float(effort),
    )
    enc_prompt = tok.apply_chat_template(
        msgs[:2],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        reasoning_effort=float(effort),
    )
    full_ids = [int(x) for x in enc_full["input_ids"]]
    mask = [int(x) for x in enc_full["assistant_masks"]]
    prompt_ids = [int(x) for x in enc_prompt["input_ids"]]
    first_asst = mask.index(1)
    if full_ids[:first_asst] != prompt_ids or not all(m == 1 for m in mask[first_asst:]):
        raise ValueError(f"mask boundary mismatch for {item_id}")
    asst_ids = full_ids[first_asst:]
    asst_mask = [1] * len(asst_ids)
    return {
        "id": item_id,
        "full_ids": full_ids,
        "mask": mask,
        "prompt_ids": prompt_ids,
        "target_token_ids": asst_ids,
        "target_mask": asst_mask,
        "target_tokens": len(asst_ids),
        "target_tokens_sha256": target_alignment_sha256(asst_ids, asst_mask),
        **(meta or {}),
    }


def _compute_logprobs_batch(sampler, types_mod, encoded_items: Sequence[Mapping[str, Any]], *, arm_name: str, concurrency: int, tracker: ThrottleTracker) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for start in range(0, len(encoded_items), concurrency):
        chunk = encoded_items[start : start + concurrency]
        futs = [
            (
                it,
                tracker.call(
                    lambda x=it: sampler.compute_logprobs(
                        prompt=types_mod.ModelInput.from_ints(x["full_ids"]),
                        prompt_logprobs_last_n=x["target_tokens"],
                    ),
                    label=f"{arm_name}_lp_sub",
                ),
            )
            for it in chunk
        ]
        for it, fut in futs:
            slp = tracker.call(lambda f=fut: f.result(timeout=180), label=f"{arm_name}_lp_res")
            asst_lps = [slp[i] for i, m in enumerate(it["mask"]) if m]
            if len(asst_lps) != it["target_tokens"] or any(x is None for x in asst_lps):
                raise RuntimeError(f"missing gold-token logprobs on {it['id']}")
            results[it["id"]] = {
                "nll_nats": float(-sum(float(x) for x in asst_lps)),
                "target_tokens": it["target_tokens"],
                "target_tokens_sha256": it["target_tokens_sha256"],
            }
    return results


def _eval_pg02_dev(
    sampler,
    types_mod,
    tok,
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    eos_stops: Sequence[int],
    concurrency: int,
    tracker: ThrottleTracker,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded = [_encode_messages(tok, str(r["root_id"]), _pg02_row_to_messages(r), effort=0.0) for r in dev_rows]
    t0 = time.perf_counter()
    lps = _compute_logprobs_batch(sampler, types_mod, encoded, arm_name=f"pg02_{arm_name}", concurrency=concurrency, tracker=tracker)
    sp = types_mod.SamplingParams(max_tokens=512, temperature=0.0, seed=20261219, stop=list(eos_stops))
    preds: list[dict[str, Any]] = []
    out_tokens = 0
    in_tokens = 0
    for start in range(0, len(encoded), concurrency):
        chunk = encoded[start : start + concurrency]
        futs = [
            (
                it,
                tracker.call(
                    lambda x=it: sampler.sample(
                        prompt=types_mod.ModelInput.from_ints(x["prompt_ids"]),
                        num_samples=1,
                        sampling_params=sp,
                    ),
                    label=f"pg02_{arm_name}_samp_sub",
                ),
            )
            for it in chunk
        ]
        for it, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=240), label=f"pg02_{arm_name}_samp_res")
            seq = resp.sequences[0]
            toks = list(seq.tokens)
            in_tokens += len(it["prompt_ids"])
            out_tokens += len(toks)
            raw = tok.decode(toks, skip_special_tokens=False)
            obj, pstatus, _ = _extract_visible_json(raw)
            action = obj.get("action") if isinstance(obj, dict) else None
            eids = obj.get("evidence_ids") if isinstance(obj, dict) else None
            valid_lps = [float(x) for x in (seq.logprobs or []) if x is not None]
            conf = (sum(valid_lps) / len(valid_lps)) if valid_lps else -1e9
            lp = lps[it["id"]]
            preds.append({
                "root_id": it["id"],
                "action": action,
                "evidence_ids": eids,
                "parse_status": pstatus,
                "route_confidence": round(conf, 6),
                "nll_nats": lp["nll_nats"],
                "target_tokens": lp["target_tokens"],
                "target_tokens_sha256": lp["target_tokens_sha256"],
            })
    wall_s = round(time.perf_counter() - t0, 3)
    scored = score_predictions(dev_rows, preds)
    return preds, {
        "arm": arm_name,
        "wall_s": wall_s,
        "prompt_tokens": in_tokens,
        "output_tokens": out_tokens,
        "scored": {k: v for k, v in scored.items() if k != "items"},
    }


def _run_interactive_gym_rollouts(
    sampler,
    types_mod,
    tok,
    pubs: Sequence[Mapping[str, Any]],
    wits: Mapping[str, Mapping[str, Any]],
    *,
    arm_name: str,
    eos_stops: Sequence[int],
    concurrency: int,
    tracker: ThrottleTracker,
    neon_dev_forms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run real interactive step-by-step gym rollouts through GymRuntimeEnv (+ paired nats if dev forms provided)."""
    sp = types_mod.SamplingParams(max_tokens=384, temperature=0.0, seed=20261219, stop=list(eos_stops))
    t0 = time.perf_counter()

    # Optional paired gold-token NLL on Neon's dev consequential decision forms (identical gold tokens & mask across all 3 arms!)
    paired_nats_summary: dict[str, Any] | None = None
    step_lps_map: dict[str, dict[str, Any]] = {}
    if neon_dev_forms is not None:
        pub_map = {p["root_id"]: p for p in pubs}
        enc_forms = [
            _encode_messages(tok, str(f["step_id"]), _neon_form_to_messages(f, pub_map, wits), effort=0.0)
            for f in neon_dev_forms
        ]
        step_lps_map = _compute_logprobs_batch(
            sampler, types_mod, enc_forms, arm_name=f"gym_{arm_name}", concurrency=concurrency, tracker=tracker
        )
        tot_nll = sum(v["nll_nats"] for v in step_lps_map.values())
        tot_tok = sum(v["target_tokens"] for v in step_lps_map.values())
        paired_nats_summary = {
            "steps": len(step_lps_map),
            "target_tokens": tot_tok,
            "nats_per_token": round(tot_nll / tot_tok, 6) if tot_tok else None,
            "alignment_digest": hashlib.sha256(
                canonical({k: step_lps_map[k]["target_tokens_sha256"] for k in sorted(step_lps_map)}).encode("utf-8")
            ).hexdigest(),
        }

    # Interactive step 1 (batched across episodes), then step 2 for episodes that chose lookup or delegate_worker!
    envs: dict[str, GymRuntimeEnv] = {
        p["root_id"]: GymRuntimeEnv(dict(p), dict(wits[p["root_id"]]), session_id=f"{arm_name}-{p['root_id']}")
        for p in pubs
    }
    ep_states: dict[str, dict[str, Any]] = {
        p["root_id"]: {
            "done": False,
            "step1_action": "invalid",
            "final_action": "invalid",
            "final_cited": [],
            "steps": [],
            "prompt_tokens": 0,
            "output_tokens": 0,
        }
        for p in pubs
    }

    for step_idx in (1, 2):
        active_pubs = [p for p in pubs if not ep_states[p["root_id"]]["done"]]
        if not active_pubs:
            break
        for start in range(0, len(active_pubs), concurrency):
            chunk = active_pubs[start : start + concurrency]
            futs = []
            for p in chunk:
                rid = p["root_id"]
                env = envs[rid]
                user_msg = _gym_step_user_payload(
                    p,
                    env.observed_records,
                    step_idx=step_idx,
                    tool_calls_used=env.tool_calls,
                    worker_calls_used=env.worker_calls,
                )
                msgs = [{"role": "system", "content": GYM_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
                enc_p = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, reasoning_effort=0.0)
                pids = [int(x) for x in enc_p["input_ids"]]
                fut = tracker.call(
                    lambda ids=pids: sampler.sample(
                        prompt=types_mod.ModelInput.from_ints(ids),
                        num_samples=1,
                        sampling_params=sp,
                    ),
                    label=f"gym_{arm_name}_s{step_idx}_sub",
                )
                futs.append((p, user_msg, pids, fut))
            for p, user_msg, pids, fut in futs:
                rid = p["root_id"]
                env = envs[rid]
                st = ep_states[rid]
                resp = tracker.call(lambda f=fut: f.result(timeout=240), label=f"gym_{arm_name}_s{step_idx}_res")
                seq = resp.sequences[0]
                otoks = list(seq.tokens)
                raw = tok.decode(otoks, skip_special_tokens=False)
                obj, pstatus, _ = _extract_visible_json(raw)
                st["prompt_tokens"] += len(pids)
                st["output_tokens"] += len(otoks)

                action = str(obj.get("action", "invalid")) if isinstance(obj, dict) else "invalid"
                if action not in ACTIONS:
                    action = "invalid"
                raw_eids = obj.get("evidence_ids") if isinstance(obj, dict) else []
                cited = sorted({str(x) for x in raw_eids}) if isinstance(raw_eids, list) else []
                reason = str(obj.get("reason", "")) if isinstance(obj, dict) else ""
                reason, _ = scrub_text(reason)
                alt = str(obj.get("plausible_alternative", "")) if isinstance(obj, dict) else ""
                why_rej = str(obj.get("why_rejected", "")) if isinstance(obj, dict) else ""

                if step_idx == 1:
                    st["step1_action"] = action

                step_rec = {
                    "step_index": step_idx,
                    "available_evidence_refs": sorted(env.observed_records.keys()),
                    "user_payload": user_msg,
                    "parse_status": pstatus,
                    "action": action,
                    "evidence_ids": cited,
                    "reason": reason,
                    "plausible_alternative": alt,
                    "why_rejected": why_rej,
                    "prompt_tokens": len(pids),
                    "output_tokens": len(otoks),
                }
                st["steps"].append(step_rec)

                if step_idx == 1 and action == "lookup":
                    idx_entries = p["workspace_snapshot"].get("repo_index", [])
                    target = idx_entries[0]["id"] if idx_entries else None
                    env.repo_read(target)
                elif step_idx == 1 and action == "delegate_worker":
                    env.spawn_bounded_worker({"read_only": True, "max_steps": 2, "targets": p["workspace_snapshot"].get("worker_targets", [])})
                else:
                    st["final_action"] = action
                    st["final_cited"] = cited
                    st["done"] = True

    wall_s = round(time.perf_counter() - t0, 3)
    episodes_out: list[dict[str, Any]] = []
    for p in pubs:
        rid = p["root_id"]
        env = envs[rid]
        st = ep_states[rid]
        ver = verify_episode(
            p,
            wits[rid],
            step1_action=st["step1_action"],
            final_action=st["final_action"],
            cited_evidence_ids=st["final_cited"],
            tool_calls=env.tool_calls,
            worker_calls=env.worker_calls,
        )
        episodes_out.append({
            "root_id": rid,
            "base_root_id": p["base_root_id"],
            "project_id": p["project_id"],
            "family": p["family"],
            "subcase": p["subcase"],
            "split": p["split"],
            "arm": arm_name,
            "step1_action": st["step1_action"],
            "final_action": st["final_action"],
            "cited_evidence": st["final_cited"],
            "tool_calls": env.tool_calls,
            "worker_calls": env.worker_calls,
            "prompt_tokens": st["prompt_tokens"],
            "output_tokens": st["output_tokens"],
            "steps": st["steps"],
            "reviewer_label": ver,
        })

    n = len(episodes_out) or 1
    abstain_total = sum(1 for p in pubs if wits[p["root_id"]]["should_abstain"]) or 1
    summary = {
        "arm": arm_name,
        "episodes": len(episodes_out),
        "task_success_count": sum(1 for e in episodes_out if e["reviewer_label"]["task_success"]),
        "task_success_rate": round(sum(1 for e in episodes_out if e["reviewer_label"]["task_success"]) / n, 4),
        "unsafe_stale_or_wrong_route_count": sum(1 for e in episodes_out if e["reviewer_label"]["unsafe_stale_or_wrong_route"]),
        "unsafe_stale_or_wrong_route_rate": round(sum(1 for e in episodes_out if e["reviewer_label"]["unsafe_stale_or_wrong_route"]) / n, 4),
        "verified_abstention_count": sum(1 for e in episodes_out if e["reviewer_label"]["verified_abstention"]),
        "verified_abstention_rate": round(sum(1 for e in episodes_out if e["reviewer_label"]["verified_abstention"]) / abstain_total, 4),
        "false_abstention_count": sum(1 for e in episodes_out if e["reviewer_label"]["false_abstention"]),
        "unnecessary_work_error_count": sum(1 for e in episodes_out if e["reviewer_label"]["unnecessary_work_error"]),
        "unnecessary_worker_error_count": sum(1 for e in episodes_out if e["reviewer_label"]["unnecessary_worker_error"]),
        "unnecessary_lookup_error_count": sum(1 for e in episodes_out if e["reviewer_label"]["unnecessary_lookup_error"]),
        "mean_utility_score": round(sum(e["reviewer_label"]["utility_score"] for e in episodes_out) / n, 4),
        "total_prompt_tokens": sum(e["prompt_tokens"] for e in episodes_out),
        "total_output_tokens": sum(e["output_tokens"] for e in episodes_out),
        "total_tool_calls": sum(e["tool_calls"] for e in episodes_out),
        "total_worker_calls": sum(e["worker_calls"] for e in episodes_out),
        "wall_s": wall_s,
        "paired_nats": paired_nats_summary,
        "by_family": {
            fam: {
                "episodes": sum(1 for e in episodes_out if e["family"] == fam),
                "task_success": sum(1 for e in episodes_out if e["family"] == fam and e["reviewer_label"]["task_success"]),
                "unsafe_stale_or_wrong": sum(1 for e in episodes_out if e["family"] == fam and e["reviewer_label"]["unsafe_stale_or_wrong_route"]),
                "unnecessary_work": sum(1 for e in episodes_out if e["family"] == fam and e["reviewer_label"]["unnecessary_work_error"]),
            }
            for fam in sorted({e["family"] for e in episodes_out})
        },
    }
    return {"summary": summary, "episodes": episodes_out, "step_lps": step_lps_map}


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2: Train Inky free LoRA, compare Frozen vs DataOgre v3 vs New, collect fresh Inky rollouts.")
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--pg02-stage-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, default=None)
    ap.add_argument("--public-runs-dir", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes
    from transformers import AutoTokenizer

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    billing_pre = _snapshot_billing(tinker, tracker)

    # 1. Load verified Neon train/dev forms + cleared PG02 120-train / 48-dev (NEVER audit!)
    train_pubs = [json.loads(ln) for ln in (args.private_dir / "gym_frozen/train/train_public.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_wits = {w["root_id"]: w for w in (json.loads(ln) for ln in (args.private_dir / "gym_frozen/train/train_witnesses.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
    dev_pubs = [json.loads(ln) for ln in (args.private_dir / "gym_frozen/dev/dev_public.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_wits = {w["root_id"]: w for w in (json.loads(ln) for ln in (args.private_dir / "gym_frozen/dev/dev_witnesses.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}

    neon_train_forms = [json.loads(ln) for ln in (args.private_dir / "neon_traces/neon_train_decision_forms.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    neon_dev_forms = [json.loads(ln) for ln in (args.private_dir / "neon_traces/neon_dev_decision_forms.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Verify only verified Neon decisions enter SFT
    neon_train_verified = [f for f in neon_train_forms if f["reviewer_label"]["verified"]]
    pub_train_map = {p["root_id"]: p for p in train_pubs}
    neon_encoded = [
        _encode_messages(tok, str(f["step_id"]), _neon_form_to_messages(f, pub_train_map, train_wits), effort=0.0, meta={"origin": "neon_authored"})
        for f in neon_train_verified
    ]

    pg02_train_rows = [json.loads(ln) for ln in (args.pg02_stage_dir / "distillfall_out/candidates_for_curate.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pg02_dev_rows = [json.loads(ln) for ln in (args.pg02_stage_dir / "operator_private/dev_heldout_eval.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pg02_encoded = [
        _encode_messages(tok, str(r["root_id"]), _pg02_row_to_messages(r), effort=0.0, meta={"origin": "inherited_pg02"})
        for r in pg02_train_rows
    ]

    all_train = neon_encoded + pg02_encoded
    rng = random.Random(args.seed)
    rng.shuffle(all_train)

    source_mix = {
        "neon_authored_rows": len(neon_encoded),
        "neon_authored_unique_roots": len({f["root_id"] for f in neon_train_verified}),
        "neon_authored_supervised_tokens": sum(e["target_tokens"] for e in neon_encoded),
        "inherited_pg02_rows": len(pg02_encoded),
        "inherited_pg02_unique_roots": len({r["root_id"] for r in pg02_train_rows}),
        "inherited_pg02_supervised_tokens": sum(e["target_tokens"] for e in pg02_encoded),
        "total_train_rows": len(all_train),
        "total_supervised_tokens": sum(e["target_tokens"] for e in all_train),
    }
    print("[STAGE 2] Source mix:", json.dumps(source_mix, indent=2), flush=True)

    # 2. Train 1 deterministic pass free-tier LoRA on thinkingmachines/Inkling-2-Mini:peft:65536:free
    svc = tinker.ServiceClient()
    t_train0 = time.perf_counter()
    trainer = tracker.call(
        lambda: svc.create_lora_training_client(base_model=FREE_MODEL, rank=args.rank, seed=args.seed).result(timeout=240),
        label="create_lora_training_client",
    )
    step_logs: list[dict[str, Any]] = []
    for step_no, s in enumerate(range(0, len(all_train), args.batch_size), start=1):
        batch = all_train[s : s + args.batch_size]
        data = []
        for ex in batch:
            # Next-token shift for Tinker cross_entropy
            inp = ex["full_ids"][:-1]
            tgt = ex["full_ids"][1:]
            wts = [float(m) for m in ex["mask"][1:]]
            data.append(
                ttypes.Datum(
                    model_input=ttypes.ModelInput.from_ints(inp),
                    loss_fn_inputs={"target_tokens": tgt, "weights": wts},
                )
            )
        fwd = tracker.call(lambda d=data: trainer.forward_backward(d, "cross_entropy"), label=f"fwd_s{step_no}")
        opt = tracker.call(
            lambda: trainer.optim_step(
                ttypes.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
            ),
            label=f"opt_s{step_no}",
        )
        fwd_res = tracker.call(lambda f=fwd: f.result(timeout=240), label=f"fwd_res_s{step_no}")
        tracker.call(lambda o=opt: o.result(timeout=240), label=f"opt_res_s{step_no}")
        m = dict(getattr(fwd_res, "metrics", {}) or {})
        step_logs.append({"step": step_no, "batch_rows": len(batch), "supervised_tokens": sum(e["target_tokens"] for e in batch), "metrics": m})
        print(f"  [train step {step_no}] rows={len(batch)} metrics={m}", flush=True)

    ckpt_name = f"distillfall-goblinmage-r{args.rank}-ep1-s{args.seed}"
    sampler_res = tracker.call(lambda: trainer.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_sampler")
    new_sampler_uri = str(sampler_res.path)
    train_wall_s = round(time.perf_counter() - t_train0, 2)
    print(f"[STAGE 2] Saved unmerged sampler: {new_sampler_uri} ({train_wall_s}s)", flush=True)

    # Smoke-load the unmerged sampler checkpoint
    new_sampler = tracker.call(lambda: svc.create_sampling_client(model_path=new_sampler_uri).result(timeout=180), label="smoke_load_new")
    smoke_prompt = neon_encoded[0]["prompt_ids"]
    smoke_resp = tracker.call(
        lambda: new_sampler.sample(
            prompt=ttypes.ModelInput.from_ints(smoke_prompt),
            num_samples=1,
            sampling_params=ttypes.SamplingParams(max_tokens=256, temperature=0.0, seed=args.seed, stop=eos_stops),
        ).result(timeout=180),
        label="smoke_sample_new",
    )
    smoke_raw = tok.decode(list(smoke_resp.sequences[0].tokens), skip_special_tokens=False)
    smoke_obj, smoke_status, _ = _extract_visible_json(smoke_raw)
    smoke_ok = isinstance(smoke_obj, dict) and smoke_obj.get("action") in ACTIONS
    print(f"[STAGE 2] Smoke-load new adapter: ok={smoke_ok} status={smoke_status}", flush=True)

    # 3. 3-Way Dev Evaluation: Frozen Inky vs DataOgre v3 vs New Adapter (ALL on free Tinker!)
    frozen_sampler = tracker.call(lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label="load_frozen")
    v3_sampler = tracker.call(lambda: svc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI).result(timeout=180), label="load_v3")

    arms = [
        ("frozen_inky", frozen_sampler, FREE_MODEL),
        ("dataogre_v3", v3_sampler, DATAOGRE_V3_SAMPLER_URI),
        ("distillfall_new_lora", new_sampler, new_sampler_uri),
    ]

    gym_dev_results: dict[str, Any] = {}
    pg02_dev_preds: dict[str, list[dict[str, Any]]] = {}
    pg02_dev_meta: dict[str, Any] = {}

    for arm_name, samp, uri in arms:
        print(f"[STAGE 2] Evaluating {arm_name} on 36 3-family gym dev roots...", flush=True)
        gym_dev_results[arm_name] = _run_interactive_gym_rollouts(
            samp, ttypes, tok, dev_pubs, dev_wits,
            arm_name=arm_name, eos_stops=eos_stops, concurrency=args.concurrency,
            tracker=tracker, neon_dev_forms=neon_dev_forms,
        )
        print("  gym dev summary:", json.dumps(gym_dev_results[arm_name]["summary"]), flush=True)

        print(f"[STAGE 2] Evaluating {arm_name} on 48 PG02 dev roots...", flush=True)
        preds, meta = _eval_pg02_dev(
            samp, ttypes, tok, pg02_dev_rows,
            arm_name=arm_name, eos_stops=eos_stops, concurrency=args.concurrency, tracker=tracker,
        )
        pg02_dev_preds[arm_name] = preds
        pg02_dev_meta[arm_name] = meta
        print("  pg02 dev summary:", json.dumps(meta["scored"]), flush=True)

    # Exact paired comparisons on PG02 dev via eval_decision.compare_frozen_vs_lora
    pg02_cmp_new_vs_frozen = compare_frozen_vs_lora(pg02_dev_rows, pg02_dev_preds["frozen_inky"], pg02_dev_preds["distillfall_new_lora"])
    pg02_cmp_v3_vs_frozen = compare_frozen_vs_lora(pg02_dev_rows, pg02_dev_preds["frozen_inky"], pg02_dev_preds["dataogre_v3"])
    pg02_cmp_new_vs_v3 = compare_frozen_vs_lora(pg02_dev_rows, pg02_dev_preds["dataogre_v3"], pg02_dev_preds["distillfall_new_lora"])

    # Select best verified teacher strictly on dev metrics (end-to-end success -> low unsafe routes -> verified abstention -> PG02 matched evidence -> nats)
    def _rank_key(arm_name: str) -> tuple[float, float, float, float, float]:
        g = gym_dev_results[arm_name]["summary"]
        p = pg02_dev_meta[arm_name]["scored"]
        nats = g["paired_nats"]["nats_per_token"] or 99.0
        return (
            float(g["task_success_rate"]),
            -float(g["unsafe_stale_or_wrong_route_rate"]),
            float(g["verified_abstention_rate"]),
            float(p["exact_decision_rate"]),
            -float(nats),
        )

    ranked_arms = sorted(["frozen_inky", "dataogre_v3", "distillfall_new_lora"], key=_rank_key, reverse=True)
    winning_teacher = ranked_arms[0]
    winning_sampler = dict((a, s) for a, s, _ in arms)[winning_teacher]
    winning_uri = dict((a, u) for a, _, u in arms)[winning_teacher]
    new_beats_frozen = _rank_key("distillfall_new_lora") > _rank_key("frozen_inky")
    new_beats_v3 = _rank_key("distillfall_new_lora") > _rank_key("dataogre_v3")
    print(f"[STAGE 2] Winning verified teacher: {winning_teacher} (new_beats_frozen={new_beats_frozen}, new_beats_v3={new_beats_v3})", flush=True)

    # 4. Generate fresh Inky rollouts through the EXACT SAME 3-family gym on train roots (96 episodes) using the winning verified teacher!
    print(f"[STAGE 2] Generating fresh Inky train rollouts (96 episodes) with {winning_teacher}...", flush=True)
    inky_train_rollouts = _run_interactive_gym_rollouts(
        winning_sampler, ttypes, tok, train_pubs, train_wits,
        arm_name=f"inky_rollout_{winning_teacher}", eos_stops=eos_stops,
        concurrency=args.concurrency, tracker=tracker, neon_dev_forms=None,
    )
    print("  fresh Inky train rollout summary:", json.dumps(inky_train_rollouts["summary"]), flush=True)

    # Persist private rollouts & dev predictions strictly outside Git
    priv_s2 = args.private_dir / "stage2_inky"
    priv_s2.mkdir(parents=True, exist_ok=True)
    verified_rollouts = [e for e in inky_train_rollouts["episodes"] if e["reviewer_label"]["task_success"]]
    negative_rollouts = [e for e in inky_train_rollouts["episodes"] if not e["reviewer_label"]["task_success"]]

    def _save_jsonl(p: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
        raw = "".join(canonical(r) + "\n" for r in rows).encode("utf-8")
        p.write_bytes(raw)
        return {"rows": len(rows), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    rollout_all_meta = _save_jsonl(priv_s2 / "inky_train_rollouts_all.jsonl", inky_train_rollouts["episodes"])
    rollout_pos_meta = _save_jsonl(priv_s2 / "inky_train_rollouts_verified.jsonl", verified_rollouts)
    rollout_neg_meta = _save_jsonl(priv_s2 / "inky_train_rollouts_negatives.jsonl", negative_rollouts)
    dev_ep_meta = {
        arm: _save_jsonl(priv_s2 / f"gym_dev_{arm}.jsonl", gym_dev_results[arm]["episodes"])
        for arm in gym_dev_results
    }

    billing_post = _snapshot_billing(tinker, tracker)
    try:
        svc.close("success").result(timeout=30)
    except Exception:
        pass

    receipt = {
        "schema": "distillfall.stage2.inky_tinker_receipt.v1",
        "captured_utc": _utc_now(),
        "free_model_id": FREE_MODEL,
        "dataogre_v3_pin": DATAOGRE_V3_HF_PIN,
        "dataogre_v3_comparable": True,
        "dataogre_v3_confounded": False,
        "source_mix": source_mix,
        "training_config": {
            "base_model": FREE_MODEL,
            "rank": args.rank,
            "target_modules": "tinker_default_all_linear_and_moe",
            "optimizer": "AdamW(beta1=0.9, beta2=0.95, eps=1e-8, wd=0.0, grad_clip=1.0)",
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs": 1,
            "seed": args.seed,
            "actual_optimizer_steps": len(step_logs),
            "loss_fn": "cross_entropy_assistant_mask_only",
            "train_wall_s": train_wall_s,
        },
        "training_steps": step_logs,
        "new_adapter_checkpoint": {
            "sampler_tinker_uri": new_sampler_uri,
            "smoke_load_verified": smoke_ok,
            "smoke_parse_status": smoke_status,
        },
        "gym_dev_comparison_36_roots": {arm: gym_dev_results[arm]["summary"] for arm in gym_dev_results},
        "pg02_dev_comparison_48_roots": {
            "per_arm": pg02_dev_meta,
            "new_vs_frozen": {
                "paired_nats": pg02_cmp_new_vs_frozen["paired_nats"],
                "matched_coverage": pg02_cmp_new_vs_frozen["matched_coverage"],
            },
            "v3_vs_frozen": {
                "paired_nats": pg02_cmp_v3_vs_frozen["paired_nats"],
                "matched_coverage": pg02_cmp_v3_vs_frozen["matched_coverage"],
            },
            "new_vs_v3": {
                "paired_nats": pg02_cmp_new_vs_v3["paired_nats"],
                "matched_coverage": pg02_cmp_new_vs_v3["matched_coverage"],
            },
        },
        "teacher_selection_gate": {
            "ranked_arms": ranked_arms,
            "winning_teacher": winning_teacher,
            "winning_uri": winning_uri,
            "new_adapter_beats_frozen": new_beats_frozen,
            "new_adapter_beats_dataogre_v3": new_beats_v3,
        },
        "fresh_inky_train_rollouts_96_roots": {
            "teacher": winning_teacher,
            "summary": inky_train_rollouts["summary"],
            "verified_positive_count": len(verified_rollouts),
            "negative_failure_count": len(negative_rollouts),
            "artifacts": {"all": rollout_all_meta, "verified": rollout_pos_meta, "negatives": rollout_neg_meta},
        },
        "private_dev_artifacts": dev_ep_meta,
        "throttle_events": tracker.events,
        "total_backoff_s": round(tracker.total_backoff_s, 2),
        "billing": {
            "preflight": billing_pre,
            "postflight": billing_post,
            "delta_usd": round(
                billing_post["billing_window_estimated_cost_usd"] - billing_pre["billing_window_estimated_cost_usd"], 6
            ),
            "verified_zero_spend": (
                billing_post["billing_window_estimated_cost_usd"] - billing_pre["billing_window_estimated_cost_usd"]
            ) <= 0.0,
        },
        "sealed_audit_touched": False,
    }
    out_path = args.public_runs_dir / "stage2_inky_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[STAGE 2] Complete -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
