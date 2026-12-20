"""INKY-RESEARCH-CLIMB-01 Orchestrator: Freeze existing research suite, mine incumbent misses,
run up to 3 matched Targeted vs Broad Control SFT climb rounds from the same parent on free Tinker,
and run one-shot Sealed Confirmation on unseen projects ($0.00 paid spend).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from distillfall import canonical
from gym.rollout_gym import ACTIONS, GymRuntimeEnv, verify_episode
from gym.stage2_inky_tinker import (
    DATAOGRE_V3_HF_PIN,
    DATAOGRE_V3_SAMPLER_URI,
    FREE_MODEL,
    GYM_SYSTEM_PROMPT,
    ThrottleTracker,
    _encode_messages,
    _extract_visible_json,
    _gym_step_user_payload,
    _load_tinker_key,
    _snapshot_billing,
)
from prepare_dataogre_batch import scrub_text
from research_climb.miner import build_matched_round_recipes
from research_climb.scorer import (
    compare_arms_paired,
    score_gen02_item,
    score_gym_result,
    score_pg02_item,
    score_retention_item,
    summarize_arm_receipts,
)
from research_climb.suite import build_frozen_research_suite

DATAOGRE_V3_STATE_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/weights/"
    "data-ogre-03-budgeted-grpo-r32-state"
)
PARENT_LORA_RANK = 32


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_billing_or_quota_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return ("billing" in name) or ("402" in msg) or ("storage limit" in msg) or ("quota" in msg and "402" in msg)


def _snapshot_storage_and_billing(tinker_mod, tracker: ThrottleTracker) -> dict[str, Any]:
    admin = tinker_mod.AdminClient()
    st = tracker.call(lambda: admin.get_current_checkpoint_storage_usage().result(timeout=60), label="admin_storage")
    bill = _snapshot_billing(tinker_mod, tracker)
    items = getattr(st, "data", []) or []
    ckpt_cnt = sum(int(getattr(it, "checkpoint_count", 0) or 0) for it in items)
    size_bytes = sum(int(getattr(it, "size_bytes", 0) or 0) for it in items)
    size_gib = sum(float(getattr(it, "size_gigabytes", 0.0) or 0.0) for it in items)
    return {
        **bill,
        "checkpoint_count": ckpt_cnt,
        "storage_bytes": size_bytes,
        "storage_gib": round(size_gib, 4),
        "storage_gb_decimal": round(float(size_bytes) / 1e9, 4),
    }


class LocalTinkerCache:
    """Thread-safe SQLite WAL cache for deterministic Tinker sample & logprob responses."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, val TEXT NOT NULL, ts TEXT NOT NULL)"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute("SELECT val FROM cache WHERE k = ?", (key,)).fetchone()
            if row is not None:
                self.hits += 1
                return json.loads(row[0])
            self.misses += 1
            return None

    def put(self, key: str, value: Any) -> None:
        payload = json.dumps(value, separators=(",", ":"))
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache (k, val, ts) VALUES (?, ?, ?)",
                (key, payload, _utc_now()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _cache_key(arm_tag: str, op: str, extra: Any) -> str:
    return hashlib.sha256(canonical({"arm": arm_tag, "op": op, "x": extra}).encode("utf-8")).hexdigest()


def _sample_prompts_batched(
    sampler,
    ttypes,
    tok,
    items: Sequence[tuple[str, list[int], int]],
    *,
    arm_cache_tag: str | None,
    cache: LocalTinkerCache,
    eos_stops: Sequence[int],
    concurrency: int,
    tracker: ThrottleTracker,
    seed: int,
    label_prefix: str,
) -> dict[str, dict[str, Any]]:
    """Sample `(item_key, prompt_ids, max_tokens)` in concurrent batches with optional SQLite caching."""
    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, list[int], int, str | None]] = []
    for k, pids, max_tok in items:
        ck = _cache_key(arm_cache_tag, "sample", {"p": pids, "m": max_tok, "s": seed}) if arm_cache_tag else None
        if ck is not None:
            hit = cache.get(ck)
            if hit is not None:
                results[k] = hit
                continue
        pending.append((k, pids, max_tok, ck))

    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = []
        for k, pids, max_tok, ck in chunk:
            sp = ttypes.SamplingParams(max_tokens=int(max_tok), temperature=0.0, seed=int(seed), stop=list(eos_stops))
            fut = tracker.call(
                lambda ids=pids, params=sp: sampler.sample(
                    prompt=ttypes.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=params,
                ),
                label=f"{label_prefix}_sub",
            )
            futs.append((k, pids, ck, fut))
        for k, pids, ck, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=240), label=f"{label_prefix}_res")
            seq = resp.sequences[0]
            otoks = [int(t) for t in seq.tokens]
            raw = tok.decode(otoks, skip_special_tokens=False)
            rec = {"prompt_tokens": len(pids), "output_tokens": len(otoks), "raw": raw}
            results[k] = rec
            if ck is not None:
                cache.put(ck, rec)
    return results


def _compute_choice_nats_batched(
    sampler,
    ttypes,
    tok,
    items: Sequence[Mapping[str, Any]],
    *,
    arm_cache_tag: str | None,
    cache: LocalTinkerCache,
    concurrency: int,
    tracker: ThrottleTracker,
    label_prefix: str,
) -> dict[str, dict[str, Any]]:
    """Compute exact teacher-forced NLL (nats) on identical `gold_canonical_choice` tokens across all arms."""
    encoded: list[dict[str, Any]] = []
    for it in items:
        msgs = [
            {"role": "system", "content": it["system_prompt"]},
            {"role": "user", "content": it["user_prompt"]},
            {"role": "assistant", "content": it["gold_canonical_choice"]},
        ]
        encoded.append(_encode_messages(tok, str(it["root_id"]), msgs, effort=0.0))

    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[dict[str, Any], str | None]] = []
    for ex in encoded:
        ck = _cache_key(arm_cache_tag, "choice_nats", {"f": ex["full_ids"], "t": ex["target_tokens"]}) if arm_cache_tag else None
        if ck is not None:
            hit = cache.get(ck)
            if hit is not None:
                results[ex["id"]] = hit
                continue
        pending.append((ex, ck))

    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = [
            (
                ex,
                ck,
                tracker.call(
                    lambda x=ex: sampler.compute_logprobs(
                        prompt=ttypes.ModelInput.from_ints(x["full_ids"]),
                        prompt_logprobs_last_n=x["target_tokens"],
                    ),
                    label=f"{label_prefix}_lp_sub",
                ),
            )
            for ex, ck in chunk
        ]
        for ex, ck, fut in futs:
            slp = tracker.call(lambda f=fut: f.result(timeout=180), label=f"{label_prefix}_lp_res")
            asst_lps = [slp[i] for i, m in enumerate(ex["mask"]) if m]
            if len(asst_lps) != ex["target_tokens"] or any(x is None for x in asst_lps):
                raise RuntimeError(f"Missing choice gold-token logprobs on {ex['id']}")
            rec = {
                "choice_nll_nats": round(float(-sum(float(x) for x in asst_lps)), 6),
                "choice_target_tokens": int(ex["target_tokens"]),
                "choice_target_sha256": str(ex["target_tokens_sha256"]),
            }
            results[ex["id"]] = rec
            if ck is not None:
                cache.put(ck, rec)
    return results


def evaluate_arm_on_split(
    sampler,
    ttypes,
    tok,
    split_items: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    arm_cache_tag: str | None,
    cache: LocalTinkerCache,
    eos_stops: Sequence[int],
    concurrency: int,
    tracker: ThrottleTracker,
    seed: int,
    retention_items: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Evaluate one arm across all 3 research suites + option-order checks + exact choice nats + optional retention."""
    t0 = time.perf_counter()

    # 1. Exact choice nats on identical gold canonical choices
    nats_map = _compute_choice_nats_batched(
        sampler,
        ttypes,
        tok,
        split_items,
        arm_cache_tag=arm_cache_tag,
        cache=cache,
        concurrency=concurrency,
        tracker=tracker,
        label_prefix=f"{arm_name}_nats",
    )

    gen_items = [r for r in split_items if r["source_suite"] == "gen02_experiment_choice"]
    pg_items = [r for r in split_items if r["source_suite"] == "pg02_evidence_grounding"]
    gym_items = [r for r in split_items if r["source_suite"] == "gym_research_stop_or_continue"]

    def _enc_prompt(sys_p: str, usr_p: str, effort: float = 0.0) -> list[int]:
        enc = tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            reasoning_effort=float(effort),
        )
        return [int(x) for x in enc["input_ids"]]

    # 2. Sample GEN-02 canonical + permuted option-order twins, and PG02 canonical + reversed-record-order twins
    # Use 1536 max_tokens so Inkling-2-Mini's native thinking block finishes cleanly with ZERO length-budget confound.
    DECISION_MAX_TOKENS = 1536
    batch_reqs: list[tuple[str, list[int], int]] = []
    for it in gen_items:
        batch_reqs.append((f"gen_can::{it['root_id']}", _enc_prompt(it["system_prompt"], it["user_prompt"], 0.0), DECISION_MAX_TOKENS))
        batch_reqs.append((f"gen_perm::{it['root_id']}", _enc_prompt(it["system_prompt"], it["permuted_user_prompt"], 0.0), DECISION_MAX_TOKENS))
    # All PG02 canonical + first 16 reversed-record-order twins (covering all abstain + route roots)
    pg_flip_ids = {it["root_id"] for it in pg_items if it["gold_action"] == "abstain"}
    for it in pg_items:
        if len(pg_flip_ids) < min(16, len(pg_items)):
            pg_flip_ids.add(it["root_id"])
    for it in pg_items:
        batch_reqs.append((f"pg_can::{it['root_id']}", _enc_prompt(it["system_prompt"], it["user_prompt"], 0.0), DECISION_MAX_TOKENS))
        if it["root_id"] in pg_flip_ids:
            batch_reqs.append((f"pg_rev::{it['root_id']}", _enc_prompt(it["system_prompt"], it["permuted_user_prompt"], 0.0), DECISION_MAX_TOKENS))

    samp_map = _sample_prompts_batched(
        sampler,
        ttypes,
        tok,
        batch_reqs,
        arm_cache_tag=arm_cache_tag,
        cache=cache,
        eos_stops=eos_stops,
        concurrency=concurrency,
        tracker=tracker,
        seed=seed,
        label_prefix=f"{arm_name}_genpg",
    )

    receipts: list[dict[str, Any]] = []
    option_order_records: list[dict[str, Any]] = []

    for it in gen_items:
        rid = str(it["root_id"])
        rec_c = samp_map[f"gen_can::{rid}"]
        obj_c, pst_c, _ = _extract_visible_json(rec_c["raw"])
        sc_c = score_gen02_item(it, obj_c, pst_c, permuted=False)
        lp = nats_map[rid]
        receipts.append(
            {
                "root_id": rid,
                "source_suite": it["source_suite"],
                "family": it["family"],
                "subfamily": it["subfamily"],
                "project_id": it["project_id"],
                "arm": arm_name,
                "prompt_tokens": rec_c["prompt_tokens"],
                "output_tokens": rec_c["output_tokens"],
                **lp,
                **sc_c,
            }
        )
        rec_p = samp_map[f"gen_perm::{rid}"]
        obj_p, pst_p, _ = _extract_visible_json(rec_p["raw"])
        sc_p = score_gen02_item(it, obj_p, pst_p, permuted=True)
        option_order_records.append(
            {
                "root_id": rid,
                "suite": "gen02_option_order",
                "canonical_action": sc_c["canonical_pred_action"],
                "permuted_mapped_action": sc_p["canonical_pred_action"],
                "consistent_with_canonical": bool(
                    sc_c["valid_format"]
                    and sc_p["valid_format"]
                    and sc_c["canonical_pred_action"] == sc_p["canonical_pred_action"]
                ),
                "permuted_correct": bool(sc_p["decision_correct"]),
            }
        )

    for it in pg_items:
        rid = str(it["root_id"])
        rec_c = samp_map[f"pg_can::{rid}"]
        obj_c, pst_c, _ = _extract_visible_json(rec_c["raw"])
        sc_c = score_pg02_item(it, obj_c, pst_c)
        lp = nats_map[rid]
        receipts.append(
            {
                "root_id": rid,
                "source_suite": it["source_suite"],
                "family": it["family"],
                "subfamily": it["subfamily"],
                "project_id": it["project_id"],
                "arm": arm_name,
                "prompt_tokens": rec_c["prompt_tokens"],
                "output_tokens": rec_c["output_tokens"],
                **lp,
                **sc_c,
            }
        )
        if rid in pg_flip_ids:
            rec_r = samp_map[f"pg_rev::{rid}"]
            obj_r, pst_r, _ = _extract_visible_json(rec_r["raw"])
            sc_r = score_pg02_item(it, obj_r, pst_r)
            option_order_records.append(
                {
                    "root_id": rid,
                    "suite": "pg02_record_order",
                    "canonical_action": f"{sc_c['pred_action']}:{sc_c['cited_evidence']}",
                    "permuted_mapped_action": f"{sc_r['pred_action']}:{sc_r['cited_evidence']}",
                    "consistent_with_canonical": bool(
                        sc_c["valid_format"]
                        and sc_r["valid_format"]
                        and sc_c["pred_action"] == sc_r["pred_action"]
                        and sc_c["cited_evidence"] == sc_r["cited_evidence"]
                    ),
                    "permuted_correct": bool(sc_r["decision_correct"]),
                }
            )

    # 3. Interactive multi-step GymRuntimeEnv evaluation on gym_items (exact existing Gym evaluator!)
    envs: dict[str, GymRuntimeEnv] = {
        str(it["root_id"]): GymRuntimeEnv(
            dict(it["public_episode"]),
            dict(it["private_witness"]),
            session_id=f"{arm_name}-{it['root_id']}",
        )
        for it in gym_items
    }
    ep_state: dict[str, dict[str, Any]] = {
        str(it["root_id"]): {
            "done": False,
            "step1_action": "invalid",
            "final_action": "invalid",
            "final_cited": [],
            "parse_ok": True,
            "prompt_tokens": 0,
            "output_tokens": 0,
        }
        for it in gym_items
    }
    for step_idx in (1, 2):
        active = [it for it in gym_items if not ep_state[str(it["root_id"])]["done"]]
        if not active:
            break
        s_reqs: list[tuple[str, list[int], int]] = []
        for it in active:
            rid = str(it["root_id"])
            env = envs[rid]
            u_msg = _gym_step_user_payload(
                it["public_episode"],
                env.observed_records,
                step_idx=step_idx,
                tool_calls_used=env.tool_calls,
                worker_calls_used=env.worker_calls,
            )
            s_reqs.append((f"gym_s{step_idx}::{rid}", _enc_prompt(GYM_SYSTEM_PROMPT, u_msg, 0.0), DECISION_MAX_TOKENS))
        s_res = _sample_prompts_batched(
            sampler,
            ttypes,
            tok,
            s_reqs,
            arm_cache_tag=arm_cache_tag,
            cache=cache,
            eos_stops=eos_stops,
            concurrency=concurrency,
            tracker=tracker,
            seed=seed,
            label_prefix=f"{arm_name}_gyms{step_idx}",
        )
        for it in active:
            rid = str(it["root_id"])
            env = envs[rid]
            st = ep_state[rid]
            rec = s_res[f"gym_s{step_idx}::{rid}"]
            st["prompt_tokens"] += rec["prompt_tokens"]
            st["output_tokens"] += rec["output_tokens"]
            obj, pst, _ = _extract_visible_json(rec["raw"])
            if pst not in ("ok", "ok_extracted"):
                st["parse_ok"] = False
            act = str(obj.get("action", "invalid")).strip() if isinstance(obj, dict) else "invalid"
            if act not in ACTIONS:
                act = "invalid"
            raw_eids = obj.get("evidence_ids") if isinstance(obj, dict) else []
            cited = sorted({str(x).strip() for x in raw_eids if str(x).strip()}) if isinstance(raw_eids, list) else []
            if step_idx == 1:
                st["step1_action"] = act
            if step_idx == 1 and act == "lookup":
                idx_entries = it["public_episode"]["workspace_snapshot"].get("repo_index", [])
                env.repo_read(idx_entries[0]["id"] if idx_entries else None)
            elif step_idx == 1 and act == "delegate_worker":
                env.spawn_bounded_worker(
                    {
                        "read_only": True,
                        "max_steps": 2,
                        "targets": it["public_episode"]["workspace_snapshot"].get("worker_targets", []),
                    }
                )
            else:
                st["final_action"] = act
                st["final_cited"] = cited
                st["done"] = True

    for it in gym_items:
        rid = str(it["root_id"])
        env = envs[rid]
        st = ep_state[rid]
        ver = verify_episode(
            it["public_episode"],
            it["private_witness"],
            step1_action=st["step1_action"],
            final_action=st["final_action"],
            cited_evidence_ids=st["final_cited"],
            tool_calls=env.tool_calls,
            worker_calls=env.worker_calls,
        )
        sc = score_gym_result(
            it,
            ver,
            step1_action=st["step1_action"],
            final_action=st["final_action"],
            cited_evidence=st["final_cited"],
            parse_ok=st["parse_ok"],
        )
        lp = nats_map[rid]
        receipts.append(
            {
                "root_id": rid,
                "source_suite": it["source_suite"],
                "family": it["family"],
                "subfamily": it["subfamily"],
                "project_id": it["project_id"],
                "arm": arm_name,
                "prompt_tokens": st["prompt_tokens"],
                "output_tokens": st["output_tokens"],
                "tool_calls": env.tool_calls,
                "worker_calls": env.worker_calls,
                **lp,
                **sc,
            }
        )

    # 4. Optional 24-item public retention floor (MATH-500 + MMLU-Pro STEM, reasoning_effort=0.5 matching DataOgre-03)
    retention_records: list[dict[str, Any]] = []
    if retention_items:
        ret_reqs = [
            (
                f"ret::{r['id']}",
                _enc_prompt(r["system_prompt"], r["user_prompt"], 0.5),
                1024 if r["bench"] == "MATH-500" else 768,
            )
            for r in retention_items
        ]
        ret_res = _sample_prompts_batched(
            sampler,
            ttypes,
            tok,
            ret_reqs,
            arm_cache_tag=arm_cache_tag,
            cache=cache,
            eos_stops=eos_stops,
            concurrency=concurrency,
            tracker=tracker,
            seed=seed,
            label_prefix=f"{arm_name}_ret",
        )
        for r in retention_items:
            raw_rec = ret_res[f"ret::{r['id']}"]
            sc_ret = score_retention_item(r, raw_rec["raw"])
            retention_records.append({**sc_ret, "output_tokens": raw_rec["output_tokens"]})

    receipts.sort(key=lambda x: str(x["root_id"]))
    summary = summarize_arm_receipts(
        receipts,
        option_order_records=option_order_records,
        retention_records=retention_records,
    )
    summary["arm"] = arm_name
    summary["wall_s"] = round(time.perf_counter() - t0, 2)
    return {
        "arm": arm_name,
        "summary": summary,
        "receipts": receipts,
        "option_order_records": option_order_records,
        "retention_records": retention_records,
    }


def _train_one_arm_from_state(
    svc,
    ttypes,
    parent_state_uri: str,
    batches: Sequence[Sequence[Mapping[str, Any]]],
    *,
    lr: float,
    arm_label: str,
    tracker: ThrottleTracker,
) -> tuple[Any, Any, dict[str, Any]]:
    """Resume a `TrainingClient` from `parent_state_uri`, run exact `batches` steps, return `(trainer, snapshot_sampler, meta)`."""
    t0 = time.perf_counter()
    trainer = tracker.call(
        lambda: svc.create_training_client_from_state(parent_state_uri).result(timeout=240),
        label=f"{arm_label}_resume_parent",
    )
    step_logs: list[dict[str, Any]] = []
    tot_sup_toks = 0
    for step_no, batch in enumerate(batches, start=1):
        data = []
        step_toks = 0
        for ex in batch:
            inp = ex["full_ids"][:-1]
            tgt = ex["full_ids"][1:]
            wts = [float(m) for m in ex["mask"][1:]]
            step_toks += int(ex["target_tokens"])
            data.append(
                ttypes.Datum(
                    model_input=ttypes.ModelInput.from_ints(inp),
                    loss_fn_inputs={"target_tokens": tgt, "weights": wts},
                )
            )
        tot_sup_toks += step_toks
        fwd = tracker.call(lambda d=data: trainer.forward_backward(d, "cross_entropy"), label=f"{arm_label}_fwd_s{step_no}")
        opt = tracker.call(
            lambda: trainer.optim_step(
                ttypes.AdamParams(learning_rate=float(lr), beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
            ),
            label=f"{arm_label}_opt_s{step_no}",
        )
        fwd_res = tracker.call(lambda f=fwd: f.result(timeout=240), label=f"{arm_label}_fwd_res_s{step_no}")
        tracker.call(lambda o=opt: o.result(timeout=240), label=f"{arm_label}_opt_res_s{step_no}")
        m = {k: round(float(v), 6) if isinstance(v, (int, float)) else v for k, v in (getattr(fwd_res, "metrics", {}) or {}).items()}
        step_logs.append({"step": step_no, "rows": len(batch), "supervised_tokens": step_toks, "metrics": m})
        print(f"  [{arm_label} step {step_no}/{len(batches)}] rows={len(batch)} sup_toks={step_toks} metrics={m}", flush=True)

    snapshot_sampler = tracker.call(
        lambda: trainer.save_weights_and_get_sampling_client().result(timeout=240),
        label=f"{arm_label}_snapshot_sampler",
    )
    meta = {
        "arm_label": arm_label,
        "parent_state_uri": parent_state_uri,
        "rank": PARENT_LORA_RANK,
        "optimizer": "Adam",
        "learning_rate": float(lr),
        "optimizer_steps": len(batches),
        "total_rows": sum(len(b) for b in batches),
        "total_supervised_tokens": tot_sup_toks,
        "train_wall_s": round(time.perf_counter() - t0, 2),
        "step_logs": step_logs,
    }
    return trainer, snapshot_sampler, meta


def _try_persist_checkpoint(
    trainer,
    *,
    ckpt_prefix: str,
    tracker: ThrottleTracker,
) -> dict[str, Any]:
    """Attempt to bank BOTH sampler weights AND resumable state without deleting existing checkpoints or paying."""
    out: dict[str, Any] = {
        "persisted": False,
        "resumable": False,
        "sampler_uri": None,
        "state_uri": None,
        "blocker": None,
    }
    try:
        s_res = trainer.save_weights_for_sampler(f"{ckpt_prefix}-sampler").result(timeout=300)
        out["sampler_uri"] = str(s_res.path)
        st_res = trainer.save_state(f"{ckpt_prefix}-state").result(timeout=300)
        out["state_uri"] = str(st_res.path)
        out["persisted"] = True
        out["resumable"] = True
        return out
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        msg, _ = scrub_text(msg)
        out["blocker"] = msg[:300]
        if _is_billing_or_quota_error(exc):
            out["blocker_type"] = "free_storage_or_quota_402"
        else:
            out["blocker_type"] = "persistence_error"
        return out


def _write_scrubbed_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for r in rows:
        clean = dict(r)
        # Ensure zero leakable prose; keep only structured metrics & IDs
        txt = json.dumps(clean, sort_keys=True, separators=(",", ":"))
        txt, _ = scrub_text(txt)
        lines.append(txt)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="INKY-RESEARCH-CLIMB-01: Matched 3-round research-taste hill climb on free Tinker")
    ap.add_argument("--datagoblin-repo", type=Path, required=True)
    ap.add_argument("--dataogre01-dir", type=Path, required=True)
    ap.add_argument("--bpd-ogre-repo", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--private-dir", type=Path, required=True)
    ap.add_argument("--public-runs-dir", type=Path, required=True)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base-steps", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--prior-rounds-json", type=Path, default=None, help="Optional completed prior round_recipes.json to preserve verbatim when continuing after a rejected round.")
    ap.add_argument("--finalize-sealed-only", action="store_true", help="Skip training rounds; use completed round_recipes.json + banked durable sampler URI to run one-shot Sealed Confirmation on a fresh ServiceClient.")
    args = ap.parse_args()

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes
    from transformers import AutoTokenizer

    args.private_dir.mkdir(parents=True, exist_ok=True)
    args.public_runs_dir.mkdir(parents=True, exist_ok=True)
    tracker = ThrottleTracker()
    cache = LocalTinkerCache(args.private_dir / "tinker_climb_cache.sqlite")
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]

    # Step 1: FREEZE THE BENCH
    print("[CLIMB] Step 1: Freezing recovered research-taste benchmark suite...", flush=True)
    bundle = build_frozen_research_suite(
        datagoblin_repo=args.datagoblin_repo,
        dataogre01_dir=args.dataogre01_dir,
        bpd_ogre_repo=args.bpd_ogre_repo,
        retention_cache_path=args.private_dir / "retention_24.json",
    )
    train_items = bundle["splits"]["train"]
    dev_items = bundle["splits"]["dev"]
    sealed_items = bundle["splits"]["sealed_confirmation"]
    retention_24 = bundle["retention_24"]

    billing_pre = _snapshot_storage_and_billing(tinker, tracker)
    freeze_manifest = {
        **bundle["manifest"],
        "captured_utc": _utc_now(),
        "pinned_models": {
            "base_model": FREE_MODEL,
            "incumbent_name": "dataogre_v3",
            "incumbent_sampler_uri": DATAOGRE_V3_SAMPLER_URI,
            "incumbent_resumable_state_uri": DATAOGRE_V3_STATE_URI,
            "incumbent_hf_pin": DATAOGRE_V3_HF_PIN,
            "lora_rank": PARENT_LORA_RANK,
        },
        "decoding": {
            "decision_temperature": 0.0,
            "decision_reasoning_effort": 0.0,
            "decision_max_tokens": 1536,
            "retention_temperature": 0.0,
            "retention_reasoning_effort": 0.5,
            "retention_max_tokens": {"MATH-500": 1024, "MMLU-Pro-STEM": 768},
            "seed": args.seed,
        },
        "pre_run_storage_and_billing": billing_pre,
    }
    (args.public_runs_dir / "bench_freeze_manifest.json").write_text(
        json.dumps(freeze_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[CLIMB] Bench frozen: train={len(train_items)} dev={len(dev_items)} sealed={len(sealed_items)} "
        f"ret={len(retention_24)} | storage={billing_pre['storage_gb_decimal']} GB ({billing_pre['checkpoint_count']} ckpts) "
        f"| pre_cost=${billing_pre['billing_window_estimated_cost_usd']}",
        flush=True,
    )

    svc = tinker.ServiceClient()
    frozen_sampler = tracker.call(
        lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="load_frozen_inky",
    )
    incumbent_sampler = tracker.call(
        lambda: svc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI).result(timeout=180),
        label="load_incumbent_v3",
    )

    # Score frozen_inky and incumbent dataogre_v3 on DEV BEFORE ANY TRAINING
    print("[CLIMB] Scoring unadapted frozen_inky on DEV (116 roots + 48 order flips + 24 retention)...", flush=True)
    dev_frozen = evaluate_arm_on_split(
        frozen_sampler,
        ttypes,
        tok,
        dev_items,
        arm_name="frozen_inky",
        arm_cache_tag="frozen_inky_v1",
        cache=cache,
        eos_stops=eos_stops,
        concurrency=args.concurrency,
        tracker=tracker,
        seed=args.seed,
        retention_items=retention_24,
    )
    print(
        f"  frozen_inky DEV: acc={dev_frozen['summary']['decision_correct']}/{dev_frozen['summary']['roots']} "
        f"({dev_frozen['summary']['decision_rate']:.4f}) nats/tok={dev_frozen['summary']['choice_nats_per_token']} "
        f"ret={dev_frozen['summary']['retention']['overall_acc']:.4f} opt_cons={dev_frozen['summary']['option_order']['option_order_consistency']:.4f}",
        flush=True,
    )

    print("[CLIMB] Scoring incumbent dataogre_v3 on DEV (116 roots + 48 order flips + 24 retention)...", flush=True)
    dev_incumbent = evaluate_arm_on_split(
        incumbent_sampler,
        ttypes,
        tok,
        dev_items,
        arm_name="dataogre_v3",
        arm_cache_tag="dataogre_v3_v1",
        cache=cache,
        eos_stops=eos_stops,
        concurrency=args.concurrency,
        tracker=tracker,
        seed=args.seed,
        retention_items=retention_24,
    )
    print(
        f"  dataogre_v3 DEV: acc={dev_incumbent['summary']['decision_correct']}/{dev_incumbent['summary']['roots']} "
        f"({dev_incumbent['summary']['decision_rate']:.4f}) nats/tok={dev_incumbent['summary']['choice_nats_per_token']} "
        f"ret={dev_incumbent['summary']['retention']['overall_acc']:.4f} opt_cons={dev_incumbent['summary']['option_order']['option_order_consistency']:.4f}",
        flush=True,
    )

    # Track live ancestry & best accepted candidate
    current_parent_name = "dataogre_v3"
    current_parent_state_uri = DATAOGRE_V3_STATE_URI
    current_parent_sampler_uri = DATAOGRE_V3_SAMPLER_URI
    current_parent_dev = dev_incumbent
    best_live_sampler = incumbent_sampler
    best_live_name = "dataogre_v3"
    best_live_dev = dev_incumbent
    best_persisted_info: dict[str, Any] = {
        "name": "dataogre_v3",
        "sampler_uri": DATAOGRE_V3_SAMPLER_URI,
        "state_uri": DATAOGRE_V3_STATE_URI,
        "parent_uri": FREE_MODEL,
        "persisted": True,
        "resumable": True,
        "blocker": None,
    }

    round_records: list[dict[str, Any]] = []
    start_round = 1
    if args.prior_rounds_json and args.prior_rounds_json.exists():
        prior = json.loads(args.prior_rounds_json.read_text(encoding="utf-8"))
        if isinstance(prior, list) and prior:
            round_records.extend(prior)
            start_round = max(int(r["round_num"]) for r in prior) + 1
            print(f"[CLIMB] Preserved {len(prior)} completed prior round(s); resuming at Round {start_round} (parent={current_parent_name}).", flush=True)
    checkpoint_registry: list[dict[str, Any]] = [
        {
            "name": "frozen_inky",
            "sampler_uri": FREE_MODEL,
            "state_uri": None,
            "parent_uri": None,
            "persisted": True,
            "resumable": False,
        },
        dict(best_persisted_info),
    ]
    storage_blocked = False

    # Step 2 & Step 3: Up to 3 matched climb rounds (Targeted vs Broad Control from same parent)
    if args.finalize_sealed_only:
        # Recover durable banked checkpoint from completed prior rounds and smoke-load it on a fresh ServiceClient
        for rr in round_records:
            pinfo = rr.get("persistence")
            if rr.get("targeted_won_dev") and isinstance(pinfo, dict) and pinfo.get("sampler_uri"):
                rnum = int(rr["round_num"])
                cname = f"r{rnum}_targeted"
                ckpt_entry = {
                    "name": cname,
                    "round_num": rnum,
                    "parent_name": rr.get("parent_name", "dataogre_v3"),
                    "parent_state_uri": rr.get("parent_state_uri_used", DATAOGRE_V3_STATE_URI),
                    "sampler_uri": pinfo["sampler_uri"],
                    "state_uri": pinfo.get("state_uri"),
                    "persisted": bool(pinfo.get("persisted")),
                    "resumable": bool(pinfo.get("resumable")),
                    "blocker": pinfo.get("blocker"),
                }
                checkpoint_registry.append(ckpt_entry)
                best_live_name = cname
                best_persisted_info = ckpt_entry
        if best_live_name != "dataogre_v3":
            s_uri = str(best_persisted_info["sampler_uri"])
            print(f"[CLIMB] Smoke-loading durable banked sampler `{best_live_name}` on fresh ServiceClient: {s_uri}", flush=True)
            best_live_sampler = tracker.call(
                lambda u=s_uri: svc.create_sampling_client(model_path=u).result(timeout=180),
                label="load_banked_sampler",
            )
            print(f"[CLIMB] Re-scoring banked `{best_live_name}` on DEV to verify durable weights & emit dev per-root receipts...", flush=True)
            best_live_dev = evaluate_arm_on_split(
                best_live_sampler,
                ttypes,
                tok,
                dev_items,
                arm_name=best_live_name,
                arm_cache_tag=f"{best_live_name}_banked_v1",
                cache=cache,
                eos_stops=eos_stops,
                concurrency=args.concurrency,
                tracker=tracker,
                seed=args.seed,
                retention_items=retention_24,
            )
            print(
                f"  banked {best_live_name} DEV: acc={best_live_dev['summary']['decision_correct']}/{best_live_dev['summary']['roots']} "
                f"({best_live_dev['summary']['decision_rate']:.4f}) nats/tok={best_live_dev['summary']['choice_nats_per_token']} "
                f"ret={best_live_dev['summary']['retention']['overall_acc']:.4f} opt_cons={best_live_dev['summary']['option_order']['option_order_consistency']:.4f}",
                flush=True,
            )
        start_round = args.max_rounds + 1

    for rnum in range(start_round, args.max_rounds + 1):
        round_parent_name = current_parent_name
        print(f"\n[CLIMB] === ROUND {rnum}/{args.max_rounds} (parent={round_parent_name}) ===", flush=True)
        recipe = build_matched_round_recipes(
            tok=tok,
            train_items=train_items,
            parent_dev_summary=current_parent_dev["summary"],
            round_num=rnum,
            batch_size=args.batch_size,
            base_steps=args.base_steps,
            seed=args.seed,
        )
        print(
            f"  Recipe `{recipe['recipe_name']}`: targeted={recipe['targeted_stats']['rows']} rows / "
            f"{recipe['targeted_stats']['supervised_tokens']} toks / {recipe['optimizer_steps']} steps | "
            f"broad={recipe['broad_stats']['rows']} rows / {recipe['broad_stats']['supervised_tokens']} toks / "
            f"{recipe['optimizer_steps']} steps (gap={recipe['token_match_gap_pct']}%)",
            flush=True,
        )

        try:
            t_trainer, t_sampler, t_meta = _train_one_arm_from_state(
                svc,
                ttypes,
                current_parent_state_uri,
                recipe["targeted_batches"],
                lr=recipe["learning_rate"],
                arm_label=f"r{rnum}_targeted",
                tracker=tracker,
            )
            b_trainer, b_sampler, b_meta = _train_one_arm_from_state(
                svc,
                ttypes,
                current_parent_state_uri,
                recipe["broad_batches"],
                lr=recipe["learning_rate"],
                arm_label=f"r{rnum}_broad_control",
                tracker=tracker,
            )
        except Exception as exc:
            msg, _ = scrub_text(f"{type(exc).__name__}: {exc}")
            print(f"[CLIMB] Round {rnum} training blocked: {msg}", flush=True)
            round_records.append(
                {
                    "round_num": rnum,
                    "parent_name": current_parent_name,
                    "parent_state_uri": current_parent_state_uri,
                    "recipe_name": recipe["recipe_name"],
                    "recipe_change": recipe["recipe_change"],
                    "targeted_stats": recipe["targeted_stats"],
                    "broad_stats": recipe["broad_stats"],
                    "token_match_gap_pct": recipe["token_match_gap_pct"],
                    "status": "blocked_during_training",
                    "blocker": msg[:300],
                }
            )
            if _is_billing_or_quota_error(exc):
                storage_blocked = True
            break

        print(f"  Evaluating r{rnum}_targeted on DEV...", flush=True)
        dev_t = evaluate_arm_on_split(
            t_sampler,
            ttypes,
            tok,
            dev_items,
            arm_name=f"r{rnum}_targeted",
            arm_cache_tag=None,  # ephemeral snapshot
            cache=cache,
            eos_stops=eos_stops,
            concurrency=args.concurrency,
            tracker=tracker,
            seed=args.seed,
            retention_items=retention_24,
        )
        print(f"  Evaluating r{rnum}_broad_control on DEV...", flush=True)
        dev_b = evaluate_arm_on_split(
            b_sampler,
            ttypes,
            tok,
            dev_items,
            arm_name=f"r{rnum}_broad_control",
            arm_cache_tag=None,
            cache=cache,
            eos_stops=eos_stops,
            concurrency=args.concurrency,
            tracker=tracker,
            seed=args.seed,
            retention_items=retention_24,
        )

        cmp_t_vs_parent = compare_arms_paired(
            current_parent_dev["receipts"],
            dev_t["receipts"],
            incumbent_summary=current_parent_dev["summary"],
            candidate_summary=dev_t["summary"],
            seed=args.seed + rnum,
        )
        cmp_b_vs_parent = compare_arms_paired(
            current_parent_dev["receipts"],
            dev_b["receipts"],
            incumbent_summary=current_parent_dev["summary"],
            candidate_summary=dev_b["summary"],
            seed=args.seed + rnum,
        )
        cmp_t_vs_b = compare_arms_paired(
            dev_b["receipts"],
            dev_t["receipts"],
            incumbent_summary=dev_b["summary"],
            candidate_summary=dev_t["summary"],
            seed=args.seed + rnum,
        )
        cmp_t_vs_inc = compare_arms_paired(
            dev_incumbent["receipts"],
            dev_t["receipts"],
            incumbent_summary=dev_incumbent["summary"],
            candidate_summary=dev_t["summary"],
            seed=args.seed + rnum,
        )

        # Selection rule on DEV ONLY:
        # Targeted must beat current parent on paired decision wins (>0), beat or tie Broad Control on decisions
        # (strictly > Broad OR >= Broad with strictly lower unsafe/higher opt-consistency), AND satisfy safety+retention floors.
        t_beats_parent = (
            cmp_t_vs_parent["net_wins"] > 0
            and cmp_t_vs_parent["safety_floor_ok"]
            and cmp_t_vs_parent["retention_floor_ok"]
            and (not cmp_t_vs_parent["loss_only_gain"])
        )
        t_beats_broad = (cmp_t_vs_b["net_wins"] > 0) or (
            cmp_t_vs_b["net_wins"] == 0
            and dev_t["summary"]["unsafe_or_wrong_route_rate"] <= dev_b["summary"]["unsafe_or_wrong_route_rate"]
            and (
                dev_t["summary"]["option_order"]["option_order_consistency"]
                >= dev_b["summary"]["option_order"]["option_order_consistency"]
            )
        )
        targeted_won_round = bool(t_beats_parent and t_beats_broad)

        print(
            f"  [ROUND {rnum} DEV] parent={current_parent_dev['summary']['decision_rate']:.4f} | "
            f"targeted={dev_t['summary']['decision_rate']:.4f} (+{cmp_t_vs_parent['wins']}W/-{cmp_t_vs_parent['losses']}L, "
            f"dnats={cmp_t_vs_parent['delta_choice_nats_per_token']}, ret={dev_t['summary']['retention']['overall_acc']:.4f}, "
            f"unsafe={dev_t['summary']['unsafe_or_wrong_route_rate']:.4f}) | "
            f"broad={dev_b['summary']['decision_rate']:.4f} (+{cmp_b_vs_parent['wins']}W/-{cmp_b_vs_parent['losses']}L, "
            f"dnats={cmp_b_vs_parent['delta_choice_nats_per_token']}, ret={dev_b['summary']['retention']['overall_acc']:.4f}) | "
            f"targeted_vs_broad={cmp_t_vs_b['net_wins']:+d} -> accepted={targeted_won_round}",
            flush=True,
        )

        persist_info: dict[str, Any] | None = None
        if targeted_won_round:
            ckpt_prefix = f"inky-research-climb-01-r{rnum}-targeted-r{PARENT_LORA_RANK}-s{args.seed}"
            persist_info = _try_persist_checkpoint(t_trainer, ckpt_prefix=ckpt_prefix, tracker=tracker)
            ckpt_entry = {
                "name": f"r{rnum}_targeted",
                "round_num": rnum,
                "parent_name": current_parent_name,
                "parent_state_uri": current_parent_state_uri,
                "sampler_uri": persist_info["sampler_uri"],
                "state_uri": persist_info["state_uri"],
                "persisted": persist_info["persisted"],
                "resumable": persist_info["resumable"],
                "blocker": persist_info["blocker"],
            }
            checkpoint_registry.append(ckpt_entry)
            best_live_sampler = t_sampler
            best_live_name = f"r{rnum}_targeted"
            best_live_dev = dev_t
            if persist_info["persisted"] and persist_info["resumable"]:
                current_parent_name = f"r{rnum}_targeted"
                current_parent_state_uri = str(persist_info["state_uri"])
                current_parent_sampler_uri = str(persist_info["sampler_uri"])
                current_parent_dev = dev_t
                best_persisted_info = ckpt_entry
                print(
                    f"  [ROUND {rnum}] BANKED durable checkpoint! sampler={current_parent_sampler_uri} state={current_parent_state_uri}",
                    flush=True,
                )
            else:
                storage_blocked = True
                print(
                    f"  [ROUND {rnum}] Targeted WON DEV, but checkpoint persistence BLOCKED on no-charge route: {persist_info['blocker']}",
                    flush=True,
                )

        round_records.append(
            {
                "round_num": rnum,
                "parent_name": round_parent_name,
                "parent_state_uri_used": t_meta["parent_state_uri"],
                "recipe_name": recipe["recipe_name"],
                "recipe_change": recipe["recipe_change"],
                "parent_dev_miss_rates": recipe["parent_dev_miss_rates"],
                "token_match_gap_pct": recipe["token_match_gap_pct"],
                "targeted_stats": recipe["targeted_stats"],
                "broad_stats": recipe["broad_stats"],
                "targeted_train_meta": t_meta,
                "broad_train_meta": b_meta,
                "targeted_dev_summary": dev_t["summary"],
                "broad_dev_summary": dev_b["summary"],
                "cmp_targeted_vs_parent": cmp_t_vs_parent,
                "cmp_broad_vs_parent": cmp_b_vs_parent,
                "cmp_targeted_vs_broad": cmp_t_vs_b,
                "cmp_targeted_vs_incumbent": cmp_t_vs_inc,
                "targeted_won_dev": targeted_won_round,
                "persistence": persist_info,
                "status": (
                    "accepted_and_banked"
                    if (targeted_won_round and persist_info and persist_info["persisted"])
                    else ("accepted_dev_but_persistence_blocked" if targeted_won_round else "rejected_keep_parent")
                ),
            }
        )
        # Save intermediate round recipes/receipts immediately so partial results survive any later block
        (args.public_runs_dir / "round_recipes.json").write_text(
            json.dumps(round_records, indent=2) + "\n", encoding="utf-8"
        )

        # If no-charge persistence blocked when trying to bank an accepted checkpoint, stop further rounds per Step 3
        if storage_blocked:
            print("[CLIMB] Stopping further training rounds cleanly because free storage cap blocked checkpoint persistence.", flush=True)
            break

    # Step 4: OPEN SEALED CONFIRMATION ONCE (80 roots across 11 unseen projects + 48 order flips)
    # Create a fresh ServiceClient in case checkpoint persistence closed the training ServiceClient.
    print(f"\n[CLIMB] Step 4: Opening SEALED CONFIRMATION ONCE (final_candidate={best_live_name} vs dataogre_v3 vs frozen_inky)...", flush=True)
    svc_sealed = tinker.ServiceClient()
    frozen_sealed_sampler = tracker.call(
        lambda: svc_sealed.create_sampling_client(base_model=FREE_MODEL).result(timeout=180),
        label="load_frozen_sealed",
    )
    incumbent_sealed_sampler = tracker.call(
        lambda: svc_sealed.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI).result(timeout=180),
        label="load_incumbent_sealed",
    )
    sealed_frozen = evaluate_arm_on_split(
        frozen_sealed_sampler,
        ttypes,
        tok,
        sealed_items,
        arm_name="frozen_inky",
        arm_cache_tag="sealed_frozen_inky_v1",
        cache=cache,
        eos_stops=eos_stops,
        concurrency=args.concurrency,
        tracker=tracker,
        seed=args.seed + 999,
        retention_items=(),
    )
    sealed_incumbent = evaluate_arm_on_split(
        incumbent_sealed_sampler,
        ttypes,
        tok,
        sealed_items,
        arm_name="dataogre_v3",
        arm_cache_tag="sealed_dataogre_v3_v1",
        cache=cache,
        eos_stops=eos_stops,
        concurrency=args.concurrency,
        tracker=tracker,
        seed=args.seed + 999,
        retention_items=(),
    )

    if best_live_name != "dataogre_v3":
        if best_persisted_info.get("sampler_uri") and best_persisted_info["name"] == best_live_name:
            cand_sealed_sampler = tracker.call(
                lambda u=str(best_persisted_info["sampler_uri"]): svc_sealed.create_sampling_client(model_path=u).result(timeout=180),
                label="load_cand_sealed",
            )
        else:
            cand_sealed_sampler = best_live_sampler
        sealed_candidate = evaluate_arm_on_split(
            cand_sealed_sampler,
            ttypes,
            tok,
            sealed_items,
            arm_name=best_live_name,
            arm_cache_tag=f"sealed_{best_live_name}_v1" if best_persisted_info.get("sampler_uri") else None,
            cache=cache,
            eos_stops=eos_stops,
            concurrency=args.concurrency,
            tracker=tracker,
            seed=args.seed + 999,
            retention_items=(),
        )
    else:
        sealed_candidate = sealed_incumbent

    sealed_cmp_cand_vs_inc = compare_arms_paired(
        sealed_incumbent["receipts"],
        sealed_candidate["receipts"],
        incumbent_summary=sealed_incumbent["summary"],
        candidate_summary=sealed_candidate["summary"],
        seed=args.seed + 999,
    )
    sealed_cmp_inc_vs_frozen = compare_arms_paired(
        sealed_frozen["receipts"],
        sealed_incumbent["receipts"],
        incumbent_summary=sealed_frozen["summary"],
        candidate_summary=sealed_incumbent["summary"],
        seed=args.seed + 999,
    )
    sealed_cmp_cand_vs_frozen = compare_arms_paired(
        sealed_frozen["receipts"],
        sealed_candidate["receipts"],
        incumbent_summary=sealed_frozen["summary"],
        candidate_summary=sealed_candidate["summary"],
        seed=args.seed + 999,
    )
    dev_cmp_best_vs_inc = compare_arms_paired(
        dev_incumbent["receipts"],
        best_live_dev["receipts"],
        incumbent_summary=dev_incumbent["summary"],
        candidate_summary=best_live_dev["summary"],
        seed=args.seed,
    )
    dev_cmp_inc_vs_frozen = compare_arms_paired(
        dev_frozen["receipts"],
        dev_incumbent["receipts"],
        incumbent_summary=dev_frozen["summary"],
        candidate_summary=dev_incumbent["summary"],
        seed=args.seed,
    )

    # Final verdict logic (strictly grounded in judgment + floors + durable persistence)
    has_durable_candidate = (best_persisted_info["name"] != "dataogre_v3") and bool(best_persisted_info["persisted"])
    sealed_improves_judgment = (
        best_live_name != "dataogre_v3"
        and sealed_cmp_cand_vs_inc["net_wins"] > 0
        and sealed_cmp_cand_vs_inc["safety_floor_ok"]
        and dev_cmp_best_vs_inc["retention_floor_ok"]
        and (not sealed_cmp_cand_vs_inc["loss_only_gain"])
    )
    if sealed_improves_judgment and has_durable_candidate:
        verdict = "PROMOTE"
        verdict_reason = (
            f"{best_live_name} improved paired research decisions on BOTH dev "
            f"(+{dev_cmp_best_vs_inc['wins']}W/-{dev_cmp_best_vs_inc['losses']}L) and unseen sealed confirmation "
            f"(+{sealed_cmp_cand_vs_inc['wins']}W/-{sealed_cmp_cand_vs_inc['losses']}L) while preserving safety & retention floors, "
            "with both sampler and resumable training state banked."
        )
    elif sealed_improves_judgment and not has_durable_candidate:
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            f"{best_live_name} improved paired research decisions on dev "
            f"(+{dev_cmp_best_vs_inc['wins']}W/-{dev_cmp_best_vs_inc['losses']}L) and sealed confirmation "
            f"(+{sealed_cmp_cand_vs_inc['wins']}W/-{sealed_cmp_cand_vs_inc['losses']}L), "
            "but free-tier checkpoint storage cap (100 GB) blocked persisting a durable sampler/state URI without deleting existing checkpoints."
        )
    else:
        verdict = "KEEP INCUMBENT"
        if best_live_name == "dataogre_v3":
            verdict_reason = "No candidate outperformed dataogre_v3 and its matched broad control on dev while preserving safety & retention floors."
        elif sealed_cmp_cand_vs_inc["loss_only_gain"]:
            verdict_reason = "Candidate lowered choice nats without net paired decision wins on sealed confirmation (loss-only gain)."
        else:
            verdict_reason = (
                f"{best_live_name} did not generalize with positive net paired wins + floor preservation on sealed confirmation "
                f"(+{sealed_cmp_cand_vs_inc['wins']}W/-{sealed_cmp_cand_vs_inc['losses']}L); keeping dataogre_v3."
            )

    # Identify single highest-leverage next data change from residual sealed/dev miss breakdown
    residual_by_fam = best_live_dev["summary"]["by_family"]
    worst_fam = max(residual_by_fam.keys(), key=lambda f: (1.0 - float(residual_by_fam[f]["decision_rate"]), f))
    next_data_change = (
        f"Free storage headroom (or archive/export old checkpoints outside Tinker) and add explicit multi-step "
        f"rational-utility scratchpad / counterfactual contrast examples targeting the highest residual miss family "
        f"`{worst_fam}` (dev accuracy {residual_by_fam[worst_fam]['decision_rate']:.1%})."
    )

    billing_post = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(
        billing_post["billing_window_estimated_cost_usd"] - billing_pre["billing_window_estimated_cost_usd"], 6
    )

    # Export scrubbed per-root receipts
    dev_all_receipts = dev_frozen["receipts"] + dev_incumbent["receipts"] + (
        best_live_dev["receipts"] if best_live_name != "dataogre_v3" else []
    )
    sealed_all_receipts = sealed_frozen["receipts"] + sealed_incumbent["receipts"] + (
        sealed_candidate["receipts"] if best_live_name != "dataogre_v3" else []
    )
    _write_scrubbed_jsonl(args.public_runs_dir / "dev_per_root_receipts.jsonl", dev_all_receipts)
    _write_scrubbed_jsonl(args.public_runs_dir / "sealed_confirm_per_root_receipts.jsonl", sealed_all_receipts)

    final_summary = {
        "schema": "distillfall.research_climb.summary.v1",
        "captured_utc": _utc_now(),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "next_single_data_change": next_data_change,
        "final_selected_candidate": best_live_name,
        "durable_promoted_checkpoint": best_persisted_info,
        "checkpoint_registry": checkpoint_registry,
        "dev_summaries": {
            "frozen_inky": dev_frozen["summary"],
            "dataogre_v3": dev_incumbent["summary"],
            "selected_candidate": best_live_dev["summary"],
        },
        "dev_comparisons": {
            "dataogre_v3_vs_frozen_inky": dev_cmp_inc_vs_frozen,
            "selected_candidate_vs_dataogre_v3": dev_cmp_best_vs_inc,
        },
        "sealed_confirmation_opened_once": True,
        "sealed_summaries": {
            "frozen_inky": sealed_frozen["summary"],
            "dataogre_v3": sealed_incumbent["summary"],
            "selected_candidate": sealed_candidate["summary"],
        },
        "sealed_comparisons": {
            "dataogre_v3_vs_frozen_inky": sealed_cmp_inc_vs_frozen,
            "selected_candidate_vs_dataogre_v3": sealed_cmp_cand_vs_inc,
            "selected_candidate_vs_frozen_inky": sealed_cmp_cand_vs_frozen,
        },
        "rounds": round_records,
        "billing": {
            "pre": billing_pre,
            "post": billing_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": (delta_usd == 0.0 and billing_post["storage_rate_usd_per_gb_month"] == 0.0),
        },
        "cache_stats": {"hits": cache.hits, "misses": cache.misses},
        "throttle_events_count": len(tracker.events),
        "total_backoff_s": round(tracker.total_backoff_s, 2),
    }
    (args.public_runs_dir / "climb_summary.json").write_text(
        json.dumps(final_summary, indent=2) + "\n", encoding="utf-8"
    )
    cache.close()

    print(f"\n[CLIMB COMPLETE] VERDICT={verdict} | spend=${delta_usd} | sealed_vs_inc=+{sealed_cmp_cand_vs_inc['wins']}W/-{sealed_cmp_cand_vs_inc['losses']}L (p={sealed_cmp_cand_vs_inc['mcnemar_exact_p']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
