"""INKY-MATH-SOAK-01 Orchestrator: Independent Inkling-2-Mini r16 exposure ladder on Tinker :free.

Compares matched Arm A (ordinary verified math SFT) vs Arm B (formalized proof-state + negative-example curriculum)
across 100K -> 500K -> 2M supervised tokens at identical per-domain budgets (20% each across 5 domains),
stopping early if held-out Dev gains flatten, evaluated via UGCS-04 cluster statistics + SBC-01 non-compensatory gates
and real CPU Lean 4 kernel checking (zero sorry/admit, zero paid spend, strictly independent of MRMB).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from transformers import AutoTokenizer

from gym.stage2_inky_tinker import (
    FREE_MODEL,
    ThrottleTracker,
    _encode_messages,
    _load_tinker_key,
    _snapshot_billing,
)
from math_soak import LORA_RANK, TOKENIZER_DIR
from math_soak.corpus_builder import SYSTEM_PROMPT_MATH
from math_soak.eval_suite import compare_arms_ugcs_sbc, score_suite_responses
from math_soak.ugcs_sbc_metrics import check_ladder_flattening


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_visible_text(raw_decoded: str) -> tuple[str, int]:
    """Extract visible assistant text from Inkling-2-Mini decoded token stream."""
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
    return "".join(texts).strip(), thinking_chars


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


def _is_billing_or_quota_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return ("billing" in name) or ("402" in msg) or ("storage limit" in msg) or ("insufficient" in msg and "balance" in msg)


class LocalEvalCache:
    """Thread-safe SQLite WAL cache for deterministic Tinker eval samples."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, val TEXT NOT NULL, ts TEXT NOT NULL)")
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT val FROM cache WHERE k = ?", (key,)).fetchone()
            if row is not None:
                self.hits += 1
                return json.loads(row[0])
            self.misses += 1
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO cache (k, val, ts) VALUES (?, ?, ?)", (key, payload, _utc_now()))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _encode_eval_prompt(tok, item_id: str, prompt_text: str, effort: float = 0.0) -> list[int]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_MATH},
        {"role": "user", "content": prompt_text},
    ]
    enc = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        reasoning_effort=float(effort),
    )
    return [int(x) for x in enc["input_ids"]]


def _sample_suite(
    sampler,
    ttypes,
    tok,
    suite_items: list[dict[str, Any]],
    *,
    arm_tag: str,
    cache: LocalEvalCache,
    eos_stops: list[int],
    concurrency: int,
    tracker: ThrottleTracker,
    seed: int,
    max_tokens: int = 768,
    use_cache: bool = True,
) -> dict[str, dict[str, Any]]:
    """Sample all items in a suite with bounded concurrency and deterministic SQLite caching."""
    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, list[int], int, str]] = []

    for it in suite_items:
        iid = it["item_id"]
        pids = _encode_eval_prompt(tok, iid, it["prompt"], effort=0.0)
        mtok = 512 if it["track"] in ("unseen_theorem_family", "wrong_premise_rejection") else max_tokens
        ck = hashlib.sha256(
            json.dumps({"arm": arm_tag, "p": pids, "m": mtok, "s": seed}, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if use_cache:
            hit = cache.get(ck)
            if hit is not None:
                results[iid] = hit
                continue
        pending.append((iid, pids, mtok, ck))

    for start in range(0, len(pending), concurrency):
        chunk = pending[start : start + concurrency]
        futs = []
        for iid, pids, mtok, ck in chunk:
            sp = ttypes.SamplingParams(max_tokens=int(mtok), temperature=0.0, seed=int(seed), stop=list(eos_stops))
            fut = tracker.call(
                lambda ids=pids, params=sp: sampler.sample(
                    prompt=ttypes.ModelInput.from_ints(ids),
                    num_samples=1,
                    sampling_params=params,
                ),
                label=f"{arm_tag}_sub",
            )
            futs.append((iid, len(pids), ck, fut))
        for iid, n_ptok, ck, fut in futs:
            resp = tracker.call(lambda f=fut: f.result(timeout=240), label=f"{arm_tag}_res")
            otoks = list(resp.sequences[0].tokens)
            raw = tok.decode(otoks, skip_special_tokens=False)
            vis, tchars = _extract_visible_text(raw)
            rec = {
                "visible_text": vis,
                "thinking_chars": tchars,
                "prompt_tokens": n_ptok,
                "output_tokens": len(otoks),
            }
            if use_cache:
                cache.put(ck, rec)
            results[iid] = rec
    return results


def _load_encoded_train_slice(
    tok,
    jsonl_path: Path,
    *,
    start_row: int,
    max_seq_tokens: int = 4096,
) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    encoded: list[dict[str, Any]] = []
    for idx, r in enumerate(rows[start_row:], start=start_row):
        try:
            enc = _encode_messages(
                tok,
                r["example_id"],
                r["messages"],
                effort=0.0,
                meta={"domain": r["domain"], "data_type": r["data_type"]},
            )
        except Exception:
            continue
        if len(enc["full_ids"]) > max_seq_tokens or enc["target_tokens"] < 4:
            continue
        encoded.append(enc)
    return encoded


def _partition_into_matched_steps(encoded_slice: list[dict[str, Any]], target_steps: int) -> list[list[dict[str, Any]]]:
    """Partition encoded examples into exact `target_steps` contiguous batches balanced by supervised tokens."""
    if not encoded_slice:
        return []
    k = max(1, min(target_steps, len(encoded_slice)))
    total_toks = sum(int(e["target_tokens"]) for e in encoded_slice)
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cum_tok = 0
    for idx, ex in enumerate(encoded_slice):
        cur.append(ex)
        cum_tok += int(ex["target_tokens"])
        rem_items = len(encoded_slice) - (idx + 1)
        rem_batches = k - len(batches) - 1
        next_boundary = (len(batches) + 1) * (total_toks / k)
        if rem_batches > 0 and (cum_tok >= next_boundary or rem_items == rem_batches):
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    return batches


def _train_slice_on_client(
    trainer,
    ttypes,
    encoded_slice: list[dict[str, Any]],
    *,
    target_steps: int,
    lr_start: float,
    lr_end: float,
    warmup_steps: int,
    global_step_offset: int,
    tracker: ThrottleTracker,
    arm_label: str,
) -> dict[str, Any]:
    """Run exact `target_steps` token-balanced SFT updates on an active Tinker r16 TrainingClient."""
    t0 = time.perf_counter()
    batches = _partition_into_matched_steps(encoded_slice, target_steps)
    n_steps = len(batches)
    step_logs: list[dict[str, Any]] = []
    sup_toks_total = 0
    all_toks_total = 0

    for local_step, batch in enumerate(batches):
        if not batch:
            continue
        gstep = global_step_offset + local_step + 1
        # Smooth linear warmup then cosine decay across the slice
        if warmup_steps > 0 and gstep <= warmup_steps:
            lr = lr_start * (gstep / warmup_steps)
        else:
            frac = local_step / max(1, n_steps - 1)
            lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))

        data = []
        b_sup = 0
        b_all = 0
        for ex in batch:
            inp = ex["full_ids"][:-1]
            tgt = ex["full_ids"][1:]
            wts = [float(m) for m in ex["mask"][1:]]
            b_sup += int(ex["target_tokens"])
            b_all += len(inp)
            data.append(
                ttypes.Datum(
                    model_input=ttypes.ModelInput.from_ints(inp),
                    loss_fn_inputs={"target_tokens": tgt, "weights": wts},
                )
            )
        fwd = tracker.call(lambda d=data: trainer.forward_backward(d, "cross_entropy"), label=f"{arm_label}_fwd_s{gstep}")
        opt = tracker.call(
            lambda cur_lr=lr: trainer.optim_step(
                ttypes.AdamParams(learning_rate=float(cur_lr), beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
            ),
            label=f"{arm_label}_opt_s{gstep}",
        )
        fwd_res = tracker.call(lambda f=fwd: f.result(timeout=300), label=f"{arm_label}_fwd_res_s{gstep}")
        tracker.call(lambda o=opt: o.result(timeout=300), label=f"{arm_label}_opt_res_s{gstep}")
        m = dict(getattr(fwd_res, "metrics", {}) or {})
        sup_toks_total += b_sup
        all_toks_total += b_all
        rec = {
            "global_step": gstep,
            "batch_rows": len(batch),
            "supervised_tokens": b_sup,
            "total_input_tokens": b_all,
            "lr": round(lr, 8),
            "loss": round(float(m.get("loss:sum", m.get("loss", 0.0))), 6) if m else None,
            "metrics": m,
        }
        step_logs.append(rec)
        if local_step == 0 or (local_step + 1) % 10 == 0 or (local_step + 1) == n_steps:
            print(
                f"  [{arm_label}] step {local_step+1}/{n_steps} (global {gstep}) "
                f"lr={lr:.2e} sup_tok={sup_toks_total} metrics={m}",
                flush=True,
            )

    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "steps_run": len(step_logs),
        "global_step_end": global_step_offset + len(step_logs),
        "rows_trained": len(encoded_slice),
        "supervised_tokens_trained": sup_toks_total,
        "total_input_tokens_trained": all_toks_total,
        "wall_s": wall_s,
        "supervised_tps": round(sup_toks_total / max(0.01, wall_s), 2),
        "first_step_metrics": step_logs[0]["metrics"] if step_logs else {},
        "last_step_metrics": step_logs[-1]["metrics"] if step_logs else {},
        "step_logs": step_logs,
    }


def _get_inmem_sampler(trainer, tracker: ThrottleTracker, label: str):
    res = tracker.call(lambda: trainer.save_weights_and_get_sampling_client(), label=label)
    if hasattr(res, "result"):
        return tracker.call(lambda r=res: r.result(timeout=240), label=f"{label}_res")
    return res


def _compact_summary_for_json(summary: dict[str, Any]) -> dict[str, Any]:
    """Strip verbose per-cluster lists from top-level summary while keeping exact metrics & UGCS deff."""
    out = {}
    for k, v in summary.items():
        if k == "by_cluster_all":
            continue
        if isinstance(v, dict) and "by_cluster" in v:
            out[k] = {sk: sv for sk, sv in v.items() if sk != "by_cluster"}
        else:
            out[k] = v
    return out


def _pick_better_admissible(
    cand_a_id: str,
    sum_a: dict[str, Any],
    gate_a: dict[str, Any],
    cand_b_id: str,
    sum_b: dict[str, Any],
    gate_b: dict[str, Any],
) -> str:
    """Non-compensatory lexicographic tie-breaker among candidates (admissibility first, never single blended score)."""
    # 1. Strictly prefer SBC-01 admissible candidates
    if gate_b["admissible"] and not gate_a["admissible"]:
        return cand_b_id
    if gate_a["admissible"] and not gate_b["admissible"]:
        return cand_a_id

    # 2. If both admissible (or neither), compare number of strictly improved axes (>= +0.01),
    # then lower wrong-premise FA, then higher Lean kernel proof pass rate, then higher unseen family rate.
    def _rank_tuple(s: dict[str, Any], g: dict[str, Any]) -> tuple:
        fa = float(s["wrong_premise_rejection"]["false_acceptance_rate"])
        lean_p = float(s["proof_completion_lean"]["kernel_pass_rate"])
        unseen = float(s["unseen_theorem_family"]["pass_rate"])
        rw = float(s["equivalent_rewrite"]["pair_both_correct_rate"])
        num = float(s["ordinary_numerical"]["pass_rate"])
        n_improved = sum(1 for v in g["axis_deltas_vs_base"].values() if v >= 0.01)
        return (int(g["admissible"]), -len(g["failed_gates"]), n_improved, round(-fa, 4), round(lean_p, 4), round(unseen, 4), round(rw, 4), round(num, 4))

    return cand_b_id if _rank_tuple(sum_b, gate_b) >= _rank_tuple(sum_a, gate_a) else cand_a_id


def run_soak(args: argparse.Namespace) -> dict[str, Any]:
    corpus_root: Path = args.corpus_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _load_tinker_key(args.key_file)
    import tinker
    from tinker import types as ttypes

    tracker = ThrottleTracker()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    eos_stops = [int(tok.eos_token_id)]
    cache = LocalEvalCache(corpus_root / "tinker_eval_cache.sqlite")

    dev_suite = [json.loads(l) for l in (corpus_root / "dev_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_suite = [json.loads(l) for l in (corpus_root / "sealed_eval_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    billing_start = _snapshot_storage_and_billing(tinker, tracker)
    print(f"[SOAK] Pre-run billing & storage: {json.dumps(billing_start)}", flush=True)

    svc = tinker.ServiceClient()
    frozen_sampler = tracker.call(lambda: svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label="load_frozen_base")

    # -----------------------------------------------------------------------
    # Step 1: Frozen Inkling-2-Mini baseline on Dev
    # -----------------------------------------------------------------------
    print(f"\n[SOAK] Evaluating frozen base ({FREE_MODEL}) on Dev ({len(dev_suite)} items)...", flush=True)
    t_b0 = time.perf_counter()
    frozen_dev_resps = _sample_suite(
        frozen_sampler, ttypes, tok, dev_suite,
        arm_tag="frozen_inky_base_dev_v1", cache=cache, eos_stops=eos_stops,
        concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens,
    )
    frozen_dev_recs, frozen_dev_sum = score_suite_responses(dev_suite, frozen_dev_resps, lean_workers=args.lean_workers)
    frozen_dev_wall = round(time.perf_counter() - t_b0, 2)
    print(
        f"[SOAK] Frozen Dev ({frozen_dev_wall}s): "
        f"unseen={frozen_dev_sum['unseen_theorem_family']['passed']}/{frozen_dev_sum['unseen_theorem_family']['total']} "
        f"rw_pair={frozen_dev_sum['equivalent_rewrite']['pair_both_correct']}/{frozen_dev_sum['equivalent_rewrite']['num_pairs']} "
        f"wp_FA={frozen_dev_sum['wrong_premise_rejection']['false_acceptance_count']}/{frozen_dev_sum['wrong_premise_rejection']['false_claims_total']} "
        f"(ctrl_ok={frozen_dev_sum['wrong_premise_rejection']['valid_controls_accepted']}/{frozen_dev_sum['wrong_premise_rejection']['valid_controls_total']}) "
        f"lean_kernel={frozen_dev_sum['proof_completion_lean']['kernel_verified_passed']}/{frozen_dev_sum['proof_completion_lean']['total']} "
        f"num={frozen_dev_sum['ordinary_numerical']['passed']}/{frozen_dev_sum['ordinary_numerical']['total']}",
        flush=True,
    )

    with (out_dir / "dev_frozen_receipts.jsonl").open("w", encoding="utf-8") as fh:
        for r in frozen_dev_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # -----------------------------------------------------------------------
    # Step 2: Matched r16 exposure ladder (100K -> 500K -> 2M) for Arm A & Arm B
    # -----------------------------------------------------------------------
    packs_dir = corpus_root / "train_packs"
    # (rung_tag, target_sup_tokens, matched_steps_for_slice, lr_start, lr_end, warmup_steps)
    rungs_spec = [
        ("100k", 100_000, 40, 1.5e-4, 1.2e-4, 4),
        ("500k", 500_000, 80, 1.2e-4, 8.0e-5, 0),
        ("2m", 2_000_000, 200, 8.0e-5, 3.0e-5, 0),
    ]
    if args.max_rung == "100k":
        rungs_spec = rungs_spec[:1]
    elif args.max_rung == "500k":
        rungs_spec = rungs_spec[:2]

    trainer_a = tracker.call(
        lambda: svc.create_lora_training_client(base_model=FREE_MODEL, rank=LORA_RANK, seed=args.seed).result(timeout=240),
        label="create_r16_arm_a",
    )
    trainer_b = tracker.call(
        lambda: svc.create_lora_training_client(base_model=FREE_MODEL, rank=LORA_RANK, seed=args.seed).result(timeout=240),
        label="create_r16_arm_b",
    )

    cursor_a = cursor_b = 0
    gstep_a = gstep_b = 0
    cum_sup_a = cum_sup_b = 0
    ladder_results: dict[str, Any] = {}
    all_dev_candidates: dict[str, dict[str, Any]] = {}
    saved_500k_uri: dict[str, str] = {}  # If advancing past 500k, safeguard the 500k winner URI
    stopped_reason: str | None = None
    quota_blocked: bool = False

    prev_sum_a: dict[str, Any] | None = None
    prev_sum_b: dict[str, Any] | None = None
    last_completed_rung: str | None = None

    for r_idx, (rtag, target_toks, slice_steps, lr_hi, lr_lo, warmup) in enumerate(rungs_spec):
        print(f"\n================ RUNG {rtag.upper()} ({target_toks:,} supervised tokens, +{slice_steps} matched steps) ================", flush=True)
        path_a = packs_dir / f"arm_a_ordinary_sft_{rtag}.jsonl"
        path_b = packs_dir / f"arm_b_formal_curriculum_{rtag}.jsonl"
        rows_a_total = sum(1 for ln in path_a.read_text(encoding="utf-8").splitlines() if ln.strip())
        rows_b_total = sum(1 for ln in path_b.read_text(encoding="utf-8").splitlines() if ln.strip())

        enc_a = _load_encoded_train_slice(tok, path_a, start_row=cursor_a)
        enc_b = _load_encoded_train_slice(tok, path_b, start_row=cursor_b)
        print(
            f"[RUNG {rtag}] Slice rows: Arm A={len(enc_a)} ({sum(e['target_tokens'] for e in enc_a):,} sup tok), "
            f"Arm B={len(enc_b)} ({sum(e['target_tokens'] for e in enc_b):,} sup tok)",
            flush=True,
        )

        try:
            train_a_rec = _train_slice_on_client(
                trainer_a, ttypes, enc_a,
                target_steps=slice_steps, lr_start=lr_hi, lr_end=lr_lo,
                warmup_steps=warmup, global_step_offset=gstep_a, tracker=tracker, arm_label=f"armA_{rtag}",
            )
            train_b_rec = _train_slice_on_client(
                trainer_b, ttypes, enc_b,
                target_steps=slice_steps, lr_start=lr_hi, lr_end=lr_lo,
                warmup_steps=warmup, global_step_offset=gstep_b, tracker=tracker, arm_label=f"armB_{rtag}",
            )
        except Exception as exc:
            if _is_billing_or_quota_error(exc):
                quota_blocked = True
                stopped_reason = f"FREE_QUOTA_BLOCKED_AT_{rtag}: {type(exc).__name__}: {exc}"
                print(f"[SOAK] {stopped_reason}", flush=True)
                break
            raise

        cursor_a = rows_a_total
        cursor_b = rows_b_total
        gstep_a = train_a_rec["global_step_end"]
        gstep_b = train_b_rec["global_step_end"]
        cum_sup_a += train_a_rec["supervised_tokens_trained"]
        cum_sup_b += train_b_rec["supervised_tokens_trained"]

        # Evaluate both arms in-memory on Dev (ZERO permanent storage consumed!)
        samp_a = _get_inmem_sampler(trainer_a, tracker, f"inmem_armA_{rtag}")
        samp_b = _get_inmem_sampler(trainer_b, tracker, f"inmem_armB_{rtag}")

        resps_a = _sample_suite(
            samp_a, ttypes, tok, dev_suite,
            arm_tag=f"arm_a_r16_{rtag}_s{args.seed}_dev", cache=cache, eos_stops=eos_stops,
            concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens, use_cache=False,
        )
        resps_b = _sample_suite(
            samp_b, ttypes, tok, dev_suite,
            arm_tag=f"arm_b_r16_{rtag}_s{args.seed}_dev", cache=cache, eos_stops=eos_stops,
            concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens, use_cache=False,
        )

        recs_a, sum_a = score_suite_responses(dev_suite, resps_a, lean_workers=args.lean_workers)
        recs_b, sum_b = score_suite_responses(dev_suite, resps_b, lean_workers=args.lean_workers)

        cmp_a_vs_base = compare_arms_ugcs_sbc(sum_a, frozen_dev_sum, seed=args.seed + r_idx * 17)
        cmp_b_vs_base = compare_arms_ugcs_sbc(sum_b, frozen_dev_sum, seed=args.seed + r_idx * 17 + 1)
        cmp_b_vs_a = compare_arms_ugcs_sbc(sum_b, sum_a, seed=args.seed + r_idx * 17 + 2)

        for arm_short, sm, cmp_b in (("Arm A (Ordinary SFT)", sum_a, cmp_a_vs_base), ("Arm B (Formal+Neg)", sum_b, cmp_b_vs_base)):
            g = cmp_b["sbc_non_compensatory_gates"]
            print(
                f"  [{rtag}] {arm_short}: "
                f"unseen={sm['unseen_theorem_family']['passed']}/{sm['unseen_theorem_family']['total']} "
                f"rw_pair={sm['equivalent_rewrite']['pair_both_correct']}/{sm['equivalent_rewrite']['num_pairs']} "
                f"wp_FA={sm['wrong_premise_rejection']['false_acceptance_count']}/{sm['wrong_premise_rejection']['false_claims_total']} "
                f"(ctrl={sm['wrong_premise_rejection']['valid_controls_accepted']}/{sm['wrong_premise_rejection']['valid_controls_total']}) "
                f"lean={sm['proof_completion_lean']['kernel_verified_passed']}/{sm['proof_completion_lean']['total']} "
                f"num={sm['ordinary_numerical']['passed']}/{sm['ordinary_numerical']['total']} "
                f"| SBC_ADMISSIBLE={g['admissible']} failed={g['failed_gates']}",
                flush=True,
            )

        with (out_dir / f"dev_arm_a_{rtag}_receipts.jsonl").open("w", encoding="utf-8") as fh:
            for r in recs_a:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (out_dir / f"dev_arm_b_{rtag}_receipts.jsonl").open("w", encoding="utf-8") as fh:
            for r in recs_b:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        flattening_rec = None
        if prev_sum_a is not None and prev_sum_b is not None:
            flattening_rec = check_ladder_flattening(prev_sum_a, prev_sum_b, sum_a, sum_b, min_axis_gain=0.02)
            print(f"  [{rtag}] Flattening check vs prev rung: {json.dumps(flattening_rec)}", flush=True)

        rung_payload = {
            "rung": rtag,
            "target_supervised_tokens": target_toks,
            "arm_a": {
                "cumulative_supervised_tokens": cum_sup_a,
                "train_receipt": {k: v for k, v in train_a_rec.items() if k != "step_logs"},
                "dev_summary": _compact_summary_for_json(sum_a),
                "vs_frozen": cmp_a_vs_base,
            },
            "arm_b": {
                "cumulative_supervised_tokens": cum_sup_b,
                "train_receipt": {k: v for k, v in train_b_rec.items() if k != "step_logs"},
                "dev_summary": _compact_summary_for_json(sum_b),
                "vs_frozen": cmp_b_vs_base,
            },
            "arm_b_vs_arm_a": cmp_b_vs_a,
            "flattening_check": flattening_rec,
        }
        ladder_results[rtag] = rung_payload
        all_dev_candidates[f"arm_a_{rtag}"] = {"arm": "arm_a", "rung": rtag, "summary": sum_a, "gates": cmp_a_vs_base["sbc_non_compensatory_gates"]}
        all_dev_candidates[f"arm_b_{rtag}"] = {"arm": "arm_b", "rung": rtag, "summary": sum_b, "gates": cmp_b_vs_base["sbc_non_compensatory_gates"]}

        # Persist progressive snapshot after every rung
        (out_dir / f"rung_{rtag}_snapshot.json").write_text(json.dumps(rung_payload, indent=2), encoding="utf-8")

        last_completed_rung = rtag
        prev_sum_a = sum_a
        prev_sum_b = sum_b

        # Apply preregistered flattening stopping rule after 500K before committing to 2M!
        if rtag == "500k" and r_idx + 1 < len(rungs_spec):
            if flattening_rec and flattening_rec["flattened"]:
                stopped_reason = "STOPPED_AT_500K_HELD_OUT_GAINS_FLATTENED"
                print(f"[SOAK] Stopping ladder at 500K per preregistered flattening rule!", flush=True)
                break
            # Before advancing from 500K to 2M, safeguard the 500K winner as a durable sampler if storage allows (<98 GB)
            st_mid = _snapshot_storage_and_billing(tinker, tracker)
            if st_mid["storage_gb_decimal"] < 98.0:
                best_500k = _pick_better_admissible(
                    "arm_a_500k", sum_a, cmp_a_vs_base["sbc_non_compensatory_gates"],
                    "arm_b_500k", sum_b, cmp_b_vs_base["sbc_non_compensatory_gates"],
                )
                tr_save = trainer_b if best_500k.startswith("arm_b") else trainer_a
                ckpt_mid = f"inky-math-soak-01-{best_500k}-r16-s{args.seed}"
                try:
                    sr_mid = tracker.call(lambda t=tr_save, nm=ckpt_mid: t.save_weights_for_sampler(nm).result(timeout=300), label="save_500k_safeguard")
                    saved_500k_uri[best_500k] = str(sr_mid.path)
                    print(f"[SOAK] Safeguarded 500K leader sampler URI: {saved_500k_uri[best_500k]}", flush=True)
                except Exception as exc:
                    print(f"[SOAK] Could not save 500K safeguard ({type(exc).__name__}: {exc}); continuing carefully.", flush=True)

    # -----------------------------------------------------------------------
    # Step 3: Select final winning Dev arm (non-compensatory) & persist durable sampler URI
    # -----------------------------------------------------------------------
    best_id = None
    for cid, cinfo in all_dev_candidates.items():
        if best_id is None:
            best_id = cid
        else:
            prev = all_dev_candidates[best_id]
            best_id = _pick_better_admissible(best_id, prev["summary"], prev["gates"], cid, cinfo["summary"], cinfo["gates"])

    assert best_id is not None and last_completed_rung is not None
    print(f"\n[SOAK] Selected Dev winner (non-compensatory): {best_id} (last_completed_rung={last_completed_rung})", flush=True)

    # Also identify best Arm A and best Arm B at the final completed rung for matched Sealed Confirmation
    final_a_id = f"arm_a_{last_completed_rung}"
    final_b_id = f"arm_b_{last_completed_rung}"

    # Ensure we have a durable sampler URI for the winning candidate (and keep storage minimal!)
    winning_sampler_uri: str | None = saved_500k_uri.get(best_id)
    if winning_sampler_uri is None:
        if best_id == final_a_id:
            win_trainer = trainer_a
        elif best_id == final_b_id:
            win_trainer = trainer_b
        else:
            # Winner was an earlier rung (e.g. 100k beat 500k): deterministically re-train exact winning rung to save durable URI
            win_arm = all_dev_candidates[best_id]["arm"]
            win_rung = all_dev_candidates[best_id]["rung"]
            print(f"[SOAK] Re-creating exact {best_id} (r=16, seed={args.seed}) to persist durable winning sampler URI...", flush=True)
            win_trainer = tracker.call(
                lambda: svc.create_lora_training_client(base_model=FREE_MODEL, rank=LORA_RANK, seed=args.seed).result(timeout=240),
                label="recreate_winner_r16",
            )
            p_win = packs_dir / (f"arm_b_formal_curriculum_{win_rung}.jsonl" if win_arm == "arm_b" else f"arm_a_ordinary_sft_{win_rung}.jsonl")
            enc_win = _load_encoded_train_slice(tok, p_win, start_row=0)
            _train_slice_on_client(
                win_trainer, ttypes, enc_win,
                target_steps=40 if win_rung == "100k" else (120 if win_rung == "500k" else 320),
                lr_start=1.5e-4, lr_end=1.2e-4 if win_rung == "100k" else 8.0e-5,
                warmup_steps=4, global_step_offset=0, tracker=tracker, arm_label=f"retrain_{best_id}",
            )

        ckpt_name = f"inky-math-soak-01-winner-{best_id}-r16-s{args.seed}"
        sr = tracker.call(lambda: win_trainer.save_weights_for_sampler(ckpt_name).result(timeout=300), label="save_winning_sampler")
        winning_sampler_uri = str(sr.path)
        print(f"[SOAK] Saved durable winning sampler URI: {winning_sampler_uri}", flush=True)

    # Fresh ServiceClient smoke-load verification of the durable winning sampler URI!
    fresh_svc = tinker.ServiceClient()
    winner_sampler_fresh = tracker.call(
        lambda: fresh_svc.create_sampling_client(model_path=winning_sampler_uri).result(timeout=180),
        label="smoke_load_winner_fresh",
    )
    smoke_pids = _encode_eval_prompt(tok, "smoke", "Compute 2 + 2. End with `FINAL_ANSWER: <exact value>`.", effort=0.0)
    smoke_resp = tracker.call(
        lambda: winner_sampler_fresh.sample(
            prompt=ttypes.ModelInput.from_ints(smoke_pids),
            num_samples=1,
            sampling_params=ttypes.SamplingParams(max_tokens=64, temperature=0.0, seed=args.seed, stop=eos_stops),
        ).result(timeout=120),
        label="smoke_sample_winner_fresh",
    )
    smoke_txt, _ = _extract_visible_text(tok.decode(list(smoke_resp.sequences[0].tokens), skip_special_tokens=False))
    smoke_ok = ("4" in smoke_txt)
    print(f"[SOAK] Fresh ServiceClient smoke-load of winning URI: ok={smoke_ok} output={smoke_txt!r}", flush=True)

    # -----------------------------------------------------------------------
    # Step 4: ONE-SHOT SEALED CONFIRMATION (unseen theorem families + unseen param subfamilies)
    # Compare: frozen_inky_base vs arm_a_{last_rung} vs arm_b_{last_rung} (+ durable winning URI if different!)
    # -----------------------------------------------------------------------
    print(f"\n================ ONE-SHOT SEALED CONFIRMATION ({len(sealed_suite)} unseen items) ================", flush=True)
    frozen_fresh = tracker.call(lambda: fresh_svc.create_sampling_client(base_model=FREE_MODEL).result(timeout=180), label="load_frozen_sealed")
    sealed_arms: list[tuple[str, Any]] = [("frozen_inky_base", frozen_fresh)]
    if best_id == final_a_id:
        sealed_arms.append((final_a_id, winner_sampler_fresh))
        sealed_arms.append((final_b_id, _get_inmem_sampler(trainer_b, tracker, "sealed_inmem_armB")))
    elif best_id == final_b_id:
        sealed_arms.append((final_a_id, _get_inmem_sampler(trainer_a, tracker, "sealed_inmem_armA")))
        sealed_arms.append((final_b_id, winner_sampler_fresh))
    else:
        sealed_arms.append((final_a_id, _get_inmem_sampler(trainer_a, tracker, "sealed_inmem_armA")))
        sealed_arms.append((final_b_id, _get_inmem_sampler(trainer_b, tracker, "sealed_inmem_armB")))
        sealed_arms.append((best_id, winner_sampler_fresh))

    sealed_sums: dict[str, dict[str, Any]] = {}
    for s_arm, s_client in sealed_arms:
        print(f"  [SEALED] Sampling & kernel-checking {s_arm}...", flush=True)
        use_c = (s_arm == "frozen_inky_base")
        s_resps = _sample_suite(
            s_client, ttypes, tok, sealed_suite,
            arm_tag=f"sealed_{s_arm}_s{args.seed}", cache=cache, eos_stops=eos_stops,
            concurrency=args.concurrency, tracker=tracker, seed=args.seed, max_tokens=args.max_tokens, use_cache=use_c,
        )
        s_recs, s_sum = score_suite_responses(sealed_suite, s_resps, lean_workers=args.lean_workers)
        sealed_sums[s_arm] = s_sum
        with (out_dir / f"sealed_{s_arm}_receipts.jsonl").open("w", encoding="utf-8") as fh:
            for r in s_recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"  [SEALED] {s_arm}: "
            f"unseen={s_sum['unseen_theorem_family']['passed']}/{s_sum['unseen_theorem_family']['total']} "
            f"rw_pair={s_sum['equivalent_rewrite']['pair_both_correct']}/{s_sum['equivalent_rewrite']['num_pairs']} "
            f"wp_FA={s_sum['wrong_premise_rejection']['false_acceptance_count']}/{s_sum['wrong_premise_rejection']['false_claims_total']} "
            f"(ctrl={s_sum['wrong_premise_rejection']['valid_controls_accepted']}/{s_sum['wrong_premise_rejection']['valid_controls_total']}) "
            f"lean={s_sum['proof_completion_lean']['kernel_verified_passed']}/{s_sum['proof_completion_lean']['total']} "
            f"num={s_sum['ordinary_numerical']['passed']}/{s_sum['ordinary_numerical']['total']}",
            flush=True,
        )

    sealed_contrasts: dict[str, Any] = {}
    for s_arm in sealed_sums:
        if s_arm != "frozen_inky_base":
            sealed_contrasts[f"{s_arm}_vs_frozen"] = compare_arms_ugcs_sbc(
                sealed_sums[s_arm], sealed_sums["frozen_inky_base"], seed=args.seed + 505
            )
    if final_a_id in sealed_sums and final_b_id in sealed_sums:
        sealed_contrasts[f"{final_b_id}_vs_{final_a_id}"] = compare_arms_ugcs_sbc(
            sealed_sums[final_b_id], sealed_sums[final_a_id], seed=args.seed + 606
        )

    billing_end = _snapshot_storage_and_billing(tinker, tracker)
    delta_usd = round(
        float(billing_end["billing_window_estimated_cost_usd"]) - float(billing_start["billing_window_estimated_cost_usd"]),
        6,
    )

    winner_sealed_gates = sealed_contrasts[f"{best_id}_vs_frozen"]["sbc_non_compensatory_gates"]
    if winner_sealed_gates["admissible"] and winner_sealed_gates["strict_improvement_ge_2pp_on_any_axis"]:
        final_verdict = "PROMOTE_INDEPENDENT_MATH_R16_ADAPTER"
    elif winner_sealed_gates["admissible"]:
        final_verdict = "ADMISSIBLE_HOLD_NO_STRICT_SEALED_LIFT"
    else:
        final_verdict = "KEEP_FROZEN_BASE_SEALED_GATE_FAILED"

    final_summary = {
        "schema": "inky_math_soak_01.summary.v1",
        "completed_at_utc": _utc_now(),
        "base_model": FREE_MODEL,
        "lora_rank": LORA_RANK,
        "independent_from_mrmb": True,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_tokens": args.max_tokens,
        "last_completed_rung": last_completed_rung,
        "stopped_reason": stopped_reason or "COMPLETED_ALL_REQUESTED_RUNGS",
        "quota_blocked": quota_blocked,
        "dev_selected_winner": best_id,
        "durable_winning_sampler_uri": winning_sampler_uri,
        "safeguard_500k_uris": saved_500k_uri,
        "fresh_smoke_load_verified": smoke_ok,
        "final_verdict": final_verdict,
        "billing_and_storage": {
            "pre": billing_start,
            "post": billing_end,
            "delta_estimated_cost_usd": delta_usd,
            "throttle_events": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "dev_frozen_baseline": _compact_summary_for_json(frozen_dev_sum),
        "ladder_dev_results": ladder_results,
        "sealed_confirmation_summaries": {k: _compact_summary_for_json(v) for k, v in sealed_sums.items()},
        "sealed_confirmation_contrasts": sealed_contrasts,
    }
    (out_dir / "soak_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    cache.close()

    print(f"\n[SOAK] COMPLETE! Verdict={final_verdict} | Winner={best_id} | URI={winning_sampler_uri} | delta_usd=${delta_usd:.4f}", flush=True)
    return final_summary


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="INKY-MATH-SOAK-01 matched r16 Tinker :free ladder runner")
    ap.add_argument(
        "--corpus-root",
        type=Path,
        default=Path(os.environ.get("MATH_SOAK_CORPUS_ROOT", str(Path.home() / ".cache" / "inky_math_soak_01_corpus"))),
    )
    ap.add_argument("--out-dir", type=Path, default=repo_root / "runs" / "inky-math-soak-01")
    ap.add_argument("--tokenizer-dir", type=Path, default=Path(TOKENIZER_DIR))
    ap.add_argument(
        "--key-file",
        type=Path,
        default=Path(os.environ["TINKER_KEY_FILE"]) if os.environ.get("TINKER_KEY_FILE") else None,
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--lean-workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-rung", choices=["100k", "500k", "2m"], default="2m")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()
    run_soak(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
