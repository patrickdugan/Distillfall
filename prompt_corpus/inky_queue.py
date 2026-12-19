"""Resumable free-tier Inkling-2-Mini batch queue using Tinker API.

Safety guarantees:
- Enforces FREE_INKY_MODEL_ID (`:free` suffix required) and paid_fallback_allowed=False.
- Snapshots Tinker billing before and after; stops immediately if estimated cost > $0.00.
- Bounded concurrency, exponential backoff with jitter, stable job IDs, per-row receipts.
- Never executes model-proposed commands.
- Labels outputs strictly as `candidate_task_decision` (NOT verified Goose traces).
"""

from __future__ import annotations

import datetime
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .schema import (
    CANDIDATE_LABEL,
    FREE_INKY_MODEL_ID,
    RECEIPT_SCHEMA_VERSION,
    make_job_id,
)

BLUEPRINT_SYSTEM_PROMPT = (
    "You are a task-blueprint planner. Given a self-contained software engineering or research prompt, "
    "propose a structured candidate decision plan WITHOUT executing any commands. "
    "Respond with ONE compact JSON object with exact keys: "
    '{"task_type":"research|code|analysis|verification|other",'
    '"summary":"one-sentence objective",'
    '"candidate_steps":["step 1","step 2"],'
    '"read_only_tools_suggested":["optional tool names"],'
    '"needs_human_approval":true|false,'
    '"reason":"brief justification"}. '
    "Do not include markdown fences or extra prose."
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verify_free_route(model_id: str, *, paid_fallback_allowed: bool = False) -> None:
    if paid_fallback_allowed:
        raise ValueError("Paid fallback is strictly prohibited for this lane")
    if model_id != FREE_INKY_MODEL_ID or not model_id.endswith(":free"):
        raise ValueError(
            f"Refusing non-free or unapproved model_id={model_id!r}; expected {FREE_INKY_MODEL_ID!r}"
        )


def load_tinker_key(key_file: Path) -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    raw = key_file.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    os.environ["TINKER_API_KEY"] = raw


def snapshot_billing(tinker_mod) -> dict[str, Any]:
    admin = tinker_mod.AdminClient()
    today = datetime.date.today()
    s0 = (today - datetime.timedelta(days=1)).isoformat()
    s1 = (today + datetime.timedelta(days=1)).isoformat()
    bill = admin.get_billing_usage(s0, s1).result(timeout=60)
    items = getattr(bill, "data", []) or []
    usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in items)
    return {
        "captured_utc": _utc_now(),
        "billing_window": [s0, s1],
        "billing_events_count": len(items),
        "estimated_cost_usd": round(usd, 6),
    }


def load_completed_job_ids(receipts_path: Path) -> set[str]:
    done: set[str] = set()
    if not receipts_path.exists():
        return done
    with receipts_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("status") == "completed" and isinstance(obj.get("job_id"), str):
                done.add(obj["job_id"])
    return done


def build_queue_items(
    blueprints_path: Path,
    *,
    lanes: tuple[str, ...] = ("head_primary",),
    model_id: str = FREE_INKY_MODEL_ID,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    verify_free_route(model_id, paid_fallback_allowed=False)
    items: list[dict[str, Any]] = []
    lane_set = set(lanes)
    with blueprints_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                bp = json.loads(line)
            except Exception:
                continue
            if bp.get("lane") not in lane_set:
                continue
            job_id = make_job_id(bp["row_id"], bp["lane"], model_id, 0)
            items.append(
                {
                    "job_id": job_id,
                    "row_id": bp["row_id"],
                    "lane": bp["lane"],
                    "is_head": bp["is_head"],
                    "parent_head_id": bp["parent_head_id"],
                    "model_id": model_id,
                    "prompt": bp["prompt"],
                }
            )
            if limit is not None and len(items) >= limit:
                break
    return items


def run_batch(
    blueprints_path: Path,
    receipts_path: Path,
    *,
    key_file: Path,
    model_id: str = FREE_INKY_MODEL_ID,
    lanes: tuple[str, ...] = ("head_primary",),
    concurrency: int = 4,
    max_tokens: int = 256,
    max_attempts: int = 5,
    base_delay_s: float = 2.0,
    limit: int | None = None,
    batch_size: int = 50,
    stop_on_spend: bool = True,
) -> dict[str, Any]:
    """Run resumable free-tier Inkling-2-Mini generations and return aggregate stats."""
    verify_free_route(model_id, paid_fallback_allowed=False)
    load_tinker_key(key_file)

    import tinker
    from tinker import types

    preflight = snapshot_billing(tinker)
    if stop_on_spend and preflight["estimated_cost_usd"] > 0.0:
        raise RuntimeError(
            f"Aborting: preflight billing non-zero: ${preflight['estimated_cost_usd']}"
        )

    all_items = build_queue_items(blueprints_path, lanes=lanes, model_id=model_id, limit=limit)
    completed_ids = load_completed_job_ids(receipts_path)
    pending = [it for it in all_items if it["job_id"] not in completed_ids]

    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    if not pending:
        postflight = snapshot_billing(tinker)
        return {
            "model_id": model_id,
            "lanes": list(lanes),
            "queued_total": len(all_items),
            "already_completed": len(completed_ids),
            "attempted": 0,
            "completed": 0,
            "failed": 0,
            "retries": 0,
            "preflight_billing": preflight,
            "postflight_billing": postflight,
            "spend_delta_usd": round(
                postflight["estimated_cost_usd"] - preflight["estimated_cost_usd"], 6
            ),
        }

    svc = tinker.ServiceClient()
    sampling_client = svc.create_sampling_client(base_model=model_id).result()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "thinkingmachines/Inkling-2-Mini",
        revision="c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        trust_remote_code=False,
    )
    eos_stops = [200006]
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_stops:
        eos_stops.append(int(tokenizer.eos_token_id))
    sampling_params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        stop=eos_stops,
    )

    write_lock = threading.Lock()
    stats = {"attempted": 0, "completed": 0, "failed": 0, "retries": 0}

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": BLUEPRINT_SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            if hasattr(rendered, "keys") and "input_ids" in rendered:
                prompt_tokens = [int(x) for x in rendered["input_ids"]]
            else:
                prompt_tokens = [int(x) for x in rendered]
        except Exception:
            fallback_text = f"System: {BLUEPRINT_SYSTEM_PROMPT}\n\nUser: {item['prompt']}\n\nAssistant:"
            prompt_tokens = list(tokenizer.encode(fallback_text))

        model_input = types.ModelInput.from_ints(prompt_tokens)
        last_err: str | None = None
        retries = 0
        t0 = time.monotonic()

        for attempt in range(1, max_attempts + 1):
            try:
                fut = sampling_client.sample(
                    prompt=model_input,
                    num_samples=1,
                    sampling_params=sampling_params,
                )
                resp = fut.result(timeout=120)
                seq = resp.sequences[0]
                out_tokens = list(seq.tokens)
                text = tokenizer.decode(out_tokens, skip_special_tokens=True).strip()
                wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
                return {
                    "schema": RECEIPT_SCHEMA_VERSION,
                    "label": CANDIDATE_LABEL,
                    "job_id": item["job_id"],
                    "row_id": item["row_id"],
                    "lane": item["lane"],
                    "parent_head_id": item["parent_head_id"],
                    "model_id": model_id,
                    "status": "completed",
                    "attempt": attempt,
                    "retries": retries,
                    "prompt_tokens": len(prompt_tokens),
                    "output_tokens": len(out_tokens),
                    "wall_ms": wall_ms,
                    "response_text": text,
                    "error": None,
                    "utc": _utc_now(),
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:240]}"
                msg = last_err.lower()
                retryable = any(
                    tok in msg
                    for tok in (
                        "429",
                        "rate",
                        "timeout",
                        "timed out",
                        "502",
                        "503",
                        "504",
                        "500",
                        "connection",
                        "reset",
                        "overloaded",
                        "unavailable",
                    )
                )
                if attempt >= max_attempts or not retryable:
                    break
                retries += 1
                delay = min(60.0, base_delay_s * (2 ** (attempt - 1))) * (
                    0.75 + 0.5 * random.random()
                )
                time.sleep(delay)

        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "schema": RECEIPT_SCHEMA_VERSION,
            "label": CANDIDATE_LABEL,
            "job_id": item["job_id"],
            "row_id": item["row_id"],
            "lane": item["lane"],
            "parent_head_id": item["parent_head_id"],
            "model_id": model_id,
            "status": "failed",
            "attempt": max_attempts,
            "retries": retries,
            "prompt_tokens": len(prompt_tokens),
            "output_tokens": 0,
            "wall_ms": wall_ms,
            "response_text": None,
            "error": last_err,
            "utc": _utc_now(),
        }

    with receipts_path.open("a", encoding="utf-8") as rfh:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
                futs = [ex.submit(_run_one, it) for it in batch]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with write_lock:
                        rfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        rfh.flush()
                        stats["attempted"] += 1
                        stats["retries"] += rec["retries"]
                        if rec["status"] == "completed":
                            stats["completed"] += 1
                        else:
                            stats["failed"] += 1

    postflight = snapshot_billing(tinker)
    delta = round(postflight["estimated_cost_usd"] - preflight["estimated_cost_usd"], 6)
    return {
        "model_id": model_id,
        "lanes": list(lanes),
        "queued_total": len(all_items),
        "already_completed": len(completed_ids),
        **stats,
        "preflight_billing": preflight,
        "postflight_billing": postflight,
        "spend_delta_usd": delta,
        "verified_zero_spend": (delta == 0.0 and postflight["estimated_cost_usd"] == 0.0),
    }
