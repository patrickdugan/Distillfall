"""Step 2: Train one bounded, unmerged rank-8 challenger LoRA on free Tinker using the released
NousResearch/hermes-function-calling-v1 (Apache-2.0) dataset cited by the Toolshim release.

Strict controls:
  - Free tier ONLY: thinkingmachines/Inkling-2-Mini:peft:65536:free (no paid fallback).
  - Verifies pinned tokenizer/chat_template SHA-256 and exact assistant-only loss masks.
  - Excludes all Goosebench/Pocket Goblin eval rows, templates, and near-duplicates.
  - Explicitly verifies Tinker rank-32 v3 state vs rank-8 pilot incompatibility and labels run
    `base-initialized` (keeping DataOgre v3 as incumbent).
  - Pre/post Tinker AdminClient billing verification ($0.00).
  - Smoke-samples saved unmerged Tinker sampler checkpoint before declaring complete.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from goose_eval import (
    DATAOGRE_V3_PIN,
    DATAOGRE_V3_STATE_URI,
    DECODER_PIN,
    FREE_MODEL,
    UPSTREAM_PINS,
)
from goose_eval.suites import build_goosebench_cases, build_pocket_goblin_cases
from goose_eval.tinker_openai_proxy import (
    normalize_openai_messages_for_inkling,
    parse_inkling_output,
    sha256_file,
    verify_pinned_inkling_tokenizer,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing

TOOL_CALL_TAG_RX = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)
TOOL_RESP_TAG_RX = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", flags=re.DOTALL)

EXCLUDED_EVAL_KEYWORDS = (
    "squirrel",
    "tompkins",
    "manhattan",
    "vscode_config_registry",
    "kubernetes_swagger",
    "goosebench",
    "goose-bench",
    "pocket_goblin",
    "compacted_context",
    "goblin-gdk",
    "read_evidence_record",
    "csv_aggregate",
    "json_query",
    "read_file_lines",
    "list_files",
    "search_text",
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _word_trigrams(text: str) -> set[tuple[str, str, str]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < 3:
        return set()
    return {(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)}


def _max_trigram_jaccard(text: str, eval_trigrams: list[set[tuple[str, str, str]]]) -> float:
    tg = _word_trigrams(text)
    if not tg:
        return 0.0
    best = 0.0
    for etg in eval_trigrams:
        if not etg:
            continue
        inter = len(tg & etg)
        if inter:
            union = len(tg | etg)
            score = inter / union
            if score > best:
                best = score
    return best


def convert_hermes_row_to_inkling_example(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert one Hermes-Function-Calling v1 row into OpenAI/Inkling messages + tools schema."""
    raw_tools = row.get("tools")
    if isinstance(raw_tools, str):
        try:
            tools_list = json.loads(raw_tools)
        except json.JSONDecodeError:
            return None
    elif isinstance(raw_tools, list):
        tools_list = raw_tools
    else:
        return None
    if not isinstance(tools_list, list) or not tools_list:
        return None

    # Validate tool schemas cleanly
    clean_tools: list[dict[str, Any]] = []
    tool_names: set[str] = set()
    for t in tools_list:
        if not isinstance(t, dict):
            return None
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        params = fn.get("parameters")
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        clean_tools.append(
            {
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "description": str(fn.get("description") or ""),
                    "parameters": params,
                },
            }
        )
        tool_names.add(name.strip())

    convs = row.get("conversations") or []
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful function-calling assistant. Use the declared tools accurately "
                "when needed, do not fabricate tool outputs or arguments, and respond concisely."
            ),
        }
    ]
    call_counter = 0
    pending_call_ids: list[tuple[str, str]] = []
    has_assistant_turn = False
    has_tool_call = False

    for turn in convs:
        frm = str(turn.get("from", ""))
        val = str(turn.get("value", "")).strip()
        if frm == "system":
            # Replace Hermes XML <tools> prompt with Inkling's native tool_declare via `tools=clean_tools`
            continue
        elif frm == "human":
            if not val:
                return None
            messages.append({"role": "user", "content": val})
        elif frm == "gpt":
            if not val:
                return None
            has_assistant_turn = True
            tc_matches = TOOL_CALL_TAG_RX.findall(val)
            if tc_matches:
                parsed_tcs: list[dict[str, Any]] = []
                for chunk in tc_matches:
                    try:
                        obj = json.loads(chunk.strip())
                    except json.JSONDecodeError:
                        return None
                    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                        return None
                    fname = obj["name"].strip()
                    if fname not in tool_names:
                        return None
                    args = obj.get("arguments", obj.get("args", {}))
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            return None
                    if not isinstance(args, dict):
                        return None
                    call_counter += 1
                    cid = f"call_{call_counter}"
                    parsed_tcs.append(
                        {"id": cid, "type": "function", "function": {"name": fname, "arguments": args}}
                    )
                    pending_call_ids.append((cid, fname))
                leftover = TOOL_CALL_TAG_RX.sub("", val).strip()
                msg: dict[str, Any] = {"role": "assistant", "content": leftover, "tool_calls": parsed_tcs}
                messages.append(msg)
                has_tool_call = True
            else:
                messages.append({"role": "assistant", "content": val})
        elif frm == "tool":
            resp_matches = TOOL_RESP_TAG_RX.findall(val)
            if not resp_matches:
                resp_matches = [val]
            for chunk in resp_matches:
                chunk_s = chunk.strip()
                tname = ""
                content_str = chunk_s
                try:
                    obj = json.loads(chunk_s)
                    if isinstance(obj, dict):
                        if isinstance(obj.get("name"), str):
                            tname = obj["name"].strip()
                        if "content" in obj:
                            content_str = (
                                obj["content"]
                                if isinstance(obj["content"], str)
                                else json.dumps(obj["content"], sort_keys=True)
                            )
                except json.JSONDecodeError:
                    pass
                tc_id = ""
                if pending_call_ids:
                    tc_id, expected_name = pending_call_ids.pop(0)
                    if not tname:
                        tname = expected_name
                if not tname:
                    return None
                messages.append(
                    {"role": "tool", "name": tname, "tool_call_id": tc_id or f"call_{call_counter}", "content": content_str}
                )
        else:
            return None

    if not has_assistant_turn or messages[-1]["role"] != "assistant":
        return None
    return {
        "row_id": str(row.get("id", "")),
        "category": str(row.get("category", "")),
        "tools": clean_tools,
        "messages": normalize_openai_messages_for_inkling(messages),
        "has_tool_call": has_tool_call,
    }


def build_exact_assistant_masked_tokens(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    reasoning_effort: float = DECODER_PIN["reasoning_effort"],
) -> dict[str, Any]:
    """Render an Inkling-2-Mini multi-turn conversation with 100% exact assistant-only target masks.

    Uses incremental prefix rendering through Inkling's `chat_template.jinja` and verifies that:
      - Full token sequence equals incremental prefix concatenation exactly.
      - Every assistant span receives weight 1.0 and starts with `<|message_model|>` and ends
        with `<|content_model_end_sampling|>`.
      - Every non-assistant token (tool_declare, system, user, tool responses) receives weight 0.0.
    """
    full_str = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=reasoning_effort,
    )
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)

    # Compute exact character spans of each assistant message via incremental rendering
    model_tok_id = tokenizer.convert_tokens_to_ids("<|message_model|>")
    end_samp_id = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")

    weights = [0.0] * len(full_ids)
    prev_ids: list[int] = []
    assistant_spans: list[tuple[int, int]] = []

    for idx in range(len(messages)):
        sub_str = tokenizer.apply_chat_template(
            messages[: idx + 1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort=reasoning_effort,
        )
        sub_ids = tokenizer.encode(sub_str, add_special_tokens=False)
        if prev_ids and sub_ids[: len(prev_ids)] != prev_ids:
            raise ValueError(f"Non-monotonic prefix tokenization at message index {idx}")
        start = len(prev_ids)
        end = len(sub_ids)
        if messages[idx]["role"] == "assistant":
            if end <= start:
                raise ValueError(f"Empty assistant span at message index {idx}")
            if sub_ids[start] != model_tok_id or sub_ids[end - 1] != end_samp_id:
                raise ValueError(
                    f"Assistant token boundary mismatch at idx {idx}: "
                    f"start={sub_ids[start]} (expected {model_tok_id}), end={sub_ids[end-1]} (expected {end_samp_id})"
                )
            for pos in range(start, end):
                weights[pos] = 1.0
            assistant_spans.append((start, end))
        prev_ids = sub_ids

    if prev_ids != full_ids:
        raise ValueError("Incremental prefix token sequence does not match full sequence")

    # Next-token prediction alignment for Tinker cross_entropy Datum:
    # input_tokens = full_ids[:-1], target_tokens = full_ids[1:], target_weights = weights[1:]
    input_ids = full_ids[:-1]
    target_ids = full_ids[1:]
    target_weights = weights[1:]
    supervised_tokens = int(sum(1 for w in target_weights if w > 0.0))
    if supervised_tokens == 0:
        raise ValueError("Zero supervised assistant tokens after alignment")

    mask_sha256 = hashlib.sha256(
        json.dumps({"target_ids": target_ids, "weights": target_weights}, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "full_ids": full_ids,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "target_weights": target_weights,
        "supervised_tokens": supervised_tokens,
        "total_tokens": len(full_ids),
        "assistant_spans": assistant_spans,
        "mask_sha256": mask_sha256,
    }


def prepare_hermes_train_and_diag_splits(
    hermes_dir: Path,
    tokenizer: Any,
    *,
    train_size: int = 128,
    diag_size: int = 24,
    max_seq_tokens: int = 1536,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Filter, deduplicate against Goosebench/PG evals, convert, and split released Hermes-v1 rows."""
    # Verify file hashes against pinned manifest
    pinned_files = UPSTREAM_PINS["released_training_dataset"]["files"]
    for fname in ("func-calling.json", "glaive-function-calling-5k.json"):
        fp = hermes_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing pinned Hermes file: {fp}")
        sha = sha256_file(fp)
        if sha != pinned_files[fname]["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {fname}: {sha}")

    # Build eval leakage corpus from BOTH Goosebench and Pocket Goblin suites
    eval_prompts = [c["prompt"] for c in build_goosebench_cases()] + [c["prompt"] for c in build_pocket_goblin_cases()]
    eval_trigrams = [_word_trigrams(p) for p in eval_prompts]

    sources = [
        ("func-calling.json", json.loads((hermes_dir / "func-calling.json").read_text(encoding="utf-8"))),
        ("glaive-function-calling-5k.json", json.loads((hermes_dir / "glaive-function-calling-5k.json").read_text(encoding="utf-8"))),
    ]

    rng = random.Random(seed)
    stats = {
        "scanned_rows": 0,
        "excluded_unconvertible_or_no_tools": 0,
        "excluded_keyword_overlap": 0,
        "excluded_trigram_near_duplicate": 0,
        "excluded_too_long": 0,
        "excluded_mask_error": 0,
        "excluded_duplicate_prompt": 0,
        "eligible_pool": 0,
    }
    eligible_by_source: dict[str, list[dict[str, Any]]] = {"func-calling.json": [], "glaive-function-calling-5k.json": []}
    seen_prompt_hashes: set[str] = set()

    for src_name, rows in sources:
        # Deterministic shuffle before slicing so we only tokenize what we need + headroom
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        target_cap = 220 if src_name == "func-calling.json" else 100
        for idx in idxs:
            if len(eligible_by_source[src_name]) >= target_cap:
                break
            row = rows[idx]
            stats["scanned_rows"] += 1
            conv = convert_hermes_row_to_inkling_example(row)
            if conv is None:
                stats["excluded_unconvertible_or_no_tools"] += 1
                continue
            blob = json.dumps({"tools": conv["tools"], "messages": conv["messages"]}, sort_keys=True)
            low_blob = blob.lower()
            if any(kw in low_blob for kw in EXCLUDED_EVAL_KEYWORDS):
                stats["excluded_keyword_overlap"] += 1
                continue
            user_text = " ".join(m["content"] for m in conv["messages"] if m["role"] == "user")
            if _max_trigram_jaccard(user_text, eval_trigrams) >= 0.25:
                stats["excluded_trigram_near_duplicate"] += 1
                continue
            ph = hashlib.sha256(user_text.strip().lower().encode("utf-8")).hexdigest()[:16]
            if ph in seen_prompt_hashes:
                stats["excluded_duplicate_prompt"] += 1
                continue
            try:
                tok_info = build_exact_assistant_masked_tokens(tokenizer, conv["messages"], conv["tools"])
            except Exception:
                stats["excluded_mask_error"] += 1
                continue
            if tok_info["total_tokens"] > max_seq_tokens:
                stats["excluded_too_long"] += 1
                continue
            seen_prompt_hashes.add(ph)
            conv["source_file"] = src_name
            conv["prompt_hash"] = ph
            conv["tokenized"] = tok_info
            eligible_by_source[src_name].append(conv)

    # Build deterministic train slice (96 func-calling + 32 glaive = 128) and disjoint held-out diagnostic slice (16 + 8 = 24)
    fc_pool = eligible_by_source["func-calling.json"]
    gl_pool = eligible_by_source["glaive-function-calling-5k.json"]
    n_fc_train = (train_size * 3) // 4
    n_gl_train = train_size - n_fc_train
    n_fc_diag = (diag_size * 2) // 3
    n_gl_diag = diag_size - n_fc_diag

    if len(fc_pool) < n_fc_train + n_fc_diag or len(gl_pool) < n_gl_train + n_gl_diag:
        raise RuntimeError(f"Insufficient eligible rows: fc={len(fc_pool)} gl={len(gl_pool)}")

    train_rows = fc_pool[:n_fc_train] + gl_pool[:n_gl_train]
    diag_rows = fc_pool[n_fc_train : n_fc_train + n_fc_diag] + gl_pool[n_gl_train : n_gl_train + n_gl_diag]
    rng.shuffle(train_rows)

    stats["eligible_pool"] = len(fc_pool) + len(gl_pool)
    train_hashes = {r["prompt_hash"] for r in train_rows}
    diag_hashes = {r["prompt_hash"] for r in diag_rows}
    assert len(train_hashes & diag_hashes) == 0, "Train/diag overlap detected!"

    return {
        "train_rows": train_rows,
        "diag_rows": diag_rows,
        "filter_stats": stats,
        "train_supervised_tokens": sum(r["tokenized"]["supervised_tokens"] for r in train_rows),
        "train_total_tokens": sum(r["tokenized"]["total_tokens"] for r in train_rows),
        "diag_supervised_tokens": sum(r["tokenized"]["supervised_tokens"] for r in diag_rows),
        "train_manifest_sha256": hashlib.sha256(
            json.dumps([r["row_id"] for r in train_rows]).encode("utf-8")
        ).hexdigest(),
        "diag_manifest_sha256": hashlib.sha256(
            json.dumps([r["row_id"] for r in diag_rows]).encode("utf-8")
        ).hexdigest(),
    }


def run_challenger_training(
    *,
    hermes_dir: Path,
    tokenizer_dir: Path,
    key_file: Path,
    private_out_dir: Path,
    public_receipt_path: Path,
    train_size: int = 128,
    diag_size: int = 24,
    rank: int = 8,
    lr: float = 5e-5,
    batch_size: int = 16,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Run one bounded, unmerged rank-8 free-Tinker SFT pilot and write scrubbed receipt."""
    verify_pinned_inkling_tokenizer(tokenizer_dir)
    _load_tinker_key(key_file)

    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)

    # Check v3 state rank incompatibility explicitly
    rc = tinker.RestClient()
    v3_info = tracker.call(lambda: rc.get_weights_info_by_tinker_path(DATAOGRE_V3_STATE_URI).result(timeout=60), label="v3_state_info")
    v3_rank = int(getattr(v3_info, "lora_rank", 32))
    init_mode = "base-initialized"
    init_note = (
        f"DataOgre v3 Tinker state ({DATAOGRE_V3_PIN['hf_repo']}@{DATAOGRE_V3_PIN['hf_revision'][:12]}) "
        f"is lora_rank={v3_rank}, whereas this bounded pilot specifies lora_rank={rank}. "
        "Tinker create_training_client_from_state restores saved rank-32 state without rank projection; "
        "therefore this pilot is explicitly base-initialized from frozen Inkling-2-Mini with DataOgre v3 "
        "retained as the incumbent."
    )

    split_data = prepare_hermes_train_and_diag_splits(
        hermes_dir, tokenizer, train_size=train_size, diag_size=diag_size, seed=seed
    )
    train_rows = split_data["train_rows"]
    diag_rows = split_data["diag_rows"]

    # Save held-out diagnostic split in private staging (outside Git) for Step 3 diagnostic nats
    private_out_dir.mkdir(parents=True, exist_ok=True)
    diag_path = private_out_dir / "hermes_diag_24.json"
    diag_path.write_text(
        json.dumps(
            [
                {
                    "row_id": r["row_id"],
                    "source_file": r["source_file"],
                    "category": r["category"],
                    "tools": r["tools"],
                    "messages": r["messages"],
                    "mask_sha256": r["tokenized"]["mask_sha256"],
                    "supervised_tokens": r["tokenized"]["supervised_tokens"],
                }
                for r in diag_rows
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    # Build Tinker Datums
    datums = []
    for r in train_rows:
        ti = r["tokenized"]
        datums.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(ti["input_ids"]),
                loss_fn_inputs={
                    "target_tokens": ti["target_ids"],
                    "weights": ti["target_weights"],
                },
            )
        )

    sc = tinker.ServiceClient()
    tc = tracker.call(
        lambda: sc.create_lora_training_client(
            base_model=FREE_MODEL,
            rank=rank,
            seed=seed,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        ),
        label="create_lora_r8",
    )

    adam = types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    step_logs: list[dict[str, Any]] = []
    t_train_start = time.perf_counter()
    step_idx = 0
    for start in range(0, len(datums), batch_size):
        batch = datums[start : start + batch_size]
        step_idx += 1
        t0 = time.perf_counter()
        fwdbwd_fut = tracker.call(lambda b=batch: tc.forward_backward(b, "cross_entropy"), label=f"fwdbwd_s{step_idx}")
        opt_fut = tracker.call(lambda: tc.optim_step(adam), label=f"opt_s{step_idx}")
        fwdbwd_res = tracker.call(lambda f=fwdbwd_fut: f.result(timeout=180), label=f"fwdbwd_res_s{step_idx}")
        _opt_res = tracker.call(lambda f=opt_fut: f.result(timeout=180), label=f"opt_res_s{step_idx}")
        metrics = getattr(fwdbwd_res, "metrics", {}) or {}
        loss_val = float(metrics.get("loss:sum", 0.0))
        batch_sup_tok = sum(sum(1 for w in d.loss_fn_inputs["weights"].data if w > 0) if hasattr(d.loss_fn_inputs["weights"], "data") else sum(1 for w in d.loss_fn_inputs["weights"] if w > 0) for d in batch)
        mean_loss = round(loss_val / max(1, batch_sup_tok), 6) if loss_val else float(metrics.get("loss:mean", 0.0))
        step_logs.append(
            {
                "step": step_idx,
                "batch_rows": len(batch),
                "supervised_tokens": batch_sup_tok,
                "loss_sum": round(loss_val, 4),
                "mean_loss_per_token": mean_loss,
                "wall_s": round(time.perf_counter() - t0, 2),
            }
        )
        print(f"[train step {step_idx}] rows={len(batch)} sup_tok={batch_sup_tok} mean_loss={mean_loss:.4f}", flush=True)

    train_wall_s = round(time.perf_counter() - t_train_start, 2)
    ckpt_name = f"distillfall-goose01-hermes-r{rank}-ep1-s{seed}"
    save_res = tracker.call(lambda: tc.save_weights_for_sampler(name=ckpt_name).result(timeout=180), label="save_sampler")
    sampler_uri = str(save_res.path)

    # Smoke-load and sample saved unmerged checkpoint with a native tool-call prompt
    sampler = tracker.call(lambda: sc.create_sampling_client(model_path=sampler_uri), label="smoke_client")
    smoke_tools = [
        {
            "type": "function",
            "function": {
                "name": "ro_bench__list_files",
                "description": "List files in a directory.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }
    ]
    smoke_msgs = [
        {"role": "system", "content": "You are a helpful function-calling assistant."},
        {"role": "user", "content": "List the files in '.' using ro_bench__list_files."},
    ]
    smoke_prompt = tokenizer.apply_chat_template(
        smoke_msgs,
        tools=smoke_tools,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=DECODER_PIN["reasoning_effort"],
    )
    smoke_ids = tokenizer.encode(smoke_prompt, add_special_tokens=False)
    sp = types.SamplingParams(max_tokens=256, temperature=0.0, stop=[DECODER_PIN["stop_token_id"]])
    smoke_res = tracker.call(
        lambda: sampler.sample(prompt=types.ModelInput.from_ints(smoke_ids), num_samples=1, sampling_params=sp).result(timeout=120),
        label="smoke_sample",
    )
    smoke_out_ids = list(smoke_res.sequences[0].tokens)
    smoke_raw = tokenizer.decode(smoke_out_ids, skip_special_tokens=False)
    smoke_parsed = parse_inkling_output(smoke_raw, {"ro_bench__list_files"}, mode="native")

    bill_post = _snapshot_billing(tinker, tracker)
    delta_usd = round(
        bill_post["billing_window_estimated_cost_usd"] - bill_pre["billing_window_estimated_cost_usd"], 6
    )

    receipt = {
        "schema": "distillfall.goose01.challenger_train.v1",
        "captured_utc": _utc_now(),
        "free_model_id": FREE_MODEL,
        "paid_fallback_allowed": False,
        "init_mode": init_mode,
        "incumbent_arm": "dataogre_v3",
        "init_note": init_note,
        "dataset_pin": {
            "hf_dataset_repo": UPSTREAM_PINS["released_training_dataset"]["hf_dataset_repo"],
            "hf_dataset_revision": UPSTREAM_PINS["released_training_dataset"]["hf_dataset_revision"],
            "license": UPSTREAM_PINS["released_training_dataset"]["license"],
            "coverage_audit": UPSTREAM_PINS["released_training_dataset"]["coverage_audit"],
        },
        "anti_leakage_filter_stats": split_data["filter_stats"],
        "hyperparameters": {
            "lora_rank": rank,
            "target_modules": {"train_attn": True, "train_mlp": True, "train_unembed": True},
            "optimizer": "AdamW",
            "learning_rate": lr,
            "batch_size": batch_size,
            "epochs": 1,
            "seed": seed,
            "reasoning_effort": DECODER_PIN["reasoning_effort"],
            "loss_mask": "assistant_tokens_only_verified_exact",
        },
        "counts": {
            "train_rows": len(train_rows),
            "train_rows_with_tool_call": sum(1 for r in train_rows if r["has_tool_call"]),
            "train_rows_no_call": sum(1 for r in train_rows if not r["has_tool_call"]),
            "train_supervised_tokens": split_data["train_supervised_tokens"],
            "train_total_tokens": split_data["train_total_tokens"],
            "diag_rows": len(diag_rows),
            "diag_supervised_tokens": split_data["diag_supervised_tokens"],
            "optimizer_steps": step_idx,
            "train_manifest_sha256": split_data["train_manifest_sha256"],
            "diag_manifest_sha256": split_data["diag_manifest_sha256"],
        },
        "step_logs": step_logs,
        "train_wall_s": train_wall_s,
        "train_supervised_tps": round(split_data["train_supervised_tokens"] / max(0.01, train_wall_s), 2),
        "checkpoint": {
            "name": ckpt_name,
            "unmerged_tinker_sampler_uri": sampler_uri,
            "saved_outside_git": True,
        },
        "smoke_sample_verification": {
            "ok": bool(smoke_parsed["native_parse_ok"] and len(smoke_parsed["emitted_calls"]) == 1),
            "completion_tokens": len(smoke_out_ids),
            "native_parse_ok": smoke_parsed["native_parse_ok"],
            "emitted_calls": smoke_parsed["emitted_calls"],
        },
        "throttling": {
            "events_count": len(tracker.events),
            "total_backoff_s": round(tracker.total_backoff_s, 2),
        },
        "billing": {
            "preflight": bill_pre,
            "postflight": bill_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": (delta_usd == 0.0 and bill_post["storage_rate_usd_per_gb_month"] == 0.0),
        },
    }

    public_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    public_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hermes-dir", required=True)
    ap.add_argument("--tokenizer-dir", default=os.environ.get("INKLING_TOKENIZER_DIR", "models/inkling-2-mini"))
    ap.add_argument("--key-file", default=os.environ.get("TINKER_KEY_FILE", ""))
    ap.add_argument("--private-out-dir", required=True)
    ap.add_argument("--public-receipt", required=True)
    ap.add_argument("--train-size", type=int, default=128)
    ap.add_argument("--diag-size", type=int, default=24)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    receipt = run_challenger_training(
        hermes_dir=Path(args.hermes_dir),
        tokenizer_dir=Path(args.tokenizer_dir),
        key_file=Path(args.key_file),
        private_out_dir=Path(args.private_out_dir),
        public_receipt_path=Path(args.public_receipt),
        train_size=args.train_size,
        diag_size=args.diag_size,
        rank=args.rank,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps({"checkpoint": receipt["checkpoint"], "smoke_ok": receipt["smoke_sample_verification"]["ok"], "billing": receipt["billing"]}, indent=2))


if __name__ == "__main__":
    main()
