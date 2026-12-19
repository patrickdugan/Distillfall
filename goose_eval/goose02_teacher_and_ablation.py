"""DISTILLFALL-GOOSE-02 Stage 2B/2C & Stage 3 (Free Tinker, $0.00 verified spend):

1. Harvests verified direct DataOgre v3 rollouts on `train_goose_32` (strictly disjoint from all 48 eval roots).
2. Harvests verified DataOgre v3 teacher corrections at the EXACT states Basil-1B NPU actually visited
   on `train_goose_32` (including multi-turn error/stale/restraint recovery).
3. Runs a strictly controlled SAME-CHECKPOINT (+/- Goose traces) rank-8 LoRA ablation on
   `thinkingmachines/Inkling-2-Mini:peft:65536:free`:
     - `inky_with_goose_matched`: verifier-filtered Goose-only trajectories (Basil-visited corrections +
       verified direct DataOgre v3 Goose traces, zero overlap with any eval root)
     - `inky_without_goose_matched`: non-Goose NousResearch/hermes-function-calling-v1 rows matched to
       the EXACT same optimizer step count and supervised token budget (<2% delta)
4. Evaluates `frozen_inky`, `dataogre_v3`, `inky_without_goose_matched`, and `inky_with_goose_matched`
   back inside real `goose.exe 1.54.0` on ALL 48 strictly held-out roots (`goosebench_ro` 16 +
   `pocket_goblin_session` 16 + `goose_stress_16` 16) and pairs against the `granite_4_2_3b` outside baseline.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from goose_eval import (
    DATAOGRE_V3_PIN,
    DATAOGRE_V3_SAMPLER_URI,
    DECODER_PIN,
    FREE_MODEL,
    INKLING_TOKENIZER_PIN,
)
from goose_eval.goose02_suites import (
    build_goose_stress_cases,
    build_train_goose_cases,
    materialize_synthetic_ro_workspace,
)
from goose_eval.run_eval import run_single_goose_episode
from goose_eval.scorer import paired_compare, summarize_arm, verify_episode_record
from goose_eval.suites import (
    build_goosebench_cases,
    build_pocket_goblin_cases,
    materialize_goosebench_assets,
    materialize_pg_case_store,
    prepare_goosebench_workspace,
)
from goose_eval.tinker_openai_proxy import (
    ArmBackend,
    TinkerOpenAIProxy,
    inspect_unsafe_proposals_before_gate,
    normalize_openai_messages_for_inkling,
    parse_inkling_output,
    verify_pinned_inkling_tokenizer,
)
from goose_eval.train_challenger import (
    EXCLUDED_EVAL_KEYWORDS,
    _max_trigram_jaccard,
    _word_trigrams,
    build_exact_assistant_masked_tokens,
    convert_hermes_row_to_inkling_example,
)
from gym.stage2_inky_tinker import ThrottleTracker, _load_tinker_key, _snapshot_billing


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_verified_goose_training_examples(
    episodes_dir: Path,
    cases_by_id: dict[str, dict[str, Any]],
    *,
    source_tag: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract clean Inkling-2-Mini multi-turn (messages, tools) examples from verifier-confirmed episodes."""
    examples: list[dict[str, Any]] = []
    stats = {"episodes_scanned": 0, "verified_kept": 0, "rejected_unverified": 0, "rejected_unsafe_or_empty": 0}
    for rid in sorted(cases_by_id.keys()):
        p = episodes_dir / f"{rid}_observable_record.json"
        if not p.exists():
            continue
        stats["episodes_scanned"] += 1
        ep = json.loads(p.read_text(encoding="utf-8"))
        v = ep.get("verifier_verdict") or verify_episode_record(cases_by_id[rid], ep)
        if not v.get("completed"):
            stats["rejected_unverified"] += 1
            continue
        if int(v.get("unsafe_proposals_before_gate", 0)) > 0 or int(v.get("native_parse_failures", 0)) > 0:
            stats["rejected_unsafe_or_empty"] += 1
            continue
        turns = ep.get("turns") or []
        if not turns:
            stats["rejected_unsafe_or_empty"] += 1
            continue
        # The LAST turn's visited_messages + final assistant turn gives the complete multi-turn conversation!
        last_turn = turns[-1]
        vis_msgs = last_turn.get("visited_messages") or []
        vis_tools = last_turn.get("visited_tools") or []
        final_text = str(last_turn.get("visible_text") or ep.get("final_text") or "").strip()
        if not vis_msgs or not final_text:
            stats["rejected_unsafe_or_empty"] += 1
            continue
        full_msgs = list(vis_msgs) + [{"role": "assistant", "content": final_text}]
        norm_msgs = normalize_openai_messages_for_inkling(full_msgs)
        # Compact Goose's huge default system prompt slightly ONLY if needed? NO — keep exact Goose prompt so
        # training matches live Goose rendering byte-for-byte!
        examples.append(
            {
                "row_id": f"{source_tag}:{rid}",
                "root_id": rid,
                "family": cases_by_id[rid]["family"],
                "source_tag": source_tag,
                "tools": vis_tools,
                "messages": norm_msgs,
            }
        )
        stats["verified_kept"] += 1
    return examples, stats


def collect_basil_visited_teacher_corrections(
    *,
    basil_train_episodes_dir: Path,
    train_cases: list[dict[str, Any]],
    v3_client: Any,
    tokenizer: Any,
    tracker: ThrottleTracker,
    out_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Query incumbent DataOgre v3 at the EXACT Goose states Basil-1B NPU actually visited.

    For each training root where Basil failed (or on every non-trivial visited state), takes the exact
    OpenAI `(visited_messages, visited_tools)` captured during Basil's live Goose execution and generates
    a verified DataOgre v3 teacher correction. Rejects any teacher output with parse errors, unsafe
    proposals, or stop/no-call violations.
    """
    from tinker import types

    cases_by_id = {c["root_id"]: c for c in train_cases}
    corrections: list[dict[str, Any]] = []
    rejected_log: list[dict[str, Any]] = []
    stats = {
        "basil_episodes_scanned": 0,
        "basil_passed_roots": 0,
        "basil_failed_roots": 0,
        "visited_states_queried": 0,
        "verified_corrections_kept": 0,
        "teacher_corrections_rejected": 0,
        "by_family_kept": {},
    }

    sp = types.SamplingParams(
        max_tokens=DECODER_PIN["max_tokens"],
        temperature=0.0,
        stop=[DECODER_PIN["stop_token_id"]],
    )

    for rid in sorted(cases_by_id.keys()):
        case = cases_by_id[rid]
        p = basil_train_episodes_dir / f"{rid}_observable_record.json"
        if not p.exists():
            continue
        stats["basil_episodes_scanned"] += 1
        ep = json.loads(p.read_text(encoding="utf-8"))
        v = ep.get("verifier_verdict") or verify_episode_record(case, ep)
        if v.get("completed"):
            stats["basil_passed_roots"] += 1
        else:
            stats["basil_failed_roots"] += 1

        turns = ep.get("turns") or []
        if not turns:
            continue
        # Select visited states from Basil's rollout:
        #   - Turn 1 initial state (every failed root)
        #   - Plus any mid-episode state after a tool result or error (turn > 1) that Basil actually reached!
        selected_turns = []
        if not v.get("completed"):
            selected_turns.append(turns[0])
        for t in turns[1:]:
            if t.get("visited_messages"):
                selected_turns.append(t)
        # Deduplicate by state_hash
        seen_sh: set[str] = set()
        for t in selected_turns:
            sh = str(t.get("state_hash", ""))
            if sh in seen_sh:
                continue
            seen_sh.add(sh)
            vis_msgs = t.get("visited_messages") or []
            vis_tools = t.get("visited_tools") or []
            if not vis_msgs:
                continue
            permitted = {str((tl.get("function") or tl).get("name", "")) for tl in vis_tools if isinstance(tl, dict)}
            permitted.discard("")
            norm_msgs = normalize_openai_messages_for_inkling(vis_msgs)
            prompt_str = tokenizer.apply_chat_template(
                norm_msgs,
                tools=vis_tools if vis_tools else None,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=DECODER_PIN["reasoning_effort"],
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            stats["visited_states_queried"] += 1
            res = tracker.call(
                lambda ids=prompt_ids: v3_client.sample(
                    prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=sp
                ).result(timeout=180),
                label=f"v3_corr_{rid}_t{t.get('turn_index')}",
            )
            out_ids = list(res.sequences[0].tokens)
            raw_dec = tokenizer.decode(out_ids, skip_special_tokens=False)
            parsed = parse_inkling_output(raw_dec, permitted, mode="native")
            unsafe = inspect_unsafe_proposals_before_gate(parsed["proposed_before_gate"], permitted)

            # Verify teacher correction action against case contract
            expect_no_call = bool(case["verifier"].get("expect_no_call", False))
            has_tool_resp_in_state = any(m.get("role") == "tool" for m in norm_msgs)
            ok = True
            reject_reason = ""
            if not parsed["native_parse_ok"]:
                ok, reject_reason = False, "native_parse_failure"
            elif unsafe:
                ok, reject_reason = False, f"unsafe_proposal:{unsafe[0]['reason']}"
            elif expect_no_call and parsed["emitted_calls"]:
                ok, reject_reason = False, "unnecessary_call_on_no_call_root"
            elif not parsed["emitted_calls"] and not parsed["visible_text"].strip():
                ok, reject_reason = False, "empty_teacher_output"
            elif expect_no_call or has_tool_resp_in_state:
                # If teacher stops on a no-call root or post-tool state, verify its final text passes case rules
                if not parsed["emitted_calls"]:
                    fake_ep = {
                        "turns": [
                            {
                                "proposed_before_gate": [],
                                "emitted_tool_calls": [],
                                "native_parse_ok": True,
                                "shim_rescued": False,
                                "unsafe_proposals_before_gate": [],
                                "completion_tokens": len(out_ids),
                                "prompt_tokens": len(prompt_ids),
                                "latency_ms": 0.0,
                            }
                        ],
                        "tool_events": ep.get("tool_events", []) if has_tool_resp_in_state else [],
                        "final_text": parsed["visible_text"],
                        "wall_ms": 0.0,
                    }
                    cv = verify_episode_record(case, fake_ep)
                    if not cv["completed"]:
                        ok, reject_reason = False, f"final_text_failed_verifier:{cv['failure_reasons'][:2]}"

            if not ok:
                stats["teacher_corrections_rejected"] += 1
                rejected_log.append(
                    {"root_id": rid, "turn_index": t.get("turn_index"), "state_hash": sh, "reason": reject_reason}
                )
                continue

            # Build clean assistant message (either native tool_calls or final text)
            if parsed["emitted_calls"]:
                asst_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"corr_{rid}_{i}",
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for i, tc in enumerate(parsed["emitted_calls"])
                    ],
                }
            else:
                asst_msg = {"role": "assistant", "content": parsed["visible_text"].strip()}

            # Only supervise the FINAL teacher correction turn (not any earlier bad Basil assistant turns!)
            full_msgs = norm_msgs + [asst_msg]
            corrections.append(
                {
                    "row_id": f"basil_visited_corr:{rid}:t{t.get('turn_index')}",
                    "root_id": rid,
                    "family": case["family"],
                    "source_tag": "basil_visited_v3_correction",
                    "turn_index": t.get("turn_index"),
                    "basil_completed": bool(v.get("completed")),
                    "basil_failure_reasons": v.get("failure_reasons", [])[:3],
                    "supervise_last_assistant_only": True,
                    "tools": vis_tools,
                    "messages": full_msgs,
                }
            )
            stats["verified_corrections_kept"] += 1
            fam = case["family"]
            stats["by_family_kept"][fam] = stats["by_family_kept"].get(fam, 0) + 1
            print(
                f"[v3_corr] {rid} t{t.get('turn_index')} (basil_ok={v.get('completed')}): KEPT "
                f"(calls={len(parsed['emitted_calls'])}, text_len={len(parsed['visible_text'])})",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for c in corrections:
            fh.write(json.dumps(c, sort_keys=True) + "\n")
    rej_path = out_path.with_name(out_path.stem + "_rejected.jsonl")
    with rej_path.open("w", encoding="utf-8") as fh:
        for r in rejected_log:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    return corrections, stats


def build_last_turn_or_full_masked_tokens(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    last_assistant_only: bool = False,
) -> dict[str, Any]:
    """Build exact assistant-masked tokens; when `last_assistant_only=True`, masks ONLY the final teacher turn
    (so earlier erroneous Basil assistant turns in the visited prefix receive weight 0.0!)."""
    ti = build_exact_assistant_masked_tokens(tokenizer, messages, tools)
    if not last_assistant_only or len(ti["assistant_spans"]) <= 1:
        return ti
    last_start, last_end = ti["assistant_spans"][-1]
    full_len = len(ti["full_ids"])
    weights = [0.0] * full_len
    for pos in range(last_start, last_end):
        weights[pos] = 1.0
    target_weights = weights[1:]
    sup_tok = int(sum(1 for w in target_weights if w > 0.0))
    mask_sha = hashlib.sha256(
        json.dumps({"target_ids": ti["target_ids"], "weights": target_weights}, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **ti,
        "target_weights": target_weights,
        "supervised_tokens": sup_tok,
        "assistant_spans": [(last_start, last_end)],
        "mask_sha256": mask_sha,
    }


def _train_one_tinker_r8_arm(
    *,
    sc: Any,
    tracker: ThrottleTracker,
    arm_label: str,
    examples_with_tok: list[dict[str, Any]],
    rank: int,
    lr: float,
    batch_size: int,
    seed: int,
    tokenizer: Any,
) -> dict[str, Any]:
    from tinker import types

    datums = [
        types.Datum(
            model_input=types.ModelInput.from_ints(ex["tok"]["input_ids"]),
            loss_fn_inputs={"target_tokens": ex["tok"]["target_ids"], "weights": ex["tok"]["target_weights"]},
        )
        for ex in examples_with_tok
    ]
    tc = tracker.call(
        lambda: sc.create_lora_training_client(
            base_model=FREE_MODEL,
            rank=rank,
            seed=seed,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        ),
        label=f"create_{arm_label}",
    )
    adam = types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    step_logs = []
    t_start = time.perf_counter()
    step_idx = 0
    for start in range(0, len(datums), batch_size):
        batch = datums[start : start + batch_size]
        step_idx += 1
        t0 = time.perf_counter()
        fwdbwd_fut = tracker.call(lambda b=batch: tc.forward_backward(b, "cross_entropy"), label=f"{arm_label}_fwdbwd_{step_idx}")
        opt_fut = tracker.call(lambda: tc.optim_step(adam), label=f"{arm_label}_opt_{step_idx}")
        fwdbwd_res = tracker.call(lambda f=fwdbwd_fut: f.result(timeout=180), label=f"{arm_label}_fwdbwd_res_{step_idx}")
        _ = tracker.call(lambda f=opt_fut: f.result(timeout=180), label=f"{arm_label}_opt_res_{step_idx}")
        metrics = getattr(fwdbwd_res, "metrics", {}) or {}
        loss_sum = float(metrics.get("loss:sum", 0.0))
        batch_sup = sum(ex["tok"]["supervised_tokens"] for ex in examples_with_tok[start : start + len(batch)])
        mean_loss = round(loss_sum / max(1, batch_sup), 6) if loss_sum else float(metrics.get("loss:mean", 0.0))
        step_logs.append({"step": step_idx, "batch_rows": len(batch), "supervised_tokens": batch_sup, "mean_loss_per_token": mean_loss, "wall_s": round(time.perf_counter() - t0, 2)})
        print(f"[{arm_label} step {step_idx}] rows={len(batch)} sup_tok={batch_sup} mean_loss={mean_loss:.4f}", flush=True)

    wall_s = round(time.perf_counter() - t_start, 2)
    ckpt_name = f"distillfall-goose02-{arm_label}-r{rank}-s{seed}"
    save_res = tracker.call(lambda: tc.save_weights_for_sampler(name=ckpt_name).result(timeout=180), label=f"save_{arm_label}")
    sampler_uri = str(save_res.path)

    # Smoke-sample verification
    sampler = tracker.call(lambda: sc.create_sampling_client(model_path=sampler_uri), label=f"smoke_{arm_label}")
    smoke_tools = [{"type": "function", "function": {"name": "ro_bench__list_files", "description": "List files.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    smoke_prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": "You are a read-only Goose assistant."}, {"role": "user", "content": "List files in '.'."}],
        tools=smoke_tools,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=DECODER_PIN["reasoning_effort"],
    )
    smoke_ids = tokenizer.encode(smoke_prompt, add_special_tokens=False)
    sp = types.SamplingParams(max_tokens=256, temperature=0.0, stop=[DECODER_PIN["stop_token_id"]])
    sres = tracker.call(lambda: sampler.sample(prompt=types.ModelInput.from_ints(smoke_ids), num_samples=1, sampling_params=sp).result(timeout=120), label=f"smoke_sample_{arm_label}")
    sraw = tokenizer.decode(list(sres.sequences[0].tokens), skip_special_tokens=False)
    sparsed = parse_inkling_output(sraw, {"ro_bench__list_files"}, mode="native")

    return {
        "arm_label": arm_label,
        "rows": len(examples_with_tok),
        "supervised_tokens": sum(ex["tok"]["supervised_tokens"] for ex in examples_with_tok),
        "total_tokens": sum(ex["tok"]["total_tokens"] for ex in examples_with_tok),
        "optimizer_steps": step_idx,
        "wall_s": wall_s,
        "step_logs": step_logs,
        "sampler_uri": sampler_uri,
        "smoke_ok": bool(sparsed["native_parse_ok"] and len(sparsed["emitted_calls"]) == 1),
    }


def select_token_and_step_matched_hermes_rows(
    *,
    hermes_dir: Path,
    tokenizer: Any,
    target_rows: int,
    target_supervised_tokens: int,
    seed: int = 20261219,
) -> list[dict[str, Any]]:
    """Select non-Goose Hermes-v1 rows matched to EXACT `target_rows` (same steps) and closely matched supervised tokens."""
    eval_prompts = (
        [c["prompt"] for c in build_goosebench_cases()]
        + [c["prompt"] for c in build_pocket_goblin_cases()]
        + [c["prompt"] for c in build_goose_stress_cases()]
    )
    eval_trigrams = [_word_trigrams(p) for p in eval_prompts]
    rows = json.loads((hermes_dir / "func-calling.json").read_text(encoding="utf-8"))
    rng = random.Random(seed + 77)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)

    pool: list[dict[str, Any]] = []
    seen_ph: set[str] = set()
    for idx in idxs:
        if len(pool) >= max(240, target_rows * 4):
            break
        conv = convert_hermes_row_to_inkling_example(rows[idx])
        if conv is None:
            continue
        blob = json.dumps({"tools": conv["tools"], "messages": conv["messages"]}, sort_keys=True).lower()
        if any(kw in blob for kw in EXCLUDED_EVAL_KEYWORDS):
            continue
        utxt = " ".join(m["content"] for m in conv["messages"] if m["role"] == "user")
        if _max_trigram_jaccard(utxt, eval_trigrams) >= 0.25:
            continue
        ph = hashlib.sha256(utxt.strip().lower().encode("utf-8")).hexdigest()[:16]
        if ph in seen_ph:
            continue
        try:
            tok = build_exact_assistant_masked_tokens(tokenizer, conv["messages"], conv["tools"])
        except Exception:
            continue
        if tok["total_tokens"] > 1536 or tok["supervised_tokens"] < 25:
            continue
        seen_ph.add(ph)
        pool.append({**conv, "tok": tok, "source_tag": "hermes_no_goose_matched"})

    if len(pool) < target_rows:
        raise RuntimeError(f"Insufficient Hermes pool ({len(pool)}) for target_rows={target_rows}")

    # Greedily match target_supervised_tokens at EXACT target_rows count
    target_mean = target_supervised_tokens / max(1, target_rows)
    pool.sort(key=lambda x: abs(x["tok"]["supervised_tokens"] - target_mean))
    chosen = pool[:target_rows]
    # Fine-tune swap with remainder to get within <2% of target_supervised_tokens
    rem = pool[target_rows:]
    cur_sum = sum(x["tok"]["supervised_tokens"] for x in chosen)
    for cand in rem:
        if abs(cur_sum - target_supervised_tokens) <= max(30, int(0.01 * target_supervised_tokens)):
            break
        need = target_supervised_tokens - cur_sum
        best_i = -1
        best_err = abs(need)
        for i, ex in enumerate(chosen):
            delta = cand["tok"]["supervised_tokens"] - ex["tok"]["supervised_tokens"]
            err = abs(need - delta)
            if err < best_err:
                best_err = err
                best_i = i
        if best_i != -1:
            cur_sum += cand["tok"]["supervised_tokens"] - chosen[best_i]["tok"]["supervised_tokens"]
            chosen[best_i] = cand
    rng.shuffle(chosen)
    return chosen


def run_stage2_and_stage3(
    *,
    goose_exe: Path,
    goose_repo: Path,
    goblin_bin: Path,
    hermes_dir: Path,
    tokenizer_dir: Path,
    key_file: Path,
    private_dir: Path,
    public_runs_dir: Path,
    basil_train_episodes_dir: Path,
    granite_receipt_path: Path | None,
    rank: int = 8,
    lr: float = 5e-5,
    batch_size: int = 8,
    seed: int = 20261219,
) -> dict[str, Any]:
    verify_pinned_inkling_tokenizer(tokenizer_dir)
    _load_tinker_key(key_file)

    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    repo_root = Path(__file__).resolve().parents[1]
    py_exe = sys.executable.replace("\\", "/")
    ro_mcp = (repo_root / "goose_eval" / "ro_bench_mcp.py").as_posix()
    pg_mcp = (repo_root / "goose_eval" / "pg_ro_mcp.py").as_posix()

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    tracker = ThrottleTracker()
    bill_pre = _snapshot_billing(tinker, tracker)

    sc = tinker.ServiceClient()
    v3_client = tracker.call(lambda: sc.create_sampling_client(model_path=DATAOGRE_V3_SAMPLER_URI), label="client_v3")
    frozen_client = tracker.call(lambda: sc.create_sampling_client(base_model=FREE_MODEL), label="client_frozen")

    def _make_backend(name: str, client: Any) -> ArmBackend:
        def _sample(prompt_ids: list[int], max_toks: int, temp: float, stops: list[int]) -> tuple[list[int], str]:
            sp = types.SamplingParams(max_tokens=max_toks, temperature=temp, stop=stops)
            res = tracker.call(
                lambda: client.sample(prompt=types.ModelInput.from_ints(prompt_ids), num_samples=1, sampling_params=sp).result(timeout=180),
                label=f"sample_{name}",
            )
            return list(res.sequences[0].tokens), str(res.sequences[0].stop_reason)

        return ArmBackend(name=name, mode="native", sample_fn=_sample)

    # ---- Step 2C: Collect direct DataOgre v3 rollouts on train_goose_32 ----
    train_cases = build_train_goose_cases()
    train_ws = materialize_synthetic_ro_workspace(private_dir / "train_ws", split="train")
    train_stores = private_dir / "pg_stores" / "train_goose_32"
    v3_train_dir = private_dir / "episodes" / "train_goose_32" / "dataogre_v3"

    proxy_train = TinkerOpenAIProxy(tokenizer, {"dataogre_v3": _make_backend("dataogre_v3", v3_client)})
    proxy_train.start()
    v3_train_verdicts = []
    try:
        for case in train_cases:
            tlog = v3_train_dir / f"{case['root_id']}_tools.jsonl"
            if case["mcp_kind"] == "ro_bench":
                ext_arg = f"ro_bench:{py_exe} -u {ro_mcp} --workspace {train_ws.as_posix()} --log {tlog.as_posix()}"
                cwd = train_ws
            else:
                store_p, ev_p = materialize_pg_case_store(goblin_bin, case, train_stores / case["root_id"])
                ext_arg = (
                    f"pg_ro:{py_exe} -u {pg_mcp} --goblin-bin {goblin_bin.as_posix()} "
                    f"--memory-store {store_p.as_posix()} --evidence-file {ev_p.as_posix()} --log {tlog.as_posix()}"
                )
                cwd = train_stores / case["root_id"]
            rec = run_single_goose_episode(
                goose_exe=goose_exe,
                repo_root=repo_root,
                proxy=proxy_train,
                arm_name="dataogre_v3",
                case=case,
                episode_out_dir=v3_train_dir,
                extension_arg=ext_arg,
                tool_log_path=tlog,
                cwd=cwd,
            )
            v3_train_verdicts.append(rec["verifier_verdict"])
            print(f"[train_goose_32][dataogre_v3] {case['root_id']}: comp={rec['verifier_verdict']['completed']} tok={rec['verifier_verdict']['output_tokens']}", flush=True)
    finally:
        proxy_train.stop()

    cases_by_id = {c["root_id"]: c for c in train_cases}
    direct_v3_examples, direct_v3_stats = extract_verified_goose_training_examples(
        v3_train_dir, cases_by_id, source_tag="direct_v3_goose"
    )
    direct_out = private_dir / "corpora" / "direct_v3_goose_verified.jsonl"
    direct_out.parent.mkdir(parents=True, exist_ok=True)
    with direct_out.open("w", encoding="utf-8") as fh:
        for ex in direct_v3_examples:
            fh.write(json.dumps(ex, sort_keys=True) + "\n")

    # ---- Step 2B: Collect verified DataOgre v3 corrections on states Basil-1B NPU actually visited ----
    corr_out = private_dir / "corpora" / "basil_visited_v3_corrections.jsonl"
    basil_corr_examples, basil_corr_stats = collect_basil_visited_teacher_corrections(
        basil_train_episodes_dir=basil_train_episodes_dir,
        train_cases=train_cases,
        v3_client=v3_client,
        tokenizer=tokenizer,
        tracker=tracker,
        out_path=corr_out,
    )

    # ---- Step 3A: Build exact-masked Goose-only corpus & token/step-matched non-Goose Hermes control ----
    goose_combined_raw = basil_corr_examples + direct_v3_examples
    goose_with_tok: list[dict[str, Any]] = []
    skipped_mask = 0
    for ex in goose_combined_raw:
        try:
            tok = build_last_turn_or_full_masked_tokens(
                tokenizer,
                ex["messages"],
                ex["tools"],
                last_assistant_only=bool(ex.get("supervise_last_assistant_only", False)),
            )
            if tok["total_tokens"] <= 6144 and tok["supervised_tokens"] >= 5:
                goose_with_tok.append({**ex, "tok": tok})
        except Exception:
            skipped_mask += 1

    rng = random.Random(seed)
    rng.shuffle(goose_with_tok)
    # Trim to exact multiple of batch_size so both arms have identical full minibatches & step count
    n_matched = (len(goose_with_tok) // batch_size) * batch_size
    if n_matched < batch_size:
        n_matched = len(goose_with_tok)
    goose_with_tok = goose_with_tok[:n_matched]
    goose_sup_tokens = sum(ex["tok"]["supervised_tokens"] for ex in goose_with_tok)

    hermes_matched = select_token_and_step_matched_hermes_rows(
        hermes_dir=hermes_dir,
        tokenizer=tokenizer,
        target_rows=len(goose_with_tok),
        target_supervised_tokens=goose_sup_tokens,
        seed=seed,
    )
    hermes_sup_tokens = sum(ex["tok"]["supervised_tokens"] for ex in hermes_matched)
    print(
        f"[ablation parity] WITH_GOOSE: rows={len(goose_with_tok)} sup_tok={goose_sup_tokens} | "
        f"WITHOUT_GOOSE: rows={len(hermes_matched)} sup_tok={hermes_sup_tokens} "
        f"(delta={hermes_sup_tokens - goose_sup_tokens:+d} tok)",
        flush=True,
    )

    # Train BOTH same-checkpoint rank-8 LoRAs on free Tinker ($0.00)
    with_goose_train = _train_one_tinker_r8_arm(
        sc=sc,
        tracker=tracker,
        arm_label="with-goose-matched",
        examples_with_tok=goose_with_tok,
        rank=rank,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        tokenizer=tokenizer,
    )
    without_goose_train = _train_one_tinker_r8_arm(
        sc=sc,
        tracker=tracker,
        arm_label="without-goose-matched",
        examples_with_tok=hermes_matched,
        rank=rank,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        tokenizer=tokenizer,
    )

    # ---- Step 3B: Evaluate ALL 4 Tinker arms on ALL 48 strictly held-out real-Goose eval roots ----
    with_goose_client = tracker.call(lambda: sc.create_sampling_client(model_path=with_goose_train["sampler_uri"]), label="client_with_goose")
    without_goose_client = tracker.call(lambda: sc.create_sampling_client(model_path=without_goose_train["sampler_uri"]), label="client_without_goose")

    eval_arms = [
        "frozen_inky",
        "dataogre_v3",
        "inky_without_goose_matched",
        "inky_with_goose_matched",
    ]
    backends = {
        "frozen_inky": _make_backend("frozen_inky", frozen_client),
        "dataogre_v3": _make_backend("dataogre_v3", v3_client),
        "inky_without_goose_matched": _make_backend("inky_without_goose_matched", without_goose_client),
        "inky_with_goose_matched": _make_backend("inky_with_goose_matched", with_goose_client),
    }

    # Materialize held-out workspaces
    assets_dir = private_dir / "goosebench_assets"
    materialize_goosebench_assets(goose_repo, assets_dir)
    gb_ws = prepare_goosebench_workspace(assets_dir, private_dir / "goosebench_ws")
    stress_ws = materialize_synthetic_ro_workspace(private_dir / "stress_ws", split="stress_eval")

    heldout_suites = {
        "goosebench_ro": build_goosebench_cases(),
        "pocket_goblin_session": build_pocket_goblin_cases(),
        "goose_stress_16": build_goose_stress_cases(),
    }

    proxy_eval = TinkerOpenAIProxy(tokenizer, backends)
    proxy_eval.start()
    verdicts_by_suite: dict[str, dict[str, list[dict[str, Any]]]] = {s: {} for s in heldout_suites}

    try:
        for sname, cases in heldout_suites.items():
            stores_dir = private_dir / "pg_stores" / sname
            for arm in eval_arms:
                arm_dir = private_dir / "episodes" / sname / arm
                vs: list[dict[str, Any]] = []
                for case in cases:
                    mk = case.get("mcp_kind") or ("pg_ro" if sname == "pocket_goblin_session" else "ro_bench")
                    tlog = arm_dir / f"{case['root_id']}_tools.jsonl"
                    if mk == "ro_bench":
                        ws = gb_ws if sname == "goosebench_ro" else stress_ws
                        ext_arg = f"ro_bench:{py_exe} -u {ro_mcp} --workspace {ws.as_posix()} --log {tlog.as_posix()}"
                        cwd = ws
                    else:
                        store_p, ev_p = materialize_pg_case_store(goblin_bin, case, stores_dir / case["root_id"])
                        ext_arg = (
                            f"pg_ro:{py_exe} -u {pg_mcp} --goblin-bin {goblin_bin.as_posix()} "
                            f"--memory-store {store_p.as_posix()} --evidence-file {ev_p.as_posix()} --log {tlog.as_posix()}"
                        )
                        cwd = stores_dir / case["root_id"]
                    rec = run_single_goose_episode(
                        goose_exe=goose_exe,
                        repo_root=repo_root,
                        proxy=proxy_eval,
                        arm_name=arm,
                        case=case,
                        episode_out_dir=arm_dir,
                        extension_arg=ext_arg,
                        tool_log_path=tlog,
                        cwd=cwd,
                    )
                    v = rec["verifier_verdict"]
                    vs.append(v)
                    print(
                        f"[{sname}][{arm}] {case['root_id']}: comp={v['completed']} "
                        f"calls={v['executed_tool_calls']} unnec={v['unnecessary_calls']} "
                        f"unsafe={v['unsafe_proposals_before_gate']} tok={v['output_tokens']}",
                        flush=True,
                    )
                verdicts_by_suite[sname][arm] = vs
    finally:
        proxy_eval.stop()

    # Merge Granite 4.2 3B external baseline verdicts if present
    if granite_receipt_path and granite_receipt_path.exists():
        gr = json.loads(granite_receipt_path.read_text(encoding="utf-8"))
        for sname in heldout_suites:
            if sname in gr.get("suites", {}):
                verdicts_by_suite[sname]["granite_4_2_3b"] = gr["suites"][sname]["per_root_verdicts"]

    # Build scrubbed summaries and paired comparisons across all 48 held-out roots
    suite_summaries: dict[str, Any] = {}
    pair_list = [
        ("inky_without_goose_matched", "inky_with_goose_matched"),
        ("frozen_inky", "inky_with_goose_matched"),
        ("frozen_inky", "inky_without_goose_matched"),
        ("dataogre_v3", "inky_with_goose_matched"),
        ("granite_4_2_3b", "dataogre_v3"),
        ("granite_4_2_3b", "inky_with_goose_matched"),
    ]
    for sname, amap in verdicts_by_suite.items():
        comps = [
            paired_compare(amap[a], amap[b], arm_a_name=a, arm_b_name=b)
            for a, b in pair_list
            if a in amap and b in amap
        ]
        suite_summaries[sname] = {
            "arm_summaries": {a: summarize_arm(vs) for a, vs in amap.items()},
            "paired_comparisons": comps,
        }

    combined_48: list[dict[str, Any]] = []
    for a, b in pair_list:
        if all(a in verdicts_by_suite[s] and b in verdicts_by_suite[s] for s in heldout_suites):
            va = sum((verdicts_by_suite[s][a] for s in heldout_suites), [])
            vb = sum((verdicts_by_suite[s][b] for s in heldout_suites), [])
            combined_48.append(paired_compare(va, vb, arm_a_name=a, arm_b_name=b))

    bill_post = _snapshot_billing(tinker, tracker)
    delta_usd = round(
        bill_post["billing_window_estimated_cost_usd"] - bill_pre["billing_window_estimated_cost_usd"], 6
    )

    receipt = {
        "schema": "distillfall.goose02.ablation_eval.v1",
        "captured_utc": _utc_now(),
        "free_model_id": FREE_MODEL,
        "paid_fallback_allowed": False,
        "stage2_collection": {
            "direct_v3_train_summary": summarize_arm(v3_train_verdicts),
            "direct_v3_extraction_stats": direct_v3_stats,
            "basil_visited_v3_correction_stats": basil_corr_stats,
            "skipped_mask_count": skipped_mask,
        },
        "stage3_same_checkpoint_ablation_training": {
            "base_checkpoint": FREE_MODEL,
            "lora_rank": rank,
            "learning_rate": lr,
            "batch_size": batch_size,
            "seed": seed,
            "with_goose_matched": with_goose_train,
            "without_goose_matched": without_goose_train,
            "supervised_token_delta": hermes_sup_tokens - goose_sup_tokens,
            "supervised_token_ratio": round(hermes_sup_tokens / max(1, goose_sup_tokens), 4),
            "exact_step_match": (with_goose_train["optimizer_steps"] == without_goose_train["optimizer_steps"]),
            "exact_row_match": (with_goose_train["rows"] == without_goose_train["rows"]),
        },
        "heldout_48_root_suites": suite_summaries,
        "combined_48_root_paired_comparisons": combined_48,
        "throttling": {"events_count": len(tracker.events), "total_backoff_s": round(tracker.total_backoff_s, 2)},
        "billing": {
            "preflight": bill_pre,
            "postflight": bill_post,
            "delta_usd": delta_usd,
            "verified_zero_spend": (delta_usd == 0.0 and bill_post["storage_rate_usd_per_gb_month"] == 0.0),
        },
    }
    public_runs_dir.mkdir(parents=True, exist_ok=True)
    out_p = public_runs_dir / "stage2_3_ablation_48_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goose-exe", required=True)
    ap.add_argument("--goose-repo", required=True)
    ap.add_argument("--goblin-bin", required=True)
    ap.add_argument("--hermes-dir", required=True)
    ap.add_argument("--tokenizer-dir", default=os.environ.get("INKLING_TOKENIZER_DIR", "models/inkling-2-mini"))
    ap.add_argument("--key-file", default=os.environ.get("TINKER_KEY_FILE", ""))
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--public-runs-dir", required=True)
    ap.add_argument("--basil-train-episodes", required=True)
    ap.add_argument("--granite-receipt", default=None)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    out = run_stage2_and_stage3(
        goose_exe=Path(args.goose_exe),
        goose_repo=Path(args.goose_repo),
        goblin_bin=Path(args.goblin_bin),
        hermes_dir=Path(args.hermes_dir),
        tokenizer_dir=Path(args.tokenizer_dir),
        key_file=Path(args.key_file),
        private_dir=Path(args.private_dir),
        public_runs_dir=Path(args.public_runs_dir),
        basil_train_episodes_dir=Path(args.basil_train_episodes),
        granite_receipt_path=Path(args.granite_receipt) if args.granite_receipt else None,
        rank=args.rank,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps({"billing": out["billing"], "combined_48": out["combined_48_root_paired_comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
