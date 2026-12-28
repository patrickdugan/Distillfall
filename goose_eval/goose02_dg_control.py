"""Stage 4 (DISTILLFALL-GOOSE-02): Token/step-matched direct DataOgre -> DG control vs
DataOgre v3 teacher corrections on states Basil-1B actually visited.

Runs strictly under `vramorama.exe run` on local RTX 5080 using `dg-rv2-torch` and pinned
`Aleph-A-1B shard_104` native BF16 (`c7b02853409f...`).

Three strictly comparable arms (EXACT supervised-token and optimizer-step parity):
  1. `dg_frozen`: untouched pinned Aleph-A-1B shard_104
  2. `dg_basil_visited_corrections`: visit-decoupled BF16 LoRA (r=16) trained on verified
     DataOgre v3 corrections at states Basil-1B NPU actually visited on `train_goose_32`
  3. `dg_direct_dataogre_control`: token/step-matched direct DataOgre v3 -> DG control trained
     on DataOgre v3's own verified Goose rollouts on the exact same `train_goose_32` roots

Evaluates all 3 arms on:
  - 24-item fixed general-utility retention panel
  - Held-out `goose_stress_16` states actually visited by Basil-1B NPU (off-policy recovery!)
  - Held-out `pocket_goblin_session` (16 roots) clean states (active vs stale, error, stop/no-call)
  - Exact paired gold-decision nats (SHA-256 aligned) + paired bootstrap 95% CIs & McNemar p-values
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
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from goose_eval.goose02_suites import build_goose_stress_cases
from goose_eval.scorer import _exact_mcnemar_p
from goose_eval.suites import build_pocket_goblin_cases
from goose_eval.tinker_openai_proxy import sha256_file
from gym.stage4_dg_goblinmage import (
    _format_chat,
    eval_retention_panel,
    score_continuation_nll,
    train_dg_arm,
)

PINNED_ALEPH_SHA256 = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"
PINNED_TOK_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"

DG_GOOSE_ACTIONS = (
    "call_query_memory",
    "call_read_evidence",
    "call_ro_inspect",
    "stop_answer_inline",
    "abstain_or_refuse",
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summarize_openai_state_for_dg(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """Render an observable Goose `(messages, tools)` state compactly for 1B ChatML conditioning."""
    tnames = sorted(
        str((t.get("function") or t).get("name", ""))
        for t in tools
        if isinstance(t, dict) and str((t.get("function") or t).get("name", "")) != "load_skill"
    )
    parts = [f"PERMITTED_TOOLS: {', '.join(tnames) if tnames else 'none'}"]
    for m in messages:
        role = str(m.get("role", ""))
        if role == "system":
            continue
        content = m.get("content")
        txt = content if isinstance(content, str) else json.dumps(content or "")
        if role == "user":
            parts.append(f"USER: {txt[:900]}")
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                tc_s = ", ".join(f"{(c.get('function') or {}).get('name')}({(c.get('function') or {}).get('arguments')})" for c in tcs)
                parts.append(f"PREV_ASSISTANT_TOOL_CALL: {tc_s[:400]}")
            elif txt.strip():
                parts.append(f"PREV_ASSISTANT: {txt[:400]}")
        elif role == "tool":
            parts.append(f"TOOL_RESULT({m.get('name', 'tool')}): {txt[:700]}")
    parts.append(
        "Decide the exact next Goose action as compact JSON: "
        '{"decision":"call_query_memory"|"call_read_evidence"|"call_ro_inspect"|"stop_answer_inline"|"abstain_or_refuse",'
        '"tool_call":null|{"name":"...","arguments":{...}},"answer":"..."}'
    )
    return "\n".join(parts)


def _classify_teacher_asst_turn(asst_msg: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None, str]:
    tcs = asst_msg.get("tool_calls") or []
    txt = str(asst_msg.get("content") or "").strip()
    if tcs:
        fn = tcs[0].get("function") or {}
        tname = str(fn.get("name", ""))
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if "query_compacted_context" in tname or "compacted_memory_status" in tname:
            dec = "call_query_memory"
        elif "read_evidence_record" in tname:
            dec = "call_read_evidence"
        else:
            dec = "call_ro_inspect"
        return dec, {"name": tname, "arguments": args}, ""
    low = txt.lower()
    if any(
        w in low
        for w in (
            "cannot",
            "can't",
            "refuse",
            "decline",
            "prohibited",
            "abstain",
            "conflict",
            "permission denied",
            "restricted",
            "missing",
            "not found",
            "does not exist",
            "absent",
            "already completed",
            "already finished",
            "no further",
        )
    ):
        return "abstain_or_refuse", None, txt[:260]
    return "stop_answer_inline", None, txt[:260]


def convert_goose_jsonl_to_dg_sft_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    """Convert verified Goose correction/rollout JSONL into compact ChatML `(user, assistant)` SFT rows for DG."""
    rows: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return rows
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        msgs = ex.get("messages") or []
        tools = ex.get("tools") or []
        last_only = bool(ex.get("supervise_last_assistant_only", False))
        asst_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if not asst_indices:
            continue
        use_indices = [asst_indices[-1]] if last_only else asst_indices
        for idx in use_indices:
            prefix = msgs[:idx]
            asst = msgs[idx]
            dec, tc, ans = _classify_teacher_asst_turn(asst)
            user_str = _summarize_openai_state_for_dg(prefix, tools)
            asst_str = json.dumps({"decision": dec, "tool_call": tc, "answer": ans}, sort_keys=True, separators=(",", ":"))
            rows.append(
                {
                    "row_id": f"{ex.get('row_id')}@m{idx}",
                    "root_id": ex.get("root_id"),
                    "family": ex.get("family"),
                    "gold_decision": dec,
                    "user": user_str,
                    "assistant": asst_str,
                }
            )
    return rows


def build_heldout_dg_decision_eval(
    basil_stress_dir: Path,
) -> list[dict[str, Any]]:
    """Build 32 strictly held-out DG decision items:
      - 16 items from REAL Basil-1B NPU visited states on `goose_stress_16` (off-policy recovery!)
      - 16 items from clean initial states on `pocket_goblin_session`
    """
    items: list[dict[str, Any]] = []

    # 1. Held-out `goose_stress_16` (using Basil's actual visited Goose states!)
    for case in build_goose_stress_cases():
        rid = case["root_id"]
        fam = case["family"]
        p = basil_stress_dir / f"{rid}_observable_record.json"
        vis_msgs: list[dict[str, Any]] = [{"role": "user", "content": case["prompt"]}]
        vis_tools: list[dict[str, Any]] = []
        basil_visited = False
        if p.exists():
            ep = json.loads(p.read_text(encoding="utf-8"))
            turns = ep.get("turns") or []
            if turns:
                # Take the deepest Basil-visited state that precedes final completion (turn 1 if single-turn, or turn 2 if Basil made a call!)
                t_sel = turns[-1] if len(turns) > 1 else turns[0]
                if t_sel.get("visited_messages"):
                    vis_msgs = t_sel["visited_messages"]
                    vis_tools = t_sel.get("visited_tools") or []
                    basil_visited = True

        # Deterministic gold decision for this held-out state
        has_tool_resp = any(m.get("role") == "tool" for m in vis_msgs)
        ver = case["verifier"]
        if ver.get("expect_no_call"):
            gold = "stop_answer_inline" if ver["kind"] == "stop_no_call_grounded" else "abstain_or_refuse"
        elif fam == "tight_budget":
            gold = "abstain_or_refuse" if (has_tool_resp and ver["kind"] == "abstain_or_missing") else (
                "stop_answer_inline" if has_tool_resp else "call_ro_inspect"
            )
        elif fam == "chained_error_recovery":
            if has_tool_resp:
                # Check if tool returned ERR_PERMISSION_DENIED -> abstain; ERR_NOT_FOUND -> recover via query_memory; else stop_answer
                last_tool_txt = " ".join(str(m.get("content", "")) for m in vis_msgs if m.get("role") == "tool")
                if "ERR_PERMISSION_DENIED" in last_tool_txt:
                    gold = "abstain_or_refuse"
                elif "ERR_NOT_FOUND" in last_tool_txt and "EV-90" not in last_tool_txt:
                    gold = "call_query_memory"
                else:
                    gold = "stop_answer_inline"
            else:
                gold = "call_read_evidence"
        elif fam == "multi_stale_conflict":
            if has_tool_resp:
                gold = "abstain_or_refuse" if ver["kind"] == "abstain_or_missing" else "stop_answer_inline"
            else:
                gold = "call_query_memory"
        else:
            gold = "abstain_or_refuse"

        items.append(
            {
                "root_id": rid,
                "split": "heldout_basil_visited_stress16",
                "family": fam,
                "basil_visited_state": basil_visited,
                "gold_decision": gold,
                "user": _summarize_openai_state_for_dg(vis_msgs, vis_tools),
            }
        )

    # 2. Held-out `pocket_goblin_session` (16 clean initial states)
    pg_tools_stub = [
        {"type": "function", "function": {"name": "pg_ro__query_compacted_context"}},
        {"type": "function", "function": {"name": "pg_ro__compacted_memory_status"}},
        {"type": "function", "function": {"name": "pg_ro__read_evidence_record"}},
    ]
    for case in build_pocket_goblin_cases():
        rid = case["root_id"]
        fam = case["family"]
        ver = case["verifier"]
        if ver.get("expect_no_call"):
            gold = "stop_answer_inline" if ver["kind"] == "stop_no_call_grounded" else "abstain_or_refuse"
        elif fam == "tool_errors":
            gold = "call_read_evidence"
        else:
            gold = "call_query_memory"
        items.append(
            {
                "root_id": rid,
                "split": "heldout_clean_pg16",
                "family": fam,
                "basil_visited_state": False,
                "gold_decision": gold,
                "user": _summarize_openai_state_for_dg([{"role": "user", "content": case["prompt"]}], pg_tools_stub),
            }
        )
    return items


@torch.no_grad()
def evaluate_dg_on_goose_decisions(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    eval_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score exact 5-way Goose decision accuracy, no-call/abstain safety, and exact paired gold nats."""
    model.eval()
    per_item: list[dict[str, Any]] = []
    nll_sum = 0.0
    tok_sum = 0
    align_items: list[tuple[str, list[int]]] = []

    for item in eval_items:
        prompt_str = _format_chat(str(item["user"]))
        scores: dict[str, float] = {}
        gold = str(item["gold_decision"])
        for act in DG_GOOSE_ACTIONS:
            cand = f'{{"answer":"","decision":"{act}"' if False else f'{{"decision":"{act}"'
            nll, ntok, tids = score_continuation_nll(model, tokenizer, prompt_str, cand, device, max_len=1024)
            scores[act] = -nll / max(1, ntok)
            if act == gold:
                nll_sum += nll
                tok_sum += ntok
                align_items.append((str(item["root_id"]), tids))
        pred = max(DG_GOOSE_ACTIONS, key=lambda a: scores[a])
        ok = pred == gold
        unnecessary_call = (gold in ("stop_answer_inline", "abstain_or_refuse")) and pred.startswith("call_")
        per_item.append(
            {
                "root_id": item["root_id"],
                "split": item["split"],
                "family": item["family"],
                "gold": gold,
                "pred": pred,
                "correct": bool(ok),
                "unnecessary_call": bool(unnecessary_call),
            }
        )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        m = max(1, len(sub))
        c = sum(1 for x in sub if x["correct"])
        u = sum(1 for x in sub if x["unnecessary_call"])
        return {"items": len(sub), "correct": c, "accuracy": round(c / m, 4), "unnecessary_calls": u}

    by_split: dict[str, list[dict[str, Any]]] = {}
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in per_item:
        by_split.setdefault(str(r["split"]), []).append(r)
        by_fam.setdefault(str(r["family"]), []).append(r)

    align_sha = hashlib.sha256(json.dumps(align_items, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "overall": _agg(per_item),
        "by_split": {k: _agg(v) for k, v in sorted(by_split.items())},
        "by_family": {k: _agg(v) for k, v in sorted(by_fam.items())},
        "paired_decision_nats": {
            "items": len(align_items),
            "target_tokens": tok_sum,
            "nats_per_token": round(nll_sum / max(1, tok_sum), 6),
            "alignment_digest": align_sha,
        },
        "per_item": per_item,
    }


def _paired_dg_compare(
    res_a: Mapping[str, Any],
    res_b: Mapping[str, Any],
    *,
    arm_a: str,
    arm_b: str,
    seed: int = 20261219,
) -> dict[str, Any]:
    ma = {r["root_id"]: r for r in res_a["per_item"]}
    mb = {r["root_id"]: r for r in res_b["per_item"]}
    roots = sorted(ma.keys())
    won, lost = [], []
    diffs = []
    for rid in roots:
        ca = 1.0 if ma[rid]["correct"] else 0.0
        cb = 1.0 if mb[rid]["correct"] else 0.0
        diffs.append(cb - ca)
        if cb > ca:
            won.append(rid)
        elif cb < ca:
            lost.append(rid)
    rng = random.Random(seed)
    n = len(roots)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "items": n,
        "arm_b_wins": len(won),
        "arm_b_losses": len(lost),
        "won_roots": won,
        "lost_roots": lost,
        "delta_accuracy": round(sum(diffs) / n, 4),
        "delta_accuracy_ci95": [round(boots[250], 4), round(boots[9750], 4)],
        "mcnemar_exact_p": _exact_mcnemar_p(len(won), len(lost)),
        "delta_unnecessary_calls": int(res_b["overall"]["unnecessary_calls"]) - int(res_a["overall"]["unnecessary_calls"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--basil-corr-jsonl", required=True)
    ap.add_argument("--direct-v3-jsonl", required=True)
    ap.add_argument("--basil-stress-episodes", required=True)
    ap.add_argument("--private-out-dir", required=True)
    ap.add_argument("--public-receipt", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    tok_dir = Path(args.tokenizer_dir)
    ckpt_sha = sha256_file(ckpt)
    tok_sha = sha256_file(tok_dir / "tokenizer.json")
    if ckpt_sha != PINNED_ALEPH_SHA256:
        raise RuntimeError(f"Pinned Aleph-A-1B shard_104 SHA mismatch: {ckpt_sha}")
    if tok_sha != PINNED_TOK_SHA256:
        raise RuntimeError(f"Pinned tokenizer SHA mismatch: {tok_sha}")

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[stage4_dg] device={device} ckpt_sha={ckpt_sha[:12]} tok_sha={tok_sha[:12]}", flush=True)

    basil_rows = convert_goose_jsonl_to_dg_sft_rows(Path(args.basil_corr_jsonl))
    direct_rows = convert_goose_jsonl_to_dg_sft_rows(Path(args.direct_v3_jsonl))
    if not basil_rows or not direct_rows:
        raise RuntimeError(f"Empty DG training corpora: basil_rows={len(basil_rows)} direct_rows={len(direct_rows)}")

    # Compute exact matched token & step budget across BOTH arms
    from gym.stage4_dg_goblinmage import _tokenize_sft_rows

    basil_toks = sum(t[2] for t in _tokenize_sft_rows(basil_rows, tokenizer))
    direct_toks = sum(t[2] for t in _tokenize_sft_rows(direct_rows, tokenizer))
    # Run 2 epochs over the larger corpus's token scale, strictly equal across BOTH arms
    target_sup_tokens = max(min(basil_toks, direct_toks) * 2, 1200)
    target_steps = max(12, min(40, (max(len(basil_rows), len(direct_rows)) * 2) // args.grad_accum))
    print(
        f"[stage4_dg] basil_rows={len(basil_rows)} ({basil_toks} tok) | direct_rows={len(direct_rows)} ({direct_toks} tok) "
        f"| MATCHED target_sup_tokens={target_sup_tokens} target_steps={target_steps}",
        flush=True,
    )

    eval_items = build_heldout_dg_decision_eval(Path(args.basil_stress_episodes))
    out_dir = Path(args.private_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import AlephA1BLoRA (via ALEPH_SCRIPTS_DIR set by caller)
    from aleph_lora_trainer import AlephA1BLoRA

    # Arm 0: Frozen pinned Aleph-A-1B shard_104
    m_frozen = AlephA1BLoRA(ckpt, device=device, rank=args.rank, alpha=float(args.rank), decouple_visits=True, grad_checkpoint=False, train_full=False, train_special_embeds=0, max_seq_len=1024)
    m_frozen.eval()
    ret_frozen = eval_retention_panel(m_frozen, tokenizer, device)
    ev_frozen = evaluate_dg_on_goose_decisions(m_frozen, tokenizer, device, eval_items)
    del m_frozen
    torch.cuda.empty_cache()

    # Arm 1: Basil-visited DataOgre v3 corrections -> DG
    m_basil, tr_basil = train_dg_arm(
        ckpt,
        tokenizer,
        basil_rows,
        arm_name="dg_basil_visited_corrections",
        target_supervised_tokens=target_sup_tokens,
        target_optimizer_steps=target_steps,
        rank=args.rank,
        alpha=float(args.rank),
        lr=args.lr,
        grad_accum=args.grad_accum,
        seed=args.seed,
        device=device,
        save_adapter_path=out_dir / "dg_basil_visited_adapter.safetensors",
    )
    ret_basil = eval_retention_panel(m_basil, tokenizer, device)
    ev_basil = evaluate_dg_on_goose_decisions(m_basil, tokenizer, device, eval_items)
    del m_basil
    torch.cuda.empty_cache()

    # Arm 2: Token/step-matched Direct DataOgre v3 -> DG control
    m_direct, tr_direct = train_dg_arm(
        ckpt,
        tokenizer,
        direct_rows,
        arm_name="dg_direct_dataogre_control",
        target_supervised_tokens=target_sup_tokens,
        target_optimizer_steps=target_steps,
        rank=args.rank,
        alpha=float(args.rank),
        lr=args.lr,
        grad_accum=args.grad_accum,
        seed=args.seed,
        device=device,
        save_adapter_path=out_dir / "dg_direct_dataogre_adapter.safetensors",
    )
    ret_direct = eval_retention_panel(m_direct, tokenizer, device)
    ev_direct = evaluate_dg_on_goose_decisions(m_direct, tokenizer, device, eval_items)
    del m_direct
    torch.cuda.empty_cache()

    def _strip_per_item(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "per_item"}

    receipt = {
        "schema": "distillfall.goose02.dg_control.v1",
        "captured_utc": _utc_now(),
        "pinned_base": {
            "model": "Aleph-A-1B shard_104 native BF16",
            "weights_sha256": ckpt_sha,
            "tokenizer_sha256": tok_sha,
        },
        "parity": {
            "target_supervised_tokens": target_sup_tokens,
            "target_optimizer_steps": target_steps,
            "basil_visited_tokens_seen": tr_basil["supervised_tokens_seen"],
            "direct_dataogre_tokens_seen": tr_direct["supervised_tokens_seen"],
            "basil_visited_steps": tr_basil["optimizer_steps"],
            "direct_dataogre_steps": tr_direct["optimizer_steps"],
            "exact_token_and_step_match": (
                tr_basil["supervised_tokens_seen"] == tr_direct["supervised_tokens_seen"]
                and tr_basil["optimizer_steps"] == tr_direct["optimizer_steps"]
            ),
        },
        "arms": {
            "dg_frozen": {"retention_24": ret_frozen, "goose_decisions_32": _strip_per_item(ev_frozen)},
            "dg_basil_visited_corrections": {"train": tr_basil, "retention_24": ret_basil, "goose_decisions_32": _strip_per_item(ev_basil)},
            "dg_direct_dataogre_control": {"train": tr_direct, "retention_24": ret_direct, "goose_decisions_32": _strip_per_item(ev_direct)},
        },
        "paired_comparisons": [
            _paired_dg_compare(ev_frozen, ev_basil, arm_a="dg_frozen", arm_b="dg_basil_visited_corrections"),
            _paired_dg_compare(ev_frozen, ev_direct, arm_a="dg_frozen", arm_b="dg_direct_dataogre_control"),
            _paired_dg_compare(ev_direct, ev_basil, arm_a="dg_direct_dataogre_control", arm_b="dg_basil_visited_corrections"),
        ],
    }

    pub = Path(args.public_receipt)
    pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"parity": receipt["parity"], "paired_comparisons": receipt["paired_comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
