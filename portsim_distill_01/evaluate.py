"""Matched held-out root evaluator for PORTSIM-DISTILL-01 (student vs base vs greedy vs teacher).

Strictly evaluates ONLY on `val_tasks.jsonl` (the 12 held-out root-disjoint `dataset_root`s from
`train.parquet`). The 50 official `tasks/eval.parquet` tasks remain SEALED and are never opened.

Reports separately (never conflating feasibility, optimality, imitation, and cost):
  - `parse_rate_strict`: strict `json.loads` returning a JSON list of dicts (zero brace repair).
  - `feasible_rate`: exact `verify_portsim_plan` feasibility over allowlisted public fields.
  - `objective_gap`: mean/median/p90 gap to CP-SAT optimal cost (computed on feasible plans ONLY,
    with infeasible count reported right alongside so failures cannot hide).
  - `exact_optimal_rate`: exact match to `optimal_cost`, PLUS `exact_opt_when_teacher_suboptimal`
    and `beats_teacher_rate` to verify generalization beyond teacher imitation.
  - `imitation_metrics`: exact plan match to teacher & per-ship `(berth_hour, section, cranes)`
    slot agreement with teacher vs with CP-SAT reference (when feasible).
  - `inference_cost`: generated tokens (mean/med/p95), wall ms/task (med/p95), peak VRAM MiB.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import pathlib
import sys
import time
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from prime_agent.fineenvs_sources import _hf_dl, verify_portsim_plan
from prime_agent.portsim_eval_fresh import _sanitize_public_task

_runner_env = os.environ.get("ALEPH_SCALE05_RUNNER_DIR", "")
if _runner_env and _runner_env not in sys.path:
    sys.path.insert(0, _runner_env)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_chat_prompt(system: str, user: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _parse_strict_json_list(text: str) -> list[dict[str, Any]] | None:
    s = (text or "").strip()
    if "<|im_end|>" in s:
        s = s.split("<|im_end|>", 1)[0].strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(obj, list) or not all(isinstance(x, dict) for x in obj):
        return None
    return obj


def _slot_map(plan: list[dict[str, Any]]) -> dict[int, tuple[int, int, int]]:
    out: dict[int, tuple[int, int, int]] = {}
    for item in plan:
        try:
            sid = int(item["ship"])
            out[sid] = (int(item["berth_hour"]), int(item["section"]), int(item["cranes"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _slot_agreement(pred: list[dict[str, Any]], ref: list[dict[str, Any]]) -> float:
    pm, rm = _slot_map(pred), _slot_map(ref)
    if not rm:
        return 0.0
    hits = sum(1 for sid, tup in rm.items() if pm.get(sid) == tup)
    return hits / len(rm)


@torch.no_grad()
def _greedy_generate_one(
    model: Any,
    inp_ids: list[int],
    *,
    eos_id: int,
    max_new: int,
    max_seq_len: int,
    device: torch.device,
) -> tuple[list[int], str, float]:
    """Simple exact greedy decoding matching `TiedAlephModel` (no KV cache drift)."""
    t0 = time.perf_counter()
    seq = list(inp_ids)
    out: list[int] = []
    reason = "length"
    budget = min(max_new, max_seq_len - len(seq))
    for _ in range(max(0, budget)):
        t_in = torch.tensor([seq], dtype=torch.long, device=device)
        hid = model.forward_hidden(t_in)[:, -1:, :]
        # Tied embeddings LM head
        hid_n = hid.float()
        hid_n = (hid_n * torch.rsqrt(hid_n.pow(2).mean(dim=-1, keepdim=True) + model.norm_eps)) * model.norm.float()
        logits = torch.nn.functional.linear(hid_n.to(model.embed.dtype), model.embed)
        nxt = int(torch.argmax(logits[0, 0]).item())
        if nxt == eos_id:
            reason = "stop"
            break
        seq.append(nxt)
        out.append(nxt)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return out, reason, wall_ms


def _load_model(
    parent_weights: pathlib.Path,
    adapter_path: pathlib.Path,
    *,
    seq_len: int,
    device: torch.device,
) -> Any:
    from silico_train_scale05_h100 import TiedAlephModel

    sd = load_file(str(parent_weights), device="cpu")
    model = TiedAlephModel(max_seq_len=seq_len, grad_checkpoint=False)
    with torch.no_grad():
        model.embed.copy_(sd["embed.weight"])
        model.norm.copy_(sd["norm.weight"])
        for i in range(14):
            blk = model.blocks[i]
            for a in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, a).copy_(sd[f"blocks.{i}.{a}.weight"])
    del sd
    model.loras.load_state_dict(load_file(str(adapter_path), device="cpu"), strict=True)
    model.eval()
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--val-jsonl", type=pathlib.Path, required=True)
    ap.add_argument("--parent-weights", type=pathlib.Path, required=True)
    ap.add_argument("--adapter", type=pathlib.Path, required=True)
    ap.add_argument("--tok-dir", type=pathlib.Path, required=True)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--seq-len", type=int, default=6144)
    ap.add_argument("--limit", type=int, default=0, help="0 = all val tasks")
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    args = ap.parse_args()

    from silico_train_scale05_h100 import EXPECTED_PARENT_SHA, sha256_file

    p_sha = sha256_file(args.parent_weights)
    a_sha = sha256_file(args.adapter)
    assert p_sha == EXPECTED_PARENT_SHA, f"Parent SHA mismatch: {p_sha}"

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir))
    eos_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
    if eos_id <= 0:
        eos_id = int(tok.eos_token_id)

    val_rows = [json.loads(ln) for ln in args.val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        val_rows = val_rows[: args.limit]

    import pyarrow.parquet as pq

    tr_by_id = {str(r["task_id"]): r for r in pq.read_table(str(_hf_dl("FineEnvs/PortSimEnv", "tasks/train.parquet"))).to_pylist()}

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = _load_model(args.parent_weights, args.adapter, seq_len=args.seq_len, device=device)

    n = len(val_rows)
    parsed_n = feas_n = exact_opt_n = beats_grd_n = ties_grd_n = loses_grd_n = beats_tch_n = ties_tch_n = loses_tch_n = 0
    beats_nve_n = exact_match_tch_n = trunc_n = 0
    opt_on_tch_subopt_n = tch_subopt_n = 0
    gaps_opt: list[float] = []
    gaps_grd: list[float] = []
    gaps_tch: list[float] = []
    slot_ag_tch: list[float] = []
    slot_ag_opt: list[float] = []
    gen_lens: list[int] = []
    walls_ms: list[float] = []
    by_diff: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    per_task: list[dict[str, Any]] = []

    for r in val_rows:
        tid = str(r["root_id"]).split(":", 1)[1]
        tr_row = tr_by_id[tid]
        pub_task = _sanitize_public_task(json.loads(str(tr_row["task"])))
        tch_plan = json.loads(str(r["content"]))
        opt_plan = json.loads(str(tr_row["optimal_plan"]))
        opt_c = float(tr_row["optimal_cost"])
        grd_c = float(tr_row["greedy_cost"])
        nve_c = float(tr_row["naive_cost"])
        tch_c = float(r["verifier"]["cost"])
        diff = str(r["difficulty"])

        p_ids = tok.encode(_format_chat_prompt(str(r["system"]), str(r["prompt"])), add_special_tokens=False)
        out_ids, fr, w_ms = _greedy_generate_one(
            model, p_ids, eos_id=eos_id, max_new=args.max_new, max_seq_len=args.seq_len, device=device
        )
        txt = tok.decode(out_ids, skip_special_tokens=False)
        pred_plan = _parse_strict_json_list(txt)

        gen_lens.append(len(out_ids))
        walls_ms.append(w_ms)
        trunc_n += int(fr == "length")
        by_diff[diff]["n"] += 1

        tch_is_subopt = tch_c > opt_c + 1e-6
        if tch_is_subopt:
            tch_subopt_n += 1

        rec: dict[str, Any] = {
            "root_id": r["root_id"],
            "dataset_root": r["dataset_root"],
            "difficulty": diff,
            "parsed_strict": pred_plan is not None,
            "feasible": False,
            "finish_reason": fr,
            "gen_tokens": len(out_ids),
            "wall_ms": round(w_ms, 2),
            "optimal_cost": opt_c,
            "greedy_cost": grd_c,
            "naive_cost": nve_c,
            "teacher_cost": tch_c,
        }
        if pred_plan is not None:
            parsed_n += 1
            by_diff[diff]["parsed_strict"] += 1
            ver = verify_portsim_plan(pub_task, pred_plan)
            rec["n_violations"] = int(ver.get("n_violations", 0))
            rec["slot_agreement_teacher"] = round(_slot_agreement(pred_plan, tch_plan), 4)
            rec["slot_agreement_optimal"] = round(_slot_agreement(pred_plan, opt_plan), 4)
            slot_ag_tch.append(rec["slot_agreement_teacher"])
            slot_ag_opt.append(rec["slot_agreement_optimal"])
            if _slot_map(pred_plan) == _slot_map(tch_plan):
                exact_match_tch_n += 1
                rec["exact_match_teacher_plan"] = True
            else:
                rec["exact_match_teacher_plan"] = False

            if ver.get("feasible"):
                feas_n += 1
                by_diff[diff]["feasible"] += 1
                c = float(ver["cost"])
                g_opt = c - opt_c
                g_grd = c - grd_c
                g_tch = c - tch_c
                gaps_opt.append(g_opt)
                gaps_grd.append(g_grd)
                gaps_tch.append(g_tch)
                rec.update({"feasible": True, "cost": c, "gap_to_opt": round(g_opt, 2), "gap_vs_greedy": round(g_grd, 2), "gap_vs_teacher": round(g_tch, 2)})
                if c <= opt_c + 1e-6:
                    exact_opt_n += 1
                    by_diff[diff]["exact_opt"] += 1
                    if tch_is_subopt:
                        opt_on_tch_subopt_n += 1
                if c < grd_c - 1e-6:
                    beats_grd_n += 1
                    by_diff[diff]["beats_greedy"] += 1
                elif abs(c - grd_c) <= 1e-6:
                    ties_grd_n += 1
                else:
                    loses_grd_n += 1
                if c < tch_c - 1e-6:
                    beats_tch_n += 1
                    by_diff[diff]["beats_teacher"] += 1
                elif abs(c - tch_c) <= 1e-6:
                    ties_tch_n += 1
                else:
                    loses_tch_n += 1
                if c < nve_c - 1e-6:
                    beats_nve_n += 1
        per_task.append(rec)

    g_sorted = sorted(gaps_opt)
    gl_sorted = sorted(gen_lens)
    w_sorted = sorted(walls_ms)
    peak_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
    summary = {
        "schema": "distillfall.portsim_distill_01.eval_receipt.v1",
        "created_utc": _utc_now(),
        "label": args.label,
        "parent_weights_sha256": p_sha,
        "adapter_sha256": a_sha,
        "official_eval_tasks_50_status": "SEALED_NEVER_OPENED",
        "n_tasks": n,
        "unique_roots": len({r["dataset_root"] for r in val_rows}),
        "parse_strict": parsed_n,
        "parse_strict_rate": round(parsed_n / max(1, n), 4),
        "truncated": trunc_n,
        "feasible": feas_n,
        "feasible_rate": round(feas_n / max(1, n), 4),
        "infeasible_or_unparsed": n - feas_n,
        "exact_optimal": exact_opt_n,
        "exact_optimal_rate": round(exact_opt_n / max(1, n), 4),
        "teacher_suboptimal_tasks": tch_subopt_n,
        "exact_opt_on_teacher_suboptimal": opt_on_tch_subopt_n,
        "beats_greedy": beats_grd_n,
        "ties_greedy": ties_grd_n,
        "loses_greedy": loses_grd_n,
        "beats_teacher": beats_tch_n,
        "ties_teacher": ties_tch_n,
        "loses_teacher": loses_tch_n,
        "beats_naive": beats_nve_n,
        "objective_gap_feasible_only": {
            "n_feasible": feas_n,
            "mean_gap_to_opt": round(sum(gaps_opt) / len(gaps_opt), 2) if gaps_opt else None,
            "median_gap_to_opt": round(g_sorted[len(g_sorted) // 2], 2) if g_sorted else None,
            "p90_gap_to_opt": round(g_sorted[int(0.9 * (len(g_sorted) - 1))], 2) if g_sorted else None,
            "mean_gap_vs_greedy": round(sum(gaps_grd) / len(gaps_grd), 2) if gaps_grd else None,
            "mean_gap_vs_teacher": round(sum(gaps_tch) / len(gaps_tch), 2) if gaps_tch else None,
        },
        "imitation_metrics": {
            "exact_plan_match_to_teacher": exact_match_tch_n,
            "exact_plan_match_to_teacher_rate": round(exact_match_tch_n / max(1, n), 4),
            "mean_slot_agreement_teacher_parsed": round(sum(slot_ag_tch) / len(slot_ag_tch), 4) if slot_ag_tch else 0.0,
            "mean_slot_agreement_optimal_parsed": round(sum(slot_ag_opt) / len(slot_ag_opt), 4) if slot_ag_opt else 0.0,
        },
        "inference_cost": {
            "gen_tokens_mean": round(sum(gen_lens) / max(1, len(gen_lens)), 1),
            "gen_tokens_median": gl_sorted[len(gl_sorted) // 2] if gl_sorted else 0,
            "gen_tokens_p95": gl_sorted[int(0.95 * (len(gl_sorted) - 1))] if gl_sorted else 0,
            "wall_ms_median": round(w_sorted[len(w_sorted) // 2], 2) if w_sorted else 0.0,
            "wall_ms_p95": round(w_sorted[int(0.95 * (len(w_sorted) - 1))], 2) if w_sorted else 0.0,
            "peak_vram_mib": peak_mib,
        },
        "by_difficulty": {k: dict(sorted(v.items())) for k, v in sorted(by_diff.items())},
        "tasks": per_task,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
