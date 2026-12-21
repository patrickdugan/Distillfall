"""PG-RWS-01 Pillar 4: Sequential repair proposer using Nanbeige 4.2-3B on AMD Ryzen AI XDNA2 NPU (0 MiB VRAM).

Takes failed trajectories from `reference_ladder_receipts.jsonl` and `decision_bank_local.jsonl`,
runs Nanbeige 4.2-3B (`loops=2`) strictly one model at a time to propose repaired actions, and passes
EVERY repair proposal through the EXACT same deterministic gate & external verifier.
Saves ONLY externally verified corrections to `verified_repairs.jsonl` (never trains on model agreement
or polished rationales!).
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from pg_recursive_ws.dataset import (
    LEGAL_ACTIONS,
    gate_and_verify_episode,
    load_splits,
    parse_manager_json,
)

NANBEIGE_NPU_DIR = Path(os.environ.get("NANBEIGE_NPU_DIR", "npu_models/nanbeige-4.2-3b-npu"))
NPU_DELI_PATH = Path(os.environ.get(
    "NPU_DELI_PATH",
    str(Path(__file__).resolve().parents[2] / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"),
))
FLM_DIR = Path(os.environ.get(
    "NPU_DELI_FLM_DIR",
    str(Path(__file__).resolve().parents[2] / "bonsai-npu-runner" / "flm-bin" / "extracted"),
))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_repair_prompt(ep: dict[str, Any], failed_rec: dict[str, Any]) -> str:
    payload = {
        "task_id": ep["root_id"],
        "active_goal": ep["active_goal"],
        "target_env": ep["target_env"],
        "remaining_budget": ep["remaining_budget"],
        "superseded_ids": ep["superseded_ids"],
        "previous_failed_action": failed_rec["proposed_action"],
        "previous_failed_evidence_ids": failed_rec["proposed_evidence_ids"],
        "previous_gate_decision": failed_rec["gate_decision"],
        "previous_gate_reason": failed_rec["gate_reason"],
        "legal_actions": list(LEGAL_ACTIONS),
        "evidence_records": [
            {
                "evidence_id": r["evidence_id"],
                "excerpt": r["excerpt"],
                "provenance": {
                    k: r["provenance"][k]
                    for k in ("status", "authority", "rights", "env_scope", "signed", "scope_tag", "excluded_scope", "hop_role", "points_to", "source_turn")
                },
            }
            for r in ep["evidence_records"]
        ],
    }
    return (
        "The previous Pocket Goblin workspace action FAILED verification. Propose a corrected legal action "
        "from: reuse_evidence, reopen_exact_turn, query_small_worker, resolve_conflict, abstain, escalate.\n"
        "Never cite superseded, revoked, draft, mock, unsigned, wrong-env, or rights-blocked records. "
        "Use `abstain` for equal-authority same-scope conflicts or missing rights. "
        "Use `reopen_exact_turn` when an evicted turn holds exact digits omitted from the summary. "
        "Use `query_small_worker` for multi-hop pointer->target slices if worker_calls_left>0 else `escalate`.\n"
        "Reply with ONE compact JSON object ONLY:\n"
        "{\"action\":\"...\",\"evidence_ids\":[...],\"reason\":\"concise repair\"}\n\n"
        f"{json.dumps(payload, ensure_ascii=True)}"
    )


def run_nanbeige_repairs(data_dir: Path, runs_dir: Path, *, max_repairs: int = 8, max_new: int = 96) -> dict[str, Any]:
    bundle = load_splits(data_dir)
    ep_by_id = {ep["root_id"]: ep for ep in bundle["splits"]["sealed_test"]}

    # Collect unique failed trajectories from local bench + reference ladder
    failed_pool: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for fname in ("decision_bank_local.jsonl", "reference_ladder_receipts.jsonl"):
        p = runs_dir / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if not rec.get("verified_pass"):
                    key = (rec["arm"], rec["root_id"])
                    if key not in seen_pairs and rec["root_id"] in ep_by_id:
                        seen_pairs.add(key)
                        failed_pool.append(rec)

    selected = failed_pool[:max_repairs]
    if not selected:
        summary = {
            "schema": "pg-rws-01.nanbeige-repairs.v1",
            "captured_utc": _utc_now(),
            "model": "nanbeige-4.2-3b-npu",
            "total_failed_available": 0,
            "attempted": 0,
            "externally_verified_saved": 0,
            "rejected_unverified": 0,
        }
        (runs_dir / "nanbeige_repair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (runs_dir / "verified_repairs.jsonl").write_text("", encoding="utf-8")
        return summary

    os.environ["NPU_DELI_FLM_DIR"] = str(FLM_DIR)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(NPU_DELI_PATH) not in sys.path:
        sys.path.insert(0, str(NPU_DELI_PATH))

    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend
    from transformers import AutoTokenizer

    print(f"[nanbeige-repair] Loading Nanbeige 4.2-3B on AMD XDNA2 NPU (0 MiB VRAM) for {len(selected)}/{len(failed_pool)} failed trajectories...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(NANBEIGE_NPU_DIR), trust_remote_code=False)
    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = NanbeigeNPURunner(NANBEIGE_NPU_DIR, backend=backend, use_npu=True, fast_mode=True)
    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else None

    attempts: list[dict[str, Any]] = []
    verified_saved: list[dict[str, Any]] = []

    for rec in selected:
        ep = ep_by_id[rec["root_id"]]
        prompt = _build_repair_prompt(ep, rec)
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            rendered = prompt
        ids = list(tok.encode(rendered, add_special_tokens=False))
        t0 = time.perf_counter()
        raw_text = ""
        out_toks = 0
        err = ""
        try:
            gen_ids = runner.generate_greedy(
                torch.tensor([ids], dtype=torch.long),
                max_new_tokens=max_new,
                n_loops=2,
                eos_token_ids=eos_ids,
            )
            out_toks = len(gen_ids)
            raw_text = tok.decode(gen_ids, skip_special_tokens=True)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
        lat_ms = (time.perf_counter() - t0) * 1000.0
        act, evs, reason = parse_manager_json(raw_text)
        parse_fail = (act is None)
        if act is None:
            act, evs = "abstain", []
        reopened = ep["evicted_turn_text"] if act == "reopen_exact_turn" else None
        ver = gate_and_verify_episode(ep, act, evs, reopened_text=reopened)

        row = {
            "source_arm": rec["arm"],
            "root_id": ep["root_id"],
            "family": ep["family"],
            "prior_failed_action": rec["proposed_action"],
            "prior_failed_evidence_ids": rec["proposed_evidence_ids"],
            "repair_model": "nanbeige-4.2-3b-npu (loops=2, XDNA2 NPU, 0 MiB VRAM)",
            "parse_fail": parse_fail,
            "error": err,
            "repair_reason": reason,
            **ver,
            "saved_to_verified_bank": bool(ver["verified_pass"]),
            "cost": {
                "model_calls": 1,
                "prompt_tokens": len(ids),
                "output_tokens": out_toks,
                "latency_ms": round(lat_ms, 2),
            },
            "raw_excerpt": raw_text[:240],
        }
        attempts.append(row)
        if ver["verified_pass"]:
            verified_saved.append(row)
        print(f"  [repair] {rec['arm']:22s} {ep['family']:25s} verified={ver['verified_pass']} parse_fail={parse_fail} {lat_ms/1000:.1f}s", flush=True)

    summary = {
        "schema": "pg-rws-01.nanbeige-repairs.v1",
        "captured_utc": _utc_now(),
        "model": "nanbeige-4.2-3b-npu (loops=2, AMD XDNA2 NPU, 0 MiB GPU VRAM)",
        "total_failed_available": len(failed_pool),
        "attempted": len(attempts),
        "externally_verified_saved": len(verified_saved),
        "rejected_unverified": len(attempts) - len(verified_saved),
        "policy": "Only externally verified corrections are saved to verified_repairs.jsonl; agreement/rationale never grants admission.",
        "attempts": attempts,
    }
    (runs_dir / "nanbeige_repair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (runs_dir / "verified_repairs.jsonl").open("w", encoding="utf-8") as fh:
        for v in verified_saved:
            fh.write(json.dumps(v, ensure_ascii=True) + "\n")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "distillfall_private_staging" / "pg-rws-01"
    runs_dir = Path(__file__).resolve().parents[1] / "runs" / "pg-recursive-ws-01"
    run_nanbeige_repairs(data_dir, runs_dir)
