"""Micro-PrimeRL 3-plane orchestrator (XDNA2 NPU + Free API Judge + VRAMorama 5080 DPO).

Never launches GPU training unprompted and enforces fail-closed GRPO gating:
defaults strictly to `dpo_from_judged_prefs_only` until NPU sampled-token
logprobs and policy-version parity pass qualification.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from eval_suite.dev_fixtures import build_dev_fixtures

from . import SCHEMA_AUDIT, SCHEMA_PLAN
from .pair_builder import build_dpo_pairs_from_group
from .ruler_judge import judge_group
from .schema import (
    CandidateRollout,
    RolloutGroup,
    check_grpo_readiness,
    seal_dict,
    to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "runs" / "micro-rlvj-01"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_three_plane_plan(
    *,
    npu_model: str = "silico_s1_500m_rem_final_step11344_npu",
    judge_model: str = "PrimeIntellect/INTELLECT-4-free",
    trainer_vram: str = "6G",
    owner_label: str = "micro-rlvj-dpo",
    rollout_policy_sha: str = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271",
    trainer_policy_sha: str = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271",
) -> dict[str, Any]:
    """Emit scrubbed, copy-paste-ready 3-plane Micro-PrimeRL plan (zero GPU launched)."""
    grpo_gate = check_grpo_readiness(
        rollout_policy_sha=rollout_policy_sha,
        trainer_policy_sha=trainer_policy_sha,
        all_candidates_have_logprobs=False,  # XDNA2 NPU runner does not yet export verified sampled logprobs
        tokenizer_eos_match=True,
        max_abs_logprob_diff=None,
    )
    plan: dict[str, Any] = {
        "schema": SCHEMA_PLAN,
        "created_utc": _utc_now(),
        "architecture": "Micro-PrimeRL (ART/RULER-style RLVJ, DPO-first)",
        "prior_art_refs": [
            "OpenPipe ART + RULER (groupwise relative LLM judge)",
            "HF TRL AsyncGRPO / online DPO (separated rollout & update planes)",
            "OpenClaw-RL (separated serving/judging/updating)",
            "PrimeRL / Verifiers remote judges alongside executable verifiers",
        ],
        "planes": {
            "rollout_plane": {
                "hardware": "AMD Ryzen AI XDNA2 NPU (aie2p, 0 MiB GPU VRAM, <1 CPU core)",
                "runtime": "Dexy's NPU Runners (`npu_deli.openai_server`)",
                "model": npu_model,
                "command_template": f"python -u -m npu_deli.openai_server --model {npu_model} --mode fast",
                "group_size_G": 4,
                "policy_version_sha": rollout_policy_sha,
                "logprobs_qualified": False,
            },
            "judge_plane": {
                "hardware": "Authorized free remote API (0 MiB GPU VRAM, $0.00 cap)",
                "model": judge_model,
                "protocol": "ART/RULER groupwise [0,1] rubric + mandatory reversed-order swap check + eval_suite.graders cross-check",
                "conflict_policy": "Quarantine verifier/judge disagreements & swap flips into CONFLICT_QUARANTINED",
                "length_ratio_guard": [0.50, 2.00],
            },
            "trainer_plane": {
                "hardware": "RTX 5080 Laptop GPU (16 GiB VRAM)",
                "scheduler": "vramorama run (attached supervision, FIFO lease, power-cap gate, Job Object cleanup)",
                "update_mode": grpo_gate.unlocked_mode,
                "command_template": (
                    f"vramorama run --vram {trainer_vram} --owner {owner_label} "
                    "--max-commit 92 --guard-power 60 --restart 3 -- "
                    "<python> -m micro_rlvj.dpo_step --pairs <admitted_pairs.jsonl> --out <adapter_dir>"
                ),
                "auto_launched": False,
            },
        },
        "grpo_readiness_gate": to_dict(grpo_gate),
    }
    return seal_dict(plan, "plan_sha256")


def _build_calibration_groups(max_groups: int = 12) -> list[RolloutGroup]:
    """Select 12 diverse evsuite01 dev tasks spanning A-G with oracle vs noop candidates."""
    by_pillar_seen: dict[str, int] = {}
    groups: list[RolloutGroup] = []
    # Pick up to 2 distinct tasks per pillar (A-G) -> up to 14, truncated to max_groups
    for it in build_dev_fixtures():
        if it["verifier"]["kind"] == "python_unit_test":
            pass
        p = it["pillar"]
        if by_pillar_seen.get(p, 0) >= 2:
            continue
        by_pillar_seen[p] = by_pillar_seen.get(p, 0) + 1
        meta = {"is_abstention_probe": bool(it.get("is_abstention_probe", False))}
        groups.append(
            RolloutGroup(
                root_id=it["id"],
                pillar=p,
                benchmark_id=it["benchmark_id"],
                system=it["system"],
                user=it["user"],
                verifier_spec=it["verifier"],
                policy_version_sha="calibration_synthetic_v1",
                npu_model="evsuite01_oracle_vs_noop_calibration",
                candidates=[
                    CandidateRollout(
                        candidate_id=f"{it['id']}__oracle",
                        text=it["oracle_output"],
                        completion_tokens=len(it["oracle_output"]) // 4,
                        policy_version_sha="calibration_synthetic_v1",
                        sampled_logprobs_present=False,
                        metadata=meta,
                    ),
                    CandidateRollout(
                        candidate_id=f"{it['id']}__noop",
                        text=it["noop_output"],
                        completion_tokens=len(it["noop_output"]) // 4,
                        policy_version_sha="calibration_synthetic_v1",
                        sampled_logprobs_present=False,
                        metadata=meta,
                    ),
                ],
            )
        )
        if len(groups) >= max_groups:
            break
    return groups


def run_calibration_audit(
    *,
    out_dir: Path = DEFAULT_OUT,
    judge_backend: str = "prime_intellect4_free",
    max_groups: int = 12,
    allow_judge_only: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = _build_calibration_groups(max_groups=max_groups)
    prime_client = None
    judge_model_id = judge_backend
    t0 = time.perf_counter()

    if judge_backend == "prime_intellect4_free":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from prime_agent import FREE_INTELLECT4_MODEL
        from prime_agent.client import PrimeInferenceClient

        judge_model_id = FREE_INTELLECT4_MODEL
        prime_client = PrimeInferenceClient(
            model_id=FREE_INTELLECT4_MODEL,
            cache_db=out_dir / "ruler_judge_cache.sqlite",
            max_concurrency=2,
            allow_paid=False,
            timeout_s=120,
            verify_free_on_init=True,
        )

    admitted_all: list[dict[str, Any]] = []
    quarantined_all: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    judge_calls = prompt_tok = comp_tok = parse_fails = 0
    ver_judge_agree = ver_judge_total = j_false_accept = j_false_reject = swap_ok_cnt = swap_tot = 0

    try:
        for grp in groups:
            judged, meta = judge_group(
                grp,
                judge_backend=judge_backend,
                prime_client=prime_client,
                swap_tol=0.35,
            )
            judge_calls += int(meta["judge_calls"])
            prompt_tok += int(meta["judge_prompt_tokens"])
            comp_tok += int(meta["judge_completion_tokens"])
            if not meta["judge_parse_ok"]:
                parse_fails += 1
            for jc in judged:
                tier_counts[jc.evidence_tier] = tier_counts.get(jc.evidence_tier, 0) + 1
                if jc.swap_consistent is not None:
                    swap_tot += 1
                    if jc.swap_consistent:
                        swap_ok_cnt += 1
                if jc.verifier_pass is not None and jc.judge_score_mean is not None:
                    ver_judge_total += 1
                    j_pred = jc.judge_score_mean >= 0.5
                    if j_pred == jc.verifier_pass:
                        ver_judge_agree += 1
                    elif (not jc.verifier_pass) and jc.judge_score_mean >= 0.70:
                        j_false_accept += 1
                    elif jc.verifier_pass and jc.judge_score_mean <= 0.30:
                        j_false_reject += 1
            adm, qua = build_dpo_pairs_from_group(
                grp,
                judged,
                judge_model_id=judge_model_id,
                allow_judge_only=allow_judge_only,
            )
            admitted_all.extend(adm)
            quarantined_all.extend(qua)
    finally:
        if prime_client is not None:
            prime_client.close()

    # Persist RTR-II-compatible admitted DPO pairs & plan
    plan = build_three_plane_plan(judge_model=judge_model_id)
    (out_dir / "orchestrator_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "admitted_dpo_pairs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in admitted_all:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    with (out_dir / "quarantined_pairs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in quarantined_all:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    receipt = seal_dict(
        {
            "schema": SCHEMA_AUDIT,
            "created_utc": _utc_now(),
            "judge_backend": judge_backend,
            "judge_model_id": judge_model_id,
            "groups_evaluated": len(groups),
            "candidates_evaluated": sum(len(g.candidates) for g in groups),
            "tier_counts": dict(sorted(tier_counts.items())),
            "judge_calls": judge_calls,
            "judge_parse_failures": parse_fails,
            "judge_prompt_tokens": prompt_tok,
            "judge_completion_tokens": comp_tok,
            "judge_total_tokens": prompt_tok + comp_tok,
            "verifier_vs_judge_total": ver_judge_total,
            "verifier_vs_judge_agree": ver_judge_agree,
            "verifier_vs_judge_agree_rate": round(ver_judge_agree / ver_judge_total, 4) if ver_judge_total else None,
            "judge_false_accepts": j_false_accept,
            "judge_false_rejects": j_false_reject,
            "swap_consistency_ok": swap_ok_cnt,
            "swap_consistency_total": swap_tot,
            "swap_consistency_rate": round(swap_ok_cnt / swap_tot, 4) if swap_tot else None,
            "admitted_dpo_pairs": len(admitted_all),
            "quarantined_pairs": len(quarantined_all),
            "grpo_unlocked_mode": plan["grpo_readiness_gate"]["unlocked_mode"],
            "grpo_block_reasons": plan["grpo_readiness_gate"]["block_reasons"],
            "cost_usd": 0.0,
            "gpu_seconds_used": 0.0,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    )
    (out_dir / "ruler_audit_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="Micro-PrimeRL (RLVJ, DPO-first) orchestrator & RULER audit")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--judge-backend", choices=["deterministic_only", "prime_intellect4_free"], default="prime_intellect4_free")
    ap.add_argument("--max-groups", type=int, default=12)
    args = ap.parse_args(argv)

    rec = run_calibration_audit(
        out_dir=args.out_dir,
        judge_backend=args.judge_backend,
        max_groups=args.max_groups,
    )
    print(
        f"[micro_rlvj] judge={rec['judge_model_id']} groups={rec['groups_evaluated']} "
        f"agree={rec['verifier_vs_judge_agree']}/{rec['verifier_vs_judge_total']} "
        f"swap={rec['swap_consistency_ok']}/{rec['swap_consistency_total']} "
        f"fa={rec['judge_false_accepts']} fr={rec['judge_false_rejects']} "
        f"admitted={rec['admitted_dpo_pairs']} quarantined={rec['quarantined_pairs']} "
        f"mode={rec['grpo_unlocked_mode']} tok={rec['judge_total_tokens']} cost=${rec['cost_usd']:.2f} "
        f"sha={rec['receipt_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
