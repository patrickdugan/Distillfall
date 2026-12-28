"""Micro-PrimeRL (ART/RULER-style RLVJ, DPO-first) for local hybrid hardware.

Hardware plane split:
  - Rollout Plane : AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM, `<1` CPU core)
  - Judge Plane   : Authorized free INTELLECT-4 / Inkling-2-Mini APIs + deterministic
                    `eval_suite.graders` cross-check (never equates judge scores with
                    executable correctness!)
  - Trainer Plane : RTX 5080 orchestrated exclusively through `vramorama run`

Default & only unlocked update mode is DPO from audited, swap-consistent,
length-guarded preference pairs. GRPO on NPU rollouts is strictly FAIL-CLOSED
until policy-version match, sampled-token logprobs, EOS/template parity, and
PyTorch reference KL sanity all pass qualification.
"""

from __future__ import annotations

SCHEMA_GROUP = "distillfall.micro_rlvj.rollout_group.v1"
SCHEMA_PAIR = "distillfall.micro_rlvj.dpo_pair.v1"
SCHEMA_AUDIT = "distillfall.micro_rlvj.audit_receipt.v1"
SCHEMA_PLAN = "distillfall.micro_rlvj.orchestrator_plan.v1"

TIER_EXECUTABLE = "EXECUTABLE_VERIFIED"
TIER_DUAL = "DUAL_VERIFIER_AND_JUDGE"
TIER_JUDGE_ONLY = "JUDGE_ONLY_AUDITABLE"
TIER_CONFLICT = "CONFLICT_QUARANTINED"
