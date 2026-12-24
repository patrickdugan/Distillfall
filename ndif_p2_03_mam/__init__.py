"""NDIF-P2-03: Multi-Objective Scientific Fidelity Evaluation on Inkling-2-Mini.

Continues the scientific track from NDIF-P2-02 (patrickdugan/Distillfall@8f27f43),
preserving its HOLD verdict and earlier NDIF-P2-01/02 artifacts untouched.

Anchored to three pinned specifications:
  - EvalMath MAM-01 (MoralityLabAI/EvalMath@98008b65): multi-objective vector F(x),
    hard feasibility predicates, simultaneous one-sided lower-bound admission G(x),
    exact rational Pareto dominance, and anti-compensation floors.
  - Official Looped Lens Challenge Phase 2 Rules (ndif-team/looped-lens-challenge@59aa1a30):
    strict single-visit single-position interface (1..10 ascending visits in 0..47, no prompt
    access, no cross-visit/cross-position mixing, no raw weight reads, <=200 MB, <=60 min).
  - BPD-PKNT-GAUGE-03 (MoralityLabAI/BPD@b23802b6): strict lane/cohort separation,
    fail-closed UNKNOWN when prerequisites are absent, and explicit refusal to claim
    causal or gauge identification from observational decodability alone.
"""

from __future__ import annotations

CAMPAIGN_ID = "NDIF-P2-03-MAM"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_HF_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

TOKENIZER_PINS = {
    "repo": MODEL_ID,
    "revision": BASE_HF_REVISION,
    "tokenizer_json_sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template_sha256": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
}

UPSTREAM_PINS = {
    "ndif_p2_01_commit": "ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6",
    "ndif_p2_02_commit": "8f27f43da28071dc43edec5ae0d18203f32be646",
    "evalmath_mam01_commit": "98008b65123f2632f3979849d2bc36db05352c18",
    "competition_rules_commit": "59aa1a3038aea47f30c37bd6b146395f754531c6",
    "bpd_gauge03_commit": "b23802b6961d734485a60e55fd5ee488cc9454c1",
}

# Permitted Phase-2 single-visit schedules (1..10 ascending unique visits in 0..47)
STARTER_VISITS: list[int] = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
BANKED_P2_01_VISITS: list[int] = [12, 16, 24, 29, 35, 36, 39, 41, 43, 45]
EARLY_CODA_VISITS: list[int] = [20, 24, 29, 32, 35, 36, 39, 41, 43, 44]
CODA_BRIDGE_VISITS: list[int] = [24, 29, 32, 35, 36, 39, 41, 43, 44, 46]
CODA_DUAL_VISITS: list[int] = [24, 29, 35, 36, 39, 41, 43, 44, 46, 47]
CODA_COMPACT5_VISITS: list[int] = [43, 44, 45, 46, 47]
EARLY_CODA_COMPACT4_VISITS: list[int] = [36, 41, 43, 44]
INTER_ONLY_VISITS: list[int] = [16, 20, 24, 29, 32, 34, 35, 36, 39, 41]

UNION_EXTRACT_VISITS: list[int] = [12, 16, 20, 24, 29, 32, 34, 35, 36, 39, 41, 43, 44, 45, 46, 47]

VISIT_STRATA_4 = {
    "early": (0, 17),
    "pass1": (18, 29),
    "pass2": (30, 41),
    "coda": (42, 47),
}

INTERMEDIATE_RANGE = (18, 41)
