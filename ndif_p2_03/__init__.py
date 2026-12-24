"""NDIF-P2-03: Banked Weight-Free Candidate + Separate Multi-Position & Family-Generalization Diagnostic.

Preserves NDIF-P2-01 (review/ndif-p2-01 @ ee581ca) and NDIF-P2-02 (review/ndif-p2-02 @ 8f27f43)
untouched. Strictly separates:
  1. `ndif_p2_03/banked_submission/`: strictly Phase-2 compliant weight-free single-position lens
     (`ilb_core_orth01` at `[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`, 0 B external weights).
  2. `ndif_p2_03/diagnostic/`: explicitly unrestricted mechanistic diagnostic OUTSIDE the contest's
     restricted single-position interface, testing:
       (a) how broadly vs narrowly the Visit-44 single-position arithmetic result generalizes across
           diverse non-associative, associative, register-state, semantic 2-hop, and symbolic families;
       (b) whether intermediate answers are represented differently (unembedded or non-unembedded) at
           earlier token positions vs absent from earlier positions and computed late at `read_pos`
           (or algebraically bypassed), via all-position weight-free scans + position-resolved causal
           activation patching with matched sham controls.
"""

from __future__ import annotations

CAMPAIGN_ID = "NDIF-P2-03"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_HF_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

TOKENIZER_PINS = {
    "repo": MODEL_ID,
    "revision": BASE_HF_REVISION,
    "tokenizer_json_sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template_sha256": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
}

CROSS_REFS = {
    "ndif_p2_01_banked_commit": "ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6",
    "ndif_p2_02_commit": "8f27f43d98ba5050449f710d0f4e64694f470472",
    "phase2_spec": "https://ndif.us/looped-lens-challenge/#phase-2",
    "competition_repo": "https://github.com/ndif-team/looped-lens-challenge",
}

# Banked single-visit Phase-2-legal schedules (0 B external weights)
STARTER_VISITS: list[int] = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
BANKED_P2_01_VISITS: list[int] = [12, 16, 24, 29, 35, 36, 39, 41, 43, 45]
BANKED_WEIGHT_FREE_VISITS: list[int] = [20, 24, 29, 32, 35, 36, 39, 41, 43, 44]

# Unrestricted 16-visit diagnostic grid spanning Prelude (5), Pass 0 (11, 17), Pass 1 (20, 24, 29),
# Pass 2 (32, 35, 36, 39, 41), and Coda (42, 43, 44, 45, 47).
DIAGNOSTIC_VISITS: list[int] = [5, 11, 17, 20, 24, 29, 32, 35, 36, 39, 41, 42, 43, 44, 45, 47]

VISIT_STRATA_4 = {
    "early": (0, 17),
    "pass1": (18, 29),
    "pass2": (30, 41),
    "coda": (42, 47),
}

INTERMEDIATE_RANGE = (18, 41)
