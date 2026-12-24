"""NDIF-P2-02: Counterbalanced Paired-Correctness Readout Evaluation on Inkling-2-Mini.

Keeps NDIF-P2-01 (review/ndif-p2-01 @ ee581ca) banked and unmodified as a reference baseline.
Judges single-visit readouts primarily by strict paired correctness on counterbalanced
benign arithmetic and state-tracking pairs sharing identical final answers and distinct
independently verified intermediate states.
"""

from __future__ import annotations

CAMPAIGN_ID = "NDIF-P2-02"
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
    "ndif_p2_01_report": "https://github.com/patrickdugan/Distillfall/blob/ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6/docs/NDIF_P2_01_REPORT.md",
    "phase2_spec": "https://ndif.us/looped-lens-challenge/#phase-2",
    "competition_repo": "https://github.com/ndif-team/looped-lens-challenge",
    "bpd_gauge_02": "https://github.com/MoralityLabAI/BPD/blob/0c948208545f6224abb8d35f57463b6675ba2a61/research/bpd_pknt_gauge_02/REPORT.md",
}

# Banked schedules from NDIF-P2-01 (kept verbatim for matched comparisons)
STARTER_VISITS: list[int] = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
BANKED_P2_01_VISITS: list[int] = [12, 16, 24, 29, 35, 36, 39, 41, 43, 45]

# Uncollapsed 4-stratum decomposition across all 48 layer visits (0..47)
VISIT_STRATA_4 = {
    "early": (0, 17),       # Prelude (0..5) + Pass 0 (6..17)
    "pass1": (18, 29),      # Pass 1 (18..29)
    "pass2": (30, 41),      # Pass 2 (30..41)
    "coda": (42, 47),       # Coda entry (42) + Coda (43..47)
}

INTERMEDIATE_RANGE = (18, 41)
