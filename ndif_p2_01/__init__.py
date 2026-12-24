"""NDIF-P2-01: Visit-resolved lens fidelity qualification for Inkling-2-Mini (NDIF Phase 2)."""

from __future__ import annotations

CAMPAIGN_ID = "NDIF-P2-01"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_HF_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

COMPETITION_REPO = "https://github.com/ndif-team/looped-lens-challenge"
COMPETITION_COMMIT = "59aa1a3038aea47f30c37bd6b146395f754531c6"

TOKENIZER_PINS = {
    "repo": MODEL_ID,
    "revision": BASE_HF_REVISION,
    "tokenizer_json_sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template_sha256": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
}

CROSS_REFS = {
    "phase2_spec": "https://ndif.us/looped-lens-challenge/#phase-2",
    "live_leaderboard": "https://ndif-looped-lens-challenge.hf.space/api/leaderboard",
    "competition_repo": COMPETITION_REPO,
    "inky_gf_bpd_01_branch": "https://github.com/patrickdugan/Distillfall/blob/review/inky-gf-bpd-01/docs/INKY_GF_BPD_01_REPORT.md",
    "inky_gf_bpd_01_ndif_receipt": "https://github.com/patrickdugan/Distillfall/raw/review/inky-gf-bpd-01/runs/inky-gf-bpd-01/ndif_mechinterp_receipt.json",
    "bpd_gauge_02": "https://github.com/MoralityLabAI/BPD/blob/0c948208545f6224abb8d35f57463b6675ba2a61/research/bpd_pknt_gauge_02/REPORT.md",
}

# All visit schedules obey official Phase 2 MAX_LAYERS=10, ascending, unique, in [0..47].
STARTER_VISITS: list[int] = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
VISIT_BALANCED_VISITS: list[int] = [12, 16, 24, 29, 35, 36, 39, 41, 43, 45]
CODA_SKEWED_SHORTCUT_VISITS: list[int] = [36, 38, 40, 41, 42, 43, 44, 45, 46, 47]

# Visit strata for uncollapsed reporting (never collapsed into one number)
VISIT_STRATA = {
    "early": (0, 17),         # Prelude (0..5) + Pass 0 (6..17)
    "intermediate": (18, 41), # Pass 1 (18..29) + Pass 2 (30..41)
    "final": (42, 47),        # Coda entry (42) + Coda layers (43..47)
}
