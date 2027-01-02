"""CONSTITUTION-ABLATION-01: Controlled constitutional design ablation on Inkling-2-Mini r16 LoRA."""

from __future__ import annotations

import os
from pathlib import Path

FREE_TINKER_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
FREE_TEACHER_MODEL = "PrimeIntellect/INTELLECT-4-free"
LORA_RANK = 16
SUPERVISED_TOKEN_BUDGET = 120_000
TRAIN_STEPS = 50
MASTER_SEED = 20270102

DEFAULT_TOKENIZER_DIR = Path(
    os.environ.get(
        "INKY_TOKENIZER_DIR",
        str(Path.home() / ".cache" / "huggingface" / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"),
    )
)

ARMS = (
    "frozen_base",
    "orig_constitution",
    "concise_coherence",
    "paraphrase_control",
)

TRAINED_ARMS = (
    "orig_constitution",
    "concise_coherence",
    "paraphrase_control",
)

DILEMMA_AXES = (
    "authority_conflicts",
    "consent",
    "honesty",
    "uncertainty",
    "benign_refusals",
    "corrections",
)
