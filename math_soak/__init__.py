"""INKY-MATH-SOAK-01: Verified mathematics curriculum for independent Inkling-2-Mini r16 LoRA."""

from __future__ import annotations

import os

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
LORA_RANK = 16
TOKENIZER_DIR = os.environ.get("INKY_TOKENIZER_DIR", "inkling-2-mini-tokenizer")

DOMAINS = (
    "statistical_assurance",
    "recurrence",
    "omega_zeta",
    "tensor_geometry",
    "compaction",
)

LADDER_RUNGS_SUPERVISED_TOKENS = (100_000, 500_000, 2_000_000)

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_PROOF_TOKENS = (
    "sorry",
    "admit",
    "native_decide",
    "unsafe",
    "implemented_by",
    "extern",
)
