"""INKY-GF-BPD-01: API-only interpretable attention comparison and calibrated adapter."""

from __future__ import annotations

CAMPAIGN_ID = "INKY-GF-BPD-01"
FREE_TINKER_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BASE_HF_REPO = "thinkingmachines/Inkling-2-Mini"
BASE_HF_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

GOODFIRE_QK_HF_REPO = "Goodfire/Inkling-2-Mini-QK-Neurons"
GOODFIRE_QK_HF_REVISION = "272377ffb77459d7a369b01a90b8f3e68657ed00"

DATAOGRE_V3_SAMPLER_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/"
    "data-ogre-03-budgeted-grpo-r32-final"
)
DATAOGRE_V3_HF_REPO = "AlephFunk/inkling-2-mini-data-ogre-03"
DATAOGRE_V3_HF_REVISION = "50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f"
DATAOGRE_V3_ADAPTER_SHA256 = (
    "4017b44c7bb2ae8bedb55f18709d113fb77fe6c621ae0830e718f7ef5b7da4bf"
)

TOKENIZER_PINS = {
    "repo": BASE_HF_REPO,
    "revision": BASE_HF_REVISION,
    "tokenizer_json_sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template_sha256": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "eos_token_id": 200006,
}

BPD_CROSS_REFS = {
    "goodfire_review": "https://github.com/MoralityLabAI/BPD/blob/main/mechinterp/bpd/docs/GOODFIRE_LOOPED_MECHINTERP_20261126.md",
    "ink_bpd_05": "https://github.com/MoralityLabAI/BPD/blob/main/mechinterp/bpd/experiments/inkling_routing/INK_BPD05_PRETRAINED_PROTOCOL.md",
    "ink_bpd_06": "https://github.com/MoralityLabAI/BPD/tree/main/mechinterp/bpd/experiments/inkling_component_flow",
    "agonist_uce_01": "https://github.com/MoralityLabAI/DataGoblin/blob/ad8ef0a8740bbfa3201d4c52e6fdb3f748b57ff5/AgonistBench/reports/AGONIST_UCE_01_REPORT.md",
    "evalmath_rlea_01": "https://github.com/MoralityLabAI/EvalMath/blob/8d151cae012dcb8a763577cd3c2b75d9b5baa001/docs/rl_environment_admission.md",
}

DECODER_PIN = {
    "reasoning_effort": 0.0,
    "temperature": 0.0,
    "max_tokens": 512,
    "seed": 20261224,
    "stop_token_id": 200006,
}
