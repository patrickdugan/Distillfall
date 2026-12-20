"""INKY-RESEARCH-CLIMB-01: Research-judgment hill-climb package recovering existing suites."""

from __future__ import annotations

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
INCUMBENT_SAMPLER_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/"
    "sampler_weights/data-ogre-03-budgeted-grpo-r32-final"
)
INCUMBENT_STATE_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/"
    "weights/data-ogre-03-budgeted-grpo-r32-state"
)
INCUMBENT_RANK = 32
DECODER_PIN = {
    "reasoning_effort": 0.25,
    "temperature": 0.0,
    "max_tokens": 768,
    "stop_token_id": 200006,
}
