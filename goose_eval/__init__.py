"""DISTILLFALL-GOOSE-01: Real-Goose qualification harness for DataOgre before Basil distillation."""

from __future__ import annotations

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

DATAOGRE_V3_SAMPLER_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/"
    "data-ogre-03-budgeted-grpo-r32-final"
)
DATAOGRE_V3_STATE_URI = (
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/weights/"
    "data-ogre-03-budgeted-grpo-r32-state"
)

DATAOGRE_V3_PIN = {
    "hf_repo": "AlephFunk/inkling-2-mini-data-ogre-03",
    "hf_revision": "50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f",
    "adapter_model_safetensors_bytes": 1484522693,
    "adapter_model_safetensors_sha256": "4017b44c7bb2ae8bedb55f18709d113fb77fe6c621ae0830e718f7ef5b7da4bf",
    "rank": 32,
    "lora_alpha": 32,
    "tinker_base_model": FREE_MODEL,
    "tinker_sampler_uri": DATAOGRE_V3_SAMPLER_URI,
    "tinker_state_uri": DATAOGRE_V3_STATE_URI,
}

DISTILLOGRE_V1_SAMPLER_URI = (
    "tinker://76e07f36-507e-528d-8ec3-82eb2cbea3b0:train:0/sampler_weights/"
    "data-ogre-04-west-r32-final"
)
DISTILLOGRE_V1_STATE_URI = (
    "tinker://76e07f36-507e-528d-8ec3-82eb2cbea3b0:train:0/weights/"
    "data-ogre-04-west-r32-state"
)

DISTILLOGRE_V1_PIN = {
    "canonical_name": "DistillOgre",
    "arm_key": "distillogre",
    "role": "fast_single_step_classifier_specialist",
    "does_not_replace": "dataogre_v3",
    "parent_state_uri": DATAOGRE_V3_STATE_URI,
    "rank": 32,
    "lora_alpha": 32,
    "tinker_base_model": FREE_MODEL,
    "tinker_sampler_uri": DISTILLOGRE_V1_SAMPLER_URI,
    "tinker_state_uri": DISTILLOGRE_V1_STATE_URI,
    "addendum_rows": 2425,
    "addendum_supervised_tokens": 215412,
    "recommended_reasoning_effort": 0.0,
    "eval_receipt": "runs/dataogre-v4-api-evals/REPORT.md",
    "status": "active_specialist_keep_dataogre_v3_incumbent",
}

# Legacy aliases (immutable Tinker URI retained as originally saved)
DATAOGRE_V4_SAMPLER_URI = DISTILLOGRE_V1_SAMPLER_URI
DATAOGRE_V4_STATE_URI = DISTILLOGRE_V1_STATE_URI
DATAOGRE_V4_PIN = DISTILLOGRE_V1_PIN

ANNOTOGRE_V1_SAMPLER_URI = (
    "tinker://47238b65-758b-5346-8bd6-d18fed8eba4e:train:0/sampler_weights/"
    "annotogre-v1-west-r32-final"
)
ANNOTOGRE_V1_STATE_URI = (
    "tinker://47238b65-758b-5346-8bd6-d18fed8eba4e:train:0/weights/"
    "annotogre-v1-west-r32-state"
)

ANNOTOGRE_V1_PIN = {
    "canonical_name": "AnnotOgre v1",
    "arm_key": "annotogre_v1",
    "role": "dataannotation_west_02_specialist",
    "parent_state_uri": DATAOGRE_V3_STATE_URI,
    "rank": 32,
    "lora_alpha": 32,
    "tinker_base_model": FREE_MODEL,
    "tinker_sampler_uri": ANNOTOGRE_V1_SAMPLER_URI,
    "tinker_state_uri": ANNOTOGRE_V1_STATE_URI,
    "train_rows": 3755,
    "train_supervised_tokens": 174724,
    "recommended_reasoning_effort": 0.0,
    "eval_receipt": "runs/annotogre-v1-west/REPORT.md",
    "selection_note": "Banked at effort=0.0 for annotation/custody (DCA 83.3% @ 20.1k tok, DB ev 0.867 @ 47.8 tok, symmetric swap 16:18); keep dataogre_v3 @ 0.2 for deliberative judgment (12/13 vs 11/13 floors).",
    "status": "banked_annotation_custody_specialist_keep_dataogre_v3_incumbent",
}

INKLING_TOKENIZER_PIN = {
    "repo": "thinkingmachines/Inkling-2-Mini",
    "revision": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
    "tokenizer_json_sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template_sha256": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
}

UPSTREAM_PINS = {
    "distillfall_starting_commit": {
        "repo": "https://github.com/patrickdugan/Distillfall",
        "commit": "e89ab6fac7f06460639d4d1b86b0aed7f2ea8cf5",
        "report": "docs/DISTILLFALL_GOBLINMAGE_01.md",
        "license": "MIT",
    },
    "pocket_goblin_app": {
        "repo": "https://github.com/patrickdugan/MCPApps",
        "commit": "3368c8b41c8ef424b36261fc9b85df693a9b282a",
        "path": "apps/pocket-goblin",
        "license": "Apache-2.0",
    },
    "goosebench_upstream": {
        "blog_url": "https://goose-docs.ai/blog/2025/03/31/goose-benchmark/",
        "repo": "https://github.com/aaif-goose/goose",
        "last_intact_goose_bench_commit": "d4865ae9fe86b08443f2c7af6120b6e9969c6dd1",
        "removal_commit": "a3ba12417",
        "path": "crates/goose-bench/src/eval_suites",
        "license": "Apache-2.0",
        "pinned_assets": {
            "squirrel-data.csv": {
                "bytes": 59169,
                "sha256": "5f6c726732ee555b86a1eca91104e16a4b902331f9abe5af350d4b6a2dbaa536",
            },
            "vscode_config_registry.ts": {
                "bytes": 38566,
                "sha256": "1f9afeeb27f1f11a96573cb67897c6e594f691dc88fa2d90871f6789f729dce0",
            },
            "kubernetes_swagger.json": {
                "bytes": 3416557,
                "sha256": "9394f48e3d3f8612928ede8823b5c46173ac1a72e6dc60f7dbf1f7d00c94d653",
            },
        },
    },
    "toolshim_upstream": {
        "blog_url": "https://goose-docs.ai/blog/2025/04/11/finetuning-toolshim/",
        "repo": "https://github.com/aaif-goose/goose",
        "blog_source_path": "documentation/blog/2025-04-11-finetuning-toolshim/index.md",
        "blog_initial_commit": "31bb81e2c",
        "runtime_path": "crates/goose/src/providers/toolshim.rs",
        "license": "Apache-2.0",
        "first_party_hosted_dataset_published": False,
        "notes": (
            "The April 11, 2025 Toolshim blog post is a fine-tuning proposal and methodology writeup; "
            "neither Block, aaif-goose, nor the post authors published a hosted Goose Toolshim training "
            "dataset or fine-tuned Toolshim checkpoint on GitHub, HuggingFace, or Ollama. The only public "
            "open-source function-calling training repository cited in the writeup is "
            "NousResearch/Hermes-Function-Calling."
        ),
    },
    "released_training_dataset": {
        "cited_code_repo": "https://github.com/NousResearch/Hermes-Function-Calling",
        "cited_code_commit": "ea3c4723e4cefdac760d483ccac6c8a428c95ab8",
        "cited_code_license": "MIT",
        "hf_dataset_repo": "NousResearch/hermes-function-calling-v1",
        "hf_dataset_revision": "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        "license": "Apache-2.0",
        "files": {
            "func-calling.json": {
                "bytes": 20554130,
                "sha256": "769478035a886678d525d057ea66e3fd1e247f43e35c8d6d7cc866e080b6742b",
                "rows": 1893,
            },
            "func-calling-singleturn.json": {
                "bytes": 17793686,
                "sha256": "fb2df9fe3f295dfd65b223c2dbf04d6b90006357d737f8f8927749f0bea09527",
                "rows": 1893,
            },
            "glaive-function-calling-5k.json": {
                "bytes": 20416419,
                "sha256": "b98eb3f160359f27ad15018e974ce6db444f566eb5be4aa9e4aa690b34d50832",
                "rows": 5209,
            },
        },
        "coverage_audit": {
            "func_calling_rows": 1893,
            "func_calling_tool_declared_rows": 1832,
            "func_calling_tool_present_no_call_rows": 10,
            "func_calling_real_tool_error_rows": 8,
            "func_calling_tool_error_retry_rows": 0,
            "glaive_rows": 5209,
            "glaive_tool_declared_rows": 4344,
            "glaive_tool_present_no_call_rows": 0,
            "glaive_real_tool_error_rows": 9,
            "glaive_tool_error_retry_rows": 0,
            "stale_or_conflicting_evidence_rows": 0,
            "gap_summary": (
                "Zero multi-turn tool-error retry/recovery trajectories across all 8,995 audited rows "
                "(17 error-explanation turns only, 0.19%), only 10 tool-present no-call rows out of 6,176 "
                "tool-declared conversations (0.16%), and 0 stale/conflicting-evidence abstention rows."
            ),
        },
    },
}

DECODER_PIN = {
    "reasoning_effort": 0.2,
    "temperature": 0.0,
    "max_tokens": 1024,
    "stop_token": "<|content_model_end_sampling|>",
    "stop_token_id": 200006,
    "goose_max_turns": 6,
    "goose_max_tool_repetitions": 2,
    "goose_mode": "auto",
}
