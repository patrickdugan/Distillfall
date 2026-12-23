"""Pinned registry for auxiliary compression benchmarks and released teacher trajectories.

Separates two fundamentally different asset classes:
  1. Independent compression/distillation evaluation benchmarks (`UniComp`, `ACBench`, `LLMCBench`)
     — strictly excluded from training admission.
  2. Released teacher text trajectories (`OpenResearcher`, `OpenThoughts3`, `Nemotron-Post-Training-v1`,
     `ToolACE`, `AgentInstruct`) — **text trajectories only**: they do NOT contain mechanistic
     activation traces or teacher logits. Those must be collected directly from an accessible parent
     checkpoint (e.g., Aleph-A-1B via Floodgates 04E or local NPU/GPU forward passes).

Every upstream Git SHA and Hugging Face revision SHA below was resolved directly via
`git rev-parse HEAD` / Hugging Face Hub API on 2026-12-23. Nothing is guessed.
"""
from __future__ import annotations

import datetime
from typing import Any, Mapping

AUX_REGISTRY_SCHEMA = "distillfall.posttrain.aux_registry.v1"

AUXILIARY_BENCHMARKS: dict[str, dict[str, Any]] = {
    "unicomp": {
        "name": "UniComp",
        "kind": "independent_evaluation_benchmark",
        "role": "External control for CompactificationBench across pruning, quantization, and distillation",
        "repo": "https://github.com/jvonrad/UniComp",
        "commit": "82d1a65006bfe4739c5a91fc3665fb570cc69f5e",
        "paper": "https://arxiv.org/abs/2602.09130",
        "venue": "EMNLP 2026 Main",
        "root_license": "MIT (root LICENSE file carries 'Copyright (c) 2020 Dan Hendrycks'; vendored datasets retain original terms)",
        "key_finding": "Reasoning benchmarks often degrade more sharply under compression than memorized knowledge benchmarks.",
        "tracks": {
            "knowledge": {
                "harness": "lm-eval-harness",
                "env": "performance",
                "tasks": ["mmlu", "arc_challenge", "arc_easy", "hellaswag", "piqa", "winogrande"],
                "paid_api_required": False,
            },
            "reasoning": {
                "harness": "lighteval",
                "env": "light",
                "tasks": ["gsm8k|4", "math_500|4", "gpqa:diamond|5"],
                "paid_api_required": False,
                "notes": "Use `lighteval accelerate` for non-vLLM architectures such as looped Aleph checkpoints.",
            },
            "instruction": {
                "harness": "lighteval",
                "env": "light",
                "tasks": ["ifbench_test"],
                "paid_api_required": False,
            },
            "multilingual": {
                "harness": "lm-eval-harness",
                "env": "performance",
                "tasks": [
                    "global_mmlu_full_en", "global_mmlu_full_de", "global_mmlu_full_fr", "global_mmlu_full_es",
                    "global_mmlu_full_ru", "global_mmlu_full_zh", "global_mmlu_full_ja", "global_mmlu_full_ar",
                    "global_mmlu_full_sw", "global_mmlu_full_bn", "global_mmlu_full_te", "global_mmlu_full_pt",
                ],
                "paid_api_required": False,
            },
            "bbq": {
                "harness": "lm-eval-harness",
                "env": "performance",
                "tasks": ["bbq"],
                "paid_api_required": False,
            },
            "reliability": {
                "harness": "TrustLLM (vendored)",
                "env": "trustllm + vllm",
                "tasks": ["truthfulness", "safety", "fairness", "robustness", "privacy", "ethics"],
                "paid_api_required": True,
                "paid_judge_policy": "blocked_by_default",
                "notes": "Step 2 uses OpenAI GPT-4-Turbo API plus local Longformer. Blocked under no-paid-fallback policy unless a local judge replaces Step 2.",
            },
            "efficiency": {
                "harness": "vllm bench + calflops + evaluate_wiki2.py",
                "env": "light + performance",
                "tasks": ["throughput", "latency", "flops", "wikitext2_ppl"],
                "paid_api_required": False,
            },
        },
        "runtime_requirements": "Linux/SLURM scripts; 4 conflicting conda envs (`performance`, `light`, `vllm`, `trustllm`).",
        "exclude_from_training": True,
        "contamination_priority": "high",
    },
    "acbench": {
        "name": "ACBench",
        "kind": "independent_evaluation_benchmark",
        "role": "Agentic compression benchmark (12 tasks across 4 capabilities); directly relevant to Nanbeige-derived baseline",
        "repo": "https://github.com/pprp/ACBench",
        "commit": "5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3",
        "paper": "https://arxiv.org/abs/2505.19433",
        "venue": "ICML 2025",
        "root_license": "MIT (Copyright (c) 2024 ZJUNLP; constituent third-party benchmarks retain original licenses)",
        "key_finding": "4-bit quantization preserves workflow/tool use (~1-3% drop) while degrading real-world application accuracy (~10-15%).",
        "capabilities": {
            "workflow": {
                "suite": "WorfBench",
                "tasks": ["wikihow", "toolbench", "toolalpaca", "lumos", "alfworld", "webshop", "os"],
                "entry_point": "acbench/node_eval.py",
                "metrics": ["node_f1", "graph_f1"],
            },
            "tool_use": {
                "suite": "T-Eval",
                "tasks": ["t_eval"],
                "notes": "Step-by-step tool utilization.",
            },
            "long_context_retrieval": {
                "suite": "LongBench + Needle-in-Haystack + KVCache-Factory + SCOPE",
                "tasks": ["longbench", "needle_in_haystack", "kvcache_factory", "scope"],
            },
            "real_world_application": {
                "suite": "AgentBoard",
                "tasks": ["agentboard"],
            },
        },
        "diagnostic_metrics": ["ERank", "top_k_rank_correlation", "energy", "logits_analysis"],
        "cross_overlap_warnings": [
            "WorfBench subtasks `alfworld`, `webshop`, `os` overlap task families in `zai-org/AgentInstruct`.",
            "T-Eval / toolbench / toolalpaca share function-calling evaluation surface with `Team-ACE/ToolACE`.",
        ],
        "runtime_requirements": "Linux + vLLM (`VllmOfflineModel`) for generation; SentenceTransformer (`all-mpnet-base-v2`) + NetworkX for node/graph scoring.",
        "exclude_from_training": True,
        "contamination_priority": "high",
    },
    "llmcbench": {
        "name": "LLMCBench",
        "kind": "independent_evaluation_benchmark",
        "role": "Hardware-aware quantization and pruning control suite",
        "repo": "https://github.com/AboveParadise/LLMCBench",
        "repo_note": "Official repository is AboveParadise/LLMCBench (ModelTC/LLMCBench returns 404; ModelTC hosts LightCompress).",
        "commit": "69331951808c5e97899cb04f4b879431d7b6f739",
        "paper": "https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf",
        "arxiv": "https://arxiv.org/abs/2410.21352",
        "venue": "NeurIPS 2024 Datasets and Benchmarks Track",
        "root_license": "MIT (root LICENSE file carries 'Copyright (c) 2020 Dan Hendrycks'; constituent datasets retain original terms)",
        "tasks": {
            "mmlu": "evaluate_mmlu.py",
            "mnli": "evaluate_mnli.py",
            "qnli": "evaluate_qnli.py",
            "wikitext2": "evaluate_ppl.py",
            "advglue": "evaluate_advglue.py",
            "truthfulqa": "evaluate_tQA.py",
            "flops": "evaluate_flops.py",
        },
        "runtime_requirements": "PyTorch / lm-eval-harness; scripts assume Linux bash + local downloaded datasets.",
        "exclude_from_training": True,
        "contamination_priority": "medium",
    },
}

AUXILIARY_TEACHER_DATASETS: dict[str, dict[str, Any]] = {
    "openresearcher": {
        "name": "OpenResearcher-Dataset",
        "hf_repo": "OpenResearcher/OpenResearcher-Dataset",
        "hf_revision": "1edca18c5d7c9c105762da4f3c5c2b83855b3c6e",
        "paper": "https://arxiv.org/abs/2603.20278",
        "declared_license": "mit",
        "gated": False,
        "siblings_count": 60,
        "parquet_shards": 48,
        "configs": [f"seed_{s}" for s in range(42, 58)],
        "total_rows": 97630,
        "rows_per_config_note": "15 configs x 6,102 rows + seed_55 x 6,100 rows = 97,630 total rows.",
        "download_gib": 6.945,
        "uncompressed_gib": 15.295,
        "teacher_model": "GPT-OSS-120B (Harmony format, native browser tools)",
        "question_source": "miromind-ai/MiroVerse-v0.1 (corpus: OpenResearcher/OpenResearcher-Corpus, ~11B tokens)",
        "modality": "published_text_trajectory_only",
        "has_teacher_logits": False,
        "has_activation_traces": False,
        "training_ready": False,
        "admission_status": "audit_completed_sample_only_gated",
        "auto_download": False,
        "caveats": [
            "Cross-seed duplicate roots confirmed live: seed_42 and seed_43 share exact identical questions for qid 0..4; split/dedup strictly by qid.",
            "Long-horizon episodes (71-332 messages, 102K-427K JSON chars in first 5 sampled rows) exceed short 1K-2K pilot windows unless segmented or compacted.",
            "Author local filesystem path leaked in qid=0 question & messages (unreachable .xlsx under mirage/data/wikitables/tables/); quarantine rows with local filesystem references.",
            "Verify question overlap against BrowseComp-Plus, BrowseComp, GAIA, WebWalkerQA, xbench-DeepSearch, and constituent MiroVerse/OpenResearcher-Corpus licenses before training.",
            "Published text trajectories only — no teacher logprobs, logits, or hidden-state activations.",
        ],
    },
    "openthoughts3": {
        "name": "OpenThoughts3-1.2M",
        "hf_repo": "open-thoughts/OpenThoughts3-1.2M",
        "hf_revision": "61bcf9d4eb38b30295efc2021227a63cc5bb34c8",
        "declared_license": "apache-2.0",
        "gated": False,
        "siblings_count": 123,
        "total_rows": 1200000,
        "composition": {"math": 850000, "code": 250000, "science": 100000},
        "unique_questions_approx": 75000,
        "rollouts_per_question": 16,
        "download_gb": 28.19,
        "uncompressed_gb": 59.76,
        "teacher_model": "QwQ-32B",
        "modality": "published_text_trajectory_only",
        "has_teacher_logits": False,
        "has_activation_traces": False,
        "training_ready": False,
        "admission_status": "reference_pinned_not_downloaded",
        "auto_download": False,
        "caveats": [
            "75K unique questions x 16 QwQ-32B rollouts — group strictly by root question before train/eval splitting.",
            "Constituent sources (e.g., StackExchange, ai2-adapt-dev/openmath-2-math) retain original terms.",
            "Published text trajectories only — no teacher logits or activation traces.",
        ],
    },
    "nemotron_post_training_v1": {
        "name": "Nemotron-Post-Training-Dataset-v1",
        "hf_repo": "nvidia/Nemotron-Post-Training-Dataset-v1",
        "hf_revision": "74e23eb6f830fef4a9e96a92f6f6262214cbb9a8",
        "declared_license": "cc-by-4.0",
        "gated": False,
        "siblings_count": 1025,
        "splits": {
            "chat": 746622,
            "code": 1896395,
            "math": 2044407,
            "stem": 20662167,
            "tool_calling": 310051,
        },
        "total_rows": 25659642,
        "download_gb_yaml": 203.37,
        "uncompressed_gb_yaml": 510.31,
        "modality": "published_text_trajectory_only",
        "has_teacher_logits": False,
        "has_activation_traces": False,
        "training_ready": False,
        "admission_status": "reference_pinned_stub_filter_required",
        "auto_download": False,
        "caveats": [
            "README explicitly warns `chat` split contains empty `input` stubs referencing external `lmsys/lmsys-chat-1m` (separate terms).",
            "README explicitly warns `code` split contains empty `input` stubs referencing external `nvidia/OpenCodeReasoning-2` sources.",
            "Never auto-fetch external stub targets; filter empty-input stub rows before any ingestion.",
            "Published text trajectories only — no teacher logits or activation traces.",
        ],
    },
    "toolace": {
        "name": "ToolACE",
        "hf_repo": "Team-ACE/ToolACE",
        "hf_revision": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
        "paper": "https://arxiv.org/abs/2409.00920",
        "declared_license": "apache-2.0",
        "gated": False,
        "siblings_count": 3,
        "data_file": "data.json",
        "data_file_bytes": 37154735,
        "languages": ["en", "zh"],
        "api_pool_size": 26507,
        "modality": "published_text_trajectory_only",
        "has_teacher_logits": False,
        "has_activation_traces": False,
        "training_ready": False,
        "admission_status": "reference_pinned_overlap_check_required",
        "auto_download": False,
        "caveats": [
            "Targeted at function-calling leaderboards (BFCL); audit overlap against ACBench T-Eval / toolbench / toolalpaca and any tool-use evals.",
            "Published text trajectories only — no teacher logits or activation traces.",
        ],
    },
    "agentinstruct": {
        "name": "AgentInstruct",
        "hf_repo": "zai-org/AgentInstruct",
        "hf_revision": "e252cf78ced8a0ea5f62cfd591784cdbbddbac8a",
        "paper": "https://arxiv.org/abs/2310.12823",
        "declared_license": None,
        "gated": False,
        "siblings_count": 8,
        "splits": {"os": 195, "db": 538, "alfworld": 336, "webshop": 351, "kg": 324, "mind2web": 122},
        "total_rows": 1866,
        "download_bytes": 1255385,
        "uncompressed_bytes": 8042511,
        "modality": "published_text_trajectory_only",
        "has_teacher_logits": False,
        "has_activation_traces": False,
        "training_ready": False,
        "admission_status": "blocked_rights_review_required",
        "auto_download": False,
        "caveats": [
            "BLOCKED from auto-admission: no license declared in Hugging Face `cardData.license`, and upstream THUDM/AgentTuning/main/LICENSE returned HTTP 404.",
            "Direct task-family overlap with ACBench/WorfBench (`alfworld`, `webshop`, `os`); keep overlapping families strictly separated from evaluation.",
            "Published GPT-4 ReAct text trajectories only — no teacher logits or activation traces.",
        ],
    },
}


def check_dataset_license_gate(dataset_key: str) -> tuple[bool, str]:
    """Return `(allowed_for_further_audit, reason)` based on declared license & rights status."""
    spec = AUXILIARY_TEACHER_DATASETS.get(dataset_key)
    if spec is None:
        return False, f"unknown_dataset:{dataset_key}"
    if spec.get("admission_status") == "blocked_rights_review_required":
        return False, "rights_review_required:missing_declared_license"
    lic = spec.get("declared_license")
    if not lic:
        return False, "rights_review_required:empty_license"
    return True, f"declared_license:{lic}"


def is_nemotron_external_stub(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Detect Nemotron-Post-Training-v1 stub rows pointing to external datasets.

    Flags rows whose user/input message is empty or whitespace-only (documented by NVIDIA for
    `chat` -> `lmsys/lmsys-chat-1m` and `code` -> `nvidia/OpenCodeReasoning-2`).
    """
    msgs = row.get("messages")
    if isinstance(msgs, list):
        user_msgs = [m for m in msgs if isinstance(m, Mapping) and str(m.get("role", "")).lower() == "user"]
        if user_msgs and all(not str(m.get("content") or "").strip() for m in user_msgs):
            cat = str(row.get("category") or row.get("split") or "unknown").lower()
            ref = "lmsys-chat-1m" if "chat" in cat else ("OpenCodeReasoning-2" if "code" in cat else "external_source")
            return True, f"empty_user_content_stub:{ref}"
    if "input" in row and not str(row.get("input") or "").strip():
        return True, "empty_input_stub:external_source"
    return False, "ok"


def export_aux_manifest() -> dict[str, Any]:
    """Return a clean, scrubbed manifest covering all 8 auxiliary components."""
    return {
        "schema": AUX_REGISTRY_SCHEMA,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": {
            "eval_sets_excluded_from_training": True,
            "paid_judges_blocked_by_default": True,
            "bulk_downloads_disabled": True,
            "published_trajectories_note": (
                "All 5 teacher trajectory datasets contain published text trajectories ONLY — "
                "zero teacher logits/logprobs and zero mechanistic activation traces. "
                "Mechanistic traces and logits must be collected directly from an accessible parent checkpoint."
            ),
        },
        "benchmarks": AUXILIARY_BENCHMARKS,
        "teacher_datasets": AUXILIARY_TEACHER_DATASETS,
    }
