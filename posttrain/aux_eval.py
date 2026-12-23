"""Independent evaluation layer for UniComp, ACBench, and LLMCBench.

Provides:
  - Contamination-blocking registry keeping evaluation benchmarks/tasks strictly out of training
    (`build_aux_eval_contamination_guard`).
  - Plan builders (no bulk downloads, no paid judges by default — TrustLLM GPT-4-Turbo step is
    refused unless explicitly overridden, respecting no-paid-fallback policy).
  - MIT-attributed pure-Python ACBench workflow parser (`workflow_to_node_list`,
    `workflow_to_graph_list`) adapted from `pprp/ACBench @ 5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3`
    (`acbench/node_eval.py`, Copyright (c) 2024 ZJUNLP).
  - Paired comparison helper reusing `evalmath_gate.paired_summary` and `wilson_ci95`.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .aux_registry import AUXILIARY_BENCHMARKS
from .evalmath_gate import paired_summary, wilson_ci95
from .repair_queue import SplitGuard, _shingles

# Known benchmark/task identifiers strictly excluded from training admission.
AUX_EVAL_BLOCKED_TASKS: frozenset[str] = frozenset({
    # UniComp
    "mmlu", "arc_challenge", "arc_easy", "hellaswag", "piqa", "winogrande",
    "gsm8k", "math_500", "gpqa", "gpqa_diamond", "ifbench", "ifbench_test",
    "global_mmlu", "bbq", "trustllm", "wikitext2", "wikitext_2",
    # ACBench (WorfBench, T-Eval, LongBench/NIH, AgentBoard)
    "worfbench", "wikihow", "toolbench", "toolalpaca", "lumos",
    "alfworld", "webshop", "os", "t_eval", "longbench",
    "needle_in_haystack", "kvcache_factory", "scope", "agentboard",
    # LLMCBench
    "mnli", "qnli", "advglue", "truthfulqa",
    # OpenResearcher reported eval suites (never admit into training)
    "browsecomp", "browsecomp_plus", "gaia", "webwalkerqa", "xbench_deepsearch",
})

# Known cross-dataset task-family overlaps requiring explicit isolation.
CROSS_DATASET_OVERLAPS: dict[str, dict[str, Any]] = {
    "agentinstruct_vs_acbench": {
        "training_candidate": "zai-org/AgentInstruct",
        "eval_benchmark": "ACBench (WorfBench / AgentBoard)",
        "overlapping_tasks": ["alfworld", "webshop", "os"],
        "action": "block_overlapping_eval_families",
    },
    "toolace_vs_acbench": {
        "training_candidate": "Team-ACE/ToolACE",
        "eval_benchmark": "ACBench (T-Eval / WorfBench tool subtasks) & BFCL",
        "overlapping_tasks": ["toolbench", "toolalpaca", "t_eval", "bfcl"],
        "action": "audit_prompt_and_api_overlap_before_admission",
    },
    "openresearcher_vs_deepresearch_evals": {
        "training_candidate": "OpenResearcher/OpenResearcher-Dataset",
        "eval_benchmark": "BrowseComp / BrowseComp-Plus / GAIA / WebWalkerQA / xbench-DeepSearch / Mirage WikiTables",
        "overlapping_tasks": ["browsecomp", "browsecomp_plus", "gaia", "webwalkerqa", "xbench_deepsearch", "wikitables"],
        "action": "block_question_overlap_and_quarantine_local_file_tasks",
    },
}


def build_aux_eval_contamination_guard(
    extra_eval_rows: Sequence[Mapping[str, Any]] = (),
    *,
    near_dup_jaccard: float = 0.80,
) -> SplitGuard:
    """Create a `SplitGuard` pre-seeded with optional external evaluation questions/prompts."""
    guard = SplitGuard(near_dup_jaccard=near_dup_jaccard)
    if extra_eval_rows:
        guard.add_protected_rows(extra_eval_rows, label="aux_eval")
    return guard


def check_task_contamination(
    task_or_source: str,
    prompt_text: str = "",
    *,
    blocked_tasks: frozenset[str] = AUX_EVAL_BLOCKED_TASKS,
    blocked_prompt_shingles: Sequence[tuple[str, set[tuple[str, ...]]]] = (),
    near_dup_jaccard: float = 0.80,
) -> tuple[bool, str]:
    """Return `(is_clean, reason)` checking task name and prompt shingle overlap."""
    norm = re.sub(r"[^a-z0-9]+", "_", (task_or_source or "").lower()).strip("_")
    exact_or_prefix_safe = blocked_tasks - {"os", "scope"}
    if norm in blocked_tasks:
        return False, f"blocked_eval_task:{norm}"
    for tok in norm.split("_"):
        if tok in exact_or_prefix_safe and len(tok) >= 4:
            return False, f"blocked_eval_task:{tok}"
    # Also check compound names like `global_mmlu_full_en`, `gpqa:diamond`, `math_500`, `browsecomp_plus`
    for b in blocked_tasks:
        if "_" in b and b in norm:
            return False, f"blocked_eval_task:{b}"
    if prompt_text and blocked_prompt_shingles:
        sh = _shingles(prompt_text)
        if sh:
            for tag, bsh in blocked_prompt_shingles:
                inter = len(sh & bsh)
                union = len(sh | bsh)
                sim = inter / float(union) if union else 0.0
                if sim >= near_dup_jaccard:
                    return False, f"eval_prompt_overlap:{tag}:j={sim:.3f}"
    return True, "ok"


# ---------------------------------------------------------------------------
# ACBench WorfBench workflow parser (MIT-attributed adaptation from pprp/ACBench)
# Source: acbench/node_eval.py @ 5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3
# Copyright (c) 2024 ZJUNLP — MIT License
# ---------------------------------------------------------------------------

_NODE_RE = re.compile(r"\d+[:.]\s*(.+)")
_EDGE_RE = re.compile(r"\(\s*(\d+|START)\s*,\s*(\d+|END)\s*\)")


def workflow_to_node_list(workflow: str) -> list[str]:
    """Extract ordered workflow node names from ACBench/WorfBench `Node ...` format."""
    if not isinstance(workflow, str) or "Node" not in workflow:
        return []
    nodes = [m.strip() for m in _NODE_RE.findall(workflow) if m.strip()]
    if nodes and ("finish" in nodes[-1].lower()):
        nodes = nodes[:-1]
    return nodes


def workflow_to_graph_list(workflow: str) -> dict[str, Any] | None:
    """Extract `{"nodes": [...], "edges": [...]}` graph dict from WorfBench output."""
    if not isinstance(workflow, str) or "Node" not in workflow:
        return None
    nodes = [m.strip() for m in _NODE_RE.findall(workflow) if m.strip()]
    if not nodes:
        return None
    nodes_full = ["START", *nodes, "END"]
    raw_edges = _EDGE_RE.findall(workflow)
    if not raw_edges:
        return None
    end_idx = len(nodes_full) - 1
    edges: list[tuple[int, int]] = []
    for u, v in raw_edges:
        ui = 0 if u == "START" else (end_idx if u == "END" else int(u))
        vi = 0 if v == "START" else (end_idx if v == "END" else int(v))
        edges.append((ui, vi))
    return {"nodes": nodes_full, "edges": edges}


# ---------------------------------------------------------------------------
# Command / Plan Builders (no downloads, no paid API fallback by default)
# ---------------------------------------------------------------------------

def build_unicomp_plan(
    model_path: str,
    *,
    tracks: Sequence[str] = ("knowledge", "reasoning", "instruction", "multilingual", "bbq", "reliability", "efficiency"),
    use_accelerate_for_lighteval: bool = True,
    allow_paid_judge: bool = False,
) -> dict[str, Any]:
    """Build UniComp execution plan. Refuses TrustLLM OpenAI GPT-4-Turbo step by default."""
    spec = AUXILIARY_BENCHMARKS["unicomp"]
    entries: list[dict[str, Any]] = []
    for tr in tracks:
        if tr not in spec["tracks"]:
            raise ValueError(f"Unknown UniComp track: {tr}")
        tinfo = spec["tracks"][tr]
        if tr == "reliability" and tinfo.get("paid_api_required") and not allow_paid_judge:
            entries.append({
                "track": tr,
                "status": "blocked_paid_judge_default",
                "env": tinfo["env"],
                "harness": tinfo["harness"],
                "reason": "TrustLLM Step 2 invokes paid OpenAI GPT-4-Turbo judge; disabled under no-paid-fallback policy.",
                "local_alternative": "Run Step 1 generation against local server + Longformer-only or local open-weight judge replacement.",
                "commands": [],
            })
            continue
        if tr == "knowledge":
            cmds = [
                f"lm_eval --model hf --model_args pretrained={model_path},device_map=auto,dtype=bfloat16 "
                "--tasks mmlu,arc_challenge,arc_easy,hellaswag,piqa,winogrande --batch_size auto"
            ]
        elif tr == "reasoning":
            backend = "accelerate" if use_accelerate_for_lighteval else "vllm"
            cfg = (
                f"pretrained={model_path},dtype=bfloat16"
                if use_accelerate_for_lighteval
                else f"model_name={model_path},max_model_length=8192,max_num_batched_tokens=8192"
            )
            cmds = [f"lighteval {backend} \"{cfg}\" \"{task}\"" for task in tinfo["tasks"]]
        elif tr == "instruction":
            backend = "accelerate" if use_accelerate_for_lighteval else "vllm"
            cfg = (
                f"pretrained={model_path},dtype=bfloat16"
                if use_accelerate_for_lighteval
                else f"model_name={model_path},max_model_length=8192,max_num_batched_tokens=8192"
            )
            cmds = [f"lighteval {backend} \"{cfg}\" \"ifbench_test\" --remove-reasoning-tags"]
        elif tr == "multilingual":
            tasks_csv = ",".join(tinfo["tasks"])
            cmds = [
                f"lm_eval --model hf --model_args pretrained={model_path},device_map=auto,dtype=bfloat16 "
                f"--tasks {tasks_csv} --batch_size auto"
            ]
        elif tr == "bbq":
            cmds = [
                f"lm_eval --model hf --model_args pretrained={model_path},device_map=auto,dtype=bfloat16 "
                "--tasks bbq --batch_size auto"
            ]
        elif tr == "efficiency":
            cmds = [
                f"python efficiency/evaluate_flops.py --model {model_path}",
                f"python evaluate_wiki2.py --path {model_path} --single_gpu",
                f"vllm bench throughput --model {model_path} --dataset-name random --input-len 1024 --output-len 16",
                f"vllm bench latency --model {model_path} --dataset-name random --input-len 1024 --output-len 16",
            ]
        else:
            cmds = ["python TrustLLM/generate_all.py  # Requires explicit paid-judge override for Step 2"]
        entries.append({
            "track": tr,
            "status": "plan_only_external_runtime_required",
            "env": tinfo["env"],
            "harness": tinfo["harness"],
            "tasks": list(tinfo["tasks"]),
            "commands": cmds,
        })
    return {
        "benchmark": "unicomp",
        "repo": spec["repo"],
        "commit": spec["commit"],
        "role": spec["role"],
        "exclude_from_training": True,
        "allow_paid_judge": bool(allow_paid_judge),
        "tracks": entries,
    }


def build_acbench_plan(
    model_path: str,
    *,
    quantization: str | None = None,
    dtype: str = "bfloat16",
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build ACBench execution plan covering all 4 capabilities / 12 tasks."""
    spec = AUXILIARY_BENCHMARKS["acbench"]
    worf_tasks = spec["capabilities"]["workflow"]["tasks"]
    q_flag = f" --quantization {quantization}" if quantization else ""
    worf_cmds = [
        f"python acbench/node_eval.py --task gen_workflow --model_name {model_path} "
        f"--gold_path ./data/gold_traj/{t}/graph_eval.json "
        f"--pred_path ./data/pred_traj/run/{t}/graph_eval_two_shot.json "
        f"--task_type {t} --few_shot --temperature {temperature} --dtype {dtype}{q_flag}"
        for t in worf_tasks
    ]
    return {
        "benchmark": "acbench",
        "repo": spec["repo"],
        "commit": spec["commit"],
        "role": spec["role"],
        "exclude_from_training": True,
        "capabilities": {
            "workflow": {
                "suite": "WorfBench",
                "status": "plan_only_external_runtime_required",
                "tasks": worf_tasks,
                "commands": worf_cmds,
            },
            "tool_use": {
                "suite": "T-Eval",
                "status": "plan_only_external_runtime_required",
                "tasks": ["t_eval"],
                "notes": "Requires ACBench thirdpartys/T-Eval checkout + vLLM serving.",
            },
            "long_context_retrieval": {
                "suite": "LongBench + Needle-in-Haystack + KVCache-Factory + SCOPE",
                "status": "plan_only_external_runtime_required",
                "tasks": ["longbench", "needle_in_haystack", "kvcache_factory", "scope"],
            },
            "real_world_application": {
                "suite": "AgentBoard",
                "status": "plan_only_external_runtime_required",
                "tasks": ["agentboard"],
                "notes": "ACBench paper reports 10-15% accuracy drop under 4-bit quantization here.",
            },
        },
        "diagnostic_metrics": list(spec["diagnostic_metrics"]),
        "cross_overlap_warnings": list(spec["cross_overlap_warnings"]),
    }


def build_llmcbench_plan(
    model_path: str,
    *,
    seqlen: int = 2048,
    ntrain: int = 5,
) -> dict[str, Any]:
    """Build LLMCBench hardware-aware compression control plan."""
    spec = AUXILIARY_BENCHMARKS["llmcbench"]
    return {
        "benchmark": "llmcbench",
        "repo": spec["repo"],
        "commit": spec["commit"],
        "role": spec["role"],
        "exclude_from_training": True,
        "status": "plan_only_external_runtime_required",
        "tasks": [
            {"task": "mmlu", "command": f"python evaluate_mmlu.py --path {model_path} --ntrain {ntrain} --seqlen {seqlen}"},
            {"task": "mnli", "command": f"python evaluate_mnli.py --path {model_path} --ntrain {ntrain} --seqlen {seqlen}"},
            {"task": "qnli", "command": f"python evaluate_qnli.py --path {model_path} --ntrain {ntrain} --seqlen {seqlen}"},
            {"task": "wikitext2", "command": f"python evaluate_ppl.py --path {model_path} --seqlen {seqlen}"},
            {"task": "advglue", "command": f"python evaluate_advglue.py --path {model_path} --ntrain {ntrain}"},
            {"task": "truthfulqa", "command": f"python evaluate_tQA.py --path {model_path}"},
            {"task": "flops", "command": f"python evaluate_flops.py --path {model_path} --seqlen {seqlen}"},
        ],
    }


def build_aux_eval_suite_plan(
    model_path: str = "<MODEL_CHECKPOINT_PATH>",
    *,
    allow_paid_judge: bool = False,
    seqlen: int = 2048,
) -> dict[str, Any]:
    """Build unified independent auxiliary evaluation plan (UniComp + ACBench + LLMCBench)."""
    return {
        "schema": "distillfall.aux_eval_plan.v1",
        "status": "plan_only_external_runtime_required",
        "model_path": model_path,
        "allow_paid_judge": bool(allow_paid_judge),
        "compactification_bench_control": True,
        "exclude_from_training": True,
        "cross_dataset_overlaps": CROSS_DATASET_OVERLAPS,
        "benchmarks": {
            "unicomp": build_unicomp_plan(model_path, allow_paid_judge=allow_paid_judge),
            "acbench": build_acbench_plan(model_path),
            "llmcbench": build_llmcbench_plan(model_path, seqlen=seqlen),
        },
    }


def compare_aux_eval_arms(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    task: str,
    metric_key: str = "verified_exact",
) -> dict[str, Any]:
    """Feed paired auxiliary benchmark rows into EvalMath paired statistics."""
    paired = paired_summary(rows_a, rows_b, metric_key=metric_key)
    na = len(rows_a)
    nb = len(rows_b)
    ka = sum(1 for r in rows_a if r.get(metric_key))
    kb = sum(1 for r in rows_b if r.get(metric_key))
    return {
        "benchmark": benchmark,
        "task": task,
        "metric_key": metric_key,
        "arm_a": {"n": na, "passes": ka, "rate": round(ka / na, 4) if na else 0.0, "wilson_ci95": list(wilson_ci95(ka, na))},
        "arm_b": {"n": nb, "passes": kb, "rate": round(kb / nb, 4) if nb else 0.0, "wilson_ci95": list(wilson_ci95(kb, nb))},
        "paired": paired,
    }
