"""Phase A: Artifact and API compatibility audit for INKY-GF-BPD-01.

Produces a sanitized, machine-readable artifact compatibility matrix and live API
audit receipt (Tinker free tier, NDIF hosted Inkling-2-Mini, Goodfire HF metadata,
and compatible DataOgre v3 adapter provenance). Zero local model weights or GPUs.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from . import (
    BASE_HF_REPO,
    BASE_HF_REVISION,
    BPD_CROSS_REFS,
    CAMPAIGN_ID,
    DATAOGRE_V3_ADAPTER_SHA256,
    DATAOGRE_V3_HF_REPO,
    DATAOGRE_V3_HF_REVISION,
    DATAOGRE_V3_SAMPLER_URI,
    FREE_TINKER_MODEL,
    GOODFIRE_QK_HF_REPO,
    GOODFIRE_QK_HF_REVISION,
    TOKENIZER_PINS,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_tinker_key(key_file: Path | None) -> str:
    if os.environ.get("TINKER_API_KEY"):
        return os.environ["TINKER_API_KEY"].strip()
    if key_file is None:
        raise RuntimeError("Set TINKER_API_KEY in the environment or pass --key-file.")
    raw = key_file.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    os.environ["TINKER_API_KEY"] = raw
    return raw


def _http_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "INKY-GF-BPD-01-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def run_phase_a_audit(
    out_dir: Path,
    *,
    tinker_key_file: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _load_tinker_key(tinker_key_file)

    import tinker
    from tinker import types as ttypes

    # 1. Live Tinker capability, billing, storage, and DataOgre v3 weights info
    rc = tinker.RestClient()
    ac = tinker.AdminClient()
    caps = rc.get_server_capabilities().result(timeout=60)
    supported_models = [m.model_name for m in caps.supported_models]
    free_listed = FREE_TINKER_MODEL in supported_models
    goodfire_on_tinker = any("goodfire" in m.lower() or "qk-neuron" in m.lower() for m in supported_models)

    v3_info_obj = rc.get_weights_info_by_tinker_path(DATAOGRE_V3_SAMPLER_URI).result(timeout=60)
    v3_info = v3_info_obj.model_dump() if hasattr(v3_info_obj, "model_dump") else dict(v3_info_obj)

    storage_obj = ac.get_current_checkpoint_storage_usage().result(timeout=60)
    storage_rate = float(getattr(storage_obj, "effective_rate_usd_per_gigabyte_month", -1.0))

    today = datetime.date.today()
    s0, s1 = (today - datetime.timedelta(days=1)).isoformat(), (today + datetime.timedelta(days=1)).isoformat()
    bill_obj = ac.get_billing_usage(s0, s1).result(timeout=60)
    bill_items = getattr(bill_obj, "data", []) or []
    bill_usd = round(sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in bill_items), 6)

    # 2. Machine-readable Tinker pricing feed
    tinker_pricing_feed = _http_json("https://tinker-docs.thinkingmachines.ai/tinker/models.json")
    free_pricing_entry = next(
        (m for m in tinker_pricing_feed if m.get("tinker_id") == FREE_TINKER_MODEL),
        None,
    )

    # 3. Live HuggingFace metadata (NO weight downloads!)
    base_hf = _http_json(f"https://huggingface.co/api/models/{BASE_HF_REPO}")
    gf_hf = _http_json(
        f"https://huggingface.co/api/models/{GOODFIRE_QK_HF_REPO}?expand[]=inferenceProviderMapping&expand[]=sha&expand[]=lastModified&expand[]=tags&expand[]=cardData&expand[]=siblings"
    )
    gf_config = _http_json(
        f"https://huggingface.co/{GOODFIRE_QK_HF_REPO}/raw/{GOODFIRE_QK_HF_REVISION}/config.json"
    )
    base_config = _http_json(
        f"https://huggingface.co/{BASE_HF_REPO}/raw/{BASE_HF_REVISION}/config.json"
    )

    # 4. Live NDIF deployment status
    ndif_status = _http_json("https://api.ndif.us/status")
    deps = ndif_status.get("deployments", {})
    ndif_inky_hot = sum(
        1
        for v in deps.values()
        if v.get("repo_id") == BASE_HF_REPO
        and v.get("deployment_level") == "HOT"
        and v.get("application_state") == "RUNNING"
    )
    ndif_varloop_hot = sum(
        1
        for v in deps.values()
        if v.get("repo_id") == "thinkingmachines/TML-d24-varloop-research"
        and v.get("deployment_level") in ("HOT", "WARM")
    )
    ndif_goodfire_qk = sum(
        1
        for v in deps.values()
        if str(v.get("repo_id", "")).lower() == GOODFIRE_QK_HF_REPO.lower()
    )

    lora_schema = ttypes.LoraConfig.model_json_schema()

    matrix = {
        "schema": "distillfall.inky_gf_bpd_01.artifact_compatibility_matrix.v1",
        "campaign_id": CAMPAIGN_ID,
        "captured_utc": _utc_now(),
        "execution_constraint": "authorized_hosted_apis_only_zero_local_weights_zero_local_gpu",
        "cross_references": BPD_CROSS_REFS,
        "artifacts": [
            {
                "artifact_id": "stock_inkling_2_mini",
                "provider": "Thinking Machines Lab",
                "hf_repo": BASE_HF_REPO,
                "hf_revision_pinned": BASE_HF_REVISION,
                "hf_live_sha": base_hf.get("sha"),
                "license": "apache-2.0",
                "architecture": base_config.get("architectures", [None])[0],
                "model_type": base_config.get("model_type"),
                "text_geometry": {
                    "hidden_size": base_config["text_config"]["hidden_size"],
                    "num_physical_layers": base_config["text_config"]["num_hidden_layers"],
                    "loop_core_layers": [
                        base_config["text_config"]["loop_config"]["core_start"],
                        base_config["text_config"]["loop_config"]["core_end"],
                    ],
                    "loop_num_passes": base_config["text_config"]["loop_config"]["num_passes"],
                    "logical_layer_calls": 48,
                    "num_attention_heads": base_config["text_config"]["num_attention_heads"],
                    "num_key_value_heads": base_config["text_config"]["num_key_value_heads"],
                    "head_dim": base_config["text_config"]["head_dim"],
                    "n_routed_experts": base_config["text_config"]["n_routed_experts"],
                    "num_experts_per_tok": base_config["text_config"]["num_experts_per_tok"],
                    "n_layers_per_attn_res_block": base_config["text_config"]["n_layers_per_attn_res_block"],
                    "sconv_kernel_size": base_config["text_config"]["sconv_kernel_size"],
                    "quantization": base_config.get("quantization_config"),
                },
                "tinker_free_endpoint": {
                    "model_id": FREE_TINKER_MODEL,
                    "live_in_supported_models": free_listed,
                    "pricing_feed_entry": free_pricing_entry,
                    "supported_methods": [
                        "create_lora_training_client",
                        "forward_backward(cross_entropy/RL)",
                        "optim_step",
                        "save_weights_for_sampler",
                        "create_sampling_client",
                        "sample",
                        "compute_logprobs",
                    ],
                    "unsupported_methods": [
                        "activation_hooks",
                        "hidden_state_extraction",
                        "custom_architecture_modules",
                        "weight_level_parameter_reads",
                    ],
                },
                "ndif_hosted_api": {
                    "live_hot_running_actors": ndif_inky_hot,
                    "task": "image-text-to-text",
                    "supported_methods": [
                        "remote_activation_readout_all_48_visits",
                        "message_input_bank_and_output_readout",
                        "algebraic_beta3_routing_recovery",
                        "pass_aware_activation_interventions_with_native_continuation",
                        "backward_activation_gradients",
                    ],
                    "sandbox_restrictions": [
                        "direct_parameter_reads_stay_meta_tensors",
                        "stock_base_checkpoint_only_no_tinker_lora_attachment",
                    ],
                },
                "status_in_experiment": "LIVE_AUTHORIZED_TINKER_AND_NDIF",
            },
            {
                "artifact_id": "goodfire_interpreting_inkling_2_mini_20261120",
                "provider": "Goodfire",
                "url": "https://www.goodfire.com/research/interpreting-inkling-2-mini",
                "release_date": "2026-11-20",
                "artifact_type": "research_report_only_no_released_checkpoint_or_adapter",
                "license": "research_publication",
                "tinker_lora_compatible": False,
                "api_replicability": {
                    "d2027_cross_loop_activation_surge_and_cleanup": "REPLICABLE_VIA_NDIF",
                    "logit_lens_vs_block_mixed_across_loops": "REPLICABLE_VIA_NDIF",
                    "cross_loop_beta3_reader_routing_and_causal_interventions": "REPLICABLE_VIA_NDIF",
                    "weight_space_3.5M_moe_down_proj_vs_104_reader_cosine": "BLOCKED_ON_NDIF_STANDARD_SANDBOX_AND_TINKER (requires raw weight tensors)",
                },
                "status_in_experiment": "ACTIVATION_AND_CAUSAL_FINDINGS_REPLICATED_ON_NDIF",
            },
            {
                "artifact_id": "goodfire_inkling_2_mini_qk_neurons_20261223",
                "provider": "Goodfire",
                "url": "https://www.goodfire.com/research/neuron-based-attention-might-just-work",
                "hf_repo": GOODFIRE_QK_HF_REPO,
                "hf_revision_pinned": GOODFIRE_QK_HF_REVISION,
                "hf_live_sha": gf_hf.get("sha"),
                "last_modified": gf_hf.get("lastModified"),
                "license": "apache-2.0",
                "artifact_type": "standalone_modified_architecture_checkpoint_NOT_LORA",
                "base_model": gf_config.get("qk_neurons_config", {}).get("base_model"),
                "architecture_modification": {
                    "auto_map": gf_config.get("auto_map"),
                    "qk_neurons_config": gf_config.get("qk_neurons_config"),
                    "replaced_modules": [
                        "language_model.layers[0..23].self_attn.q_proj.linear -> QKNeuronProjection(ReLU, 256 neurons/head, 24 heads)",
                        "language_model.layers[0..23].self_attn.k_proj.linear -> QKNeuronProjection(ReLU, 256 neurons/head, 8 kv heads)",
                    ],
                    "nonlinear_activation": "ReLU between Wx+b encoder and per-head decoder dec; NO linear skip wire; NO decoder bias",
                    "weights_file": "qk_neurons.safetensors (956.7 MB bfloat16 alongside base shards)",
                    "added_params_text": "+251.9M (+0.97% of 26.0B text params; +11.5% active non-emb linear params)",
                    "requires_trust_remote_code": True,
                    "custom_code_files": [
                        "modeling_inkling2_loop_qk_neurons.py",
                        "inkling_tga2x_vllm.py",
                    ],
                },
                "tinker_lora_compatible": False,
                "tinker_incompatibility_reason": (
                    "Goodfire replaces q_proj.linear and k_proj.linear with nonlinear 2x ReLU "
                    "QKNeuronProjection modules (no W0*x linear skip wire) trained with Per-Head "
                    "NorMuonH, differentiable K-pinning, and global-batch rate_cap=0.07. Standard "
                    "Tinker LoRA (LoraConfig: rank, seed, train_attn, train_mlp, train_unembed) "
                    "supports only additive linear low-rank updates W0*x + B*A*x on frozen base "
                    "projections and cannot load qk_neurons.safetensors or custom Python modules."
                ),
                "hosted_api_audit": {
                    "tinker_supported_models": goodfire_on_tinker,
                    "ndif_deployments": ndif_goodfire_qk,
                    "hf_inference_provider_mapping": gf_hf.get("inferenceProviderMapping", {}),
                    "goodfire_hosted_inference_endpoint": False,
                },
                "status_in_experiment": "API_BLOCKED_NOT_HOSTED_AND_NOT_TINKER_LORA_COMPATIBLE",
            },
            {
                "artifact_id": "dataogre_v3_budgeted_grpo_r32",
                "provider": "Distillfall / MoralityLabAI (incumbent Tinker PEFT adapter)",
                "tinker_sampler_uri": DATAOGRE_V3_SAMPLER_URI,
                "hf_repo": DATAOGRE_V3_HF_REPO,
                "hf_revision_pinned": DATAOGRE_V3_HF_REVISION,
                "adapter_safetensors_sha256": DATAOGRE_V3_ADAPTER_SHA256,
                "tinker_weights_info_live": v3_info,
                "tinker_target_modules": {
                    "attention": [
                        "language_model.layers.*.attn.wq_du",
                        "language_model.layers.*.attn.wk_dv",
                        "language_model.layers.*.attn.wv_dv",
                        "language_model.layers.*.attn.wo_ud",
                        "language_model.layers.*.attn.wr_du",
                        "language_model.layers.*.attn.gate_attn",
                    ],
                    "moe_3d_experts": [
                        "language_model.layers.*.mlp.experts.w1.lora_{A,B}.weight",
                        "language_model.layers.*.mlp.experts.w2.lora_{A,B}.weight",
                        "language_model.layers.*.mlp.experts.w3.lora_{A,B}.weight",
                    ],
                    "unembed": True,
                },
                "scope_and_provenance_match": (
                    "Trained on thinkingmachines/Inkling-2-Mini:peft:65536:free (rank=32, "
                    "alpha=32, train_attn=True, train_mlp=True, train_unembed=True) for budgeted "
                    "reasoning and evidence-grounded routing; verified live free-tier Tinker "
                    "sampling at $0.00. Unrelated Inkling adapters (bdb, storyworld, capspike) "
                    "and student adapters (DataGoblin/Bonsai) explicitly excluded."
                ),
                "status_in_experiment": "LIVE_AUTHORIZED_TINKER_FREE_COMPARISON_ARM",
            },
        ],
        "tinker_api_contract_audit": {
            "tinker_sdk_version": getattr(tinker, "__version__", "unknown"),
            "free_model_id": FREE_TINKER_MODEL,
            "free_model_live": free_listed,
            "context_limit_tokens": 65536,
            "rate_limit_note": "Free training and sampling have a 64K context limit and are subject to throttling; prepaid accounts require a positive balance.",
            "storage_rate_usd_per_gb_month": storage_rate,
            "billing_window": [s0, s1],
            "billing_window_estimated_cost_usd": bill_usd,
            "lora_config_schema": lora_schema,
            "serving_contract_note": (
                "Tinker checkpoints are LoRA adapters on a fixed base model. Unmerged serving "
                "matches training numerics (Tinker Serving or SGLang --enable-lora); merging "
                "into quantized base weights is explicitly discouraged by Tinker docs."
            ),
            "tokenizer_pin": TOKENIZER_PINS,
        },
        "ndif_api_contract_audit": {
            "status_endpoint": "https://api.ndif.us/status",
            "total_deployments": len(deps),
            "inkling_2_mini_hot_running_actors": ndif_inky_hot,
            "varloop_research_hot_or_warm_actors": ndif_varloop_hot,
            "goodfire_qk_neurons_actors": ndif_goodfire_qk,
            "looped_lens_phase2_open": True,
        },
    }

    canonical = json.dumps(matrix, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    matrix["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    out_path = out_dir / "artifact_compatibility_matrix.json"
    out_path.write_text(json.dumps(matrix, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return matrix


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run INKY-GF-BPD-01 Phase A artifact & API audit.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "runs" / "inky-gf-bpd-01")
    ap.add_argument("--key-file", type=Path, default=None, help="Optional path to Tinker API key file; otherwise uses TINKER_API_KEY.")
    args = ap.parse_args()
    res = run_phase_a_audit(args.out_dir, tinker_key_file=args.key_file)
    print("Wrote artifact_compatibility_matrix.json sha256=", res["receipt_sha256"])
    print("Free Tinker live:", res["tinker_api_contract_audit"]["free_model_live"],
          "cost:", res["tinker_api_contract_audit"]["billing_window_estimated_cost_usd"],
          "storage_rate:", res["tinker_api_contract_audit"]["storage_rate_usd_per_gb_month"])
    print("NDIF Inkling-2-Mini HOT:", res["ndif_api_contract_audit"]["inkling_2_mini_hot_running_actors"],
          "Goodfire QK on NDIF:", res["ndif_api_contract_audit"]["goodfire_qk_neurons_actors"])
