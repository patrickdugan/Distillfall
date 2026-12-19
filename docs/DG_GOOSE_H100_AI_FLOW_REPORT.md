# DG-GOOSE-H100: AI-Flow Trace Audit & Negative-Result Report

**Experiment:** `exp_01ma6njw72f3yvpgzykxtack04` (single H100 80 GB, ~23 rounded GPU minutes across 3 allocations under a 60 GPU-minute cap)  
**Classification:** `negative_harness_result` / AI-flow topology & contrastive seed dataset (`training_ready: false`)  
**Custody:** Raw prompts and replies stay strictly outside Git in the immutable HF dataset pin below. No weights, secrets, or local paths are included here.

## Executive Summary

For ~1 RU of total experiment spend (including staging overhead), this run produced **244 verified, matched live request/response pairs** (`150,882` total tokens: `136,632` prompt + `14,250` generated) across **DG Arm A (`Q8_0`)**, **Basil-1B (`BF16`)**, and **Nanbeige4.3-3B (`BF16`)**.

The raw token count is tiny because it ran an **unbatched `np=1` eval harness**, not a production rollout generator. Its lasting value for **Distillfall** is structural: real multi-model **AI-flow topology**, verified native tool-call trajectories, 3-model format-contrast pairs on identical Storyworld encounters, and exact hardware bottleneck measurements for sizing future `8× H100` data-parallel distillation runs.

## Audited Hardware & Throughput Results

Original CSV `end_to_end_output_tps` subtracted `cold_load_s` from `arm_wall_s` (which already started after model loading), producing an invalid `2.176×10⁹` TPS for Nanbeige. The table below uses the independently audited **arm-wall** and **arm-wall + cold-load** rates (`runs/dg-goose-h100-exp_01ma6njw72f3/metrics_audited.csv`).

| Condition | Interaction Mode | Decode TPS (solo / agg) | Output TPS (arm / + load) | p95 Latency | Peak VRAM | Arm Wall | Cold Load |
|---|---|---:|---:|---:|---:|---:|---:|
| DG solo (`Arm A Q8_0`) | `solo` | `453.1` / `436.1` | `151.5` / `93.53` | `575.5 ms` | `13,159 MiB` | `65.69 s` | `40.71 s` |
| Basil isolated (`BF16`) | `isolated_peer` | `18.74` / `24.12` | `23.50` / `15.45` | `3,822 ms` | `13,691 MiB` | `45.19 s` | `23.53 s` |
| Nanbeige isolated (`BF16`) | `isolated_peer` | `17.41` / `16.00` | `15.98` / `7.247` | `11,220 ms` | `14,061 MiB` | `136.2 s` | `164.1 s` |
| DG + Basil | `independent_coresident` | n/a / `9.84` | `19.04` / `19.04` | `2,438 ms` | `14,269 MiB` | `2.521 s` | reused |
| DG + Basil + Nanbeige | `independent_coresident` | n/a / `6.76` | `14.45` / `14.45` | `24,560 ms` | `14,407 MiB` | `25.68 s` | reused |
| DG ↔ Basil | `interacting_dyad` | n/a / `22.17` | `20.38` / `20.38` | `1,030 ms` | `14,407 MiB` | `3.238 s` | reused |
| DG ↔ Basil ↔ Nanbeige | `interacting_triad` | n/a / `16.99` | `16.82` / `16.82` | `12,080 ms` | `14,419 MiB` | `34.25 s` | reused |

- **API wait and API cost:** `0` across all arms.
- **Scripted replay (`arm_0_scripted_replay`):** kept strictly separate (`mixed_with_live_scores: false`).
- **Co-resident independent vs interacting:** `independent_coresident` rows carry `is_dyad_or_triad: false` and are never pooled with dyad/triad runs.
- **VRAM headroom:** All 3 models co-resided simultaneously in **`14,419 MiB` / 80 GB HBM** (`~65 GiB` free for KV cache and continuous batching).
- **Warmup vs steady-state prefill (DG Arm A):** `3` cold CUDA warmup outliers (`22.80 s` on `28` prompt tokens, `8.92 s`, `4.41 s`) accounted for **`36.14 s` (`94.4%`)** of Arm A's `38.30 s` total prefill. Across the **`186` steady-state calls (`<1 s` prefill)**: **`2.24 s` total prefill (`12.0 ms/call`)**, **`453.5` mean decode TPS** (peak **`489.9` TPS**, ~`2.9–3.0×` RTX 5080's `158–163` decode TPS).
- **Peer bottleneck:** Eager PyTorch/HF `generate()` (`16–24` TPS, `164.1 s` Nanbeige cold load) dragged multi-model arms down ~25× relative to Arm A.

## Exact Token Accounting

| Model | Calls | Prompt Tokens | Generated Tokens | Total Tokens |
|---|---:|---:|---:|---:|
| `aleph-s104-gym-armA-control-q8_0` | 189 | 123,270 | 10,010 | 133,280 |
| `basil-1b` | 30 | 6,688 | 1,231 | 7,919 |
| `nanbeige4.3-3b` | 25 | 6,674 | 3,009 | 9,683 |
| **Grand total** | **244** | **136,632** | **14,250** | **150,882** |

## Root-Cause Audit: Why Headline Quality Looked Near-Zero

Inspecting every raw request/response pair reversed the naive interpretation of the headline scores:

1. **GB-V5 (`0/8` dev8, `0/32` public_test_32) — Harness Prompt & Turn-Cap Artifact:**
   - DG Arm A emitted **`76` valid native tool calls across `97` turns** (`19 × list_files`, `57 × read_file`, **`0` failed calls**).
   - All `40/40` episodes terminated as `model_stopped` with `0` `submit_report` calls because `runner/evaluators.py` sent a minimal 1-line prompt (omitting canonical GB-V5 `SYSTEM_PROMPT` instructing `run_checks` → edit → `submit_report`) and capped `max_turns=4`.
   - Basil (`0/8`) and Nanbeige (`0/8`) had no tool-calling bridge wired (`harness_omission`).

2. **Storyworld Reaction Repair — Format Strictness vs Actual Candidate Selection:**

| Model | `n` | Strict `json.loads()` | Fenced / Embedded JSON | Valid Candidate Mentioned in Text |
|---|---:|---:|---:|---:|
| `basil-1b` (`BF16`) | 12 | **12/12 (100%)** | **12/12 (100%)** | 12/12 (100%) |
| `nanbeige4.3-3b` (`BF16`) | 12 | 0/12 *(parser false neg)* | **12/12 (100%)** | 12/12 (100%) |
| `aleph-s104-gym-armA-control-q8_0` (`Q8_0`) | 60 | 1/60 (1.67%) | 1/60 (1.67%) | **41/60 (68.3%)** |

*(Valid candidate ID hit measures format/candidate validity only, not sealed gold semantic optimality.)*

## Why These Traces Matter for Distillfall (AI-Flow Distillation Value)

Even at `14.25k` generated tokens, these **244 verified multi-model traces** capture 4 concrete AI-flow patterns directly relevant to training **DataGoblin** to model real agentic workflows:

1. **Tool-use entry & truncation loops (`76` valid DG calls, `0` errors):** Exact `list_files` → `read_file` native tool sequences paired with the `model_stopped` truncation failure mode — contrastive negative material once paired with completed `run_checks` → edit → `submit_report` trajectories.
2. **3-model format-contrast triples on identical Storyworld encounters (`84` calls):** Side-by-side **Basil** (strict raw JSON, `12/12`), **Nanbeige** (Markdown-fenced JSON + rationale, `12/12`), and **DG Arm A** (prose citing valid candidate IDs, `41/60`) — ideal format-alignment / DPO contrast pairs showing *why* raw prose breaks machine parsers.
3. **Multi-agent interaction topology (`12` dyad/triad vs `10` independent co-resident):** Real `proposer → reviewer → verifier` handoff transcripts over shared state across heterogeneous `1B` / `1B` / `3B` models, strictly separated from parallel independent requests.
4. **Persona holdout outputs (`22` DG calls):** Baseline ungraded dual-register generations ready for downstream constitutional review.

**Distillfall admission gate:** Keep all rows `training_ready: false`. Do **not** mix these traces into positive SFT. Admit only as **contrastive negatives / workflow schema fixtures** after pairing with verified positive full-horizon rollouts generated cheaply off-H100.

## Annotated Tag Summary (`244` pairs)

| Cause Attribution | Count | Meaning |
|---|---:|---|
| `harness_limit` | 76 | Valid native tool call truncated by `max_turns=4` |
| `format_noncompliance` | 40 | DG prose mentioning valid Storyworld candidate ID (no JSON) |
| `ungraded_throughput_slice` | 25 | Ind+1/+2, dyad, and triad completions (no task grade) |
| `harness_eval_only` | 22 | Persona holdout generations |
| `ambiguous_prompt_or_model` | 21 | DG stop without tool call on 1-line minimal prompt |
| `model_or_format_failure` | 19 | DG Storyworld reply with no valid candidate ID or JSON |
| `harness_omission` | 16 | No tool bridge wired for Basil/Nanbeige |
| `pass` | 13 | Strict JSON valid candidate (12 Basil, 1 DG) |
| `parser_strictness` | 12 | Nanbeige fenced JSON rejected by strict `json.loads()` |

## Pinned Inputs & External Artifact Manifest

- **DG Arm A (`Q8_0`):** `AlephFunk/aleph-10b-stage-100m-checkpoints@e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc` (`aleph-s104-gym-armA-control-q8_0.gguf`, `1,780,307,840` B, SHA-256 `fb31c54ed1435707f43a9d5e5f8b7a83d21a02cf54ba3a66ae8bc18df70fc552`) — served via `llama-server b12686` (`82dd97047`) with `--override-kv llama.context_length=int:4096`.
- **Basil-1B (`BF16`):** `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` (`model.safetensors`, SHA-256 `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`).
- **Nanbeige4.3-3B (`BF16`):** `Nanbeige/Nanbeige4.3-3B@2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12` (shards `77c7bb12...`, `eb7d0fdb...`).
- **Container image:** `nvcr.io/nvidia/pytorch:25.06-py3@sha256:025d9b102b5436d4af8af58f12c6a46b7e5d16f19543b1d2cc4446bf2650b4f1` (Python `3.12.3`, Torch `2.8.0a0+5228986c39.nv25.06`, glibc `2.39`, NumPy `1.26.4`).
- **Raw & annotated dataset repo (private HF dataset, rev `5835cbf2134aea52712faac8557020b106c17213`):**
  - Source archive: `dg_goose_h100_results.tar.gz` (`275,393` B, SHA-256 `03f6eacf9d7274915d33f73b37d6a79d7e11071e57818fb42496a7018c0e768d`)
  - Annotated traces: `https://huggingface.co/datasets/AlephFunk/dg-goose-h100-results-20261219-njw72f3/resolve/5835cbf2134aea52712faac8557020b106c17213/annotated/negative_results_annotated.jsonl` (`858,008` B, SHA-256 `36bbb05d162b8b9f57153ee42a5b8d886555446851b12a8199c0b9a2cb62c882`)
  - Companion audit: `https://huggingface.co/datasets/AlephFunk/dg-goose-h100-results-20261219-njw72f3/resolve/5835cbf2134aea52712faac8557020b106c17213/annotated/NEGATIVE_RESULTS_ANALYSIS.md` (`4,681` B, SHA-256 `8d9cdd72237bc5681ac4bb222a16ad9dd4efd3154fe8ad3afa04af8a741b2d09`)

## Plan for Remaining Compute Budget (~`149.8 RU`)

1. **Zero RU for debugging:** Fix canonical GB-V5 `SYSTEM_PROMPT` + `max_turns=12`, fenced-JSON reporting alongside strict JSON, peer tool bridges, and Arms 4–7 task grading locally on RTX 5080 / XDNA2 NPU first.
2. **HF-first output publishing:** Upload verified shards and receipts straight to a pinned HF dataset repo from every H100 job (no platform artifact-store hops).
3. **Production serving stack:** Replace eager HF peer `generate()` with **vLLM / SGLang** continuous batching + prefix caching and **`basil_infer` CUDA-graph `fast_engine`**, serving DG Arm A at `-np 64+` (or BF16 continuous batching) fed by `64–256` async CPU gym workers per GPU.
4. **Target metric:** `verified_unique_training_tokens_per_h100_hour` (raw TPS without verified completion yields zero usable distillation signal).
