# Distillfall Post-Trainer Auxiliary Components (`POSTTRAIN-01`)

Auxiliary integration pinning 3 independent compression/distillation evaluation benchmarks and 5 released teacher text-trajectory datasets on `review/distillfall-posttrainer-01`.

> **Critical Modality Distinction:** All 5 released teacher datasets are **published text trajectories only**. They contain **zero teacher logits/logprobs and zero mechanistic activation traces**. Activation traces and teacher logits must be collected directly from an accessible parent checkpoint (e.g., Aleph-A-1B via Floodgates `04E`, or local NPU/GPU forward passes).

## 1. Independent Evaluation Layer (Excluded from Training)

| Benchmark | Repo / Pinned Commit | License Note | Role & Caveats |
|---|---|---|---|
| **UniComp** | [`jvonrad/UniComp @ 82d1a650`](https://github.com/jvonrad/UniComp/tree/82d1a65006bfe4739c5a91fc3665fb570cc69f5e) (`arXiv:2602.09130`, EMNLP 2026) | MIT root (`Copyright (c) 2020 Dan Hendrycks`); vendored datasets retain original terms | External control for CompactificationBench across `knowledge`, `reasoning`, `instruction`, `multilingual`, `bbq`, `reliability`, `efficiency`. **TrustLLM Step 2 uses paid OpenAI GPT-4-Turbo judge and is BLOCKED by default** (`status="blocked_paid_judge_default"`). Requires 4 conflicting conda envs + Linux/SLURM; use `lighteval accelerate` for looped Aleph checkpoints. |
| **ACBench** | [`pprp/ACBench @ 5f7b4be1`](https://github.com/pprp/ACBench/tree/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3) (`arXiv:2505.19433`, ICML 2025) | MIT (`Copyright (c) 2024 ZJUNLP`); third-party suites retain original terms | 12 tasks across 4 capabilities: WorfBench (`wikihow`, `toolbench`, `toolalpaca`, `lumos`, `alfworld`, `webshop`, `os`), T-Eval, LongBench/Needle-in-Haystack/KVCache-Factory/SCOPE, AgentBoard. Includes MIT-attributed pure-Python `workflow_to_node_list` / `workflow_to_graph_list` parser and `ERank`/top-k/energy hooks. **Overlaps `AgentInstruct` on `alfworld`, `webshop`, `os`.** |
| **LLMCBench** | [`AboveParadise/LLMCBench @ 69331951`](https://github.com/AboveParadise/LLMCBench/tree/69331951808c5e97899cb04f4b879431d7b6f739) ([NeurIPS 2024 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf), `arXiv:2410.21352`) | MIT root (`Copyright (c) 2020 Dan Hendrycks`); constituent datasets retain original terms | Hardware-aware quantization/pruning controls (`mmlu`, `mnli`, `qnli`, `wikitext2`, `advglue`, `truthfulqa`, `flops`). Note: official repo is `AboveParadise/LLMCBench` (`ModelTC/LLMCBench` returns 404). |

All external runtimes are unexecuted here (`status="plan_only_external_runtime_required"`). Paired deltas integrate with `evalmath_gate.paired_summary()` via `posttrain.aux_eval.compare_aux_eval_arms()`.

## 2. Released Teacher Text Trajectories (Pinned Metadata Only — No Bulk Downloads)

| Dataset | HF Repo / Pinned Revision | Declared License | Size / Rows | Admission Status & Key Caveats |
|---|---|---|---|---|
| **OpenResearcher** | [`OpenResearcher/OpenResearcher-Dataset @ 1edca18c`](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset/tree/1edca18c5d7c9c105762da4f3c5c2b83855b3c6e) | `mit` | `6.945 GiB` dl / `15.295 GiB` raw; `97,630` rows (`16` seeds, `seed_55=6,100`) | **Sample-audited, gated.** Text-only GPT-OSS-120B Harmony trajectories (`browser.search`/`open`/`find`). See Section 3. |
| **OpenThoughts3** | [`open-thoughts/OpenThoughts3-1.2M @ 61bcf9d4`](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/tree/61bcf9d4eb38b30295efc2021227a63cc5bb34c8) | `apache-2.0` | `28.19 GB` dl / `59.76 GB` raw; `1,200,000` rows | Pinned, not downloaded. ~`75K` questions × `16` QwQ-32B rollouts — group strictly by root question before splitting; constituent sources retain original terms. |
| **Nemotron v1** | [`nvidia/Nemotron-Post-Training-Dataset-v1 @ 74e23eb6`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1/tree/74e23eb6f830fef4a9e96a92f6f6262214cbb9a8) | `cc-by-4.0` | `203.37 GB` dl / `510.31 GB` raw (YAML); `25,659,642` rows | Pinned, **stub filter required.** README warns `chat` has empty-input stubs referencing `lmsys/lmsys-chat-1m` and `code` has empty-input stubs referencing `nvidia/OpenCodeReasoning-2`. Enforced by `is_nemotron_external_stub()`. |
| **ToolACE** | [`Team-ACE/ToolACE @ 6bda777c`](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) | `apache-2.0` | `data.json` (`37,154,735 B`), `en`+`zh` | Pinned, overlap check required against ACBench (`T-Eval`/`toolbench`/`toolalpaca`) and BFCL. |
| **AgentInstruct** | [`zai-org/AgentInstruct @ e252cf78`](https://huggingface.co/datasets/zai-org/AgentInstruct/tree/e252cf78ced8a0ea5f62cfd591784cdbbddbac8a) | **None declared** | `1.26 MB` dl / `8.04 MB` raw; `1,866` rows | **BLOCKED (`rights_review_required`).** No `cardData.license` and `THUDM/AgentTuning/main/LICENSE` returns 404. Also overlaps ACBench/WorfBench on `alfworld`, `webshop`, `os`. |

## 3. OpenResearcher Sample Audit (`runs/posttrain-01/openresearcher_audit_receipt.json`)

Live sample audit of `seed_42` rows `0..4` plus cross-seed check against `seed_43` rows `0..4` (zero raw episode text or author host paths committed):
- **Cross-seed duplicate roots confirmed:** `5/5` sampled `qid`s (`0..4`) overlap between `seed_42` and `seed_43` with `5/5` exact identical questions. Root-level `qid` grouping (`assign_qid_group_splits()`) is mandatory.
- **Exact row count verified:** `15` configs × `6,102` + `seed_55` (`6,100`) = **`97,630` total rows** across `48` parquet shards (`60` repo siblings).
- **Long-horizon scale:** `71–332` messages and `102,507–426,921` JSON chars per episode (`5/5` exceed a `32K`-char window; requires segmentation or compaction for `1K–2K` Aleph windows).
- **Local filesystem path leak detected & scrubbed:** `qid=0` references an unreachable author-home `.xlsx` file (`author_home_mirage_wikitables:.xlsx`; `1` hit in `question`, `11` hits in `messages`) and was **quarantined** (`4` rows `admit_pending_rights_and_qid_split`, `1` row `quarantine`). `find_local_filesystem_paths()` uses negative lookbehind so web URLs containing `/home/` produce `0` false positives on `qid=1..4`.
- **Mechanistic signals absent:** `has_teacher_logits=false`, `has_activation_traces=false` across all sampled rows.
- **Eval/license checks pending before ingestion:** check question overlap against BrowseComp-Plus, BrowseComp, GAIA, WebWalkerQA, xbench-DeepSearch, and verify constituent `miromind-ai/MiroVerse-v0.1` / `OpenResearcher/OpenResearcher-Corpus` licenses.

## 4. Verification & New Entry Points

- Modules added: `posttrain/aux_registry.py`, `posttrain/aux_eval.py`, `posttrain/openresearcher_audit.py`, `posttrain/trajectory_compiler.py`, `tests/test_aux_components.py`, `tests/test_trajectory_compiler.py`.
- CLI subcommands added: `python -m posttrain.cli aux-manifest`, `aux-eval-plan`, `audit-openresearcher`, `compile-trajectories`.
- Receipts committed: `runs/posttrain-01/aux_components_manifest.json`, `runs/posttrain-01/aux_eval_plan.json`, `runs/posttrain-01/openresearcher_audit_receipt.json`, `runs/posttrain-01/trajectory_compile_receipt.json`.
- Unit tests: **`61/61` OK** (`14.587s`) via `python -m unittest discover -s tests -v`.
- No bulk downloads, no paid API calls, no changes to running jobs, no merges, no default switches.

## 5. Trajectory Compiler & 8K Packer (`runs/posttrain-01/trajectory_compile_receipt.json`)

Added `posttrain/trajectory_compiler.py` between the data registry (`aux_registry`, `openresearcher_audit`, `repair_queue`) and the sequence packer/learner:
- **Common unit IR (`CompiledDecisionUnit`, `distillfall.decision_unit.v1`):** splits heterogeneous episodes into indivisible decision units keeping bounded `preceding_evidence` + `evidence_ids`, `chosen_action`, `outcome` (`positive` | `repair` | `abstention`), `verification_status` (`independently_verified` vs `source_self_reported_success` vs `unverified`), optional `repair` delta, and canonical `root_id`.
- **Root-locked splits & RLVR/license/eval guards:** `assign_root_split()` + `assert_no_root_split_leakage()` keep all seed/rollout variants of a `root_id` in one split; teacher repairs and published text trajectories remain `is_on_policy_rlvr=False`; `agentinstruct` stays blocked without license review; `nemotron` empty-input stubs and eval benchmarks (`AUX_EVAL_BLOCKED_TASKS`) are dropped.
- **Anti-repetition & pre-pack coverage gates (`FamilyCoveragePolicy`):** tracks `unique_roots`, `supervised_token_yield`, `positive`/`repair`/`abstention` balance, `max_variants_per_root`, `max_root_repetition`, and joined `downstream_gains` per family, failing coverage checks instead of manufacturing coverage via 30× repetition.
- **Dry-run receipt on cached OpenResearcher `seed_42` sample (`qid=0..4`, `max_pack_tokens=8192`):**
  - `qid=0` quarantined (`0` units); `qid=1..4` yielded **`214` candidate decisions → `214` bounded structural units** (`qid=1: 33`, `qid=2: 23`, `qid=3: 81`, `qid=4: 77`).
  - Strict mode admitted **`0` units** (`not_independently_verified: 214`), refusing to treat source-self-reported `status="success"` as independent verification.
  - Under `max_root_repetition=2`, `max_variants_per_root=2`, `min_unique_roots=100`: `12` units packed into `6` × `8,192`-token packs (`pack_utilization=0.8195`, `202` skipped by repetition cap), with `deep_research_browser` yield **`0.4843`** (`4,158 / 8,586` toks) vs `deep_research_final` yield **`0.0770`** (`2,440 / 31,692` toks). Both families honestly failed `insufficient_unique_roots:4<100`.
