# Distillfall FineEnvs v1 — DAB Nutrition Stream (`Int-4 2x` + `frozen_inky 4x`)

Free-tier (`$0.00`) streaming harvester targeting **FineEnvs** as a distinct DataGoblin **DAB nutrition source** (`nutrition_source = "fineenvs_v1"`), normalized to Aleph's `tool_call_bash_v1` schema with strict dataset-root disjointness, honest verification flags, and exact Aleph loss-token counts (`est_aleph_sup_tokens`).

## Live Private Hugging Face Datasets

- **INTELLECT-4 free (`2x` concurrency):** https://huggingface.co/datasets/AlephFunk/distillfall-fineenvs-prime-2x (`PrimeIntellect/INTELLECT-4-free`, `$0.00/Mtok`)
- **Frozen Inkling-2-Mini (`4x` concurrency):** https://huggingface.co/datasets/AlephFunk/distillfall-fineenvs-inky (`inkling-2-mini:frozen_inky`, `$0.00` billing guard)

## Pinned Source Revisions & Licenses

| Source Repo | Pinned Revision | License | Policy / Exclusion |
| :--- | :--- | :--- | :--- |
| `FineEnvs/SmolDataEnvs` | `ebb06bebbe03350a292385cf42ef4f5d47f5e074` | `mit` | All `eval`/`eval_verified`/`test`/`test_verified` `task_id` (`394`) and `kaggle_dataset` roots (`170`) strictly sealed |
| `FineEnvs/SmolDataEnvs-sft` | `a9fa95ab5dff4f4522081f7eb003109e56b7a36d` | `mit` | `3,019` rows overlapping sealed Kaggle roots dropped; `1,658` disjoint rows (`345` roots) kept |
| `FineEnvs/SmolDataEnvs-multiharness-sft` | `c966b75df92940890c922bb12d2381a39ad3986c` | `mit-inherited` | 4 shards × 4 harnesses (`opencode`, `claude-code`, `codex`, `mini-swe-agent`); sealed IDs/roots excluded |
| `FineEnvs/MiMo-V2.6-RL-harbor-terminal` | `b74a53f26a1c7a4070a32a2c96b0dc301dce9472` | `apache-2.0` | `15` security/forensics/cryptography/RE tasks dropped; `49` benign tasks kept (`MiMo-V2.6-RL-harbor-cyber` never loaded) |
| `FineEnvs/PortSimEnv` | `5304899c94f5fbe16b7c6b7fbce98fd90dc9899b` | `cc-by-sa-4.0` | `train` split only (`1,050` rows / `75` `quay:week` roots); CPU rule+cost verifier (`1,050/1,050` optimal-plan match) |
| `lm-provers/FineProofs-RL` | `61c9ade2e04ab4ee7e257434e0826cb9b737f63e` | `unlisted-hf-research` | `2,000` sampled train tasks; hidden rubrics excluded from prompts (`rubric_judge_verified=false`) |

## Disjoint Stream Pool (`8,304` unique rows per provider)

| Lane | Rows | Unique Roots | Verification Flag |
| :--- | ---: | ---: | :--- |
| `smoldata_sft_reconstruct` | `1,658` | `345` | `execution_verified=false` (schema + ref-file contract only) |
| `smoldata_multiharness_norm` | `3,547` | `207` | `execution_verified=false` (canonical `tool_call_bash_v1` normalization) |
| `mimo_harbor_terminal_norm` | `49` | `49` | `execution_verified=false` (planning/schema contract only) |
| `portsim_berth_plan` | `1,050` | `75` | Exact CPU rule + cost evaluator (`optimal_cost`, `greedy_cost`, `naive_cost`) |
| `fineproofs_olympiad` | `2,000` | `2,000` | `rubric_judge_verified=false` (structure + conclusion check only) |

## Live Startup Check (`n=30` synced snapshot, `0` errors, `0` `<LOCAL_PATH>` leaks)

| Provider | Synced Rows | Total Tokens | Tokens/min | Aleph Sup Tokens | Errors | Blocked (Safety) | Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PrimeIntellect/INTELLECT-4-free` (`2x`) | `30` | `78,116` | `28,526.5` | `8,658` | `0` | `8` | `$0.00` |
| `inkling-2-mini:frozen_inky` (`4x`) | `30` | `83,655` | `32,738.7` | `5,478` | `0` | `8` | `$0.00` |

Per-lane startup snapshot (`31` Int-4 / `34` Inky rows on disk):

- **`Int-4 (2x)`:** `smoldata_sft_reconstruct` `7/8` pass (`4,355` sup), `fineproofs_olympiad` `3/7` pass (`3,064` sup), `smoldata_multiharness_norm` `1/2` pass (`536` sup), `mimo_harbor_terminal_norm` `0/8` pass (`703` sup; omits `done`), `portsim_berth_plan` `0/6` (`0` sup).
- **`frozen_inky (4x)`:** `mimo_harbor_terminal_norm` `9/9` pass (`1,013` sup), `smoldata_sft_reconstruct` `9/10` pass (`3,260` sup), `fineproofs_olympiad` `3/7` pass (`2,283` sup), `smoldata_multiharness_norm` `1/2` pass (`96` sup), `portsim_berth_plan` `0/6` (`0` sup).

> **Observed bottleneck (`portsim_berth_plan`):** Both free endpoints exhaust the `4,096`-token completion cap inside reasoning on single-shot berth-scheduling prompts (`sup=0`, `~35%` of raw served tokens so far). Both streams remain `$0.00` and error-free; a follow-up revision should add `--skip-lanes portsim_berth_plan` or pair `PortSimEnv` with a deterministic Python solver/RLVR harness instead of single-shot text generation.

## Contracts & Safeguards Fixed Before Launch

1. Split `TOOL_CALL_BASH_SYSTEM` (3–8 offline steps + required `done`) from `TOOL_CALL_NORM_SYSTEM` (1–2 step harness normalization + required `done`).
2. Rewrote synthetic container `/home/user/` paths to `/workspace/` inside `fineenvs_sources.py` so the strict outbound API scrubber stays intact without injecting `<LOCAL_PATH>` into teacher outputs (`0` `<LOCAL_PATH>` hits across live shards).
3. Fixed `_parse_json_any` delimiter precedence (earliest `{` vs `[`) plus single-trailing-`}` `raw_decode` recovery for `Inky`, and blocked unclosed truncated `<|content_thinking|>` blocks from leaking into `visible_text` / `est_aleph_sup_tokens`.
4. Tightened `_CYBER_DROP_RX` (`15` MiMo security/forensics/cryptography/RE tasks dropped).
5. Verified unit suite (`8/8` pytest passed) and `ruff check` (`All checks passed!`).

## Replay Commands

```bash
# INTELLECT-4 free (2x concurrency)
CUDA_VISIBLE_DEVICES="" python -u -m prime_agent.fineenvs_stream \
  --provider prime --concurrency 2 --max-jobs 0 \
  --hf-sync-first-rows 25 --hf-sync-every-rows 150 --hf-sync-every-tokens 2000000 \
  --target-tokens 25000000 --mh-shards-per-harness 4 --fineproofs-limit 2000 \
  --hf-repo-id AlephFunk/distillfall-fineenvs-prime-2x --out-dir <OUT_DIR_PRIME>

# Frozen Inkling-2-Mini free (4x concurrency, Tinker venv)
CUDA_VISIBLE_DEVICES="" python -u -m prime_agent.fineenvs_stream \
  --provider inky --concurrency 4 --max-jobs 0 \
  --hf-sync-first-rows 25 --hf-sync-every-rows 150 --hf-sync-every-tokens 2000000 \
  --target-tokens 25000000 --mh-shards-per-harness 4 --fineproofs-limit 2000 \
  --hf-repo-id AlephFunk/distillfall-fineenvs-inky --out-dir <OUT_DIR_INKY>
```
