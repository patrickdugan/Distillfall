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

## Final Completed Stream Results (`exit 0`, `err=0`, `$0.00`, `HF_SYNC OK`)

| Provider | Elapsed | Rows | Total Tok | Tok/min | Aleph Sup Tok | Blocked | Errors | Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PrimeIntellect/INTELLECT-4-free` (`2x`) | `12.84 hr` | `7,053` | `19,232,731` | `24,968.1` | `2,509,168` | `1,251` | `0` | `$0.00` |
| `inkling-2-mini:frozen_inky` (`4x`) | `10.87 hr` | `7,053` | `23,199,925` | `35,569.7` | `1,334,391` | `1,251` | `0` | `$0.00` |
| **Combined** | — | **`14,106`** | **`42,432,656`** | — | **`3,843,559`** | `2,502` | **`0`** | **`$0.00`** |

| Lane | `Int-4` Pass | `Int-4` Sup Tok | `Inky` Pass | `Inky` Sup Tok | Blocked / Stream |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `smoldata_sft_reconstruct` | `1,239 / 1,658` (`74.7%`) | `942,492` | `1,533 / 1,658` (`92.5%`) | `608,533` | `0` |
| `smoldata_multiharness_norm` | `2,360 / 2,597` (`90.9%`) | `493,108` | `2,333 / 2,597` (`89.8%`) | `354,708` | `950` |
| `mimo_harbor_terminal_norm` | `1 / 48`\* (`QUARANTINED`) | `5,687` (quarantined) | `48 / 48`\* (`QUARANTINED`) | `5,904` (quarantined) | `1` |
| `fineproofs_olympiad` | `667 / 1,981` (`33.7%`) | `1,066,211` | `482 / 1,981` (`24.3%`) | `365,246` | `19` |
| `portsim_berth_plan` | `0 / 769` (`0.0%`) | `1,670` | `0 / 769` (`0.0%`) | `0` | `281` |

> **QUARANTINED (`mimo_harbor_terminal_norm`):** \*Logged counts reflect single-shot parser artifacts and are **excluded from training** (`eligible_for_training=false`). See [`mimo_quarantine_manifest.json`](mimo_quarantine_manifest.json) (also uploaded to both private HF datasets: `AlephFunk/distillfall-fineenvs-prime-2x` @ `5aacf1d6` and `AlephFunk/distillfall-fineenvs-inky` @ `19526be5`). Release requires strict `json.loads` (no trailing-`}}` repair), real Harbor/Docker sandbox execution, and edit+verify steps.
>
> **Confirmed bottleneck (`portsim_berth_plan`):** Both single-shot free endpoints exhausted the `4,096`-token completion cap inside reasoning (`0 / 1,538` combined feasible; `9.50M` raw tokens for `1,670` Aleph sup tokens). Replaced by frozen deterministic zero-oracle teacher `portsim_solver_v1` below.

## MiMo `48/48` (`Inky`) vs `1/48` (`Int-4`) Audit

Source: [`mimo_audit_receipt.json`](mimo_audit_receipt.json) — **`FORMAT_CONTRACT_ARTIFACT_NOT_CAPABILITY_GAP`**.

| Metric (`n=48` paired tasks) | `Int-4 (2x)` | `frozen_inky (4x)` |
| :--- | ---: | ---: |
| `all_pass` (as logged, `raw_decode` enabled) | `1 / 48` (`2.1%`) | `48 / 48` (`100.0%`) |
| `strict_json` **without** trailing-`}` repair | `1 / 48` (`2.1%`) | **`0 / 48` (`0.0%`)** |
| `schema_ok` + ref-file **sans `done`** | **`34 / 48` (`70.8%`)** | `48 / 48` (`100.0%`) |
| Failed **solely** on `missing_done` | `33 / 48` | `0 / 48` |
| Unparsed turn-1 interactive prose | `14 / 48` | `0 / 48` |
| Extra trailing closing brace `}}` | **`0 / 48`** | **`48 / 48`** |
| `>= 3` steps (requested `3–8`) | `8 / 48` | `17 / 48` |
| Mutating / exec-keyword rows | **`14 / 48`** | `4 / 48` |
| Verify-keyword rows (`pytest`/`test`/`assert`/etc.) | `1 / 48` | **`0 / 48`** |
| `valid_tool_calls` (mean / median / max) | `1.77 / 2.0 / 8` | `2.29 / 2.0 / 5` |
| `done` chars median | `387` | `53` (boilerplate `"Inspect workspace..."`) |
| Total `est_aleph_sup_tokens` | `5,687` | `5,904` |

`Inky` is **not** genuinely stronger at `MiMo`: every `Inky` row needed single-trailing-`}` repair and emitted read-only `ls`/`cat` inspection stubs with `0/48` verification commands, while `33/48` `Int-4` rows passed `schema_ok` and failed only on omitting `"done"` (`re_parse_done_mismatch=0`). Harvest `MiMo` inside a real multi-turn sandbox (and enforce strict `json.loads` + edit/verify requirements) in v2.

## Deterministic Zero-Oracle `PortSimEnv` CPU Solver

Source: [`prime_agent/portsim_solver.py`](../../prime_agent/portsim_solver.py) · Benchmark: [`portsim_solver_benchmark.json`](portsim_solver_benchmark.json). Reads only public task constraints (never `optimal_plan`, `optimal_cost`, or `greedy_cost`), runs multi-order constructive dispatch + exact single-ship relocate/crane optimization + windowed ruin-and-recreate, and verifies every output through `verify_portsim_plan`.

| Split | Tasks | Feasible | Beat Greedy | Tie Greedy | Beat Naive | Exact Optimal |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard` | `266` | `266` (`100%`) | `262` | `2` | `266` | `106` (`39.8%`) |
| `busy` | `260` | `260` (`100%`) | `258` | `2` | `260` | `41` (`15.8%`) |
| `storm` | `262` | `262` (`100%`) | `261` | `0` | `262` | `22` (`8.4%`) |
| `extreme` | `262` | `262` (`100%`) | `261` | `0` | `262` | `13` (`5.0%`) |
| **Total** | **`1,050`** | **`1,050` (`100.0%`)** | **`1,042` (`99.2%`)** | `4` | **`1,050` (`100.0%`)** | **`182` (`17.3%`)** |

- **Elapsed:** **`182.83 s`** CPU-only (`0` GPU VRAM, `0` API tokens, `$0.00`).
- **Cost gaps:** **`mean_gap_vs_greedy = -620.4`**, `mean_gap_to_opt = 139.6` (`1,046 / 1,050` beat or tie greedy).
- **Teacher class & freeze:** **`STRONG_DETERMINISTIC_TEACHER_NOT_OPTIMAL_SOLVER`** — frozen verbatim at SHA-256 `b0197dcd64fe9ee74a03a1fc4d8befe4c1e3591bc5aae3ec728eff9af61dbde3` ([`portsim_frozen_v1_manifest.json`](portsim_frozen_v1_manifest.json)).
- **Train-only trajectory export (exported):** [`prime_agent/portsim_export_train.py`](../../prime_agent/portsim_export_train.py) · Receipt: [`portsim_train_export_receipt.json`](portsim_train_export_receipt.json) · Private HF dataset: https://huggingface.co/datasets/AlephFunk/distillfall-fineenvs-portsim-solver-v1 (`train` split only, `0` `task_id` / `0` `(quay, week)` overlap vs `tasks/eval.parquet`, zero fake CoT).
  - Local verified shard (`1,050` rows, `75` roots, SHA-256 `eb3419302537fdf22e2421b36fbadb2d293ebd9dc68608b475fa97c36d6b378b`): `2,622,529` Aleph prompt + **`808,616` Aleph supervised** (`3,431,145` total, `23.57%` yield).
  - Scrubbed private HF snapshot (`764` rows, `286` dropped by conservative `_PII_RE` numeric matches such as `1120`/`1099`, `0` credential hits): `1,863,149` prompt + **`568,041` Aleph supervised**.

### Fresh Held-Out Validation (`tasks/eval.parquet`, `n=50`, `0` `(quay, week)` / `task_id` overlap)

Source: [`prime_agent/portsim_eval_fresh.py`](../../prime_agent/portsim_eval_fresh.py) · Receipt: [`portsim_fresh_eval_receipt.json`](portsim_fresh_eval_receipt.json) (`eval_plans_exported_for_training=false`, all `reference`/`optimal_*`/`greedy_*`/`naive_*` fields stripped prior to solver call).

| Split | Tasks | Feasible | Beat Greedy | Tie / Lose | Beat Naive | Exact Optimal | Mean Gap vs Opt | Mean Gap vs Greedy | Reward Est. (`unav_lb` – `unav_0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard` | `9` | `9` (`100%`) | `9` | `0 / 0` | `9` | `3` (`33.3%`) | `31.56` | `-293.67` | `0.7696` – `0.8189` |
| `busy` | `15` | `15` (`100%`) | `15` | `0 / 0` | `15` | `3` (`20.0%`) | `67.67` | `-365.27` | `0.7328` – `0.8217` |
| `storm` | `13` | `13` (`100%`) | `13` | `0 / 0` | `13` | `2` (`15.4%`) | `126.69` | `-610.54` | `0.6607` – `0.7459` |
| `extreme` | `13` | `13` (`100%`) | `13` | `0 / 0` | `13` | `1` (`7.7%`) | `125.00` | `-382.77` | `0.6957` – `0.8219` |
| **Total** | **`50`** | **`50` (`100.0%`)** | **`50` (`100.0%`)** | **`0 / 0`** | **`50` (`100.0%`)** | **`9` (`18.0%`)** | **`91.42`** | **`-420.70`** | **`0.7111` – `0.8015`** |

- **Elapsed:** `8.07 s` total (`median = 127.85 ms`, `p95 = 341.59 ms`), `50/50` `proven_optimal` reference optima. Note: parquet omits the exact hidden `unavoidable` constant, so both conservative lower-bound and `unavoidable=0` reward estimates are reported alongside exact cost gaps. Published frontier reference on the same 50-task split: `GPT-6.1 Sol 0.888`, `Claude Sonnet 5.5 0.782`, `GLM-5.3-Flash 0.470`, `Qwen3.8-2.4T 0.380`, `Qwen3.8-27B 0.211`.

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
