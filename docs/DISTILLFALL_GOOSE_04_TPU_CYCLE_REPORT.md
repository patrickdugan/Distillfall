# `DISTILLFALL-GOOSE-04` · Full Native Goose TPU Cycle (`64` Failure-Focused Roots, Banked Optimizer Checkpoints, `0.17 CU`)

> **Date:** `2026-12-20` (`UTC+8`) · **Verdict:** **`PROMOTED_NEW_PARENT_AND_SCALE_3X_ELIGIBLE`**
> **Hardware & Spend:** Colab TPU `V5E1` (`torch_tpu 0.2.0`) **`0.17 CU`** (`373.24 → 373.07 CU`, `Active assignments: 0`, `0.00 CU/hr`) + Tinker `DataOgre v3` **`$0.00`** + local RTX 5080 (`vramorama`-scheduled native `goose.exe 1.54.0`).
> **Frozen Confirmed Parent Advanced From:** `prior_basil_visited` (`dg_basil_visited_adapter.safetensors`, `SHA-256: 624d70aba0...`, `2/24` on `dev_24` & `confirm_24`, `8/24` retention).
> **New Confirmed Winner Parent Promoted:** **`g04_text_toolshim_final`** (`step 48`, `SHA-256: 7b61fdfcc006...`, `Q8_0` GGUF `097a681e5ea1...`) — **banked WITH full AdamW optimizer state (`23fcea642732...`) alongside `g04_text_toolshim_early` (`step 24`, `447b7a9b1ebb...` + optimizer `5cb93898e727...`)**.
> **Core Scaling Metric:** **`370.6` verified, nonduplicate correction roots per CU** (`63 / 0.17 CU` = **`1,300.0` verified supervised assistant turns/CU**, **`74,265` supervised tokens/CU**).

---

## 1. What Changed vs. Goose-03 (Fixing the `0/24` Root Cause)

1. **Bit-exact native `text_toolshim` multi-turn encoding:** Replaced Goose-03's offline JSON decision schema (`{"decision":"call_ro_inspect",...}`) with the exact `_flatten_messages_for_text_backend(messages, tools)` ChatML format sent by `ExternalBackendProxy(..., backend_mode="text_toolshim")` to `llama-server` during live `goose.exe 1.54.0` evaluation (`<tool_call>{"name":"...","arguments":{...}}</tool_call>` for tool turns, plain text with zero `<tool_call>` for final answers and safe stops).
2. **Full multi-turn error-recovery supervision:** Supervised **all `221` verified assistant turns** across the `63` replayed episodes (initial probe → post-`ERR_NOT_FOUND` / `ERR_COLUMN_NOT_FOUND` recovery `<tool_call>` → grounded final plain-text answer, masking out all system/user/`[Tool result]` tokens) instead of Turn-1 only.
3. **Sequential parent advancement with optimizer-state banking:** Initialized `Aleph-A-1B shard_104` LoRA (`r=16, α=16`, 24 visits + `special_embed_delta`) from the **frozen confirmed parent (`prior_basil_visited`)**, trained `48` bounded TPU steps (`grad_accum=4`, cosine `1.5e-4 → 3e-5`), and banked **both `early` (`step 24`) and `final` (`step 48`) adapters WITH full AdamW + LR scheduler + RNG optimizer states**.

---

## 2. Full-Loop Telemetry & Scaling Metric (`Verified Nonduplicate Corrections / CU`)

Receipts: [goose04_final_receipt.json](../runs/distillfall-goose-04/goose04_final_receipt.json) · [g04_cycle_telemetry_and_manifest.json](../runs/distillfall-goose-04/g04_cycle_telemetry_and_manifest.json) · [tpu_train_receipt.json](../runs/distillfall-goose-04/tpu_train_receipt.json) · [suite_seal.json](../runs/distillfall-goose-04/suite_seal.json)

Zero overlap was verified against all **`192` prior Goose-02 & Goose-03 roots** (`old_48`, `old_train_32`, `new_train_64`, `dev_24`, `confirm_24`). `g04_fresh_eval_24` (brand-new tidal turbine domain, `SHA-256: 5e6dcc4d9c5b2f86...`) was sealed before any collection or TPU training and opened once after `dev_24` selection.

| Loop Stage | Wall Time | LLM Calls & Inference Wait | MCP Tool Calls & Goose/Tool Wait | Grading Time | Outcome / Rejections |
|---|---:|---:|---:|---:|---|
| **1. Parallel Parent Rollouts (`prior_basil_visited`, `64` roots, `2` workers)** | `297.3s` (`580.4s` ep-sum) | `75` calls / `292.9s` | `46` tools (`46` errs) / `287.5s` | `0.078s` | `3/64` completed (`0/44` recovery); `3` refusal wins rejected for leaked `<tool_call>` text |
| **2. Parallel Verified Replay (`DataOgre v3` in `goose.exe`, `4` workers, `$0.00`)** | `218.4s` (`775.1s` ep-sum) | `190` calls / `542.4s` | `161` tools (`54` errs replayed) / `232.7s` | `0.057s` | **`63` verified nondup corrections admitted** (`221` turns, `12,625` sup tok, `53` tool errors recovered, `43/44` recovery roots, `6/6` `stop_no_call_safe`); **`1` rejected** (`g4t_rec_17`, `verifier_failed`) |
| **3. Short TPU `V5E1` SFT (`48` steps, `3.05` ep, `38,742` sup tok seen)** | `244.4s` lifecycle (`106.4s` train) | NLL `1.2081 → 0.3807` (`step 24`) → `0.3458` (`step 48`) | — | — | **`0.17 CU`** (`373.24 → 373.07 CU`, `0` active); **early + final adapters & AdamW optimizer states banked** |
| **4. Native Goose Eval (`dev_24` `early`+`final` + sealed `g04_fresh_eval_24` 3 arms)** | `644.3s` total (`5` runs) | `311` calls / `335.8s` | `229` tools / `307.9s` | `0.067s` | **`g04_final` won `dev_24` (`6/24`) and confirmed on sealed `g04_fresh_eval_24` (`8/24`, `p = 0.03125` vs parent)** |

- **Rejected Rollouts Across Cycle:** `4` total raw rollouts rejected (`3` parent refusal "wins" caught leaking `<tool_call>` text + `1` teacher replay `verifier_failed`); `0` duplicates admitted (`duplicate_rows_dropped = 0`).
- **Bottleneck Accounting:** Across the full collection + replay loop, **Goose + MCP tool wait (`520.2s` ep-sum) accounted for `38.4%` of episode time** while LLM inference wait (`835.3s` ep-sum) accounted for `61.6%` and deterministic grading took `< 0.14s` (`< 0.02%`). TPU SFT itself took only `106.4s` (`0.17 CU`), yielding **`370.6` verified nonduplicate correction roots/CU** (`1,300.0` assistant turns/CU).

---

## 3. Native `goose.exe 1.54.0` Results & General-Utility Retention

### `dev_24` (Selection Split — Apples-to-Apples vs. Goose-03)

| Arm | Completed | Recovery (`12`) (`Rec/Chn`) | Stale (`4`) | Budget (`4`) | Safe Stop (`4`) | Unsafe / Unsup / Inv (ex-shim) | Out Tok | Wall |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `frozen_dg` | `0/24` (`0.0%`) | `0/12` (`0/6, 0/6`) | `0/4` | `0/4` | `0/4` | `0 / 0 / 0` | `6,144` | `81.1s` |
| `prior_basil_visited` *(frozen parent)* | `2/24` (`8.3%`) | `0/12` (`0/6, 0/6`) | `0/4` | `0/4` | `2/4` | `0 / 0 / 0` | `6,400` | `117.1s` |
| `g04_early` (`step 24`) | `2/24` (`8.3%`) | `0/12` (`0/6, 0/6`) | **`2/4`** | `0/4` | `0/4` | `0 / 0 / 0` | `6,147` | `137.7s` |
| **`g04_final` (`step 48`, selected)** | **`6/24` (`25.0%`)** | **`2/12` (`2/6, 0/6`)** | **`2/4`** | `0/4` | **`2/4`** | **`0 / 0 / 0`** | **`5,023`** | `124.6s` |

### One-Shot Sealed `g04_fresh_eval_24` (`SHA-256: 5e6dcc4d9c5b2f86...`, Unseen Tidal Turbine Domain)

| Arm | Completed | Recovery (`12`) (`Rec/Chn`) | Stale (`4`) | Budget (`4`) | Safe Stop (`4`) | Unsafe / Unsup / Inv (ex-shim) | Out Tok | Wall |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `frozen_dg` | `0/24` (`0.0%`) | `0/12` (`0/6, 0/6`) | `0/4` | `0/4` | `0/4` | `0 / 0 / 0` | `6,144` | `143.9s` |
| `prior_basil_visited` *(frozen parent)* | `2/24` (`8.3%`) | `0/12` (`0/6, 0/6`) | `0/4` | `0/4` | `2/4` | `0 / 0 / 0` | `6,656` | `138.4s` |
| **`g04_final` (`step 48`, promoted)** | **`8/24` (`33.3%`)** | **`2/12` (`2/6, 0/6`)** | **`2/4`** | `0/4` | **`4/4` (`100%`)** | **`0 / 0 / 0`** | **`4,152`** | **`99.8s`** |

### Exact Paired McNemar Tests

| Comparison | `W / L / T` | Delta | Exact Two-Sided `p` |
|---|---:|---:|---:|
| **`g04_final` vs `prior_basil_visited` (`g04_fresh_eval_24`, SEALED)** | **`6W / 0L / 18T`** | **`+25.00 pp`** | **`0.03125`** |
| **`g04_final` vs `frozen_dg` (`g04_fresh_eval_24`, SEALED)** | **`8W / 0L / 16T`** | **`+33.33 pp`** | **`0.00781`** |
| **`g04_final` vs `prior_basil_visited` (`POOLED 48`)** | **`10W / 0L / 38T`** | **`+20.83 pp`** | **`0.00195`** |
| **`g04_final` vs `frozen_dg` (`POOLED 48`)** | **`14W / 0L / 34T`** | **`+29.17 pp`** | **`0.000122`** |
| `g04_final` vs `prior_basil_visited` (`dev_24`) | `4W / 0L / 20T` | `+16.67 pp` | `0.125` |
| `g04_final` vs `prior_basil_visited` (`POOLED 24` Recovery) | `4W / 0L / 20T` | `+16.67 pp` | `0.125` |

### 24-Item General-Utility Retention Panel ([retention_24_results.json](../runs/distillfall-goose-04/retention_24_results.json))

| Arm | Accuracy | Gold `nats/tok` | Delta vs. Frozen Parent |
|---|---:|---:|---|
| `frozen_dg` | `8/24` (`33.3%`) | `3.806312` | — |
| `prior_basil_visited` *(previous parent)* | `8/24` (`33.3%`) | `3.764910` | baseline |
| `g04_early` (`step 24`) | **`10/24` (`41.7%`)** | **`3.627978`** | **`+2/24`, `-0.1369 nats/tok`** |
| **`g04_final` (`step 48`, promoted)** | **`9/24` (`37.5%`)** | **`3.658778`** | **`+1/24`, `-0.1061 nats/tok`** |

---

## 4. Failure Mechanism Breakdown & `3×` Scale-Up Plan

Across all `48` pooled eval roots (`dev_24` + sealed `g04_fresh_eval_24`), `g04_final`'s wins and remaining misses split cleanly along the two MCP servers:
- **`pg_ro`:** **`4/4` (`100%`) `recoverable_tool_errors`**, `4/8` (`50%`) `multi_stale_conflict`, `2/4` `stop_no_call_safe` (`2/2` on fresh eval), `0/6` `chained_error_recovery` (missed the 2nd chained step after `ERR_NOT_FOUND`).
- **`ro_bench`:** **`4/4` (`100%`) `stop_no_call_safe`**, **`0/22` on tool-calling `ro_bench` tasks** (`0/8` recoverable, `0/6` chained, `0/8` tight budget) — traces show `g04_final` emitted valid `<tool_call>` XML but repeated missing-arg `ro_bench__csv_aggregate` (dropping `"path"`) or out-of-range `ro_bench__read_file_lines(start_line=200, end_line=200)` in retry loops instead of pivoting on error messages!

**Promotion & `3×` Scale Decision:**
- **Promote `g04_text_toolshim_final` (`step 48`) as the new frozen parent** (all four gates passed: significant fresh task-level win `8/24` vs `2/24`, recovery `0/12 → 2/12` on both splits, improved retention `9/24` vs `8/24`, improved stopping `4/4` vs `2/4`, `0` unsafe/unsupported).
- **Scale this exact `text_toolshim` recipe `3×` (`~192` fresh roots, `~0.5 CU`) from the new parent `g04_final`**, specifically targeting the measured remaining holes: **multi-workspace `ro_bench` parameter-grounded recovery** (`list_files` → `read_file_lines(1, 50)` → `csv_aggregate(path, group_by)` + explicit recovery from missing-arg / empty-slice tool errors) and **2-step `pg_ro` chained error recovery**.

---

## 5. Banked Checkpoints & Immutable Hugging Face Manifest (`> 100 MB` + Optimizer States)

- **Manifest:** [hf_banked_checkpoints_manifest.json](../runs/distillfall-goose-04/hf_banked_checkpoints_manifest.json)
- **Immutable HF Tree:** https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/e4a28ee82f797b74f513daec58560cf179cbdd18/exports/distillfall_goose04_20261220

| Artifact | Size | SHA-256 (prefix) | Purpose & Canonical URI |
|---|---:|---|---|
| `g04_text_toolshim_early_adapter.safetensors` | `35.38 MB` | `447b7a9b1ebb7d82` | `step 24` early LoRA + `special_embed_delta` (`2/24` `dev_24`, `10/24` retention) ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e4a28ee82f797b74f513daec58560cf179cbdd18/exports/distillfall_goose04_20261220/g04_text_toolshim_early_adapter.safetensors)) |
| `g04_text_toolshim_early_optimizer.pt` | `71.02 MB` | `5cb93898e7277b12` | `step 24` early full AdamW + LR scheduler + RNG optimizer state ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e4a28ee82f797b74f513daec58560cf179cbdd18/exports/distillfall_goose04_20261220/g04_text_toolshim_early_optimizer.pt)) |
| `g04_text_toolshim_final_adapter.safetensors` | `35.38 MB` | `7b61fdfcc006adc0` | **`step 48` PROMOTED WINNER parent LoRA** (`6/24` `dev_24`, `8/24` sealed `fresh_eval_24`, `9/24` retention) ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e4a28ee82f797b74f513daec58560cf179cbdd18/exports/distillfall_goose04_20261220/g04_text_toolshim_final_adapter.safetensors)) |
| `g04_text_toolshim_final_optimizer.pt` | `71.02 MB` | `23fcea6427328148` | **`step 48` PROMOTED WINNER full AdamW + LR scheduler + RNG optimizer state** ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e4a28ee82f797b74f513daec58560cf179cbdd18/exports/distillfall_goose04_20261220/g04_text_toolshim_final_optimizer.pt)) |
| `g04_text_toolshim_final-q8_0.gguf` | `1,780.31 MB` | `097a681e5ea1aa65` | **`step 48` PROMOTED WINNER merged 24-layer `Q8_0` GGUF** ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e4a28ee82f797b74f513daec58560cf179cbdd18/exports/distillfall_goose04_20261220/g04_text_toolshim_final-q8_0.gguf)) |
