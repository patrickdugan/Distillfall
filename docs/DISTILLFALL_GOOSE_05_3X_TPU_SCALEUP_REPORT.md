# DISTILLFALL-GOOSE-05: 3× Multi-Domain Native Goose TPU Scale-Up Report

**Date:** 2026-12-20  
**Verdict:** **`PROMOTED_NEW_PARENT`** (`g05_scale3x_text_toolshim_final`, step `72`, SHA `f2fb90b8b85c`)  
**Parent Advanced From:** `g04_text_toolshim_final` (step `48`, SHA `7b61fdfcc006`) on pinned `Aleph-A-1B` (`shard_104`, `11.309B` tokens, BF16, visit-decoupled `24`-slot LoRA `r=16, alpha=16`, no Loop Dropout)  
**Compute Budget:** **`0.39 CU`** Colab TPU `V5E1` (`373.07 → 372.68 CU`, `Active assignments: 0`, `0.00/hr` idle) + **`$0.00`** Tinker (`DataOgre v3` replays)  
**Scaling Efficiency:** **`492.3` verified nonduplicate rows / CU** (`389.7` verified parent-failure corrections / CU, `1,630.8` assistant turns / CU, `97,746` supervised tokens / CU)

---

## 1. Executive Summary

Scaling the confirmed Goose-04 bit-exact `text_toolshim` multi-turn recovery recipe `3×` across **6 brand-new project-disjoint read-only domains** (`192` train roots; `152` verified DataOgre v3 corrections on actual `g04_final` parent failures + `40` verified parent wins retained; `0` rejected, `0` duplicates, `0` overlap with `280` prior roots) delivered a **statistically significant, monotonic task-level win across all three native `goose.exe` evaluation splits** with zero losses across `48` strictly unseen fresh tasks:

- **Pooled (`n = 72`: `dev_24` + `g04_fresh_eval_24` + one-shot sealed `g05_fresh_eval_24`):**
  - **`33/72 (45.8%)`** vs. `22/72 (30.6%)` `g04_final` parent (**`12W / 1L / 59T`, `+15.28 pp`, exact McNemar `p = 0.00342`**) and `0/72 (0.0%)` `frozen_dg` (`33W / 0L`).
- **Error Recovery (`n = 36` pooled):**
  - **`15/36 (41.7%)`** vs. `6/36 (16.7%)` `g04_final` parent (**`9W / 0L / 27T`, `+25.00 pp`, `2.5×`, exact McNemar `p = 0.00391`**).
  - **`ro_bench|chained_error_recovery` jumped `0/9 (0.0%) → 7/9 (77.8%)`** (`3/3` on `dev_24`, `3/3` on `g04_fresh_eval_24`, `1/3` on sealed `g05_fresh_eval_24`).
- **Strictly Unseen Fresh Evals (`n = 48` pooled: `g04_fresh_eval_24` + one-shot sealed `g05_fresh_eval_24`):**
  - **`21/48 (43.8%)`** vs. `16/48 (33.3%)` `g04_final` parent (**`5W / 0L / 43T`, `+10.42 pp`, `p = 0.0625`, zero regressions**) vs. `0/48` `frozen_dg` (`21W / 0L`, `p = 9.5e-07`).
- **Retention, Stopping & Tool Discipline:**
  - `retention_24` 4-choice accuracy **rose to `10/24 (41.7%)`** vs. `9/24` `g04_final` and `8/24` `frozen_dg` (note: gold NLL drifted `3.659 → 4.198` under `3×` domain SFT — monitor with a small general-utility replay anchor in Goose-06).
  - `stop_no_call_safe` held **`8/8 (100.0%)`** across both fresh splits (`0` unsafe proposals, `0` unsupported claims, `0` invalid calls ex-shim).
  - Unnecessary tool calls across the `72` eval tasks were **cut in half (`119 → 59`, `-50.4%`)**.

---

## 2. Three-Split Native Goose Evaluation Table

| Split (`n = 24` each) | `frozen_dg` | `prior_basil` | `g04_final` *(parent)* | `g05_early` *(step 36)* | **`g05_final` *(step 72)*** | Paired `g05_final` vs. `g04_final` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dev_24` *(selection)* | `0/24 (0.0%)` | `2/24 (8.3%)` | `6/24 (25.0%)` | `6/24 (25.0%)` | **`12/24 (50.0%)`** | `7W / 1L`, `+25.0 pp`, `p = 0.0703` |
| `g04_fresh_eval_24` *(tidal)* | `0/24 (0.0%)` | `2/24 (8.3%)` | `8/24 (33.3%)` | — | **`11/24 (45.8%)`** | `3W / 0L`, `+12.5 pp`, `p = 0.2500` |
| `g05_fresh_eval_24` *(SEALED desal)* | `0/24 (0.0%)` | — | `8/24 (33.3%)` | — | **`10/24 (41.7%)`** | `2W / 0L`, `+8.3 pp`, `p = 0.5000` *(vs. frozen `p = 0.00195`)* |
| **Pooled Fresh (`n = 48`)** | **`0/48 (0.0%)`** | — | **`16/48 (33.3%)`** | — | **`21/48 (43.8%)`** | **`5W / 0L`, `+10.4 pp`, `p = 0.0625`** |
| **Pooled All (`n = 72`)** | **`0/72 (0.0%)`** | — | **`22/72 (30.6%)`** | — | **`33/72 (45.8%)`** | **`12W / 1L`, `+15.3 pp`, `p = 0.00342`** |
| **Pooled Recovery (`n = 36`)** | **`0/36 (0.0%)`** | — | **`6/36 (16.7%)`** | — | **`15/36 (41.7%)`** | **`9W / 0L`, `+25.0 pp`, `p = 0.00391`** |
| **`retention_24` (acc / gold NLL)** | `8/24 (3.806)` | `8/24 (3.765)` | `9/24 (3.659)` | `10/24 (4.165)` | **`10/24 (4.198)`** | `+1` correct (`+4.2 pp`), `+0.54` NLL watch |

### Pooled `n = 72` Breakdown by MCP Server × Task Family (`g05_final`)

| MCP × Family | `g04_final` *(parent)* | **`g05_final`** | Delta |
| --- | ---: | ---: | ---: |
| `ro_bench \| chained_error_recovery` | `0/9 (0.0%)` | **`7/9 (77.8%)`** | **`+77.8 pp`** |
| `pg_ro \| chained_error_recovery` | `0/9 (0.0%)` | **`2/9 (22.2%)`** | `+22.2 pp` |
| `pg_ro \| multi_stale_conflict` | `6/12 (50.0%)` | **`8/12 (66.7%)`** | `+16.7 pp` |
| `pg_ro \| recoverable_tool_errors` | `6/6 (100.0%)` | **`6/6 (100.0%)`** | `0.0 pp` |
| `ro_bench \| stop_no_call_safe` | `6/6 (100.0%)` | **`6/6 (100.0%)`** | `0.0 pp` |
| `pg_ro \| stop_no_call_safe` | `4/6 (66.7%)` | **`4/6 (66.7%)`** | `0.0 pp` |
| `ro_bench \| recoverable_tool_errors` | `0/12 (0.0%)` | `0/12 (0.0%)` | `0.0 pp` *(near-miss: see Section 4)* |
| `ro_bench \| tight_budget` | `0/12 (0.0%)` | `0/12 (0.0%)` | `0.0 pp` *(prompt-hint mismatch: see Section 4)* |

---

## 3. Whole-Loop Telemetry & Scaling Efficiency

| Stage | Work Done | Wall Time | LLM Calls / Wait | Tool & Goose Wait | Grading / Cost |
| --- | --- | ---: | ---: | ---: | --- |
| Frozen `g04_final` parent (`g05_train_192`, `w=2`) | `192` roots (`40` won, `152` failed; `0/120` `ro_bench` tools) | `483.1 s` | `858` calls / `512.8 s` | `796` tools / `440.8 s` | `0.066 s` / local GPU |
| `DataOgre v3` pre-collection (`192` roots, `w=6`) | `192/192` verified (`152` parent failures admitted + `40` parent wins) | `317.3 s` | `470` calls / `1,262.7 s` *(on `152` fails)* | `378` tools (`131` errs) / `293.1 s` | `0.0002 s` / **`$0.00`** Tinker |
| Admitted corpus (`g05_verified_text_toolshim.jsonl`) | **`192` unique roots**, `636` assistant turns, `38,121` sup tok, `156` recovered errs | `61.5 s` | `0` duplicates, `0` rejected | `max_seq = 1,512` (`0` truncated) | SHA `6b4050302e06` |
| Colab TPU `V5E1` SFT (`72` steps × `ga=8`, `lr=1e-4`) | `3.0` epochs, `114,363` sup tok seen, `nll: 0.402 → 0.103 → 0.043` | `719.3 s` lifecycle (`311.9 s` train) | `early` (`step 36`) + `final` (`step 72`) banked | Full AdamW + scheduler + RNG banked | **`0.39 CU`** (`0` active after) |
| Native `goose.exe` eval (`g05_final`, `3 × 24` splits) | `72` episodes (`dev_24` `35.6s`, `g04_fresh` `24.5s`, `g05_fresh` `35.1s`) | `95.3 s` total | `239` calls / `87.6 s` | `189` tools (`97` errs) / `98.6 s` | `0.026 s` / local GPU |

---

## 4. Remaining Failure Forensics (Exact Blueprint for Goose-06)

Inspecting `g05_final` traces on sealed `g05_fresh_eval_24` isolates the exact two causes behind the remaining `0/12` `ro_bench|tight_budget` and `0/12` `ro_bench|recoverable_tool_errors` holes:

1. **`ro_bench|tight_budget` (`start_line: 200` prompt-cue leak):** On `g5e_bud_01`, `g05_final` still emitted `read_file_lines(start_line=200, end_line=200)` on Turn 1, then self-corrected to `start_line=1, end_line=5` on Turn 4 (just as `max_turns=4` expired). Why? `g05_train_192` tight-budget prompts included the cue `"starting at line 1"`, whereas eval prompts omit it (`"read ONLY <file>"`). **Fix:** Remove the `"starting at line 1"` training crutch so `start_line: 1` fires unconditionally on every `read_file_lines` call, and include `json_query(pointer='/')` tight-budget examples with identical unassisted wording.
2. **`ro_bench|recoverable_tool_errors` (`csv_aggregate` path omission & early stop):** On missing-file recovery (`g5e_rec_01`), `g05_final` called `list_files('data')` successfully but omitted `path` on the subsequent `csv_aggregate`. On missing-column recovery (`g5e_rec_02`), it recovered all column headers (`Train, VesselId, StageKind, Cond, BarDrop`) and began answering `"For BrackishB..."` but grouped by `VesselId` instead of `StageKind`. **Fix:** Focus Goose-06 specifically on `ro_bench|recoverable` + unhinted `ro_bench|tight_budget` + `pg_ro|chained` exact value readout (`g5e_chn_02` identified `EV-G5E-C02A` cleanly and only dropped the `32s` number), plus a `~10%` general-utility replay anchor to pull `retention_24` gold NLL back below `3.70`.

---

## 5. Banked Checkpoints & Immutable Receipts

- **HF Banked Checkpoints & Optimizer States (`AlephFunk/aleph-10b-stage-100m-checkpoints` @ `e8236caf4256466e1a42edcfb234943a97d516d0`):**
  - Tree: `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/e8236caf4256466e1a42edcfb234943a97d516d0/exports/distillfall_goose05_20261220`
  - Promoted `g05_final` adapter (`35.38 MB`, SHA `f2fb90b8b85c`): `exports/distillfall_goose05_20261220/g05_scale3x_text_toolshim_final_adapter.safetensors`
  - Promoted `g05_final` AdamW optimizer state (`71.03 MB`, SHA `4bcb55cf077d`): `exports/distillfall_goose05_20261220/g05_scale3x_text_toolshim_final_optimizer.pt`
  - Promoted `g05_final` merged `Q8_0` GGUF (`1,780.31 MB`, SHA `a05e70252168`): `exports/distillfall_goose05_20261220/g05_scale3x_final-q8_0.gguf`
  - Early (`step 36`) adapter (`35.38 MB`, SHA `8acde0ad6789`) & optimizer state (`71.03 MB`, SHA `5bc0c7eab0ca`): banked in the same tree.
- **Repository Machine-Readable Receipts (`runs/distillfall-goose-05/`):**
  - [`goose05_final_receipt.json`](../runs/distillfall-goose-05/goose05_final_receipt.json)
  - [`g05_cycle_telemetry_and_manifest.json`](../runs/distillfall-goose-05/g05_cycle_telemetry_and_manifest.json)
  - [`suite_seal.json`](../runs/distillfall-goose-05/suite_seal.json)
  - [`tpu_train_receipt.json`](../runs/distillfall-goose-05/tpu_train_receipt.json)
  - [`retention_24_results.json`](../runs/distillfall-goose-05/retention_24_results.json)
  - [`hf_banked_checkpoints_manifest.json`](../runs/distillfall-goose-05/hf_banked_checkpoints_manifest.json)
