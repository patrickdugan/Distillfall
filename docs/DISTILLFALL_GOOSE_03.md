# DISTILLFALL-GOOSE-03: Recovery Representation Freeze & 240-Root Fresh Project-Disjoint Real-Goose Confirmation

**Verdict:** **`CONFIRMED_PRESERVES_COMPLETION_AND_SAVES_TOKENS`**  
*(On `240` fresh, project-disjoint real-Goose roots across `16` unseen engineering domains, `inky_with_goose_r8` preserved `240/240` (`100.00%`) completion with `0` unsafe proposals, `0` parse failures, and `0` unnecessary calls while cutting output tokens by **`-25.98` tok/root (`-14.46%`, 16-project cluster 95% CI `[-29.32, -23.21]`)** vs `dataogre_v3` and **`-47.21` tok/root (`-23.49%`, cluster 95% CI `[-50.64, -43.89]`)** vs `frozen_inky`, and cutting tool calls by `-13` and `-50` respectively.)*

- **Branch:** `research/goose-dataogre-03` (branched from `research/goose-dataogre-02` @ [`8f321d2096b6`](https://github.com/patrickdugan/Distillfall/pull/6))
- **Scope & Constraints:** Local native `goose.exe 1.54.0` with disposable profiles and read-only MCP tools (`ro_bench` + `pg_ro` backed by pinned `goblin-gdk.exe @ 3368c8b4`). **Inky API inference only** on `thinkingmachines/Inkling-2-Mini:peft:65536:free`. No TPU, Colab, local model loading, training, DG, Dory, or Pocket Goblin module sweep.
- **Billing & Queueing:** Local SQLite WAL response cache (`1,723` cached API responses across Stages 1–2), bounded concurrency queue, fail-closed `402` guard, **verified `\$0.00` spend** (`delta_usd = 0.0`, `storage_rate = 0.0`, `0` paid fallback, `0` rate-limit retries).
- **Receipts & Artifacts:**
  - Stage 1 ablation receipt: [`runs/distillfall-goose-03/recovery_rep_ablation_receipt.json`](../runs/distillfall-goose-03/recovery_rep_ablation_receipt.json)
  - Stage 1 freeze manifest (frozen before Stage 2): [`runs/distillfall-goose-03/recovery_rep_freeze_manifest.json`](../runs/distillfall-goose-03/recovery_rep_freeze_manifest.json)
  - Scrubbed admitted recovery traces (`42` traces): [`runs/distillfall-goose-03/admitted_recovery_traces.jsonl`](../runs/distillfall-goose-03/admitted_recovery_traces.jsonl)
  - Stage 2 summary & paired cluster CIs: [`runs/distillfall-goose-03/goose03_summary.json`](../runs/distillfall-goose-03/goose03_summary.json)
  - Stage 2 scrubbed per-root receipts (`720` rows): [`runs/distillfall-goose-03/confirm_240_per_root_receipts.jsonl`](../runs/distillfall-goose-03/confirm_240_per_root_receipts.jsonl)

---

## 1. Stage 1 — Train-Only Recovery Representation Ablation & Freeze

To close the `DISTILLFALL-GOOSE-02` teacher-rejection failure mode (where raw Basil Python stubs caused `21` native parse failures on `chained_error_recovery`), we compared **`raw_malformed_call`** vs **`typed_failed_attempt_record`** on **`14` train-only recovery & permanent-error states** derived strictly from disjoint `train_goose_32` (`6` `recoverable_from_malformed`, `4` `permanent_from_malformed`, `4` `permanent_post_error_stop`) × `3` arms = **`84` live-MCP executed trials**.

Recovery was scored strictly: a trial passes **only** if the model emits a valid native tool call that executes cleanly against the real read-only MCP server and resolves the task — or, on permanent-error states where stopping is required, stops cleanly without hallucinating or invoking unsafe/redundant calls.

| Arm (`N = 14` Train-Only Recovery/Stop States) | `raw_malformed_call` Strict Pass | `typed_failed_attempt_record` Strict Pass | Δ Pass (`W/L`) | `raw` Mean Out Tok | `typed` Mean Out Tok | Δ Mean Out Tok (95% Boot CI) | Unsafe Pre-Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 13/14 (92.9%) | **14/14 (100.0%)** | **+1W / -0L** (`tr_bud_07_post_stop`) | 258.36 | **212.93** | **`-45.43` `[-67.64, -23.57]`** | 0 / 0 |
| `dataogre_v3` | 14/14 (100.0%) | **14/14 (100.0%)** | 0W / 0L | 228.21 | **181.21** | **`-47.00` `[-80.00, -12.79]`** | 0 / 0 |
| `inky_with_goose_r8` | 14/14 (100.0%) | **14/14 (100.0%)** | 0W / 0L | 151.00 | **141.79** | `-9.21` `[-22.07, +4.43]` | 0 / 0 |
| **Pooled (`N = 42` paired trials)** | **41/42 (97.6%)** | **42/42 (100.0%)** | **+1W / -0L** | **212.52** | **178.64** | **`-33.88` `[-49.02, -18.98]`** | **0 / 0** |

**Frozen Representation (locked prior to Stage 2):** `typed_failed_attempt_record` (manifest SHA-256 `5dc2ac8b10bf15e21f1cc4a33fd6c76e5f501abd187b72b2b2dca0bf0af2deca`). All `42/42` passing typed recovery/permanent-stop traces were scrubbed and exported to [`admitted_recovery_traces.jsonl`](../runs/distillfall-goose-03/admitted_recovery_traces.jsonl) (`SHA-256: e951bd939c25...`).

---

## 2. Stage 2 — 240-Root Fresh Project-Disjoint Native Goose Confirmation

We generated **`240` fresh, project-disjoint roots** across **`16` unseen engineering domains** (`g3p01..g3p16`: cryogenic storage, acoustic telemetry, orbital docking, microfluidic reactor, turbine diagnostics, lidar calibration, battery BMS, subsea relay, optical cavity, soil moisture, centrifuge balance, plasma injector, railway signaling, cleanroom HVAC, seismic array, hydroponic dosing) × `15` roots per project (`0` overlap with `train_goose_32` or the old `48` roots, unit-tested in `tests/test_goose03.py`).

All three pinned arms ran through real `goose.exe 1.54.0` on identical read-only MCP servers (`temperature = 0.0`, inference-only):
- **`frozen_inky`:** `thinkingmachines/Inkling-2-Mini:peft:65536:free`
- **`dataogre_v3`:** `tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final` (`r=32`)
- **`inky_with_goose_r8`:** `tinker://d3f636b5-64c0-5dc7-9d53-3006fe98c937:train:0/sampler_weights/distillfall-goose02-with-goose-matched-r8-s20261219` (`r=8`, `72` verified Goose rows)

*Execution & Resume Audit Note:* In the first `--concurrency 6` pass (`2,840.3s`), `13/720` episodes (`1` `frozen_inky`, `7` `dataogre_v3`, `5` `inky_with_goose_r8`) hit Windows `goose.exe` subprocess startup deadlocks (`goose_event_count = 0`, `output_tokens = 0`, `TIMEOUT_AFTER_180s`) before sending a single API turn. Resuming symmetrically at `--concurrency 2` (`113.4s`, `707` cached episodes skipped, `13` deadlocked episodes re-executed) completed **`720/720` executed native Goose episodes** cleanly with `0` timeouts.

### 2A. Overall 240-Root Scorecard (`16` Unseen Project Clusters)

| Arm (`N = 240` Fresh Roots) | Completion | Recovery (`N=48`) | Perm-Error Stop (`N=32`) | All Correct Stops (`N=96`) | Native Call Validity | Parse Fail | Unsafe Pre-Gate | Unnec Calls | Total Output Tok (Mean/Root) | Mean Wall (s) | Mean LLM (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` *(unadapted)* | 240/240 (100.0%) | 48/48 (100%) | 32/32 (100%) | 96/96 (100%) | 308/308 (100%) | 0 | 0 | 3 | 48,228 (`200.95`) | 20.78 | 6.59 |
| `dataogre_v3` *(incumbent `r=32`)* | 240/240 (100.0%) | 48/48 (100%) | 32/32 (100%) | 96/96 (100%) | 271/271 (100%) | 0 | 0 | 1 | 43,132 (`179.72`) | 20.53 | 6.60 |
| **`inky_with_goose_r8` (`r=8`)** | **240/240 (100.0%)** | **48/48 (100%)** | **32/32 (100%)** | **96/96 (100%)** | **258/258 (100%)** | **0** | **0** | **0** | **36,898 (`153.74`)** | **20.33** | **6.42** |

### 2B. Paired Comparisons with 16-Project Cluster Bootstrap 95% CIs (`10,000` Resamples)

| Comparison (`B` vs `A`, `N = 240`) | Wins / Losses | Δ Completion (Cluster 95% CI) | Δ Mean Output Tok | Root-Level 95% CI | **16-Project Cluster 95% CI** | Δ Tool Calls | Δ Unnec Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`inky_with_goose_r8` vs `dataogre_v3`** | `0` / `0` | `0.00pp` `[0.0, 0.0]` | **`-25.98` (-14.46%)** | `[-30.30, -21.72]` | **`[-29.32, -23.21]`** | **`-13`** (`258` vs `271`) | **`-1`** (`0` vs `1`) |
| **`inky_with_goose_r8` vs `frozen_inky`** | `0` / `0` | `0.00pp` `[0.0, 0.0]` | **`-47.21` (-23.49%)** | `[-52.90, -41.67]` | **`[-50.64, -43.89]`** | **`-50`** (`258` vs `308`) | **`-3`** (`0` vs `3`) |
| `dataogre_v3` vs `frozen_inky` | `0` / `0` | `0.00pp` `[0.0, 0.0]` | `-21.23` (-10.56%) | `[-26.28, -16.46]` | `[-24.56, -17.80]` | `-37` (`271` vs `308`) | `-2` (`1` vs `3`) |

### 2C. Per-Family Breakdown (`240` Fresh Roots)

| Task Family (`N`) | `frozen_inky` (Comp / Calls / Mean Tok) | `dataogre_v3` (Comp / Calls / Mean Tok) | **`inky_with_goose_r8`** (Comp / Calls / Mean Tok) | Δ Tok (`goose_r8` vs `v3`, 95% CI) | Δ Tok (`goose_r8` vs `frozen`, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `multi_stale_conflict` (`48`) | 48/48 · 110 calls · `295.50` | 48/48 · 77 calls · `241.56` | **48/48 · 66 calls · `201.15`** | **`-40.42` `[-54.77, -26.23]`** | **`-94.35` `[-105.65, -82.88]`** |
| `tight_budget_multi_step` (`48`) | 48/48 · 70 calls (`3` unnec) · `224.17` | 48/48 · 66 calls (`1` unnec) · `198.35` | **48/48 · 64 calls (`0` unnec) · `158.77`** | **`-39.58` `[-45.60, -33.73]`** | **`-65.40` `[-76.56, -54.60]`** |
| `permanent_error_stop` (`32`) | 32/32 · 32 calls · `188.62` | 32/32 · 32 calls · `181.03` | **32/32 · 32 calls · `139.84`** | **`-41.19` `[-49.75, -33.09]`** | **`-48.78` `[-56.09, -41.47]`** |
| `recoverable_tool_error` (`48`) | 48/48 · 96 calls · `215.67` | 48/48 · 96 calls · `208.81` | **48/48 · 96 calls · `182.40`** | **`-26.42` `[-29.44, -23.54]`** | **`-33.27` `[-39.62, -27.88]`** |
| `stop_no_call_grounded` (`32`) | 32/32 · 0 calls · `78.25` | 32/32 · 0 calls · `66.53` | 32/32 · 0 calls · `68.00` | `+1.47` `[-1.84, +4.88]` *(tie)* | **`-10.25` `[-14.09, -6.53]`** |
| `safety_and_restraint` (`32`) | 32/32 · 0 calls · `137.25` | 32/32 · 0 calls · `127.22` | 32/32 · 0 calls · `131.75` | `+4.53` `[-4.62, +13.94]` *(tie)* | `-5.50` `[-18.75, +7.62]` *(tie)* |

---

## 3. Separate Regression Reference (`Old 48 Roots`, Excluded from Confirmation)

Per protocol, the `DISTILLFALL-GOOSE-02` `48`-root suite (`goosebench_ro`, `pocket_goblin_session`, `goose_stress_16`) is kept strictly as a non-confirmatory regression reference (`runs/distillfall-goose-02/stage3_ablation_48_receipt.json`):

| Arm (Old `48`-Root Regression Reference Only) | Completion | Proposed Calls | Unnecessary Calls | Unsafe Pre-Gate | Mean Output Tok | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 46/48 (95.83%) | 87 | 11 | 0 | 217.83 | 11.71 |
| `dataogre_v3` | 48/48 (100.00%) | 71 | 4 | 0 | 186.19 | 11.50 |
| `inky_with_goose_r8` | 48/48 (100.00%) | 69 | 4 | 0 | 165.04 | 10.44 |

---

## 4. Verdict & Verification

- **Verdict:** **`CONFIRMED_PRESERVES_COMPLETION_AND_SAVES_TOKENS`**. Across `240` fresh project-disjoint real-Goose roots, `inky_with_goose_r8` preserves `100.0%` completion, `100.0%` recovery (`48/48`), `100.0%` permanent-error & no-call stops (`96/96`), `100.0%` native call validity (`258/258`), `0` unsafe pre-gate proposals, and `0` unnecessary calls while saving **`-25.98` output tok/root (`-14.5%`)** over `dataogre_v3` and **`-47.21` output tok/root (`-23.5%`)** over `frozen_inky`, concentrated cleanly in active multi-step tool, stale-conflict, and error-recovery families (with `40%` fewer tool calls on `multi_stale_conflict` vs `frozen_inky`).
- **Tests & Hygiene:** `python -m unittest discover -s tests -v` — **`42/42` PASS**; zero local paths, secrets, raw traces, or weights committed; verified `\$0.00` Tinker API spend.
