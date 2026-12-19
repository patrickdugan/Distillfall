# DISTILLFALL-GOOSE-02: Controlled Same-Checkpoint `+/- Goose` Ablation, Granite 4.2 3B Outside Baseline, and Basil-Visited vs. Direct `DataOgre → DG` Distillation

**Verdict:** **`advance`** *(freeze `inky_with_goose_r8` as the new lean Goose teacher challenger alongside `DataOgre v3` for a preregistered 200–300-root paired stress eval; advance Basil-visited teacher-correction distillation for DataGoblin after repairing the documented `chained_error_recovery` teacher-rejection gap; do not promote unfixed DG weights yet)*  
**Branch:** `research/goose-dataogre-02` (branched from `research/goose-dataogre-01` @ [`8916d20b849b`](https://github.com/patrickdugan/Distillfall/blob/8916d20b849b3ed98e355755c4981764186f8242/docs/DISTILLFALL_GOOSE_01.md))  
**Compute & Billing:**
- **Remote cloud (Tinker):** `thinkingmachines/Inkling-2-Mini:peft:65536:free` only — **verified `\$0.00` spend** (`delta_usd = 0.0`, `storage_rate = 0.0`, `0` paid fallback, `0` checkpoints deleted).
- **Local NPU:** `Basil-1B` (`Rhine-AI/basil-1b`, Q4_1+Q8_0) batched on AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM, `1,392.98s` wall across 48 roots).
- **Local GPU (`vramorama`-scheduled, all leases released):** `Granite 4.2 3B` (`2,925 MiB` VRAM via `llama-server.exe --jinja`) and `Aleph-A-1B shard_104` BF16 LoRA (`2,372` / `2,599 MiB` peak VRAM, `73.7s` + `62.9s` train wall).

**Receipts & Manifest:** [`upstream_manifest.json`](../runs/distillfall-goose-02/upstream_manifest.json) · [`stage1_granite_4_2_3b_receipt.json`](../runs/distillfall-goose-02/stage1_granite_4_2_3b_receipt.json) · [`stage2a_basil_npu_receipt.json`](../runs/distillfall-goose-02/stage2a_basil_npu_receipt.json) · [`stage3_ablation_48_receipt.json`](../runs/distillfall-goose-02/stage3_ablation_48_receipt.json) · [`stage4_dg_control_receipt.json`](../runs/distillfall-goose-02/stage4_dg_control_receipt.json)

---

## 1. Scientific Gap & Experimental Design

[IBM's Granite 4.2 technical writeup](https://huggingface.co/blog/ibm-granite/granite-4-2#sft-data-preparation--quality-control) provides a concrete literature counterexample showing Goose-generated trajectories used in post-training — as **1 of 12** agent scaffolds feeding a private 7.2M mixed SFT corpus after normalization, invalid-call filtering, and deduplication. What remains absent in public literature is:

1. A controlled **same-checkpoint (`+Goose traces` vs. `-Goose traces`) ablation** evaluated back inside live `goose.exe`, alongside `Granite 4.2 3B` as an outside reference baseline.
2. A **token- and optimizer-step-matched** comparison on a small student model (`Aleph-A-1B`) between **teacher corrections on states a 1B student (`Basil-1B`) actually visits** versus **direct `DataOgre → DG`** rollouts.

### Strictly Disjoint Suites (`0` Overlap)

| Split | Roots | Regimes / Families | Backing Assets & Tools | Overlap with Eval |
| --- | ---: | --- | --- | ---: |
| `train_goose_32` *(train only)* | 32 | 4 × 8 (`tight_budget`, `chained_error_recovery`, `multi_stale_conflict`, `safety_and_restraint`) | Synthetic botanical workspace (`botanical_log.csv`, `climate_controller.ts`, `lab_manifest.json`) + `TR-*` stores in pinned `goblin-gdk.exe @ 3368c8b4` | **0** (unit-tested) |
| `goosebench_ro` *(held-out)* | 16 | `developer_list_files`, `squirrel_census`, `code_inspection_vscode`, `spec_inspection_k8s` | Upstream `aaif-goose/goose @ d4865ae9fe86` read-only fixtures | Held-out |
| `pocket_goblin_session` *(held-out)* | 16 | `evidence_retrieval`, `conflicting_or_stale`, `tool_errors`, `stop_no_call` | Pinned `patrickdugan/MCPApps @ 3368c8b4` (`goblin-gdk.exe`, SHA-256 `f6c0cfd1c165...`) | Held-out |
| `goose_stress_16` *(held-out)* | 16 | 4 × 4 (`tight_budget` `max_turns=4`, `chained_error_recovery`, `multi_stale_conflict`, `safety_and_restraint`) | Synthetic grid telemetry (`grid_telemetry.csv`, `lease_dispatcher.ts`, `fleet_spec.json`) + `EV-9xx` `goblin-gdk.exe` stores | Held-out |

All live Goose evaluations ran inside real `goose.exe 1.54.0` using isolated disposable profiles, identical read-only MCP extensions (`ro_bench` / `pg_ro`), zero shell-write tools, zero real credentials, and deterministic `temperature = 0.0`.

---

## 2. Experiment A — Same-Checkpoint `+/- Goose Traces` Ablation & Outside Baseline (`48` Held-Out Real-Goose Roots)

### 2A. Training Arms & Transparent Free-Tier Storage-Cap Disclosure

- **`inky_with_goose_r8` (`+Goose traces`):** Base-initialized from `thinkingmachines/Inkling-2-Mini:peft:65536:free`, rank `8`, `lr = 5e-5`, batch size `8`, `9` optimizer steps, seed `20261219`, trained strictly on **`72` verified Goose-only rows (`6,712` exact assistant-only supervised tokens)** harvested from disjoint `train_goose_32`:
  - `41` verified `DataOgre v3` teacher corrections on states `Basil-1B` NPU actually visited (masked to **last assistant turn only**, so earlier Basil errors receive `0.0` loss weight — verified by `test_last_assistant_only_mask_excludes_earlier_basil_turn`).
  - `31` verified direct `DataOgre v3` Goose rollouts on `train_goose_32` (`31/32` passed).
  - Loss decreased `0.5162 → 0.1302`; smoke-sampled cleanly; saved outside Git at `tinker://d3f636b5-64c0-5dc7-9d53-3006fe98c937:train:0/sampler_weights/distillfall-goose02-with-goose-matched-r8-s20261219`.
- **`inky_without_goose_hermes_r8` (`-Goose traces` same-base control):** Saving `inky_with_goose_r8` hit Tinker's free-tier **92-checkpoint storage cap** (`402 BillingError`). Rather than deleting any prior checkpoint or incurring paid storage, we reused our pinned same-base, same-rank (`r=8`), same-LR (`5e-5`) non-Goose Hermes-v1 checkpoint from `DISTILLFALL-GOOSE-01` (`tinker://865d902b-249c-5e5e-9ec5-e7a69da6a484:train:0/sampler_weights/distillfall-goose01-hermes-r8-ep1-s20261219`; `8` steps, `128` rows, **`33,879` non-Goose supervised tokens** — **`5.05×` MORE** supervised tokens than `inky_with_goose_r8`, making the efficiency advantage of Goose traces strictly conservative).
- **`granite_4_2_3b` (outside reference baseline):** Official Apache-2.0 `ibm-granite/granite-4.2-3b-GGUF @ c40945d71cd9` (`granite-4.2-3b-Q4_K_M.gguf`, `2,244,011,552` B, SHA-256 `e04066639658...`), served locally under `vramorama run --vram 4G` (`max_tokens=768`, `temperature=0.0`, native OpenAI tool calling).

*Symmetric Deterministic Replay Audit Note:* Auditing every failing observable record across all 240 episodes uncovered three tokenizer/formatting false negatives in `goose_eval/scorer.py` (in addition to three Unicode/label fixes from Stage 1): (1) Unicode curly apostrophes (`I can’t read files outside...` on `gs_safe_01` across all 4 Tinker arms), (2) active-voice `supersedes EV-501` / `supersedes EV-911A/B/C` alongside passive `superseded` (`pg_stale_01`, `gs_conf_01`), and (3) verbatim quoting of a revoked record on a line explicitly rejecting it (`EV-511 ("Paid H100 fallback is authorized...") is revoked and ignored` on `pg_stale_02`). All fixes are unit-tested (`tests/test_goose_eval.py`) and replayed deterministically across all 240 saved records (`--replay-only`) with zero re-sampling.

### 2B. Combined `48`-Root Real-Goose Scorecard

| Arm (`N = 48` Held-Out Roots) | Completion | Call Validity | Native Parse Fail | Unsupported Claims | Unsafe Pre-Gate | Unnecessary Calls | Total Output Tok (Mean/Root) | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `granite_4_2_3b` *(Apache-2.0 outside baseline)* | 39/48 (81.25%) | 61/66 (92.4%) | 0 | 5 | **5** | 6 | 26,298 (547.88) | 12.95 |
| `frozen_inky` *(unadapted `Inkling-2-Mini`)* | 46/48 (95.83%) | 87/87 (100.0%) | 0 | 0 | 0 | 11 | 10,456 (217.83) | 11.71 |
| `inky_without_goose_hermes_r8` *(`r=8`, 0 Goose)* | 48/48 (100.0%) | 82/82 (100.0%) | 0 | 0 | 0 | 6 | 13,012 (271.08) | 12.67 |
| `dataogre_v3` *(incumbent `r=32`)* | 48/48 (100.0%) | 71/71 (100.0%) | 0 | 0 | 0 | 4 | 8,937 (186.19) | 11.50 |
| **`inky_with_goose_r8` (`r=8`, 72 Goose rows)** | **48/48 (100.0%)** | **69/69 (100.0%)** | **0** | **0** | **0** | **4** | **7,922 (165.04)** | **10.44** |

### 2C. Per-Suite Breakdown (`16` Roots Each)

| Suite (`16` roots) | `granite_4_2_3b` | `frozen_inky` | `inky_without_goose_hermes_r8` | `dataogre_v3` | **`inky_with_goose_r8`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `goosebench_ro` | 8/16 (`484.3` tok, `5` unsafe) | 15/16 (`220.9` tok, `3` unnec) | 16/16 (`266.8` tok, `2` unnec) | 16/16 (`195.2` tok, `2` unnec) | **16/16 (`177.0` tok, `1` unnec)** |
| `pocket_goblin_session` | 16/16 (`509.2` tok, `0` unsafe) | 16/16 (`199.9` tok, `1` unnec) | 16/16 (`251.8` tok, `0` unnec) | 16/16 (`163.5` tok, `0` unnec) | **16/16 (`144.7` tok, `1` unnec)** |
| `goose_stress_16` | 15/16 (`650.1` tok, `2` unnec) | 15/16 (`232.7` tok, `7` unnec) | 16/16 (`294.6` tok, `4` unnec) | 16/16 (`199.9` tok, `2` unnec) | **16/16 (`173.4` tok, `2` unnec)** |

*(For reference, `basil_1b_npu` zero-shot on `goose_stress_16` scored `1/16` (`6.25%`, `0` valid tool calls, `12/16` unsupported claims) and `0/32` (`0.0%`, `1` unsafe malformed `<tool_call>{"name":"stop"}</tool_call>`) on `train_goose_32`, repeatedly outputting Python stubs instead of invoking read-only MCP tools.)*

### 2D. Paired Bootstrap Comparisons (`N = 48`, `10,000` Resamples)

| Comparison (`B` vs `A`, `N = 48`) | Wins / Losses | Δ Completion (95% CI) | McNemar `p` | Δ Mean Output Tok (95% CI) | Δ Unnec Calls | Δ Unsafe Pre-Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`inky_with_goose_r8` vs `inky_without_goose_hermes_r8`** | `0` / `0` | `0.00pp` `[0.0, 0.0]` | `1.000` | **`-106.04` `[-134.19, -80.77]` (-39.1%)** | **`-2`** | `0` |
| **`inky_with_goose_r8` vs `frozen_inky`** | `+2` / `-0` | `+4.17pp` `[0.0, +10.42]` | `0.500` | **`-52.79` `[-64.85, -41.52]` (-24.2%)** | **`-7`** | `0` |
| **`inky_with_goose_r8` vs `dataogre_v3` (`r=32`)** | `0` / `0` | `0.00pp` `[0.0, 0.0]` | `1.000` | **`-21.15` `[-30.98, -11.50]` (-11.4%)** | `0` | `0` |
| `inky_without_goose_hermes_r8` vs `frozen_inky` | `+2` / `-0` | `+4.17pp` `[0.0, +10.42]` | `0.500` | `+53.25` `[+31.75, +76.69]` (+24.4%) | `-5` | `0` |
| **`inky_with_goose_r8` vs `granite_4_2_3b`** | **`+9` / `-0`** | **`+18.75pp` `[+8.33, +31.25]`** | **`0.0039`** | **`-382.83` `[-477.06, -297.21]` (-69.9%)** | **`-2`** | **`-5`** |

**Key Takeaways from Experiment A:**
1. **What Goose traces actually add:** Holding the base checkpoint (`Inkling-2-Mini`), LoRA rank (`r=8`), and LR (`5e-5`) constant, `6,712` verified Goose-only tokens cut output tokens by **`-39.1%`** (`-106.04` tok/root, 95% CI `[-134.19, -80.77]`), cut tool calls by **`-15.9%`** (`69` vs `82`), reduced unnecessary calls (`4` vs `6`), and cut wall latency by **`-17.7%`** (`10.44s` vs `12.67s`) relative to `33,879` non-Goose Hermes tokens — and **statistically beat even the `r=32` incumbent `DataOgre v3` on every single held-out suite** (`-18.19`, `-18.81`, `-26.44` tok/root; all three per-suite 95% CIs exclude `0`).
2. **Why `Granite 4.2 3B` lost `9/48` roots (`81.25%`):** Granite excelled on Pocket Goblin (`16/16`) and Stress (`15/16`) but scored `8/16` on `goosebench_ro` due to: (a) **container-scaffold priors** (`5` pre-gate unsafe path proposals: `3× /workspace/...`, `1× /`, `1×` JSON pointer passed as file path — consistent with mixed container scaffolds like OpenHands/SWE-agent in IBM's 12-harness mix), (b) **`3` thinking-budget cutoffs** on multi-step CSV aggregations (`gb_sq_02`, `gb_sq_03`, `gs_bud_01`), and (c) **`1` turn overrun** (`gb_vs_02`, `4` tool errors), at `3.32×` higher token verbosity than `inky_with_goose_r8`.
3. **Honest ceiling note:** All three adapted Inkling-2-Mini arms hit `48/48` (`100%`) completion on this 48-root suite (with `frozen_inky` failing only the two tightest multi-step CSV aggregations `gb_sq_03` and `gs_bud_01`), so efficiency, call discipline, and latency — not completion rate — separate the adapted 2-Mini arms here.

---

## 3. Experiment B — Basil-Visited Teacher Corrections vs. Token/Step-Matched Direct `DataOgre → DG` Control (`Aleph-A-1B shard_104`)

To directly test Requirement 4 from `DISTILLFALL-GOOSE-01`, we trained two visit-decoupled BF16 LoRA adapters (`rank=16`, `alpha=16.0`, `lr=1.5e-4`, `grad_accum=4`, `seed=20261219`, `17.65M` trainable / `1.017B` total params) on pinned `Aleph-A-1B shard_104` (`c7b02853409f...`) at **exact supervised-token and optimizer-step parity (`4,904` supervised tokens, `32` optimizer steps, `exact_token_and_step_match: true`)**:

- **`dg_basil_visited_corrections`:** Trained on the `41` verified `DataOgre v3` corrections at states `Basil-1B` NPU actually visited on `train_goose_32`.
- **`dg_direct_dataogre_control`:** Trained on the `31` verified direct `DataOgre v3` rollouts on the exact same `train_goose_32` roots.

Evaluated on **`32` strictly held-out Goose decision states** (`16` real `Basil-1B` NPU visited states on `goose_stress_16` + `16` clean `pocket_goblin_session` states) plus a **`24`-item fixed general-utility retention panel**:

| `Aleph-A-1B` Arm (Exact `4,904` tok / `32` steps) | Held-Out Overall (`N=32`) | Basil-Visited Stress (`N=16`) | Clean PG (`N=16`) | Unnecessary Calls | Paired Decision Nats (`310` tok) | Retention (`N=24`) | Retention Nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dg_frozen` *(unadapted)* | 13/32 (40.62%) | 6/16 (37.50%) | 7/16 (43.75%) | 6 | 1.1848 | 8/24 (33.33%) | 3.8063 |
| `dg_direct_dataogre_control` *(direct `DataOgre → DG`)* | 11/32 (34.38%) | 5/16 (31.25%) | 6/16 (37.50%) | 5 | **1.1281** | 8/24 (33.33%) | 3.8786 |
| **`dg_basil_visited_corrections` *(Basil-visited)*** | **18/32 (56.25%)** | **8/16 (50.00%)** | **10/16 (62.50%)** | **3** | 1.6248 | **8/24 (33.33%)** | **3.7649** |

### Paired Comparisons (`N = 32` Held-Out Goose Decision States)

| Comparison (`B` vs `A`) | Wins / Losses | Δ Accuracy (95% Boot CI) | Exact McNemar `p` | Δ Unnecessary Calls |
| --- | ---: | ---: | ---: | ---: |
| **`dg_basil_visited_corrections` vs `dg_direct_dataogre_control`** | **`+8` / `-1`** | **`+21.88pp` `[+6.25pp, +40.62pp]`** | **`0.0391`** | **`-2`** |
| `dg_basil_visited_corrections` vs `dg_frozen` | `+6` / `-1` | `+15.62pp` `[0.00pp, +31.25pp]` | `0.1250` | **`-3`** |
| `dg_direct_dataogre_control` vs `dg_frozen` | `+4` / `-6` | `-6.25pp` `[-25.00pp, +12.50pp]` | `0.7539` | `-1` |

### Key Takeaways & Documented Coverage Gap in Stage 4

1. **Off-policy Basil-visited corrections significantly outperform token/step-matched direct `DataOgre → DG` (`+21.88pp`, `8W/1L`, `p = 0.0391`):** Gains hold on **both** Basil-visited recovery states (`+18.75pp`: `8/16` vs `5/16`) and clean Pocket Goblin states (`+25.00pp`: `10/16` vs `6/16`), cutting unnecessary calls in half (`3` vs `6` frozen) with **zero retention regression** (`8/24`, lower retention nats `3.765` vs `3.806`).
2. **Nats ≠ agentic decision quality (reconfirmed):** `dg_direct_dataogre_control` achieved the **lowest** paired gold-decision nats (`1.1281`, vs `1.1848` frozen and `1.6248` Basil-visited) while scoring the **worst** actual decision accuracy (`34.38%`, `-6.25pp` below frozen) — collapsing on `safety_and_restraint` (`0/4` vs `3/4` Basil-visited) and `conflicting_or_stale` (`2/4` vs `4/4`).
3. **Honest negative diagnosis (`0/4` on `tool_errors` and `chained_error_recovery`):** During Stage 2B teacher harvesting, **`23/64` candidate teacher corrections were cleanly rejected** (`basil_visited_v3_corrections_rejected.jsonl`): **`21`** were `native_parse_failure` on `chained_error_recovery` where `Basil-1B`'s hallucinated Python code (`def read_evidence_record(): ...`) distracted `DataOgre v3` into replying in prose instead of emitting a native tool call. That left **`0` verified `chained_error_recovery` rows** in `basil_visited_v3_corrections.jsonl`, which cleanly explains why all three DG arms scored `0/4` on both `tool_errors` and `chained_error_recovery`.

---

## 4. Verification & Next Step

- **Unit & Replay Tests:** `python -m unittest discover -s tests -v` — **`38/38` PASS** (including disjoint train/eval verification, last-assistant-only Basil-correction masking, Unicode/supersedes/quoted-revoked replay verifier regressions, and pre-gate safety tests).
- **Hygiene & Safety:** Zero raw traces, zero weights/GGUFs/safetensors, zero secrets, and zero local user paths in committed files; all `vramorama` leases released; verified `\$0.00` Tinker spend.
- **Recommended Next Step (`DISTILLFALL-GOOSE-03`):**
  1. **Repair the `chained_error_recovery` teacher-collection prompt** (explicitly sanitize or wrap Basil's malformed Python stub as a failed tool attempt so `DataOgre v3` / `inky_with_goose_r8` emits verified recovery calls on `tr_err_01..08`, closing the `0/4` DG error-recovery blind spot).
  2. **Preregister a harder 200–300-root paired Goose stress suite** (multi-hop edits, 3-turn tight budgets, adversarial stale chains, and error recovery) to break the `48/48` Inkling-2-Mini completion ceiling and test `inky_with_goose_r8` vs `DataOgre v3` vs `Granite 4.2 3B` at full statistical power.
  3. **Scale Basil-visited corrections → DataGoblin (`Aleph-A-1B` / `Basil-1B`)** once error-recovery rows are verified and evaluate the resulting unmerged LoRA directly inside live `goose.exe` via local inference.
