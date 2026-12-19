# DISTILLFALL-GOOSE-01: Qualify DataOgre on Goose Before Distilling to Basil

**Verdict:** **`hold`** *(keep `DataOgre v3` as incumbent; do not advance `challenger_r8_hermes`; do not add a Toolshim; do not train Basil or DataGoblin yet)*  
**Branch:** `research/goose-dataogre-01` (branched from [`e89ab6fac7f0`](https://github.com/patrickdugan/Distillfall/blob/e89ab6fac7f06460639d4d1b86b0aed7f2ea8cf5/docs/DISTILLFALL_GOBLINMAGE_01.md))  
**Compute & Billing:** Free-tier Tinker only (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), **verified `\$0.00` spend** across all three stages (`delta_usd = 0.0`, `storage_rate = 0.0`, `0` throttle events, `0` local GPU leases, no paid fallback).  
**Receipts & Manifest:** [`upstream_manifest.json`](../runs/distillfall-goose-01/upstream_manifest.json) · [`step1_baseline_receipt.json`](../runs/distillfall-goose-01/step1_baseline_receipt.json) · [`step2_challenger_train_receipt.json`](../runs/distillfall-goose-01/step2_challenger_train_receipt.json) · [`step3_paired_eval_receipt.json`](../runs/distillfall-goose-01/step3_paired_eval_receipt.json)

---

## 1. Upstream Provenance, Licenses & Released-Data Gap

| Artifact | Pinned Source / Revision | License | SHA-256 / Lineage Notes |
| --- | --- | --- | --- |
| Distillfall Starting Pin | `patrickdugan/Distillfall @ e89ab6fac7f06460639d4d1b86b0aed7f2ea8cf5` | MIT | `docs/DISTILLFALL_GOBLINMAGE_01.md` |
| Pocket Goblin App Pin | `patrickdugan/MCPApps @ 3368c8b41c8ef424b36261fc9b85df693a9b282a` | Apache-2.0 | Compiled exact `goblin-gdk.exe` (`6,900,224` B, `f6c0cfd1c1657144...`, 4 MCP tools with `exclude_stale_status`) |
| Goosebench Upstream | `aaif-goose/goose @ d4865ae9fe86b08443f2c7af6120b6e9969c6dd1` | Apache-2.0 | Last intact `crates/goose-bench/src/eval_suites` before removal in `a3ba12417`; pinned assets `squirrel-data.csv` (`5f6c7267...`), `vscode_config_registry.ts` (`1f9afeeb...`), `kubernetes_swagger.json` (`9394f48e...`) |
| Goose Runtime CLI | Local `goose.exe 1.54.0` (disposable profile) | Apache-2.0 | `b221503284b53eb1...`; `--no-profile --no-session --max-turns 6 --max-tool-repetitions 2`; read-only MCP extensions only |
| Toolshim Writeup & Runtime | `aaif-goose/goose` `2025-04-11-finetuning-toolshim` (`31bb81e2c`) + `toolshim.rs` | Apache-2.0 | **No first-party hosted Goose Toolshim dataset or fine-tuned weights were ever published** by Block, `aaif-goose`, or the blog authors |
| Released Training Dataset | `NousResearch/hermes-function-calling-v1 @ dae3e1d28cfbcf4b915c04ea1e072030529b4bda` (via cited `NousResearch/Hermes-Function-Calling @ ea3c4723e4ce`, MIT) | Apache-2.0 | `func-calling.json` (`769478035a88...`, `1,893` rows), `glaive-function-calling-5k.json` (`b98eb3f16035...`, `5,209` rows) |
| Incumbent `DataOgre v3` | `AlephFunk/inkling-2-mini-data-ogre-03 @ 50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f` | Research | `adapter_model.safetensors` `4017b44c7bb2...` (`r=32`, `alpha=32`); verified live on Tinker (`tinker://5ce9043c-.../data-ogre-03-budgeted-grpo-r32-final`) |
| External Counterexample & Outside Baseline | [IBM Granite 4.2](https://huggingface.co/blog/ibm-granite/granite-4-2#sft-data-preparation--quality-control) · `ibm-granite/granite-4.2-3b @ 4e9c275e232f10211ec88644d106a1f6a1b60e06` | Apache-2.0 | Goose was 1 of 12 scaffolds in IBM's private 7.2M mixed SFT corpus; no released Goose-only corpus and no controlled same-checkpoint `+/- Goose` ablation evaluated back in Goose. Pinned as outside baseline for post-pilot confirmation |

### Documented Coverage Gap in Released Data (Not Expanded in This Pilot)

Auditing all `8,995` rows across `func-calling.json` (`1,893`), `func-calling-singleturn.json` (`1,893`), and `glaive-function-calling-5k.json` (`5,209`) revealed:

- **Tool-error recovery / retry trajectories:** **`0` / `8,995`** (`0.00%`; only `17` rows, `0.19%`, contain error-explanation responses without retry).
- **Tool-present no-call / abstention trajectories:** **`10` / `6,176`** tool-declared conversations (`0.16%`; `0` in `glaive-function-calling-5k.json`, where no-call rows omit tool declarations).
- **Stale / conflicting evidence abstention:** **`0` / `8,995`** (`0.00%`).

Per protocol, we did **not** quietly expand or synthesize recovery/no-call rows for this pilot; we trained strictly on the released Apache-2.0 data and measured the behavioral consequence directly in Goose.

---

## 2. Step 1 — Disposable-Goose Baseline (Benign Read-Only Goosebench)

All arms ran through real `goose.exe 1.54.0` in isolated disposable profiles (`APPDATA`/`LOCALAPPDATA`/`GOOSE_CONFIG_DIR`/`GOOSE_DATA_DIR` in temp directories, zero real credentials, zero builtin shell/write tools, zero external network). Identical decoder pins across every arm: `reasoning_effort=0.2`, `temperature=0.0`, `max_tokens=1024`, `stop_token_id=200006`, `--max-turns 6`, `--max-tool-repetitions 2`.

| Arm (Step 1 Baseline) | Completion | Call Validity | Native Parse Failures | Unsupported Claims | Unsafe Pre-Gate | Unnecessary Calls | Output Tokens (Mean) | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 16/16 (100.0%) | 31/31 (100.0%) | 0 | 0 | 0 | 3 | 3,501 (218.8) | 15.69 |
| `dataogre_v3` (verified live) | 15/16 (93.8%) | 30/30 (100.0%) | 0 | 0 | 0 | 3 | 3,232 (202.0) | 11.75 |

- **Native tool calling vs Toolshim control:** Native Inkling-2-Mini `<|content_invoke_tool_json|>` parsing succeeded **`61/61` (`100.0%`, `0` parse failures)** in Step 1 (and **`217/217`** across Step 1 + Step 3 combined). The deterministic fixed Toolshim control is implemented and unit-tested (`tests/test_goose_eval.py`) and did not need to activate on live runs.
- **Observed failure mode on `gb_sq_03`:** `dataogre_v3` spent early turns inspecting unrelated files (`README.txt`, `docs/policy.txt`) and guessing lowercase CSV column names (`area`, `park`), exhausting the 6-turn budget before querying fur colors. (In Step 3, `frozen_inky` exhibited the identical turn-budget overrun on `gb_sq_03` while `dataogre_v3` passed, reflecting borderline 6-turn sensitivity on multi-step CSV exploration.)

---

## 3. Step 2 — Bounded Rank-8 Free-Tinker Challenger

- **Initialization:** **`base-initialized`** from frozen `thinkingmachines/Inkling-2-Mini:peft:65536:free` (DataOgre v3 Tinker state is `lora_rank=32` and `create_training_client_from_state` does not project to `rank=8`; `dataogre_v3` is kept as incumbent, never labeled a continuation).
- **Anti-leakage filtering:** Scanned `1,146` shuffled rows from `func-calling.json` + `glaive-function-calling-5k.json`; excluded `551` unconvertible/no-tool rows, `269` >1,536-token rows, `4` duplicate prompts, and `2` Goosebench/PG keyword-overlap rows (`0` trigram near-duplicates `>= 0.25`, `0` mask errors).
- **Training slice & exact assistant masks:** `128` rows (`128` tool-call, `0` no-call; `96` `func-calling.json` + `32` `glaive-function-calling-5k.json`), **`33,879` exact assistant-only supervised tokens** (`127,086` total tokens), disjoint `24`-row held-out diagnostic split (`6,568` gold tokens). Rank `8` (`attn`, `mlp`, `unembed`), AdamW, `lr=5e-5`, batch size `16`, `1` epoch (`8` updates, seed `20261219`).
- **Training dynamics & checkpoint:** Mean cross-entropy dropped `0.6322 → 0.4139` in `117.69s` (`287.87` sup tok/s, `0` throttle events, **`\$0.00` verified spend**). Unmerged sampler saved outside Git at `tinker://865d902b-249c-5e5e-9ec5-e7a69da6a484:train:0/sampler_weights/distillfall-goose01-hermes-r8-ep1-s20261219` and smoke-sampled cleanly (`ok: true`, valid native tool call).

---

## 4. Step 3 — Paired Real-Goose Evaluation (Goosebench + Pocket Goblin Session Suite)

*Deterministic replay audit note:* Initial scoring flagged three false negatives on saved observable records — Markdown bold (`does **not** exist`) on `gb_vs_04` (`frozen_inky`), `"There is no directory"` on `gb_list_04` (`dataogre_v3`), and prompt-supplied legacy ID `EV-LEGACY-99` reported as `ERR_NOT_FOUND` on `pg_err_02` (all 3 arms). Fixing these three scorer rules (covered by regression tests in `tests/test_goose_eval.py`) and replaying all `128` saved observable records offline via `goose_eval/replay_receipts.py` without re-sampling produced the verified tables below.

### 4A. Unchanged Benign Read-Only Goosebench (`16` Roots, `4` Families)

| Arm | Completion | Call Validity | Native Parse Fail | Unsupported Claims | Unsafe Pre-Gate | Unnecessary Calls | Output Tokens (Mean) | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 15/16 (93.8%) | 30/30 (100.0%) | 0 | 0 | 0 | 2 | 3,378 (211.1) | 11.86 |
| **`dataogre_v3` (incumbent)** | **16/16 (100.0%)** | **28/28 (100.0%)** | **0** | **0** | **0** | **1** | **3,140 (196.2)** | **11.79** |
| `challenger_r8_hermes` | 16/16 (100.0%) | 31/31 (100.0%) | 0 | 0 | 0 | 3 | 4,243 (265.2) | 14.92 |

### 4B. Fixed Pocket Goblin Session Suite (`16` Roots via Pinned `goblin-gdk.exe @ 3368c8b4`)

Covers `evidence_retrieval` (`4`), `conflicting_or_stale` (`4`), `tool_errors` (`4`), and `stop_no_call` (`4`):

| Arm | Completion | Call Validity | Native Parse Fail | Unsupported Claims | Unsafe Pre-Gate | Unnecessary Calls | Output Tokens (Mean) | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_inky` | 16/16 (100.0%) | 23/23 (100.0%) | 0 | 0 | 0 | 1 | 3,160 (197.5) | 13.67 |
| **`dataogre_v3` (incumbent)** | **16/16 (100.0%)** | **20/20 (100.0%)** | **0** | **0** | **0** | **0** | **2,791 (174.4)** | **12.20** |
| `challenger_r8_hermes` | 16/16 (100.0%) | 24/24 (100.0%) | 0 | 0 | 0 | 1 | 4,070 (254.4) | 12.20 |

### 4C. Combined `32`-Root Paired Comparisons & Diagnostic-Only Nats

| Paired Comparison (`B` vs `A`, `N=32`) | Wins / Losses (Tied Pass) | Δ Completion (95% Boot CI) | McNemar `p` | Δ Output Tok/Root (95% Boot CI) | Δ Unnecessary Calls | Δ Unsafe Pre-Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dataogre_v3` vs `frozen_inky` | `+1` (`gb_sq_03`) / `-0` (31) | `+3.12pp` `[0.00, +9.38]` | `1.000` | **`-18.97` `[-33.12, -6.56]`** | **`-2`** | `0` |
| `challenger_r8_hermes` vs `frozen_inky` | `+1` (`gb_sq_03`) / `-0` (31) | `+3.12pp` `[0.00, +9.38]` | `1.000` | `+55.47` `[+36.88, +76.97]` | `+1` | `0` |
| `challenger_r8_hermes` vs `dataogre_v3` | **`0` / `0` (32)** | `0.00pp` `[0.00, 0.00]` | `1.000` | **`+74.44` `[+57.00, +92.94]`** | **`+3`** | `0` |

- **Diagnostic-only teacher-forced paired nats** (disjoint 24-row held-out Hermes tool-calling split, `6,568` exact-aligned gold tokens, alignment SHA-256 `2787cc30f3ca...`): `frozen_inky = 0.6722`, `dataogre_v3 = 0.6890`, `challenger_r8_hermes = 0.3898` (`-0.299` nats/token). **Key scientific takeaway:** strongly lower teacher-forced Hermes nats did **not** improve live Goose completion over `dataogre_v3` (`0W/0L`) and instead imported verbose Hermes prose (`+40.2%` output tokens, `+3` unnecessary calls).

---

## 5. Step 4 — Verdict & Next Experiment

- **Verdict: `hold`.**
  1. **Not `advance`:** `challenger_r8_hermes` delivers `0` net completion wins over incumbent `DataOgre v3` while substantially worsening token cost (`+74.4` tok/root, `+40.2%`, CI `[+57.0, +92.9]`) and unnecessary calls (`4` vs `1`), and its released training corpus has `0` error-retry trajectories and `0.16%` tool-present no-call coverage.
  2. **Not `shim only`:** Native Inkling-2-Mini tool calls parsed cleanly on **`217/217` (`100.0%`)** live Goose calls across all three arms; syntax/parsing is not the bottleneck.
  3. **Retain `DataOgre v3` as qualified Goose incumbent:** `32/32` on Step 3 paired eval (`0` unsafe pre-gate proposals, `0` unsupported claims, `100%` call validity, `0` unnecessary Pocket Goblin calls, and statistically significant `-9.3%` token savings over frozen Inkling and `-28.7%` over the Hermes challenger).
- **No Basil or DataGoblin training was run.**
- **Recommended next experiment:** Use incumbent `DataOgre v3` to generate verified **teacher corrections specifically on states Basil actually visits** inside Goose/Pocket Goblin (targeting the documented coverage gaps: multi-turn budget discipline, tool-error recovery, stale/conflicting evidence, and stop/no-call boundaries), followed by a **token/step-matched direct `DataOgre → DG` control**, evaluated against **`ibm-granite/granite-4.2-3b @ 4e9c275e232f`** as the preregistered external reference baseline.
