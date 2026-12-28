# DISTILLFALL-EVAL-SUITE-01 — Curated Post-Training Evaluation Suite & Competency Roadmap

- **Registry SHA-256:** `4249ef9fd5b0257373a4a56b927975521254d2f9d5547c2be0ebf9f2d8784bbd` (`32` benchmarks: `27` basic A–F, `5` specialized G; `14` `external_known`, `18` `internal_novel`; **`0` LLM judges**)
- **Verified Sources:** `22` pinned HF/Git sources (`14` HF cards missing explicit license metadata; `1` redistribution-safe Apache-2.0)
- **Root Overlap & Leak Audit:** `evsuite01_x_df_omega_overlap=0`, `nl_custody_gate_overlap=0`, `dg_spec_8k_v3_sealed_leaks=0`, `eval_roots_converted_to_train=0`
- **Sealed Confirm Policy:** **UNOPENED / FAIL-CLOSED** (`python -m eval_suite.runner --tier confirm` exits `2`; `sealed_500_PRIVATE`, `confirm_v3_west`, `CB confirm_35`, `TB2` holdouts untouched)
- **Compute & Spend:** CPU-only + free authorized endpoints (`PrimeIntellect/INTELLECT-4-free`, `thinkingmachines/Inkling-2-Mini:peft:65536:free`), **`$0.00` paid compute, `0` RTX 5080 GPU seconds**
- **Interactive Air-Gap Dashboard:** [`dashboard.html`](dashboard.html)

> **Scope separation:** Basic competence (Pillars A–F) is reported separately from Specialized Pillars (G: Constellation/LMCB, AgonistBench, Compactification, Goose-03, DistillBench). Known external benchmarks are distinguished from novel internal panels in [`eval_registry.json`](eval_registry.json) and below.

## 1. Live Unified Dev Suite Receipts (`evsuite01`, 58 Deterministic Items)

| Model / Backend | Overall | Basic (A–F) | Spec (G) | A | B | C | D | E | F | G | Trunc | ParseErr | Wrong | False Acc | Abstain | Recovery | Rewrite | Swap | Total Tok | Avg Lat | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_control` (oracle_check) | 58/58 (100.0%) | 50/50 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 10/10 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 0/58 (0.0%) | 0/58 (0.0%) | 0/58 (0.0%) | 0/58 (0.0%) | 15/15 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 2/2 (100.0%) | 0 | 0 ms | `$0.00` |
| `noop_control` (noop_check) | 0/58 (0.0%) | 0/50 (0.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 0/10 (0.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 0/8 (0.0%) | 0/58 (0.0%) | 0/58 (0.0%) | 58/58 (100.0%) | 18/58 (31.0%) | 0/15 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 0/2 (0.0%) | 0 | 0 ms | `$0.00` |
| `PrimeIntellect/INTELLECT-4-free` (prime_intellect4_free) | 55/58 (94.8%) | 48/50 (96.0%) | 7/8 (87.5%) | 8/8 (100.0%) | 7/8 (87.5%) | 8/8 (100.0%) | 9/10 (90.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 7/8 (87.5%) | 2/58 (3.4%) | 0/58 (0.0%) | 1/58 (1.7%) | 0/58 (0.0%) | 13/15 (86.7%) | 4/4 (100.0%) | 4/4 (100.0%) | 2/2 (100.0%) | 13,949 | 1791 ms | `$0.00` |
| `thinkingmachines/Inkling-2-Mini:peft:65536:free` (tinker_inky_free) | 56/58 (96.6%) | 49/50 (98.0%) | 7/8 (87.5%) | 8/8 (100.0%) | 7/8 (87.5%) | 8/8 (100.0%) | 10/10 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) | 7/8 (87.5%) | 0/58 (0.0%) | 0/58 (0.0%) | 2/58 (3.4%) | 0/58 (0.0%) | 14/15 (93.3%) | 4/4 (100.0%) | 4/4 (100.0%) | 2/2 (100.0%) | 25,748 | 6195 ms | `$0.00` |

## 2. Corpus Coverage Matrix (Consumed vs Unconsumed Verified Supervision)

| Pillar | Consumed (`dg-spec-8k-v3`) | Unconsumed Staged* | Int4-free (dev) | Inky-free (dev) | Aleph Clean (prior) | Nanbeige MVP (prior) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **A** — Terminal & Recovery | `4,739,225` | `267,150` | 100.0% | 100.0% | 10/14 practice_dev_14 (71.4%); 0/5 tb2 (90.5% valid calls) | not yet run on terminal suite |
| **B** — Documents, Tables & Exact JSON | `5,371,496` | `0` | 87.5% | 87.5% | not yet run on doc/table JSON suite | not yet run |
| **C** — Knowledge, Retrieval & Abstention | `5,825,369` | `31,200` | 100.0% | 100.0% | not yet run on WikiSearch/MRMB suite | not yet run |
| **D** — Annotation, Pairwise Orders & Custody | `20,368,115` | `326,882` | 90.0% | 100.0% | 36/80 nl_custody (45.0%), 9/64 hs2_clear, 0/64 hs2_ties | not yet run on custody/pairwise |
| **E** — Practical Math & Accounting | `0` | `450,000` | 100.0% | 100.0% | 0 verified accounting rows trained | 0 verified accounting rows trained |
| **F** — Code & Retention | `21,627,568` | `904,680` | 100.0% | 100.0% | BLiMP 252/300, cd_bpb 0.68365, math 6/16, code 0/16, stop 4/32 | NB43-DG-RCO-01 cal_tf CE 1.512 -> 0.112 (exact_seq 0.0 -> 0.495) |
| **G** — Specialized Pillars (Separate from Basic) | `18,556,949` | `424,215` | 87.5% | 87.5% | specialized suite not yet run on Aleph | not yet run |

*Total consumed `dg-spec-8k-v3`: `76,488,722` sup tok; unconsumed verified staged: `2,404,127` sup tok. Excludes ~400M raw unverified R2/R3/R5 tokens and `aleph-posttrain-500m-v1` (`501.04M` general cold-start sup tok: 81.8% Tulu 3 + NuminaMath).*

## 3. Prioritized Deficit Table & Next Training Syllabus

| Priority | Pillar | Gap | Alloc% | Status | Fresh Train-Only Action |
| :---: | :---: | --- | ---: | --- | --- |
| P1 | `E` | Accounting Minor-Unit Double-Entry (0% student coverage) | `18%` | `READY_UNCONSUMED` | Ingest existing Apache-2.0 ACCOUNT-INKY-01 export (5,000 decisions + 1,395 verified traces) directly + pair with AST-safe exact minor-unit calculator tool calls; keep dev_500 & sealed_500 strictly untouched. |
| P2 | `D` | Pairwise True Ties & Swapped-Order Invariance (0/64 ties, 9-12/64 clear) | `16%` | `DEFICIT_MISSING_TIE_CLASS` | Synthesize >=1,500 fresh CC-BY-4.0 HelpSteer2-style swapped (A,B)/(B,A) TIE and subtle-winner pairs from fresh train-only roots (zero bt_val/confirm overlap), plus keep R3 hs2:clean permanently blocked. |
| P3 | `F` | Bare-Python Code Regression & Stop Calibration (2/16 -> 0/16; stop 4/32 clean) | `15%` | `REGRESSION_NEEDS_REPLAY` | Add 2,000+ fresh unit-test-verified bare-Python tasks (data structures, CSV/JSON transforms, numeric edge cases) plus clean EOS stop examples alongside cooldown replay; track SimpleQA coverage separately from accuracy. |
| P4 | `A` | Multi-Constraint Terminal Solving (0/5 TB2 despite 90.5% valid calls) | `18%` | `PARTIAL_SCAFFOLD_ONLY` | Generate fresh multi-step LF-stdin WSL2 debugging/binary-file/diff/merge/scheduling templates (structurally analogous to hard CLI tasks, zero TB2 roots!) with masked failing-turn error recovery; also deliver to Nanbeige MVP. |
| P5 | `B` | Document Reconciliation, Spreadsheet Rollforwards & PDF-Text Exact JSON | `12%` | `DEFICIT_MISSING_TABLES` | Generate fresh synthetic invoice/ERP/spreadsheet/OCR-table reconciliation tasks with distractor docs, exact doc-ID citation checks, and missing-doc abstention twins. |
| P6 | `C` | WikiSearch Cited Evidence & Missing-Evidence Abstention Twins | `9%` | `UNDER_COVERED_ABSTENTION` | Pair multi-hop cited-passage rows with exact bridge-removed abstention twins and superseded-scope reversed-order pairs (exact 50/50 order balance). |
| P7 | `G` | Specialized: Compactification Operator Audit (4% vs 100%) & LMCB Confirm (47.9%) | `12%` | `SPECIALIZED_FRONTIER_GAP` | Separate Stage-2 specialized lane: use deterministic Compactification Bench v2 strong_reference operator traces (NOT unverified teacher DPO!) + LMCB multihop/schema-repair rows + Agonist budget-sum-100 rows; keep strictly segregated from basic A-F reporting. |

### Syllabus Phases

- **Stage 1 — Basic Competence Patch (A–F, Clean Lineage)** (`3,500,000` sup tok):
  - `E` (`18%`): ACCOUNT-INKY-01 Apache-2.0 export + fresh exact-calc minor-unit rows
  - `A` (`18%`): DF-OMEGA-01 i4_v4 LF + fresh multi-constraint WSL2 recovery templates
  - `D` (`16%`): Fresh HelpSteer2-style swapped TIE + subtle-winner pairs + West 4-bucket
  - `F` (`15%`): Bare-Python unit-tested code + EOS stop + cleared cooldown replay
  - `B` (`12%`): Fresh invoice/spreadsheet/OCR-table reconciliation + DCA-style schema audits
  - `C` (`9%`): WikiSearch bridge-removed abstention twins + balanced MRMB superseded-scope
  - `G` (`12%`): Deterministic Compactification strong_reference + LMCB + Agonist (tagged separately)
- **Stage 2 — Teacher Calibration & Specialized Distillation (G)** (`1,500,000` sup tok):
  - `G` (`100%`): Verified strong_reference Compactification traces, fresh LMCB state-planning/schema-repair, and Agonist allocation trajectories

## 4. Verified Starting Pins & Artifacts

- Terminal/annotation pin: `patrickdugan/compactRSISequencer@d4b5a8941a748c6693bf82475e828a498eff6369` (`annot_v4_clean` `10/14` practice_dev, `36/80` custody, `90.5%` TB2 valid calls; `annot_v4_ce` `47/80` custody, `3/14` practice_dev)
- Accounting pin: `MoralityLabAI/EvalMath@fc26874c64b329f3a4c7aa7d72c3bee8be4cce0b` (`adapted_inky_v3_cyborg` `128/128` on `dev_confirm_v2`, `$0.00` free SKU)
- Accounting export pin: `patrickdugan/Distillfall@4b0d31a0a54115c92114a88b01d236a502aa4313` (`5,000` decisions + `1,395` verified traces, Apache-2.0)
- Artifacts in this directory: [`eval_registry.json`](eval_registry.json), [`verified_source_manifest.json`](verified_source_manifest.json), [`coverage_matrix.json`](coverage_matrix.json), [`deficit_table.json`](deficit_table.json), [`next_training_syllabus.json`](next_training_syllabus.json), [`dashboard.html`](dashboard.html), and `receipts/*.json`.

## 5. Honest Caveats

- **Basil NPU deferred:** Local NPU daemon (`ag_stream_supervisor.py --execute-npu`) is live in another session; skipped Basil NPU live rollout to avoid contending with it.
- **License card gaps:** Most private `AlephFunk/*` HF datasets lack explicit card `license:` tags (`license=null`); flagged in `verified_source_manifest.json` (`redistribution_allowed: false` until individually cleared).
- **Teacher dev micro-suite vs full external benchmarks:** `evsuite01` (`58` items) enables fast, apples-to-apples, zero-leak regression checks across A–G, while historical receipts (`DCA-Bench 210`, `ACCOUNT-INKY-01 128`, `TB2 5`, `CompactBench dev 25`, `nl_custody_gate_v1 80`, `hs2_val_ties 64`) remain the full-scale reference denominators.
- **Student checkpoints not yet evaluated on `evsuite01`:** Aleph and Nanbeige student rows cite existing verified receipts until the next checkpoint is promoted; RTX 5080 was untouched.
- **Prompt-spec quirk (`evsuite01_B_doc_06`):** Both free teachers extracted `"v2.3"` verbatim from `'Dataset v2.3'`, while the gold object expected `"2.3"` (without leading `v`). Kept frozen in v1 for audit honesty; clarify prefix format in v2 rather than silently patching.
- **Live teacher error modes:** `INTELLECT-4-free` ran `3.46×` faster and used `45.8%` fewer tokens (`13,949` vs `25,748`), but hit `max_tokens=1536` (`truncated_length`) on `D_cust_03` and `G_cb_01`. `Inkling-2-Mini:free` had `0` truncations and `100%` parse, missing `G_cb_01` semantically (`HOLD_GATE_FAIL` instead of `REJECT_DOMINATED`).

## 6. Replay Commands

```bash
python -m eval_suite.runner --validate-registry --write-registry runs/distillfall-eval-suite-01/eval_registry.json
python -m eval_suite.runner --tier dev --backend oracle_check --out runs/distillfall-eval-suite-01/receipts/oracle_dev.json
python -m eval_suite.runner --tier dev --backend prime_intellect4_free --max-tokens 1536 --out runs/distillfall-eval-suite-01/receipts/intellect4_free_dev.json
python -m eval_suite.runner --tier dev --backend tinker_inky_free --max-tokens 1536 --out runs/distillfall-eval-suite-01/receipts/inky_free_dev.json
python -m eval_suite.runner --tier confirm --backend oracle_check  # exits 2 (sealed)
```
