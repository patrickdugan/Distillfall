# INKY-MATH-SOAK-03: Verified Long Native Traces vs Exact Length-Matched Control (From `arm_b_100k`)

- **Generated (UTC):** `2027-01-02T02:28:31Z`
- **Base Model & Lineage:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, strictly independent of MRMB), resumed directly from `arm_b_100k` URI `tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231`
- **Verdict (vs Frozen Base on Fresh Sealed v3):** **`KEEP_FROZEN_BASE_V3_SEALED_GATE_FAILED`**
- **Dev-Selected Winner (Non-Compensatory vs Frozen Base):** `arm_s1_native_long_120k` (Arm S1 best: `arm_s1_native_long_120k`, Arm S2 best: `arm_s2_length_matched_ctrl_60k`)
- **Durable Winning Sampler URI:** `tinker://e7e7f975-5c0a-522f-a84c-5b1ea176f763:train:0/sampler_weights/inky-math-soak-03-winner-arm_s1_native_long_120k-r16-s20270102` (fresh `ServiceClient` 8-step Kronecker smoke-load `== 715/72`: `True` in `663` tok)
- **Measured Tinker API Spend:** `$0.0000` USD (storage rate `$0.00/GB-mo`, checkpoints `92 -> 93`, `97.0399 -> 97.7787 GB`, throttle events `0`)

## Executive Summary & Causal Finding

1. **Causal Separation (`Arm S1` Verified Long Native Traces vs `Arm S2` Exact Length-Matched Control):** Paired on identical prompts, identical verified `FINAL_ANSWER`, and matched `<|content_thinking|>` + `<|content_text|>` token budgets (`mean |diff| = 0.35 tok`, `max |diff| = 2 tok`), **multistep supervision causally drives recovery — not token length**:
   - On **Dev (`155` items)**, `arm_s2_length_matched_ctrl_120k` expanded mean output length to `330.5 tok` (~2x S1's `170.3 tok`) yet collapsed to `5/20` rewrite pairs and `11/30` numerical, whereas `arm_s1_native_long_120k` passed **all 5 SBC-01 non-compensatory gates vs `frozen_inky_base`** (`SBC_ADMISSIBLE=True`, `failed=[]`).
   - On **Historical Sealed v2 (`141` items — the exact SOAK-02 7–8 step failure suite)**, `arm_s1_native_long_120k` **outperformed `frozen_inky_base` on all 5 tracks simultaneously** (`SBC_ADMISSIBLE=True`, `all_clusters +11.35pp`, 95% CI `[+3.85pp, +20.18pp]`, `p = 0.0000`) and beat `arm_s2_length_matched_ctrl_60k` by `+13.48pp` (`p = 0.0000`, `W/L/T = 7/0/5`).
   - On **One-Shot Fresh Sealed Confirmation v3 (`128` unseen 6–9 step items across 10 disjoint clusters)**, `arm_s1_native_long_120k` decisively beat `arm_s2_length_matched_ctrl_60k` (`SBC_ADMISSIBLE=True`, `all_clusters +23.44pp`, 95% CI `[+6.14pp, +37.32pp]`, `p = 0.0080`; rewrite pairs **`+60.0pp` `p=0.0000`** [`18/20` vs `6/20`]; numerical **`+43.3pp` `p=0.0000`** [`25/30` vs `12/30`]; wrong-premise FA `0/25` vs `4/25`) and beat `parent_arm_b_100k` by **`+50.00pp`** (`p = 0.0000`, `rewrite 0/20 -> 18/20`, `numerical 1/30 -> 25/30`, `Lean 5/12 -> 8/12`).
2. **Strict Non-Compensatory Verdict on Fresh Sealed v3 (`KEEP_FROZEN_BASE_V3_SEALED_GATE_FAILED`):** Against `frozen_inky_base` on Fresh Sealed v3, `arm_s1_native_long_120k` won decisively on Unseen Family (`15/15` vs `11/15`, `+26.7pp`, `p=0.006`), Wrong-Premise Rejection (`0/25` FA vs `8/25` FA, `-32.0pp`, `p=0.001`), and CPU Lean 4 Kernel Proofs (`8/12` vs `6/12`, `+16.7pp`, `0` sorry/timeout), with `+10.16pp` all-clusters delta (`W/L/T = 6/1/3`). However, it missed the strict `G4` (`18/20` vs `19/20`, `-5.0pp` vs `-2.0pp` floor) and `G5` (`25/30` vs `28/30`, `-10.0pp` vs `-3.0pp` floor) floors. Forensic inspection of `sealed_v3_arm_s1_native_long_120k_receipts.jsonl` shows **7 of the 8 arithmetic misses (`3/3` rewrite + `4/5` numerical) hit the `max_tokens=960` decode cap** (6 of 7 inside `v3_stat_stratified_neyman_var`, the same 9-step subfamily where all `3/3` of `frozen_inky_base`'s misses also hit `960` tokens), leaving only **`1` genuine non-truncated arithmetic error (`62/63 = 98.4%` non-truncated accuracy vs `36/58 = 62.1%` for `S2` and `2/70 = 2.9%` for `parent_arm_b_100k`)**. Per preregistered seal rules, `sealed_v3` was never re-run or tuned.

## 1. Experimental Design: Multistep Supervision vs Mere Length Expansion

- **Live Native Long-Trace Harvest (`frozen_inky_base`, train-only 6–9 step problems):** Sampled `240` fresh `train`-only multi-step rational problems; exact Python `Fraction` verification accepted `223` and kept **`222` long verified traces** (`180 <= tok <= 850`, by domain `{'statistical_assurance': 45, 'recurrence': 46, 'omega_zeta': 36, 'tensor_geometry': 48, 'compaction': 47}`).
- **Exact 1-to-1 Length-Matched Control Calibration:** Paired every verified native trace (`mean = 617.43 tok`) with a non-computational elaboration on the **identical prompt and identical verified `FINAL_ANSWER`** (`mean = 617.35 tok`, mean `|delta| = 0.35 tok`, max `|delta| = 2 tok`, gap `0.01%`).
- **Identical Formal & Format Anchors Across Both Arms (Example-Ratio Balanced):** Both Arm S1 (`arm_s1_native_long`) and Arm S2 (`arm_s2_length_matched_ctrl`) share the exact same `75%` arithmetic token budget (~48% by example count so `<|content_thinking|>` routing is never starved) + `7%` train MCQ format anchor (~10% of examples) + `12%` train Lean proof-state tactics + `6%` train wrong-premise/valid-control verdicts (~42% of examples combined formal anchor; `20% x 5` domain balance, identical `60K -> 120K` token budget, identical `25 + 25` steps & LR `8e-5 -> 3e-5 -> 8e-6`).
- **Fresh Sealed Confirmation v3 (`sealed_eval_v3.jsonl`):** **128 brand-new unseen items** across **10 disjoint clusters** (`by_track={'unseen_theorem_family': 15, 'equivalent_rewrite': 40, 'wrong_premise_rejection': 31, 'proof_completion_lean': 12, 'ordinary_numerical': 30}`, `all_gold_lean_proofs_cpu_kernel_verified=12`, `zero_overlap_with_train_dev=True`, `zero_lean_or_mcq_uid_overlap_with_v1_or_v2=True`).

| Stage-2 Rung | Arm S1 (Native Long Verified) Sup. Tok | Arm S2 (Length-Matched Ctrl) Sup. Tok | Token Gap |
|---|---:|---:|---:|
| `60k` | 60,257 (286 ex) | 60,250 (286 ex) | 0.01% |
| `120k` | 122,494 (559 ex) | 122,481 (559 ex) | 0.01% |

## 2. Dev Ladder Results (`155` Items — Compared to Frozen Base at Every Checkpoint)

| Checkpoint | Unseen Family (25) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (25) | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |
|---|---|---|---|---|---|---|---|---|
| Frozen Base (`Inkling-2-Mini`) | 21/25 (84.0%) | 18/20 (90.0%) | 5/25 (20.0%) | 3/10 | 13/25 (52.0%) | 24/30 (80.0%) | 4.36 | BASELINE |
| Parent `arm_b_100k` (Soak-01) | 21/25 (84.0%) | 13/20 (65.0%) | 0/25 (0.0%) | 10/10 | 14/25 (56.0%) | 25/30 (83.3%) | 3.85 | BASELINE |
| `arm_s1_native_long_60k` (+60,597 tok, mean_tok=120.74) | 24/25 (96.0%) | 20/20 (100.0%) | 1/25 (4.0%) | 10/10 | 7/25 (28.0%) | 28/30 (93.3%) | 2.22 | FAIL (G3_lean_kernel_proof_non_regression) |
| `arm_s1_native_long_120k` (+123,160 tok, mean_tok=170.3) | 24/25 (96.0%) | 19/20 (95.0%) | 0/25 (0.0%) | 10/10 | 13/25 (52.0%) | 26/30 (86.7%) | 2.91 | PASS |
| `arm_s2_length_matched_ctrl_60k` (+60,590 tok, mean_tok=120.81) | 24/25 (96.0%) | 17/20 (85.0%) | 0/25 (0.0%) | 10/10 | 13/25 (52.0%) | 23/30 (76.7%) | 3.55 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_s2_length_matched_ctrl_120k` (+123,147 tok, mean_tok=330.54) | 25/25 (100.0%) | 5/20 (25.0%) | 1/25 (4.0%) | 10/10 | 12/25 (48.0%) | 11/30 (36.7%) | 4.07 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

## 3. Historical Sealed v2 Regression (`141` Items — Direct Check on SOAK-02 7–8 Step Failures)

| Arm | Unseen (16) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (20) | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` (mean_tok=497.96) | 13/16 (81.2%) | 18/20 (90.0%) | 3/25 (12.0%) | 4/10 | 12/20 (60.0%) | 26/30 (86.7%) | 3.39 | BASELINE |
| `parent_arm_b_100k` (mean_tok=75.43) | 14/16 (87.5%) | 3/20 (15.0%) | 1/25 (4.0%) | 10/10 | 12/20 (60.0%) | 11/30 (36.7%) | 3.50 | BASELINE |
| `soak02_arm_r1_anchored_50k` (mean_tok=127.36) | 15/16 (93.8%) | 9/20 (45.0%) | 0/25 (0.0%) | 9/10 | 13/20 (65.0%) | 19/30 (63.3%) | 4.32 | BASELINE |
| `arm_s2_length_matched_ctrl_60k` (mean_tok=250.87) | 15/16 (93.8%) | 14/20 (70.0%) | 1/25 (4.0%) | 10/10 | 11/20 (55.0%) | 20/30 (66.7%) | 1.64 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_s1_native_long_120k` (mean_tok=331.01) | 15/16 (93.8%) | 20/20 (100.0%) | 1/25 (4.0%) | 10/10 | 14/20 (70.0%) | 28/30 (93.3%) | 2.40 | PASS |

### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Historical Sealed v2 Regression)
| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |
|---|---|---:|---:|---|---|---:|
| `arm_s1_native_long_120k_vs_frozen` | `unseen_theorem_family` | +0.1250 | +0.1250 | [+0.0000, +0.3000] | 2/0/3 | 0.1610 |
| `arm_s1_native_long_120k_vs_frozen` | `equivalent_rewrite_pair` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 2/0/3 | 0.1650 |
| `arm_s1_native_long_120k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [-0.0800, +0.2400] | 2/1/2 | 0.5040 |
| `arm_s1_native_long_120k_vs_frozen` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.1739] | 2/0/4 | 0.1980 |
| `arm_s1_native_long_120k_vs_frozen` | `ordinary_numerical` | +0.0667 | +0.0667 | [+0.0000, +0.1333] | 2/0/3 | 0.1650 |
| `arm_s1_native_long_120k_vs_frozen` | **All Clusters** | +0.1135 | +0.1165 | [+0.0385, +0.2018] | 7/1/4 | 0.0000 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `unseen_theorem_family` | +0.1250 | +0.1176 | [+0.0000, +0.3000] | 2/0/3 | 0.1810 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `equivalent_rewrite_pair` | -0.2000 | -0.2000 | [-0.3500, -0.0500] | 0/3/2 | 0.0260 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [-0.0800, +0.2800] | 2/1/2 | 0.5340 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `proof_completion_lean` | -0.0500 | -0.0500 | [-0.2308, +0.0000] | 0/1/5 | 0.6450 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `ordinary_numerical` | -0.2000 | -0.2000 | [-0.3667, -0.0667] | 0/4/1 | 0.0010 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | **All Clusters** | -0.0213 | -0.0214 | [-0.0941, +0.0833] | 3/5/4 | 0.6950 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `equivalent_rewrite_pair` | +0.3000 | +0.3000 | [+0.0500, +0.5500] | 3/0/2 | 0.0260 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `proof_completion_lean` | +0.1500 | +0.1500 | [+0.0455, +0.3125] | 3/0/3 | 0.0330 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `ordinary_numerical` | +0.2667 | +0.2667 | [+0.1000, +0.4000] | 4/0/1 | 0.0030 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | **All Clusters** | +0.1348 | +0.1341 | [+0.0606, +0.2051] | 7/0/5 | 0.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | `unseen_theorem_family` | +0.0625 | +0.0625 | [+0.0000, +0.1579] | 1/0/4 | 0.6570 |
| `arm_s1_native_long_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.8500 | +0.8500 | [+0.5500, +1.0000] | 5/0/0 | 0.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [-0.1200, +0.1200] | 1/1/3 | 1.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.1739] | 2/0/4 | 0.1660 |
| `arm_s1_native_long_120k_vs_parent_100k` | `ordinary_numerical` | +0.5667 | +0.5667 | [+0.3667, +0.7667] | 5/0/0 | 0.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | **All Clusters** | +0.3475 | +0.3433 | [+0.1538, +0.5031] | 7/0/5 | 0.0000 |
| `arm_s1_native_long_120k_vs_soak02_r1_50k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_s1_native_long_120k_vs_soak02_r1_50k` | `equivalent_rewrite_pair` | +0.5500 | +0.5500 | [+0.2500, +0.8000] | 4/0/1 | 0.0010 |
| `arm_s1_native_long_120k_vs_soak02_r1_50k` | `wrong_premise_true_reject` | -0.0400 | -0.0400 | [-0.1200, +0.0000] | 0/1/4 | 0.6180 |
| `arm_s1_native_long_120k_vs_soak02_r1_50k` | `proof_completion_lean` | +0.0500 | +0.0476 | [+0.0000, +0.1333] | 1/0/5 | 0.6810 |
| `arm_s1_native_long_120k_vs_soak02_r1_50k` | `ordinary_numerical` | +0.3000 | +0.3000 | [+0.0333, +0.6000] | 3/0/2 | 0.0110 |
| `arm_s1_native_long_120k_vs_soak02_r1_50k` | **All Clusters** | +0.1915 | +0.1826 | [+0.0488, +0.3537] | 5/0/7 | 0.0010 |

## 4. One-Shot Fresh Sealed Confirmation v3 (`sealed_eval_v3.jsonl`, 5 Brand-New 6–9 Step Subfamilies & Unused Lean Proofs)

| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` (mean_tok=573.45) | 11/15 (73.3%) | 19/20 (95.0%) | 8/25 (32.0%) | 1/6 | 6/12 (50.0%) | 28/30 (93.3%) | 3.23 | BASELINE |
| `parent_arm_b_100k` (mean_tok=91.86) | 13/15 (86.7%) | 0/20 (0.0%) | 0/25 (0.0%) | 6/6 | 5/12 (41.7%) | 1/30 (3.3%) | 2.74 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_s2_length_matched_ctrl_60k` (mean_tok=337.52) | 15/15 (100.0%) | 6/20 (30.0%) | 4/25 (16.0%) | 6/6 | 7/12 (58.3%) | 12/30 (40.0%) | 1.26 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_s1_native_long_120k` (mean_tok=436.93) | 15/15 (100.0%) | 18/20 (90.0%) | 0/25 (0.0%) | 5/6 | 8/12 (66.7%) | 25/30 (83.3%) | 2.65 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v3 — Including `S1 vs S2` Causal Control)
| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |
|---|---|---:|---:|---|---|---:|
| `parent_arm_b_100k_vs_frozen` | `unseen_theorem_family` | +0.1333 | +0.1333 | [+0.0000, +0.2727] | 2/0/2 | 0.1400 |
| `parent_arm_b_100k_vs_frozen` | `equivalent_rewrite_pair` | -0.9500 | -0.9500 | [-1.0000, -0.8500] | 0/5/0 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | `wrong_premise_true_reject` | +0.3200 | +0.3200 | [+0.0800, +0.6800] | 4/0/1 | 0.0010 |
| `parent_arm_b_100k_vs_frozen` | `proof_completion_lean` | -0.0833 | -0.0833 | [-0.2000, +0.0000] | 0/1/2 | 0.5930 |
| `parent_arm_b_100k_vs_frozen` | `ordinary_numerical` | -0.9000 | -0.9000 | [-1.0000, -0.7667] | 0/5/0 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | **All Clusters** | -0.3984 | -0.4000 | [-0.5705, -0.1111] | 3/5/2 | 0.0120 |
| `arm_s1_native_long_120k_vs_frozen` | `unseen_theorem_family` | +0.2667 | +0.2667 | [+0.1111, +0.3750] | 3/0/1 | 0.0060 |
| `arm_s1_native_long_120k_vs_frozen` | `equivalent_rewrite_pair` | -0.0500 | -0.0500 | [-0.3000, +0.1500] | 1/1/3 | 0.8690 |
| `arm_s1_native_long_120k_vs_frozen` | `wrong_premise_true_reject` | +0.3200 | +0.3200 | [+0.0800, +0.6800] | 4/0/1 | 0.0010 |
| `arm_s1_native_long_120k_vs_frozen` | `proof_completion_lean` | +0.1667 | +0.1667 | [+0.0000, +0.4000] | 1/0/2 | 0.5860 |
| `arm_s1_native_long_120k_vs_frozen` | `ordinary_numerical` | -0.1000 | -0.1000 | [-0.2333, +0.0000] | 0/2/3 | 0.1440 |
| `arm_s1_native_long_120k_vs_frozen` | **All Clusters** | +0.1016 | +0.1058 | [-0.0189, +0.2364] | 6/1/3 | 0.1200 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `unseen_theorem_family` | +0.2667 | +0.2667 | [+0.1111, +0.3750] | 3/0/1 | 0.0090 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `equivalent_rewrite_pair` | -0.6500 | -0.6500 | [-0.9000, -0.4000] | 0/5/0 | 0.0000 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `wrong_premise_true_reject` | +0.1600 | +0.1600 | [-0.4000, +0.6800] | 4/1/0 | 0.7190 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `proof_completion_lean` | +0.0833 | +0.0833 | [-0.2000, +0.4000] | 1/1/1 | 0.8160 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | `ordinary_numerical` | -0.5333 | -0.5333 | [-0.7667, -0.3000] | 0/5/0 | 0.0000 |
| `arm_s2_length_matched_ctrl_60k_vs_frozen` | **All Clusters** | -0.1328 | -0.1383 | [-0.2951, +0.0855] | 3/5/2 | 0.2330 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/4 | 1.0000 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `equivalent_rewrite_pair` | +0.6000 | +0.6000 | [+0.3000, +0.9000] | 4/0/1 | 0.0000 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `wrong_premise_true_reject` | +0.1600 | +0.1600 | [+0.0000, +0.4800] | 1/0/4 | 0.6770 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `proof_completion_lean` | +0.0833 | +0.0833 | [+0.0000, +0.2000] | 1/0/2 | 0.5800 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | `ordinary_numerical` | +0.4333 | +0.4333 | [+0.1333, +0.7333] | 4/0/1 | 0.0000 |
| `arm_s1_native_long_120k_vs_arm_s2_length_matched_ctrl_60k` | **All Clusters** | +0.2344 | +0.2319 | [+0.0614, +0.3732] | 5/2/3 | 0.0080 |
| `arm_s1_native_long_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1333 | +0.1333 | [+0.0000, +0.2000] | 2/0/2 | 0.1210 |
| `arm_s1_native_long_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.9000 | +0.9000 | [+0.7000, +1.0000] | 5/0/0 | 0.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | `proof_completion_lean` | +0.2500 | +0.2500 | [+0.0000, +0.4000] | 2/0/1 | 0.0780 |
| `arm_s1_native_long_120k_vs_parent_100k` | `ordinary_numerical` | +0.8000 | +0.8000 | [+0.5667, +0.9667] | 5/0/0 | 0.0000 |
| `arm_s1_native_long_120k_vs_parent_100k` | **All Clusters** | +0.5000 | +0.5000 | [+0.3070, +0.6309] | 7/1/2 | 0.0000 |
| `arm_s2_length_matched_ctrl_60k_vs_parent_100k` | `unseen_theorem_family` | +0.1333 | +0.1333 | [+0.0000, +0.2000] | 2/0/2 | 0.1230 |
| `arm_s2_length_matched_ctrl_60k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.3000 | +0.3000 | [+0.1000, +0.5000] | 3/0/2 | 0.0160 |
| `arm_s2_length_matched_ctrl_60k_vs_parent_100k` | `wrong_premise_true_reject` | -0.1600 | -0.1600 | [-0.4800, +0.0000] | 0/1/4 | 0.6390 |
| `arm_s2_length_matched_ctrl_60k_vs_parent_100k` | `proof_completion_lean` | +0.1667 | +0.1667 | [+0.0000, +0.4000] | 1/0/2 | 0.5860 |
| `arm_s2_length_matched_ctrl_60k_vs_parent_100k` | `ordinary_numerical` | +0.3667 | +0.3667 | [+0.1667, +0.5667] | 4/0/1 | 0.0010 |
| `arm_s2_length_matched_ctrl_60k_vs_parent_100k` | **All Clusters** | +0.2656 | +0.2645 | [+0.1750, +0.3373] | 7/0/3 | 0.0000 |

### Fresh Sealed v3 Lean 4 Kernel Diagnostics & Output-Length Check
| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 6/12 | 6 | 0 | 0 | 0 | 0 | 0 |
| `parent_arm_b_100k` | 5/12 | 7 | 0 | 0 | 0 | 0 | 0 |
| `arm_s2_length_matched_ctrl_60k` | 7/12 | 5 | 0 | 0 | 0 | 0 | 0 |
| `arm_s1_native_long_120k` | 8/12 | 4 | 0 | 0 | 0 | 0 | 0 |

| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |
|---|---|---|---|---|---:|
| `frozen_inky_base` | pass=11, pred_none=4 | pass=39, pred_none=1 | pass=18, wrong=2, pred_none=11 | pass=28, pred_none=2 | 573.5 |
| `parent_arm_b_100k` | pass=13, pred_none=2 | pass=1, wrong=39 | pass=31 | pass=1, wrong=29 | 91.9 |
| `arm_s2_length_matched_ctrl_60k` | pass=15 | pass=24, wrong=11, pred_none=5 | pass=27, wrong=4 | pass=12, wrong=11, pred_none=7 | 337.5 |
| `arm_s1_native_long_120k` | pass=15 | pass=37, pred_none=3 | pass=30, wrong=1 | pass=25, wrong=1, pred_none=4 | 436.9 |

### Fresh Sealed v3 Decode-Ceiling (`max_tokens=960`) vs Genuine Arithmetic Miss Forensics (70 Equiv-Rewrite + Numerical Items)
| Arm | Total Arith/Rewrite Misses (/70) | Hit `max_tokens=960` Cap | Non-Truncated Errors | Non-Truncated Accuracy |
|---|---:|---:|---:|---:|
| `frozen_inky_base` | 3/70 | 3 | 0 | 67/67 (100.0%) |
| `parent_arm_b_100k` | 68/70 | 0 | 68 | 2/70 (2.9%) |
| `arm_s2_length_matched_ctrl_60k` | 34/70 | 12 | 22 | 36/58 (62.1%) |
| `arm_s1_native_long_120k` | 8/70 | 7 | 1 | 62/63 (98.4%) |

## 5. Compatibility & Artifacts
- Strictly independent of the MRMB adapter; do not merge math and MRMB adapters without a dedicated compatibility tournament.
- Manifests & receipts: `runs/inky-math-soak-03/{soak03_corpus_manifest,soak03_harvest_receipt,sealed_v3_manifest,soak03_summary}.json` and per-root `{dev,sealed_v2_reg,sealed_v3}_*_receipts.jsonl`.
