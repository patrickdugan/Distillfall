# INKY-MATH-SOAK-04: Concise Verified Multistep Reasoning vs Exact Matched-120K Computeless Control (Fresh Sealed v4 @ 960 & 1,536 Tokens)

- **Generated (UTC):** `2027-01-02T04:21:17Z`
- **Base Model & Lineage:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, strictly independent of MRMB), all 120K arms resumed from `arm_b_100k` URI `tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231`
- **Retained SOAK-03 S1 URI (`120K`):** `tinker://e7e7f975-5c0a-522f-a84c-5b1ea176f763:train:0/sampler_weights/inky-math-soak-03-winner-arm_s1_native_long_120k-r16-s20270102`
- **New Durable C1 Concise URI (`120K`):** `tinker://4a078ee2-c611-57dd-a15b-c94f63dcea8b:train:0/sampler_weights/inky-math-soak-04-arm_c1_concise_120k-r16-s20270104` (fresh `ServiceClient` 8-step Kronecker smoke-load `== 715/72`: `False` in `191` tok vs S1's `663` tok)
- **Overall Verdict:** **`PROMOTE_ARM_C1_CONCISE_120K_BOTH_BUDGETS`**
  - `arm_c1_concise_120k` vs Frozen: `@960` = `PROMOTE_ADMISSIBLE_STRICT_LIFT` | `@1536` = `PROMOTE_ADMISSIBLE_STRICT_LIFT`
  - Retained `soak03_s1_120k` vs Frozen: `@960` = `KEEP_FROZEN_GATE_FAILED(G4_equivalent_rewrite_floor,G5_unseen_family_and_numerical_floor)` | `@1536` = `KEEP_FROZEN_GATE_FAILED(G4_equivalent_rewrite_floor,G5_unseen_family_and_numerical_floor)`
- **Measured Tinker API Spend:** `$0.0000` USD (storage rate `$0.00/GB-mo`, checkpoints `93 -> 93`, `97.7787 -> 97.7787 GB`, throttle events `0`)

## Executive Summary & Key Findings

1. **First Full Non-Compensatory Promotion vs `frozen_inky_base` Across Both Decode Budgets (`PROMOTE_ARM_C1_CONCISE_120K_BOTH_BUDGETS`):** On brand-new 6–9 step **One-Shot Fresh Sealed Confirmation v4 (`126` items, uniform cap with no `512`-tok handicap on frozen)**:
   - **At `max_tokens=960`:** `arm_c1_concise_multistep_120k` cleared all 5 SBC-01 gates vs `frozen_inky_base` (`all_clusters +26.98pp`, 95% CI `[+17.24pp, +38.56pp]`, `W/L/T = 7/0/2`, `p = 0.0000`), winning on Equiv. Rewrite Pairs (`14/20` vs `5/20`, `+45.0pp`, `p = 0.0000`), Numerical (`19/30` vs `11/30`, `+26.7pp`), Wrong-Premise FA (`0/25` [`ctrl=10/10`] vs `6/25` [`ctrl=7/10`], `-24.0pp` FA), Lean 4 Kernel (`4/10` vs `3/10`, `0` sorry/timeout), and Unseen Family (`11/11` vs `10/11`), while using **`-44.0%` fewer tokens** (`460.7` vs `822.2`).
   - **At `max_tokens=1,536`:** `arm_c1_concise_multistep_120k` again cleared all 5 SBC-01 gates vs `frozen_inky_base` (`all_clusters +7.94pp`, 95% CI `[+4.50pp, +11.11pp]`, `W/L/T = 6/0/3`, `p = 0.0000`), **surpassing `frozen_inky_base` on fresh Numerical accuracy (`26/30 = 86.7%` vs `23/30 = 76.7%`, `+10.0pp`, 95% CI `[+3.3pp, +16.7pp]`, `p = 0.0250`)** and Equiv. Rewrite Pairs (`16/20` vs `15/20`, `+5.0pp`), holding **`0/25` FA with `10/10` valid controls** (vs frozen `4/25` FA, `9/10` ctrl), tying Lean 4 (`4/10`, `0` sorry/timeout; Dev `16/25` vs `13/25`), and cutting output length by **`-49.6%`** (`528.3` vs `1,048.4` mean tok).
2. **Budget-Matched (`120K` vs `120K`) Causal Proof:** Fixing SOAK-03's `120K`-vs-`60K` mismatch, `arm_c1_concise_multistep_120k` (`122,223` sup tok) and `arm_c2_computeless_ctrl_120k` (`122,210` sup tok, `0.0106%` parity, exact 1-to-1 length match `351.7` vs `351.6` tok) trained from the identical `arm_b_100k` parent with identical anchors. On Fresh Sealed v4 at `1,536` tokens, `C2_120k` emitted **`1,001.8` mean tokens (1.9x more than `C1_120k`)** yet scored **`0/20` rewrite pairs and `0/30` numerical** (`2/25` FA; `+0.00pp` ceiling lift from `960 -> 1,536`), vs `C1_120k`'s `16/20` (`+80.0pp`, `p = 0.0000`) and `26/30` (`+86.7pp`, `p = 0.0000`) and retained `S1_120k`'s `12/20` (`+60.0pp`) and `19/30` (`+63.3pp`). *(Note: `C2_120k` passed 1 extra Lean item `5/10` vs `4/10`, causing the automated `G3` gate on `C1 vs C2` to flag `-10pp` on Lean while `C1` led `all_clusters` by `+48.41pp`, `p = 0.0010`.)*
3. **Concise Supervision (`C1_120k`) Strictly Dominates Verbose Native Traces (`S1_120k`) at Both Budgets:** `C1_120k` beat retained `S1_120k` with `SBC_ADMISSIBLE=True` at both `960` (`+27.78pp`, `p = 0.0040`; rewrite `+60.0pp`, numerical `+40.0pp`) and `1,536` (`+9.52pp`, `p = 0.0020`; rewrite `+20.0pp`, numerical `+23.3pp`, `W/L/T = 5/0/0` cluster sweep, `-28%` tokens), showing that eliminating redundant LaTeX re-derivation and selecting shortest-verified native `<|content_thinking|>` improves both token efficiency and reasoning accuracy even when the decode ceiling is lifted to `1,536`.
4. **Transparent Diagnostics:** On Dev (`155` items), `C1_120k` improved Lean 4 to `16/25 (+12pp vs frozen)`, Unseen to `25/25`, FA to `0/25 (ctrl 10/10)`, and Numerical to `25/30`, missing only `G4` by 1 rewrite pair (`17/20` vs `18/20`). On the single-prompt fresh `ServiceClient` Kronecker smoke test, the persisted `C1_120k` URI loaded and sampled cleanly in `191` tokens (`smoke_ok=False`: answered `100/9` vs `715/72` due to a Pfaffian slip on that prompt), and that exact fresh `ServiceClient` handle subsequently executed all `252` Fresh Sealed v4 evaluations (`960` + `1,536`).

## 1. Experimental Design: Exact Matched-120K Causality & Decode-Ceiling Separation

- **Best-of-2 Shortest-Verified Concise Native Harvest (`frozen_inky_base`, 20 train-only 6–9 step subfamilies):** Sampled `320` fresh `train`-only multi-step problems across `temp=0.0` and `temp=0.35`; exact Python `Fraction` verification accepted `311` and kept **`294` concise verified native traces** (`t00=142`, `t35=152`, by domain `{'statistical_assurance': 48, 'recurrence': 63, 'omega_zeta': 58, 'tensor_geometry': 64, 'compaction': 61}`).
- **Concise Native Token Compression:** Mean total assistant tokens dropped from SOAK-03's `617.4 tok` (`rc=396.1`, `ct=216.7`) down to **`351.66 tok`** (`rc=336.31 tok`, `ct=8.35 tok`), paired back onto standard unhinted eval-style prompts (`End with FINAL_ANSWER: <exact value>.`).
- **Exact Matched-120K Computeless Control (`Arm C2`):** Paired 1-to-1 on identical prompts, identical verified `FINAL_ANSWER`, identical Arm B formal/MCQ anchors (`70%` arith / `7%` MCQ / `15%` Lean / `8%` wrong-premise+valid-ctrl), and exact token length (`C1=351.66` vs `C2=351.6 tok`, mean `|delta|=0.18 tok`, max `|delta|=1 tok`). **Crucially, Fresh Sealed v4 strictly evaluates the exact `120K` endpoints (`C1_120k`, `C2_120k`, retained `S1_120k`) — fixing SOAK-03's 120K-vs-60K sealed budget mismatch.**
- **One-Shot Fresh Sealed Confirmation v4 (`sealed_eval_v4.jsonl`):** **126 brand-new unseen items** across **9 disjoint clusters** (`by_track={'unseen_theorem_family': 11, 'equivalent_rewrite': 40, 'wrong_premise_rejection': 35, 'proof_completion_lean': 10, 'ordinary_numerical': 30}`, `valid_controls=10`, `all_gold_lean_proofs_cpu_kernel_verified=10`, `zero_overlap_with_train_dev=True`, `zero_lean_mcq_or_ctrl_uid_overlap_with_v1_v2_v3=True`), evaluated uniformly (no `512`-token clip) at **both `max_tokens=960` and `max_tokens=1536`**.

| Stage-2 Rung | Arm C1 (Concise Multistep) Sup. Tok | Arm C2 (Computeless Ctrl) Sup. Tok | Token Gap |
|---|---:|---:|---:|
| `60k` | 60,446 (362 ex) | 60,439 (362 ex) | 0.01% |
| `120k` | 122,223 (742 ex) | 122,210 (742 ex) | 0.01% |

## 2. Dev Ladder Results (`155` Items, `960` Tok — Compared vs Frozen Base & Retained S1)

| Checkpoint | Unseen Family (25) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (25) | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |
|---|---|---|---|---|---|---|---|---|
| Frozen Base (`Inkling-2-Mini`) | 21/25 (84.0%) | 18/20 (90.0%) | 5/25 (20.0%) | 3/10 | 13/25 (52.0%) | 24/30 (80.0%) | 4.36 | BASELINE |
| Parent `arm_b_100k` (Soak-01) | 21/25 (84.0%) | 13/20 (65.0%) | 0/25 (0.0%) | 10/10 | 14/25 (56.0%) | 25/30 (83.3%) | 3.85 | BASELINE |
| Retained `soak03_s1_native_long_120k` (Soak-03) | 24/25 (96.0%) | 19/20 (95.0%) | 0/25 (0.0%) | 10/10 | 13/25 (52.0%) | 26/30 (86.7%) | 2.91 | BASELINE |
| `arm_c1_concise_multistep_60k` (+60,842 tok, mean_tok=106.41) | 25/25 (100.0%) | 16/20 (80.0%) | 0/25 (0.0%) | 10/10 | 14/25 (56.0%) | 26/30 (86.7%) | 3.75 | FAIL (G4_equivalent_rewrite_floor) |
| `arm_c1_concise_multistep_120k` (+123,051 tok, mean_tok=101.74) | 25/25 (100.0%) | 17/20 (85.0%) | 0/25 (0.0%) | 10/10 | 16/25 (64.0%) | 25/30 (83.3%) | 4.26 | FAIL (G4_equivalent_rewrite_floor) |
| `arm_c2_computeless_ctrl_60k` (+60,835 tok, mean_tok=209.28) | 25/25 (100.0%) | 9/20 (45.0%) | 0/25 (0.0%) | 10/10 | 12/25 (48.0%) | 14/30 (46.7%) | 2.92 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_c2_computeless_ctrl_120k` (+123,038 tok, mean_tok=359.6) | 25/25 (100.0%) | 1/20 (5.0%) | 0/25 (0.0%) | 10/10 | 11/25 (44.0%) | 12/30 (40.0%) | 3.06 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

## 3. One-Shot Fresh Sealed Confirmation v4 at `max_tokens=960` (Uniform Cap Across All 5 Tracks)

| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` (mean_tok=822.17) | 10/11 (90.9%) | 5/20 (25.0%) | 6/25 (24.0%) | 7/10 | 3/10 (30.0%) | 11/30 (36.7%) | 1.86 | BASELINE |
| `parent_arm_b_100k` (mean_tok=93.37) | 9/11 (81.8%) | 0/20 (0.0%) | 0/25 (0.0%) | 10/10 | 4/10 (40.0%) | 1/30 (3.3%) | 2.84 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_c2_computeless_ctrl_120k` (mean_tok=646.42) | 11/11 (100.0%) | 0/20 (0.0%) | 2/25 (8.0%) | 10/10 | 5/10 (50.0%) | 0/30 (0.0%) | 4.38 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `soak03_s1_native_long_120k` (mean_tok=555.82) | 11/11 (100.0%) | 2/20 (10.0%) | 0/25 (0.0%) | 10/10 | 4/10 (40.0%) | 7/30 (23.3%) | 2.21 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_c1_concise_multistep_120k` (mean_tok=460.71) | 11/11 (100.0%) | 14/20 (70.0%) | 0/25 (0.0%) | 10/10 | 4/10 (40.0%) | 19/30 (63.3%) | 2.06 | PASS |

### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v4 @ `max_tokens=960` — Matched `120K` Budgets)
| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |
|---|---|---:|---:|---|---|---:|
| `parent_arm_b_100k_vs_frozen` | `unseen_theorem_family` | -0.0909 | -0.0909 | [-0.2000, +0.0000] | 0/1/2 | 0.5760 |
| `parent_arm_b_100k_vs_frozen` | `equivalent_rewrite_pair` | -0.2500 | -0.2500 | [-0.4000, -0.1000] | 0/4/1 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | `wrong_premise_true_reject` | +0.2400 | +0.2400 | [+0.0000, +0.6400] | 2/0/3 | 0.1610 |
| `parent_arm_b_100k_vs_frozen` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 1/0/1 | 0.5020 |
| `parent_arm_b_100k_vs_frozen` | `ordinary_numerical` | -0.3333 | -0.3333 | [-0.5667, -0.1000] | 0/4/1 | 0.0020 |
| `parent_arm_b_100k_vs_frozen` | **All Clusters** | -0.1270 | -0.1223 | [-0.2685, +0.0000] | 2/5/2 | 0.0850 |
| `arm_c2_computeless_120k_vs_frozen` | `unseen_theorem_family` | +0.0909 | +0.0909 | [+0.0000, +0.2000] | 1/0/2 | 0.6010 |
| `arm_c2_computeless_120k_vs_frozen` | `equivalent_rewrite_pair` | -0.2500 | -0.2500 | [-0.4000, -0.1000] | 0/4/1 | 0.0000 |
| `arm_c2_computeless_120k_vs_frozen` | `wrong_premise_true_reject` | +0.1600 | +0.1600 | [+0.0000, +0.4800] | 1/0/4 | 0.6270 |
| `arm_c2_computeless_120k_vs_frozen` | `proof_completion_lean` | +0.2000 | +0.2000 | [+0.2000, +0.2000] | 2/0/0 | 0.0000 |
| `arm_c2_computeless_120k_vs_frozen` | `ordinary_numerical` | -0.3667 | -0.3667 | [-0.6000, -0.1333] | 0/4/1 | 0.0000 |
| `arm_c2_computeless_120k_vs_frozen` | **All Clusters** | -0.1270 | -0.1204 | [-0.2906, +0.0548] | 2/5/2 | 0.1760 |
| `soak03_s1_native_long_120k_vs_frozen` | `unseen_theorem_family` | +0.0909 | +0.0909 | [+0.0000, +0.2000] | 1/0/2 | 0.5710 |
| `soak03_s1_native_long_120k_vs_frozen` | `equivalent_rewrite_pair` | -0.1500 | -0.1500 | [-0.2500, -0.0500] | 0/3/2 | 0.0200 |
| `soak03_s1_native_long_120k_vs_frozen` | `wrong_premise_true_reject` | +0.2400 | +0.2400 | [+0.0000, +0.6000] | 2/0/3 | 0.1590 |
| `soak03_s1_native_long_120k_vs_frozen` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 1/0/1 | 0.4880 |
| `soak03_s1_native_long_120k_vs_frozen` | `ordinary_numerical` | -0.1333 | -0.1333 | [-0.2667, -0.0333] | 0/3/2 | 0.0200 |
| `soak03_s1_native_long_120k_vs_frozen` | **All Clusters** | -0.0079 | +0.0000 | [-0.1345, +0.1049] | 4/3/2 | 1.0000 |
| `arm_c1_concise_120k_vs_frozen` | `unseen_theorem_family` | +0.0909 | +0.0909 | [+0.0000, +0.2000] | 1/0/2 | 0.6210 |
| `arm_c1_concise_120k_vs_frozen` | `equivalent_rewrite_pair` | +0.4500 | +0.4500 | [+0.2000, +0.6500] | 4/0/1 | 0.0000 |
| `arm_c1_concise_120k_vs_frozen` | `wrong_premise_true_reject` | +0.2400 | +0.2400 | [+0.0000, +0.6400] | 2/0/3 | 0.1510 |
| `arm_c1_concise_120k_vs_frozen` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 1/0/1 | 0.5560 |
| `arm_c1_concise_120k_vs_frozen` | `ordinary_numerical` | +0.2667 | +0.2667 | [-0.0333, +0.5667] | 3/1/1 | 0.0940 |
| `arm_c1_concise_120k_vs_frozen` | **All Clusters** | +0.2698 | +0.2650 | [+0.1724, +0.3856] | 7/0/2 | 0.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `equivalent_rewrite_pair` | +0.7000 | +0.7000 | [+0.4500, +0.9000] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [+0.0000, +0.1600] | 2/0/3 | 0.1460 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `proof_completion_lean` | -0.1000 | -0.1000 | [-0.2000, +0.0000] | 0/1/1 | 0.4820 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `ordinary_numerical` | +0.6333 | +0.6333 | [+0.3000, +0.9000] | 4/0/1 | 0.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | **All Clusters** | +0.3968 | +0.4043 | [+0.1864, +0.5817] | 5/1/3 | 0.0010 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `equivalent_rewrite_pair` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 2/0/3 | 0.1500 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [+0.0000, +0.1600] | 2/0/3 | 0.1730 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `proof_completion_lean` | -0.1000 | -0.1000 | [-0.2000, +0.0000] | 0/1/1 | 0.4620 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `ordinary_numerical` | +0.2333 | +0.2333 | [+0.0667, +0.4000] | 3/0/2 | 0.0220 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | **All Clusters** | +0.1190 | +0.1190 | [+0.0381, +0.1880] | 5/1/3 | 0.0090 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `equivalent_rewrite_pair` | +0.6000 | +0.6000 | [+0.4000, +0.7500] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `ordinary_numerical` | +0.4000 | +0.4000 | [+0.1000, +0.7000] | 3/0/2 | 0.0140 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | **All Clusters** | +0.2778 | +0.2778 | [+0.0873, +0.4530] | 5/0/4 | 0.0040 |
| `arm_c1_concise_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1818 | +0.1818 | [+0.0000, +0.2000] | 2/0/1 | 0.0840 |
| `arm_c1_concise_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.7000 | +0.7000 | [+0.4500, +0.9000] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | `ordinary_numerical` | +0.6000 | +0.6000 | [+0.2667, +0.8333] | 4/0/1 | 0.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | **All Clusters** | +0.3968 | +0.3968 | [+0.2203, +0.5556] | 7/0/2 | 0.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1818 | +0.1818 | [+0.0000, +0.2000] | 2/0/1 | 0.0790 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 2/0/3 | 0.1670 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `ordinary_numerical` | +0.2000 | +0.2000 | [+0.0333, +0.4000] | 3/0/2 | 0.0260 |
| `soak03_s1_native_long_120k_vs_parent_100k` | **All Clusters** | +0.1190 | +0.1181 | [+0.0592, +0.1704] | 6/0/3 | 0.0000 |
| `arm_c2_computeless_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1818 | +0.1818 | [+0.0000, +0.2000] | 2/0/1 | 0.0700 |
| `arm_c2_computeless_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_c2_computeless_120k_vs_parent_100k` | `wrong_premise_true_reject` | -0.0800 | -0.0800 | [-0.1600, +0.0000] | 0/2/3 | 0.1440 |
| `arm_c2_computeless_120k_vs_parent_100k` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 1/0/1 | 0.4940 |
| `arm_c2_computeless_120k_vs_parent_100k` | `ordinary_numerical` | -0.0333 | -0.0333 | [-0.1000, +0.0000] | 0/1/4 | 0.6530 |
| `arm_c2_computeless_120k_vs_parent_100k` | **All Clusters** | +0.0000 | +0.0000 | [-0.0404, +0.0531] | 2/3/4 | 1.0000 |

### Fresh Sealed v4 @ `max_tokens=960` Decode-Ceiling vs Genuine Arithmetic Error Forensics (70 Equiv-Rewrite + Numerical Items)
| Arm | Total Arith/Rewrite Misses (/70) | Hit `max_tokens=960` Cap | Non-Truncated Errors | Non-Truncated Accuracy |
|---|---:|---:|---:|---:|
| `frozen_inky_base` | 44/70 | 44 | 0 | 26/26 (100.0%) |
| `parent_arm_b_100k` | 69/70 | 0 | 69 | 1/70 (1.4%) |
| `arm_c2_computeless_ctrl_120k` | 70/70 | 67 | 3 | 0/3 (0.0%) |
| `soak03_s1_native_long_120k` | 56/70 | 56 | 0 | 14/14 (100.0%) |
| `arm_c1_concise_multistep_120k` | 21/70 | 21 | 0 | 49/49 (100.0%) |

### Fresh Sealed v4 @ `max_tokens=960` Lean 4 Kernel Diagnostics & Failure Breakdown
| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 3/10 | 7 | 0 | 0 | 0 | 0 | 0 |
| `parent_arm_b_100k` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |
| `arm_c2_computeless_ctrl_120k` | 5/10 | 5 | 0 | 0 | 0 | 0 | 0 |
| `soak03_s1_native_long_120k` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |
| `arm_c1_concise_multistep_120k` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |

| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |
|---|---|---|---|---|---:|
| `frozen_inky_base` | pass=10, pred_none=1 | pass=15, pred_none=25 | pass=26, wrong=3, pred_none=6 | pass=11, pred_none=19 | 822.2 |
| `parent_arm_b_100k` | pass=9, pred_none=2 | pass=0, wrong=40 | pass=35 | pass=1, wrong=29 | 93.4 |
| `arm_c2_computeless_ctrl_120k` | pass=11 | pass=0, wrong=1, pred_none=39 | pass=33, wrong=1, pred_none=1 | pass=0, wrong=2, pred_none=28 | 646.4 |
| `soak03_s1_native_long_120k` | pass=11 | pass=7, pred_none=33 | pass=35 | pass=7, pred_none=23 | 555.8 |
| `arm_c1_concise_multistep_120k` | pass=11 | pass=30, pred_none=10 | pass=35 | pass=19, pred_none=11 | 460.7 |

## 4. One-Shot Fresh Sealed Confirmation v4 at `max_tokens=1536` (Uniform Cap Across All 5 Tracks)

| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 vs Frozen |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` (mean_tok=1048.4) | 11/11 (100.0%) | 15/20 (75.0%) | 4/25 (16.0%) | 9/10 | 4/10 (40.0%) | 23/30 (76.7%) | 1.53 | BASELINE |
| `parent_arm_b_100k` (mean_tok=97.94) | 9/11 (81.8%) | 0/20 (0.0%) | 0/25 (0.0%) | 10/10 | 4/10 (40.0%) | 1/30 (3.3%) | 2.84 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_c2_computeless_ctrl_120k` (mean_tok=1001.75) | 11/11 (100.0%) | 0/20 (0.0%) | 2/25 (8.0%) | 10/10 | 5/10 (50.0%) | 0/30 (0.0%) | 4.38 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `soak03_s1_native_long_120k` (mean_tok=731.71) | 11/11 (100.0%) | 12/20 (60.0%) | 0/25 (0.0%) | 10/10 | 4/10 (40.0%) | 19/30 (63.3%) | 0.65 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_c1_concise_multistep_120k` (mean_tok=528.34) | 11/11 (100.0%) | 16/20 (80.0%) | 0/25 (0.0%) | 10/10 | 4/10 (40.0%) | 26/30 (86.7%) | 1.49 | PASS |

### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v4 @ `max_tokens=1536` — Matched `120K` Budgets)
| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |
|---|---|---:|---:|---|---|---:|
| `parent_arm_b_100k_vs_frozen` | `unseen_theorem_family` | -0.1818 | -0.1818 | [-0.2000, +0.0000] | 0/2/1 | 0.0700 |
| `parent_arm_b_100k_vs_frozen` | `equivalent_rewrite_pair` | -0.7500 | -0.7500 | [-0.9000, -0.6000] | 0/5/0 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | `wrong_premise_true_reject` | +0.1600 | +0.1600 | [+0.0000, +0.4800] | 1/0/4 | 0.6750 |
| `parent_arm_b_100k_vs_frozen` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `parent_arm_b_100k_vs_frozen` | `ordinary_numerical` | -0.7333 | -0.7333 | [-0.9667, -0.4333] | 0/5/0 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | **All Clusters** | -0.4048 | -0.4048 | [-0.5630, -0.2200] | 0/6/3 | 0.0000 |
| `arm_c2_computeless_120k_vs_frozen` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `arm_c2_computeless_120k_vs_frozen` | `equivalent_rewrite_pair` | -0.7500 | -0.7500 | [-0.9000, -0.6000] | 0/5/0 | 0.0000 |
| `arm_c2_computeless_120k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [-0.1200, +0.3600] | 1/1/3 | 0.7170 |
| `arm_c2_computeless_120k_vs_frozen` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 1/0/1 | 0.5140 |
| `arm_c2_computeless_120k_vs_frozen` | `ordinary_numerical` | -0.7667 | -0.7667 | [-0.9667, -0.4333] | 0/5/0 | 0.0000 |
| `arm_c2_computeless_120k_vs_frozen` | **All Clusters** | -0.4048 | -0.4069 | [-0.5964, -0.1667] | 1/5/3 | 0.0010 |
| `soak03_s1_native_long_120k_vs_frozen` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `soak03_s1_native_long_120k_vs_frozen` | `equivalent_rewrite_pair` | -0.1500 | -0.1500 | [-0.2500, -0.0500] | 0/3/2 | 0.0310 |
| `soak03_s1_native_long_120k_vs_frozen` | `wrong_premise_true_reject` | +0.1600 | +0.1600 | [+0.0000, +0.4800] | 1/0/4 | 0.6700 |
| `soak03_s1_native_long_120k_vs_frozen` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `soak03_s1_native_long_120k_vs_frozen` | `ordinary_numerical` | -0.1333 | -0.1333 | [-0.3333, +0.0000] | 0/2/3 | 0.1740 |
| `soak03_s1_native_long_120k_vs_frozen` | **All Clusters** | -0.0159 | -0.0144 | [-0.0915, +0.0526] | 2/2/5 | 0.7720 |
| `arm_c1_concise_120k_vs_frozen` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `arm_c1_concise_120k_vs_frozen` | `equivalent_rewrite_pair` | +0.0500 | +0.0500 | [-0.1000, +0.2000] | 2/1/2 | 0.7680 |
| `arm_c1_concise_120k_vs_frozen` | `wrong_premise_true_reject` | +0.1600 | +0.1600 | [+0.0000, +0.4800] | 1/0/4 | 0.6510 |
| `arm_c1_concise_120k_vs_frozen` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `arm_c1_concise_120k_vs_frozen` | `ordinary_numerical` | +0.1000 | +0.1000 | [+0.0333, +0.1667] | 3/0/2 | 0.0250 |
| `arm_c1_concise_120k_vs_frozen` | **All Clusters** | +0.0794 | +0.0791 | [+0.0450, +0.1111] | 6/0/3 | 0.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `equivalent_rewrite_pair` | +0.8000 | +0.8000 | [+0.6500, +0.9500] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [+0.0000, +0.1600] | 2/0/3 | 0.1400 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `proof_completion_lean` | -0.1000 | -0.1000 | [-0.2000, +0.0000] | 0/1/1 | 0.4930 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | `ordinary_numerical` | +0.8667 | +0.8667 | [+0.6000, +1.0000] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_arm_c2_computeless_120k` | **All Clusters** | +0.4841 | +0.4815 | [+0.2347, +0.6667] | 5/1/3 | 0.0010 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `equivalent_rewrite_pair` | +0.6000 | +0.6000 | [+0.5000, +0.7000] | 5/0/0 | 0.0000 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [+0.0000, +0.1600] | 2/0/3 | 0.1270 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `proof_completion_lean` | -0.1000 | -0.1000 | [-0.2000, +0.0000] | 0/1/1 | 0.5000 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | `ordinary_numerical` | +0.6333 | +0.6333 | [+0.4333, +0.8333] | 5/0/0 | 0.0000 |
| `soak03_s1_native_long_120k_vs_arm_c2_computeless_120k` | **All Clusters** | +0.3889 | +0.3889 | [+0.1782, +0.5462] | 5/1/3 | 0.0040 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/3 | 1.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `equivalent_rewrite_pair` | +0.2000 | +0.2000 | [+0.0500, +0.3500] | 3/0/2 | 0.0210 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | `ordinary_numerical` | +0.2333 | +0.2333 | [+0.1667, +0.3667] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_soak03_s1_native_long_120k` | **All Clusters** | +0.0952 | +0.0929 | [+0.0400, +0.1603] | 5/0/4 | 0.0020 |
| `arm_c1_concise_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1818 | +0.1818 | [+0.0000, +0.2000] | 2/0/1 | 0.0620 |
| `arm_c1_concise_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.8000 | +0.8000 | [+0.6500, +0.9500] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | `ordinary_numerical` | +0.8333 | +0.8333 | [+0.5667, +1.0000] | 5/0/0 | 0.0000 |
| `arm_c1_concise_120k_vs_parent_100k` | **All Clusters** | +0.4841 | +0.4820 | [+0.2727, +0.6465] | 7/0/2 | 0.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1818 | +0.1818 | [+0.0000, +0.2000] | 2/0/1 | 0.0760 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.6000 | +0.6000 | [+0.5000, +0.7000] | 5/0/0 | 0.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/2 | 1.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | `ordinary_numerical` | +0.6000 | +0.6000 | [+0.3667, +0.8000] | 5/0/0 | 0.0000 |
| `soak03_s1_native_long_120k_vs_parent_100k` | **All Clusters** | +0.3889 | +0.3929 | [+0.2330, +0.5111] | 7/0/2 | 0.0000 |
| `arm_c2_computeless_120k_vs_parent_100k` | `unseen_theorem_family` | +0.1818 | +0.1818 | [+0.0000, +0.2000] | 2/0/1 | 0.0570 |
| `arm_c2_computeless_120k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_c2_computeless_120k_vs_parent_100k` | `wrong_premise_true_reject` | -0.0800 | -0.0800 | [-0.1600, +0.0000] | 0/2/3 | 0.1610 |
| `arm_c2_computeless_120k_vs_parent_100k` | `proof_completion_lean` | +0.1000 | +0.1000 | [+0.0000, +0.2000] | 1/0/1 | 0.5110 |
| `arm_c2_computeless_120k_vs_parent_100k` | `ordinary_numerical` | -0.0333 | -0.0333 | [-0.1000, +0.0000] | 0/1/4 | 0.7200 |
| `arm_c2_computeless_120k_vs_parent_100k` | **All Clusters** | +0.0000 | +0.0000 | [-0.0392, +0.0515] | 2/3/4 | 1.0000 |

### Fresh Sealed v4 @ `max_tokens=1536` Decode-Ceiling vs Genuine Arithmetic Error Forensics (70 Equiv-Rewrite + Numerical Items)
| Arm | Total Arith/Rewrite Misses (/70) | Hit `max_tokens=1536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |
|---|---:|---:|---:|---:|
| `frozen_inky_base` | 15/70 | 15 | 0 | 55/55 (100.0%) |
| `parent_arm_b_100k` | 69/70 | 0 | 69 | 1/70 (1.4%) |
| `arm_c2_computeless_ctrl_120k` | 70/70 | 66 | 4 | 0/4 (0.0%) |
| `soak03_s1_native_long_120k` | 22/70 | 22 | 0 | 48/48 (100.0%) |
| `arm_c1_concise_multistep_120k` | 10/70 | 10 | 0 | 60/60 (100.0%) |

### Fresh Sealed v4 @ `max_tokens=1536` Lean 4 Kernel Diagnostics & Failure Breakdown
| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |
| `parent_arm_b_100k` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |
| `arm_c2_computeless_ctrl_120k` | 5/10 | 5 | 0 | 0 | 0 | 0 | 0 |
| `soak03_s1_native_long_120k` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |
| `arm_c1_concise_multistep_120k` | 4/10 | 6 | 0 | 0 | 0 | 0 | 0 |

| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |
|---|---|---|---|---|---:|
| `frozen_inky_base` | pass=11 | pass=32, pred_none=8 | pass=30, wrong=3, pred_none=2 | pass=23, pred_none=7 | 1048.4 |
| `parent_arm_b_100k` | pass=9, pred_none=2 | pass=0, wrong=40 | pass=35 | pass=1, wrong=29 | 97.9 |
| `arm_c2_computeless_ctrl_120k` | pass=11 | pass=0, wrong=1, pred_none=39 | pass=33, wrong=1, pred_none=1 | pass=0, wrong=3, pred_none=27 | 1001.8 |
| `soak03_s1_native_long_120k` | pass=11 | pass=29, pred_none=11 | pass=35 | pass=19, wrong=1, pred_none=10 | 731.7 |
| `arm_c1_concise_multistep_120k` | pass=11 | pass=34, pred_none=6 | pass=35 | pass=26, pred_none=4 | 528.3 |

## 5. Decode-Ceiling Sensitivity (`1,536` vs `960` Tokens on Identical Fresh Sealed v4 Items)

| Arm (`@1536` vs `@960`) | Δ Equiv. Rewrite Pair | Δ Ordinary Numerical | Δ Lean 4 | Δ All Clusters | 95% Cluster CI | p (2-sided) |
|---|---:|---:|---:|---:|---|---:|
| `frozen_inky_base_m1536_vs_m960` | +0.5000 | +0.4000 | +0.1000 | +0.2778 | [+0.1744, +0.4000] | 0.0000 |
| `parent_arm_b_100k_m1536_vs_m960` | +0.0000 | +0.0000 | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 1.0000 |
| `arm_c2_computeless_ctrl_120k_m1536_vs_m960` | +0.0000 | +0.0000 | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 1.0000 |
| `soak03_s1_native_long_120k_m1536_vs_m960` | +0.5000 | +0.4000 | +0.0000 | +0.2698 | [+0.1279, +0.4189] | 0.0010 |
| `arm_c1_concise_multistep_120k_m1536_vs_m960` | +0.1000 | +0.2333 | +0.0000 | +0.0873 | [+0.0229, +0.1615] | 0.0110 |

## 6. Compatibility & Artifacts
- Strictly independent of the MRMB adapter; do not merge math and MRMB adapters without a dedicated compatibility tournament.
- Manifests & receipts: `runs/inky-math-soak-04/{soak04_corpus_manifest,soak04_harvest_receipt,sealed_v4_manifest,soak04_summary}.json` and per-root `{dev,sealed_v4_m960,sealed_v4_m1536}_*_receipts.jsonl`.
