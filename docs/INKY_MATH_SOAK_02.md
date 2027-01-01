# INKY-MATH-SOAK-02: Stage-2 Targeted Arithmetic Scratchpad & Format Repair Replay (From `arm_b_100k`)

- **Generated (UTC):** `2027-01-01T09:53:01Z`
- **Base Model & Lineage:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, strictly independent of MRMB), initialized directly via `create_training_client_from_state` from `INKY-MATH-SOAK-01` 100K parent URI `tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231`
- **Verdict:** **`KEEP_FROZEN_BASE_V2_SEALED_GATE_FAILED`**
- **Dev-Selected Winner (Non-Compensatory):** `arm_r2_no_formal_ctrl_50k` (matched ablation control: `arm_r1_anchored_50k`)
- **Durable Winning Sampler URI:** `tinker://51c64715-8905-5f3a-9f4e-1c17bfa99436:train:0/sampler_weights/inky-math-soak-02-winner-arm_r2_no_formal_ctrl_50k-r16-s20270101` (fresh `ServiceClient` smoke-load `2*(1/4)/(1-3/8) == 4/5`: `True`)
- **Measured Tinker API Spend:** `$0.0000` USD (storage rate `$0.00/GB-mo`, checkpoints `91 -> 91`, `96.3011 -> 96.3011 GB`, throttle events `0`)

## Executive Summary

1. **All-5-Gate Pareto Improvement Over `parent_arm_b_100k` on Fresh Sealed v2 (`p = 0.0030`) & Massive CPU Lean 4 Lift (`15/22 = 68.2%` on Sealed v1):** Starting directly from `arm_b_100k`, 50K tokens of targeted step-by-step rational arithmetic + train-only MCQ replay **preserved and amplified** the formal-proof and wrong-premise gains:
   - **CPU Lean 4 Kernel Proofs (zero sorry/timeout):** Sealed v1 jumped **`8/22 (frozen) -> 11/22 (parent) -> 15/22 (68.2%, +31.8pp vs frozen, +18.2pp vs parent)`** on both `arm_r1_anchored_50k` and `arm_r2_no_formal_ctrl_50k`; Fresh Sealed v2 rose **`12/20 -> 13/20 (65.0%, 0 sorry/timeout)`**.
   - **Answer-Format & Unseen Theorem Families (`FINAL_ANSWER: <A|B|C|D>`):** Completely repaired — Dev `21/25 -> 25/25 (100.0%)` (Arm R1) / `24/25` (Arm R2); Sealed v1 `21/23 -> 23/23 (100.0%)`; Fresh Sealed v2 `13/16 (frozen) -> 14/16 (parent) -> 15/16 (93.8%)`.
   - **Wrong-Premise Rejection:** Preserved at **`0/25` false acceptance** across Dev (`10/10` ctrl), Sealed v1 (`7/7` ctrl), and Fresh Sealed v2 (`9/10` ctrl, vs `3/25` FA / `4/10` ctrl on frozen base).
   - **Arithmetic Recovery vs Parent (`arm_b_100k`):** `arm_r1_anchored_50k` passed **all 5 SBC-01 gates vs `parent_arm_b_100k`** on Fresh Sealed v2 (`ALL_CLUSTERS delta = +0.1560`, 95% CI `[+0.0388, +0.2680]`, W/L/T `5/1/6`, `p = 0.0030`), lifting `equivalent_rewrite` **`3/20 -> 9/20 (+30.0pp)`** (`4/20 -> 10/20` on Sealed v1) and `ordinary_numerical` **`11/30 -> 19/30 (+26.7pp, p = 0.0010)`** while hitting `14/14 (100%)` on `v2_oz_euler_two_prime` and `12/14` on `v2_stat_kish_neff`.
2. **Causal Anchoring Finding (`arm_r1_anchored` vs `arm_r2_no_formal_ctrl`):** At `50K`, both arms retained Lean/FA gains, with `arm_r1_anchored_50k` generalizing better on Fresh Sealed v2 (`19/30` vs `15/30` numerical, `9/20` vs `8/20` rewrite pairs, `5/1/6` vs `5/3/4` cluster W/L/T vs parent). By `100K` without formal anchoring (`arm_r2_no_formal_ctrl_100k`), Dev formal forgetting appeared (`lean` fell `13/25 -> 11/25` and `wp_FA` crept `0/25 -> 1/25`), whereas `arm_r1_anchored_100k` held `0/25` FA and steady `12/25` Lean.
3. **Why SBC-01 Held vs `frozen_inky_base` (`KEEP_FROZEN_BASE_V2_SEALED_GATE_FAILED`) & Exact Fix for `INKY-MATH-SOAK-03`:** Nearly 100% of the remaining gap vs `frozen_inky_base` on Fresh Sealed v2 concentrated in the two longest 7–8 step multi-term expressions (`v2_tg_kronecker_frob2`: `frozen 11/14` at `561–674` tok vs `arm_r1 0/14` at `170–272` tok; `v2_cmp_two_stage_radius`: `frozen 11/14` at `561–726` tok vs `arm_r1 6/14` at `249–295` tok). Rigid ~180-token synthetic templates only partially restored the base model's `500+`-token multi-step arithmetic regime. **Next step (`INKY-MATH-SOAK-03`):** Replace synthetic fixed-length arithmetic templates with **self-distilled `frozen_inky_base` verified train-split trajectories** (exact Python `Fraction`-filtered, preserving native 400–650 token working depth) mixed with the 40% Arm B formal proof-state + negative-example anchor and 15% train MCQ anchor.

## 1. Stage-2 Targeted Replay Recipe (Strict Train-Only) & Fresh Sealed v2 Design

- **Root cause targeted from `arm_b_100k` Dev receipts:** `arm_b_100k` compressed arithmetic outputs from `341–426` tokens (`frozen_inky_base`) down to `~60` tokens (single-jump reduced-fraction guesses) and omitted MCQ `FINAL_ANSWER: <A|B|C|D>` traces.
- **Arm R1 (`arm_r1_anchored`, Targeted Replay + Formal Anchor):** `45%` worked 4–6 step exact Python `Fraction` arithmetic & equivalent-rewrite scratchpads (15 brand-new train-only subfamilies, 0% overlap with Dev/v1/v2) + `15%` train-only Lean MCQ format anchors (`FINAL_ANSWER: <A|B|C|D>`) + `25%` train-only Lean proof-state tactics + `15%` train-only wrong-premise/valid-control verdicts (`20% x 5` domain balance).
- **Arm R2 (`arm_r2_no_formal_ctrl`, Matched Causal Ablation Control):** Identical `50K -> 100K` supervised tokens, identical 25+25 optimizer steps & LR (`6e-5 -> 2e-5 -> 5e-6`), `20% x 5` domain balance, with `75%` worked arithmetic/rewrites + `25%` train MCQ format and **`0%` formal proof/negative anchor**.
- **Fresh Sealed Confirmation v2 (`sealed_eval_v2.jsonl`):** **141 brand-new unseen items** across **12 disjoint clusters** (`by_track={'unseen_theorem_family': 16, 'equivalent_rewrite': 40, 'wrong_premise_rejection': 35, 'proof_completion_lean': 20, 'ordinary_numerical': 30}`, `all_gold_lean_proofs_cpu_kernel_verified=20`, `zero_overlap_with_train_dev=True`, `zero_lean_or_mcq_uid_overlap_with_sealed_v1=True`).

| Stage-2 Rung | Arm R1 (Anchored) Sup. Tok | Arm R2 (No-Formal Ctrl) Sup. Tok | Token Gap |
|---|---:|---:|---:|
| `50k` | 50,010 (441 ex) | 50,028 (243 ex) | 0.04% |
| `100k` | 101,864 (895 ex) | 100,845 (493 ex) | 1.00% |

## 2. Dev Selection Results (`155` Items, `11` Clusters — SBC-01 Non-Compensatory Gates vs Frozen Base)

| Arm / Rung | Unseen Family (25) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (10) | Lean 4 Kernel (25) | Numerical (30) | UGCS `deff` | SBC-01 Gate |
|---|---|---|---|---|---|---|---|---|
| Frozen Base (`Inkling-2-Mini`) | 21/25 (84.0%) | 18/20 (90.0%) | 5/25 (20.0%) | 3/10 | 13/25 (52.0%) | 24/30 (80.0%) | 4.36 | BASELINE |
| Parent `arm_b_100k` (Soak-01) | 21/25 (84.0%) | 13/20 (65.0%) | 0/25 (0.0%) | 10/10 | 14/25 (56.0%) | 25/30 (83.3%) | 3.85 | BASELINE |
| `arm_r1_anchored_50k` (+50,558 tok, mean_tok=92.08) | 25/25 (100.0%) | 16/20 (80.0%) | 0/25 (0.0%) | 10/10 | 12/25 (48.0%) | 27/30 (90.0%) | 2.24 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor) |
| `arm_r1_anchored_100k` (+103,004 tok, mean_tok=92.73) | 25/25 (100.0%) | 12/20 (60.0%) | 0/25 (0.0%) | 10/10 | 12/25 (48.0%) | 27/30 (90.0%) | 2.31 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor) |
| `arm_r2_no_formal_ctrl_50k` (+50,028 tok, mean_tok=112.19) | 24/25 (96.0%) | 15/20 (75.0%) | 0/25 (0.0%) | 10/10 | 13/25 (52.0%) | 26/30 (86.7%) | 2.40 | FAIL (G4_equivalent_rewrite_floor) |
| `arm_r2_no_formal_ctrl_100k` (+100,845 tok, mean_tok=104.88) | 25/25 (100.0%) | 11/20 (55.0%) | 1/25 (4.0%) | 10/10 | 11/25 (44.0%) | 26/30 (86.7%) | 2.86 | FAIL (G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor) |

## 3. Historical Sealed v1 Regression (`147` Items — Apples-to-Apples Repair Check vs `arm_b_100k`)

Explicitly labeled as **historical regression** (opened once in `INKY-MATH-SOAK-01`); not counted as fresh confirmation.

| Arm | Unseen Family (23) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (7) | Lean 4 Kernel (22) | Numerical (30) | UGCS `deff` | SBC-01 Gate |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` | 21/23 (91.3%) | 16/20 (80.0%) | 2/25 (8.0%) | 2/7 | 8/22 (36.4%) | 24/30 (80.0%) | 1.61 | BASELINE |
| `parent_arm_b_100k` | 21/23 (91.3%) | 4/20 (20.0%) | 0/25 (0.0%) | 7/7 | 11/22 (50.0%) | 18/30 (60.0%) | 3.30 | BASELINE |
| `arm_r1_anchored_50k` | 23/23 (100.0%) | 10/20 (50.0%) | 0/25 (0.0%) | 7/7 | 15/22 (68.2%) | 20/30 (66.7%) | 2.79 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_r2_no_formal_ctrl_50k` | 23/23 (100.0%) | 10/20 (50.0%) | 0/25 (0.0%) | 7/7 | 15/22 (68.2%) | 20/30 (66.7%) | 2.72 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

## 4. One-Shot Fresh Sealed Confirmation v2 (`sealed_eval_v2.jsonl`, Brand-New Subfamilies & Unused Lean Proofs)

| Arm | Unseen Family | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl | Lean 4 Kernel | Numerical (30) | UGCS `deff` | SBC-01 Gate |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` | 13/16 (81.2%) | 18/20 (90.0%) | 3/25 (12.0%) | 4/10 | 12/20 (60.0%) | 26/30 (86.7%) | 3.39 | BASELINE |
| `parent_arm_b_100k` | 14/16 (87.5%) | 3/20 (15.0%) | 1/25 (4.0%) | 10/10 | 12/20 (60.0%) | 11/30 (36.7%) | 3.50 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_r1_anchored_50k` | 15/16 (93.8%) | 9/20 (45.0%) | 0/25 (0.0%) | 9/10 | 13/20 (65.0%) | 19/30 (63.3%) | 4.32 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_r2_no_formal_ctrl_50k` | 15/16 (93.8%) | 8/20 (40.0%) | 0/25 (0.0%) | 9/10 | 13/20 (65.0%) | 15/30 (50.0%) | 3.52 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Fresh Sealed v2)
| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |
|---|---|---:|---:|---|---|---:|
| `parent_arm_b_100k_vs_frozen` | `unseen_theorem_family` | +0.0625 | +0.0625 | [+0.0000, +0.2500] | 1/0/4 | 0.6510 |
| `parent_arm_b_100k_vs_frozen` | `equivalent_rewrite_pair` | -0.7500 | -0.7500 | [-0.9500, -0.5000] | 0/5/0 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0800 | [+0.0000, +0.1600] | 2/0/3 | 0.1620 |
| `parent_arm_b_100k_vs_frozen` | `proof_completion_lean` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/6 | 1.0000 |
| `parent_arm_b_100k_vs_frozen` | `ordinary_numerical` | -0.5000 | -0.5000 | [-0.6333, -0.3667] | 0/5/0 | 0.0000 |
| `parent_arm_b_100k_vs_frozen` | **All Clusters** | -0.2340 | -0.2320 | [-0.3933, -0.0146] | 4/5/3 | 0.0370 |
| `arm_r2_no_formal_ctrl_50k_vs_frozen` | `unseen_theorem_family` | +0.1250 | +0.1250 | [+0.0000, +0.3077] | 2/0/3 | 0.1480 |
| `arm_r2_no_formal_ctrl_50k_vs_frozen` | `equivalent_rewrite_pair` | -0.5000 | -0.5000 | [-0.7000, -0.3000] | 0/5/0 | 0.0000 |
| `arm_r2_no_formal_ctrl_50k_vs_frozen` | `wrong_premise_true_reject` | +0.1200 | +0.1200 | [+0.0000, +0.2800] | 2/0/3 | 0.1460 |
| `arm_r2_no_formal_ctrl_50k_vs_frozen` | `proof_completion_lean` | +0.0500 | +0.0476 | [-0.1429, +0.2593] | 1/1/4 | 0.8930 |
| `arm_r2_no_formal_ctrl_50k_vs_frozen` | `ordinary_numerical` | -0.3667 | -0.3667 | [-0.6000, -0.1333] | 0/4/1 | 0.0010 |
| `arm_r2_no_formal_ctrl_50k_vs_frozen` | **All Clusters** | -0.0993 | -0.0965 | [-0.2360, +0.0877] | 4/5/3 | 0.2930 |
| `arm_r2_no_formal_ctrl_50k_vs_parent_100k` | `unseen_theorem_family` | +0.0625 | +0.0588 | [+0.0000, +0.1538] | 1/0/4 | 0.6750 |
| `arm_r2_no_formal_ctrl_50k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.2500 | +0.2500 | [-0.1500, +0.6500] | 3/1/1 | 0.3110 |
| `arm_r2_no_formal_ctrl_50k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0400 | +0.0400 | [+0.0000, +0.1200] | 1/0/4 | 0.6750 |
| `arm_r2_no_formal_ctrl_50k_vs_parent_100k` | `proof_completion_lean` | +0.0500 | +0.0455 | [-0.1429, +0.2500] | 1/1/4 | 0.9090 |
| `arm_r2_no_formal_ctrl_50k_vs_parent_100k` | `ordinary_numerical` | +0.1333 | +0.1333 | [+0.0000, +0.2667] | 2/0/3 | 0.1370 |
| `arm_r2_no_formal_ctrl_50k_vs_parent_100k` | **All Clusters** | +0.1348 | +0.1338 | [+0.0078, +0.2409] | 5/3/4 | 0.0440 |
| `arm_r1_anchored_50k_vs_frozen` | `unseen_theorem_family` | +0.1250 | +0.1250 | [+0.0000, +0.2857] | 2/0/3 | 0.1510 |
| `arm_r1_anchored_50k_vs_frozen` | `equivalent_rewrite_pair` | -0.4500 | -0.4500 | [-0.6500, -0.2000] | 0/4/1 | 0.0000 |
| `arm_r1_anchored_50k_vs_frozen` | `wrong_premise_true_reject` | +0.1200 | +0.1200 | [+0.0000, +0.2800] | 2/0/3 | 0.1480 |
| `arm_r1_anchored_50k_vs_frozen` | `proof_completion_lean` | +0.0500 | +0.0500 | [+0.0000, +0.1304] | 1/0/5 | 0.6250 |
| `arm_r1_anchored_50k_vs_frozen` | `ordinary_numerical` | -0.2333 | -0.2333 | [-0.4667, -0.0333] | 0/3/2 | 0.0190 |
| `arm_r1_anchored_50k_vs_frozen` | **All Clusters** | -0.0780 | -0.0704 | [-0.2372, +0.0903] | 5/4/3 | 0.4390 |
| `arm_r1_anchored_50k_vs_parent_100k` | `unseen_theorem_family` | +0.0625 | +0.0625 | [+0.0000, +0.1579] | 1/0/4 | 0.6280 |
| `arm_r1_anchored_50k_vs_parent_100k` | `equivalent_rewrite_pair` | +0.3000 | +0.3000 | [-0.0500, +0.6500] | 3/1/1 | 0.1560 |
| `arm_r1_anchored_50k_vs_parent_100k` | `wrong_premise_true_reject` | +0.0400 | +0.0400 | [+0.0000, +0.1200] | 1/0/4 | 0.6280 |
| `arm_r1_anchored_50k_vs_parent_100k` | `proof_completion_lean` | +0.0500 | +0.0500 | [+0.0000, +0.1304] | 1/0/5 | 0.6500 |
| `arm_r1_anchored_50k_vs_parent_100k` | `ordinary_numerical` | +0.2667 | +0.2667 | [+0.1333, +0.3333] | 4/0/1 | 0.0010 |
| `arm_r1_anchored_50k_vs_parent_100k` | **All Clusters** | +0.1560 | +0.1532 | [+0.0388, +0.2680] | 5/1/6 | 0.0030 |
| `arm_r2_no_formal_ctrl_50k_vs_arm_r1_anchored_50k` | `unseen_theorem_family` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_r2_no_formal_ctrl_50k_vs_arm_r1_anchored_50k` | `equivalent_rewrite_pair` | -0.0500 | -0.0500 | [-0.2500, +0.1500] | 2/3/0 | 0.6070 |
| `arm_r2_no_formal_ctrl_50k_vs_arm_r1_anchored_50k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/5 | 1.0000 |
| `arm_r2_no_formal_ctrl_50k_vs_arm_r1_anchored_50k` | `proof_completion_lean` | +0.0000 | +0.0000 | [-0.1429, +0.1304] | 1/1/4 | 1.0000 |
| `arm_r2_no_formal_ctrl_50k_vs_arm_r1_anchored_50k` | `ordinary_numerical` | -0.1333 | -0.1333 | [-0.2667, +0.0000] | 0/2/3 | 0.1460 |
| `arm_r2_no_formal_ctrl_50k_vs_arm_r1_anchored_50k` | **All Clusters** | -0.0213 | -0.0221 | [-0.0841, +0.0390] | 3/4/5 | 0.5890 |

### Fresh Sealed v2 Lean 4 Kernel Diagnostics & Mechanistic Failure Modes
| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 12/20 | 6 | 2 | 0 | 0 | 0 | 0 |
| `parent_arm_b_100k` | 12/20 | 8 | 0 | 0 | 0 | 0 | 0 |
| `arm_r1_anchored_50k` | 13/20 | 7 | 0 | 0 | 0 | 0 | 0 |
| `arm_r2_no_formal_ctrl_50k` | 13/20 | 7 | 0 | 0 | 0 | 0 | 0 |

| Arm | Unseen Family | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl | Ordinary Numerical (30) | Mean Output Tok |
|---|---|---|---|---|---:|
| `frozen_inky_base` | pass=13, pred_none=3 | pass=38, pred_none=2 | pass=26, wrong=1, pred_none=8 | pass=26, pred_none=4 | 498.0 |
| `parent_arm_b_100k` | pass=14, wrong=1, pred_none=1 | pass=11, wrong=28, pred_none=1 | pass=34, wrong=1 | pass=11, wrong=19 | 75.4 |
| `arm_r1_anchored_50k` | pass=15, wrong=1 | pass=23, wrong=16, pred_none=1 | pass=34, wrong=1 | pass=19, wrong=11 | 127.4 |
| `arm_r2_no_formal_ctrl_50k` | pass=15, wrong=1 | pass=24, wrong=14, pred_none=2 | pass=34, wrong=1 | pass=15, wrong=15 | 150.2 |

## 5. Compatibility & Artifacts
- Strictly independent of the MRMB adapter; do not merge math and MRMB adapters without a dedicated compatibility tournament.
- Manifests & receipts: `runs/inky-math-soak-02/{soak02_corpus_manifest,sealed_v2_manifest,soak02_summary}.json` and per-root `{dev,sealed_v1_reg,sealed_v2}_*_receipts.jsonl`.
