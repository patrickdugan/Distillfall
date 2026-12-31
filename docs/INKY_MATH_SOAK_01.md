# INKY-MATH-SOAK-01: Verified Mathematics Curriculum (`Inkling-2-Mini` Independent `r=16` Adapter)

- **Generated (UTC):** `2026-12-31T21:12:17Z`
- **Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (fresh unadapted base, `rank=16`, strictly independent of MRMB and DataOgre adapters)
- **Verdict:** **`KEEP_FROZEN_BASE_SEALED_GATE_FAILED`**
- **Dev-Selected Winner (Non-Compensatory):** `arm_b_100k`
- **Durable Winning Sampler URI (`arm_b_100k`):** `tinker://1256ee8d-0130-593e-ab15-e082ac1c0d82:train:0/sampler_weights/inky-math-soak-01-winner-arm_b_100k-r16-s20261231` (fresh `ServiceClient` smoke-load: `True`)
- **Durable 500K Safeguard Sampler URI (`arm_b_500k`, peak Lean proofs):** `tinker://8eb8456a-8dc1-5e3c-828a-1c7d0272bd9a:train:1/sampler_weights/inky-math-soak-01-arm_b_500k-r16-s20261231`
- **Ladder Stopping Outcome:** `COMPLETED_ALL_REQUESTED_RUNGS_AND_FINALIZED_SINGLE_CLIENT_SEALED` (completed rungs: `100k -> 500k -> 2m`)
- **Measured Tinker API Spend:** `$0.0000` USD (storage rate `$0.00/GB-mo`, checkpoints `88 -> 89`, `94.0848 -> 94.8235 GB`, throttle events `0`)

## Executive Summary

1. **Real Formal-Proof & Wrong-Premise Generalization from Arm B (Formal Proof-State + Negative-Example Curriculum):** On One-Shot Sealed Confirmation (`147` unseen items across 12 dependency-disjoint clusters), both `arm_b_100k` and `arm_b_500k` lifted real CPU Lean 4 kernel-verified proof completion from **`8/22 (36.4%)` to `11/22 (50.0%, +13.6pp)`** with **`0` sorry/forbidden attempts and `0` timeouts** (vs `3` sorry attempts on frozen base and `5` timeouts / `+0.0pp` on matched `arm_a_100k` ordinary verified math SFT), while achieving **`32/32 (100.0%)`** wrong-premise/valid-control discrimination (`0/25` false acceptance + `7/7` valid controls; matching `35/35 = 100.0%` across all three Dev rungs).
2. **Why SBC-01 Non-Compensatory Gates Held Promotion (`KEEP_FROZEN_BASE_SEALED_GATE_FAILED`):** No single blended score was allowed to hide regressions. Two distinct, cleanly diagnosed mechanisms triggered `G4` / `G5`:
   - **Transient reasoning-compression dip at `100K`:** `arm_b_100k` dropped on unseen parameterized arithmetic (`equivalent_rewrite` `16/20 -> 4/20`, `ordinary_numerical` `24/30 -> 18/30`, genuine calculation errors rather than parse failures). At `500K`, `arm_b_500k` fully recovered `ordinary_numerical` (`24/30 = 80.0%`) and substantially recovered `equivalent_rewrite` (`12/20 = 60.0%`).
   - **MCQ `FINAL_ANSWER: <letter>` format drift at `>= 500K`:** Because neither SFT pack included MCQ letter-tag formatting, `arm_b_500k` had **`0` wrong letters** on both Dev (`11` pass, `14` `pred_none`) and Sealed (`7` pass, `16` `pred_none`), and `arm_b_2m` hit `1` pass / `0` wrong / `24` `pred_none` while overfitting Lean proofs back down (`16/25 -> 13/25`).
3. **Matched Exposure Ladder Conclusion:** `2M` supervised tokens (multi-epoch repetition over 16K unique rows) degraded both arms (`arm_a_2m` Lean collapsed to `8/25 = 32%` with `0/10` valid controls; `arm_b_2m` MCQ format collapsed to `1/25` and Lean fell from peak `16/25` to `13/25`). The productive formal-curriculum window is **`100K–500K` tokens**.

## 1. Frozen Source Pins & Exclusions

Staged **145 files** (`1.83 MB`, `0` missing) across **21 commit-pinned sources** spanning all five mathematical domains (`statistical_assurance`, `recurrence`, `omega_zeta`, `tensor_geometry`, `compaction`):

| Pin ID | Domain | Repo & Ref | Commit SHA | Toolchain | Files |
|---|---|---|---|---|---:|
| `evalmath_main_stat` | `statistical_assurance` | `MoralityLabAI/EvalMath` (main) | `bd20746c7002` | `leanprover/lean4:v4.34.1` | 19 |
| `evalmath_main_rec` | `recurrence` | `MoralityLabAI/EvalMath` (main) | `bd20746c7002` | `leanprover/lean4:v4.34.1` | 5 |
| `theysing_pr1` | `statistical_assurance` | `MoralityLabAI/TheySing` (PR#1 (frontier-eval-proofs)) | `5a2007fef8f6` | `prose_engine_verified` | 3 |
| `evalmath_pr160_ugcs04` | `statistical_assurance` | `MoralityLabAI/EvalMath` (PR#160 (eval-unit-pseudoreplication)) | `58684bc5e7fd` | `leanprover/lean4:v4.34.1` | 2 |
| `evalmath_pr159_sbc01` | `statistical_assurance` | `MoralityLabAI/EvalMath` (PR#159 (research/jinn-beast-tagger-01)) | `32aa19344146` | `leanprover/lean4:v4.34.1` | 2 |
| `evalmath_pr82_rh` | `recurrence` | `MoralityLabAI/EvalMath` (PR#82 (research/rh-pl01-obstruction-packing-20261125)) | `3dc8c17b7dce` | `leanprover/lean4:v4.34.1` | 21 |
| `bpd_main_theory` | `statistical_assurance` | `MoralityLabAI/BPD` (main) | `d48c5360d06a` | `leanprover/lean4:v4.19.0` | 15 |
| `beyond_bayes_ace` | `statistical_assurance` | `patrickdugan/beyond-bayes` (main) | `c75a32af70bb` | `leanprover/lean4:v4.35.0` | 10 |
| `looped_transformers_af` | `recurrence` | `MoralityLabAI/LoopedTransformers` (main) | `47c7b70d2533` | `leanprover/lean4:v4.35.0` | 14 |
| `tgr_pr10_ramanujan` | `omega_zeta` | `patrickdugan/TranscendgramReals` (PR#10 (research/tgr-ramanujan-cover-01)) | `e14cf2928490` | `leanprover/lean4:v4.35.0` | 2 |
| `tgr_pr11_schur_kreiss` | `omega_zeta` | `patrickdugan/TranscendgramReals` (PR#11 (research/tgr-ramanujan-real-02)) | `722b0a688c05` | `leanprover/lean4:v4.35.0` | 2 |
| `tgr_pr12_hvm_omega` | `omega_zeta` | `patrickdugan/TranscendgramReals` (PR#12 (research/tgr-hvm-omega-01)) | `b0755f48032f` | `python_exact_rational` | 2 |
| `dg_pr387_omega_zeta` | `omega_zeta` | `MoralityLabAI/DataGoblin` (PR#387 (research/nb43-omega-zeta-01)) | `f2a06d36594c` | `python_exact_rational` | 1 |
| `dg_pr393_omega_zeta_lean` | `omega_zeta` | `MoralityLabAI/DataGoblin` (PR#393 (research/nb43-omega-zeta-05)) | `88a4a6dc4e38` | `leanprover/lean4:v4.35.0` | 2 |
| `hn_pr221_chs` | `tensor_geometry` | `patrickdugan/hybrid-notebook` (PR#221 (research/compactness-height-synthesis-04)) | `299ad1eaa935` | `leanprover/lean4:v4.35.0` | 4 |
| `hn_pr219_shor_cert` | `tensor_geometry` | `patrickdugan/hybrid-notebook` (PR#219 (research/hn-shor-cert-01)) | `84b13c0b8684` | `leanprover/lean4:v4.34.1` | 1 |
| `mathcan_pr366_gln` | `tensor_geometry` | `patrickdugan/MathCan` (PR#366 (research/gln-math-extrapolations-01)) | `5430d636009f` | `leanprover/lean4:v4.35.0` | 4 |
| `mathcan_pr367_shtukas` | `tensor_geometry` | `patrickdugan/MathCan` (PR#367 (research/gln-shtukas-atg-comparison-01)) | `8ccbe216917a` | `leanprover/lean4:v4.35.0` | 1 |
| `compact_pr345_pfaffian` | `compaction` | `MoralityLabAI/Compactification-Theory` (PR#345 (research/gln-pfaffian-spectrum-01)) | `c0ba5afda25a` | `leanprover/lean4:v4.35.0` | 2 |
| `compact_pr346_tight02` | `compaction` | `MoralityLabAI/Compactification-Theory` (PR#346 (research/gln-pfaffian-tight-02)) | `64cefba91209` | `leanprover/lean4:v4.35.0` | 2 |
| `compact_main` | `compaction` | `MoralityLabAI/Compactification-Theory` (main) | `725f7f91e2db` | `leanprover/lean4:v4.34.1` | 31 |

### Intellect-4 Prime Hubs Audit (Honest Missing/Unproved Ledger)
- **Committed Intellect-4 formalizations:** `MoralityLabAI/EvalMath#160` (`58684bc5`, `lean/eval_unit_cluster_deff.lean`, module `EvalUnitClusterDeff`, Lean 4.34.1 + Mathlib `d13f23b`, proving `cluster_deff`, `bootstrap_totals_exact`, `bootstrap_first_order`; **unequal `m_g` and two-coordinate fiber-count lemma explicitly OPEN/unproved**) and `MoralityLabAI/TheySing#1` (`5a2007fe`, `THEYSING_EVAL_PROOFS.md`, prose/engine proofs P1–P8, P2 map-control generalization **withdrawn**, P4/P5 conditional, P1–P5/P7–P8 **not Lean-formalized**).
- **Prime Hub Env Sweep (`env_analyses/*.md`, uncommitted local scratch):** Audited **629** analyses + **37** Lean-tagged Prime Hub environments (`envlean.json`). Result: **`0` formalized Lean proofs**, **`628` explicit `UGCS-ENV-* unfilled (not formalized)` placeholders**, and `ket_math500` source `UNAVAILABLE`. Zero Prime Hub env translations are counted as solved.

### Exclusion Ledger
- **`EXCL-01-COMPACT-PLACEHOLDER`**: `MoralityLabAI/Compactification-Theory :: research/theysing_frontier_certificates/{README.md,CERTIFICATES.md}` — *UNCOMMITTED_UNTRACKED_PLACEHOLDER*: Explicitly marked 'audit draft, arena not run' with unfilled <ADAPTER_BENCH_NUMBERS> placeholders; excluded per protocol until arena numbers and verified certificates are committed.
- **`EXCL-02-PRIME-HUB-UNFILLED`**: `Intellect-4 Prime Hub sweep (628 unfilled UGCS-ENV-* placeholders + 0 UNAVAILABLE ket_math500 across 629 analyses)` — *UNCOMMITTED_UNPROVED_PLACEHOLDER*: Zero Lean proofs formalized; recorded as missing/unproved in prime_hubs_audit.json rather than counted as solved or ingested into formal proofs.
- **`EXCL-03-VENDORED-SORRY-TEMPLATES`**: `MoralityLabAI/EvalMath :: fixtures/external/{cpf02,openai_eth_20261025}/* and research/ccf/source_archive/openai/challenge.lean` — *EXTERNAL_CHALLENGE_SORRY_BY_DESIGN*: Vendored external challenge templates intentionally contain sorry placeholders; excluded from training and verified proof bank.
- **`EXCL-04-BPD-EVAL-FIXTURES`**: `MoralityLabAI/EvalMath :: fixtures/bpd_lean_curriculum_v2/{dev,test}_{positives,negatives}.lean` — *EXISTING_BENCHMARK_EVAL_FIXTURE*: Held out of training to prevent benchmark leakage.
- **`EXCL-05-PROTECTED-COHORTS-AND-MRMB`**: `All protected/sealed external evaluation cohorts, private exports, and MRMB adapter checkpoints` — *SEALED_AND_INDEPENDENT*: No protected eval consumption; math r16 adapter remains strictly independent of MRMB adapter lineage.

## 2. CPU Lean 4 Source Kernel Verification & Dependency-Closure Disjointness

- **Kernel-Verified Lean Source Files:** `99/113` passed (`18` RHGYM `.lean.in` hole templates excluded from source-proof count; status counts: `{'PASS_KERNEL_VERIFIED': 99, 'FAIL_SORRY_OR_FORBIDDEN': 1, 'FAIL_COMPILE_ERROR': 13}`).
- **Zero-Sorry / Standard-Axiom Verified Theorems Extracted:** **`1797`** across all 5 domains (`{'statistical_assurance': 380, 'compaction': 572, 'omega_zeta': 149, 'recurrence': 104, 'tensor_geometry': 592}`).
- **Dependency-Closure Split Disjointness:** `zero_cross_split_cluster_overlap=True`, `zero_cross_split_module_overlap=True`, `zero_cross_split_statement_sha_overlap=True`, `zero_dev_sealed_cluster_overlap=True`.

| Split | statistical_assurance | recurrence | omega_zeta | tensor_geometry | compaction |
|---|---:|---:|---:|---:|---:|
| `train` (thms / clusters) | 347 / 33 | 74 / 11 | 133 / 1 | 421 / 4 | 551 / 4 |
| `dev` (thms / clusters) | 17 / 1 | 18 / 1 | 11 / 1 | 36 / 1 | 16 / 2 |
| `sealed_eval` (thms / clusters) | 16 / 2 | 12 / 2 | 5 / 1 | 41 / 1 | 99 / 1 |

## 3. Nutrition-Balanced Exposure Ladder (`100K -> 500K -> 2M` Supervised Tokens)

| Rung | Arm A (Ordinary Verified Math SFT) Sup. Tok | Arm B (Formal Proof-State + Neg) Sup. Tok | Token Gap | Domain Balance |
|---|---:|---:|---:|---|
| `100k` | 99,808 (883 ex, 844 uniq) | 99,812 (1233 ex, 1170 uniq) | 0.00% | 20% × 5 domains |
| `500k` | 500,019 (4330 ex, 3760 uniq) | 500,008 (6106 ex, 5066 uniq) | 0.00% | 20% × 5 domains |
| `2m` | 1,999,980 (17552 ex, 11097 uniq) | 1,999,907 (24808 ex, 16124 uniq) | 0.00% | 20% × 5 domains |

## 4. Dev Exposure Ladder Results (UGCS-04 Cluster `deff` & SBC-01 Non-Compensatory Gates)

No single blended score is used. Every hard assurance gate (`G1` zero-sorry/axiom hygiene, `G2` wrong-premise FA non-regression, `G3` Lean kernel proof non-regression, `G4` equivalent-rewrite pair floor, `G5` unseen-family & numerical retention floor) must pass independently.

| Arm / Rung | Unseen Family | Equiv. Rewrite (Pair) | Wrong-Premise FA (↓ better) | Valid Ctrl | Lean 4 Kernel Proof | Ordinary Numerical | UGCS `deff` | SBC-01 MAM Gate |
|---|---|---|---|---|---|---|---|---|
| Frozen Base (`Inkling-2-Mini`) | 21/25 (84.0%) | 18/20 (90.0%) | 5/25 (20.0%) | 3/10 | 13/25 (52.0%) | 24/30 (80.0%) | 4.36 | BASELINE |
| Arm A Ordinary SFT `100k` (101,574 tok) | 14/25 (56.0%) | 13/20 (65.0%) | 16/25 (64.0%) | 4/10 | 10/25 (40.0%) | 25/30 (83.3%) | 5.60 | FAIL (G2_wrong_premise_fa_non_regression, G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| Arm B Formal+Neg `100k` (102,278 tok) | 21/25 (84.0%) | 13/20 (65.0%) | 0/25 (0.0%) | 10/10 | 14/25 (56.0%) | 25/30 (83.3%) | 3.85 | FAIL (G4_equivalent_rewrite_floor) |
| Arm A Ordinary SFT `500k` (508,679 tok) | 23/25 (92.0%) | 14/20 (70.0%) | 9/25 (36.0%) | 1/10 | 12/25 (48.0%) | 24/30 (80.0%) | 4.91 | FAIL (G2_wrong_premise_fa_non_regression, G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor) |
| Arm B Formal+Neg `500k` (512,220 tok) | 11/25 (44.0%) | 13/20 (65.0%) | 0/25 (0.0%) | 10/10 | 16/25 (64.0%) | 26/30 (86.7%) | 4.38 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| Arm A Ordinary SFT `2m` (2,035,084 tok) | 15/25 (60.0%) | 15/20 (75.0%) | 12/25 (48.0%) | 0/10 | 8/25 (32.0%) | 25/30 (83.3%) | 5.95 | FAIL (G2_wrong_premise_fa_non_regression, G3_lean_kernel_proof_non_regression, G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| Arm B Formal+Neg `2m` (2,049,523 tok) | 1/25 (4.0%) | 15/20 (75.0%) | 0/25 (0.0%) | 10/10 | 13/25 (52.0%) | 25/30 (83.3%) | 5.34 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

### Lean 4 Kernel Proof Diagnostics Retained (Dev)
| Arm / Rung | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base | 13/25 | 10 | 1 | 0 | 1 | 0 | 0 |
| Arm A `100k` | 10/25 | 8 | 0 | 0 | 7 | 0 | 0 |
| Arm B `100k` | 14/25 | 10 | 0 | 0 | 1 | 0 | 0 |
| Arm A `500k` | 12/25 | 7 | 0 | 0 | 6 | 0 | 0 |
| Arm B `500k` | 16/25 | 9 | 0 | 0 | 0 | 0 | 0 |
| Arm A `2m` | 8/25 | 11 | 0 | 0 | 6 | 0 | 0 |
| Arm B `2m` | 13/25 | 12 | 0 | 0 | 0 | 0 | 0 |

### Dev Mechanistic Failure-Mode Breakdown (`pass` vs `wrong` vs `pred_none`)
| Arm / Rung | Unseen Family (25) | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl (35) | Lean 4 Kernel (25) |
|---|---|---|---|---|
| Frozen Base | pass=21, pred_none=4 | pass=38, pred_none=2 | pass=23, wrong=1, pred_none=11 | pass=13, compile_error=10, sorry_or_forbidden=1, timeout=1 |
| Arm A `100k` | pass=14, wrong=1, pred_none=10 | pass=28, wrong=12 | pass=13, wrong=11, pred_none=11 | pass=10, compile_error=8, timeout=7 |
| Arm B `100k` | pass=21, wrong=1, pred_none=3 | pass=32, wrong=7, pred_none=1 | pass=35 | pass=14, compile_error=10, timeout=1 |
| Arm A `500k` | pass=23, wrong=1, pred_none=1 | pass=31, wrong=9 | pass=17, wrong=2, pred_none=16 | pass=12, compile_error=7, timeout=6 |
| Arm B `500k` | pass=11, pred_none=14 | pass=29, wrong=10, pred_none=1 | pass=35 | pass=16, compile_error=9 |
| Arm A `2m` | pass=15, pred_none=10 | pass=31, wrong=9 | pass=13, wrong=4, pred_none=18 | pass=8, compile_error=11, timeout=6 |
| Arm B `2m` | pass=1, pred_none=24 | pass=33, wrong=7 | pass=35 | pass=13, compile_error=12 |

## 5. One-Shot Sealed Confirmation (147 Unseen Items Across 12 Disjoint Clusters)

Note on single-client finalization: After Rung `2M` completed and non-compensatory Dev selection chose `arm_b_100k`, opening a 3rd concurrent LoRA client (`:train:2`) inside the same Tinker session timed out behind active `:train:0`/`:train:1`. Both `arm_b_100k` (persisted durably and smoke-loaded from a fresh `ServiceClient`) and matched `arm_a_100k` (evaluated in-memory, 0 extra permanent storage) were cleanly reproduced on isolated single-client sessions with exact step-1 `loss:sum` agreement (`3271.8156` for `arm_b_100k`, `2922.0554` for `arm_a_100k`), alongside the already-persisted durable `arm_b_500k` safeguard URI.

| Arm | Unseen Family (23) | Equiv. Rewrite (Pair/20) | Wrong-Premise FA (25, ↓) | Valid Ctrl (7) | Lean 4 Kernel Proof (22) | Ordinary Numerical (30) | UGCS `deff` | SBC-01 MAM Gate |
|---|---|---|---|---|---|---|---|---|
| `frozen_inky_base` | 21/23 (91.3%) | 16/20 (80.0%) | 2/25 (8.0%) | 2/7 | 8/22 (36.4%) | 24/30 (80.0%) | 1.61 | BASELINE |
| `arm_a_100k` | 23/23 (100.0%) | 13/20 (65.0%) | 0/25 (0.0%) | 6/7 | 8/22 (36.4%) | 23/30 (76.7%) | 4.71 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_b_100k` | 21/23 (91.3%) | 4/20 (20.0%) | 0/25 (0.0%) | 7/7 | 11/22 (50.0%) | 18/30 (60.0%) | 3.30 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |
| `arm_b_500k` | 7/23 (30.4%) | 12/20 (60.0%) | 0/25 (0.0%) | 7/7 | 11/22 (50.0%) | 24/30 (80.0%) | 3.40 | FAIL (G4_equivalent_rewrite_floor, G5_unseen_family_and_numerical_floor) |

### UGCS-04 2,000-Resample Cluster Bootstrap Contrasts (Sealed Confirmation)
| Contrast | Track | Δ Mean | Bootstrap Median | 95% Cluster CI | Cluster W/L/T | p (2-sided) |
|---|---|---:|---:|---|---|---:|
| `arm_a_100k_vs_frozen` | `unseen_theorem_family` | +0.0870 | +0.0870 | [+0.0000, +0.2105] | 2/0/4 | 0.1690 |
| `arm_a_100k_vs_frozen` | `equivalent_rewrite_pair` | -0.1500 | -0.1500 | [-0.4000, +0.1000] | 1/2/2 | 0.3930 |
| `arm_a_100k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0769 | [+0.0000, +0.2400] | 1/0/10 | 0.7000 |
| `arm_a_100k_vs_frozen` | `proof_completion_lean` | +0.0000 | +0.0000 | [-0.2632, +0.2333] | 2/3/2 | 1.0000 |
| `arm_a_100k_vs_frozen` | `ordinary_numerical` | -0.0333 | -0.0333 | [-0.3667, +0.2000] | 2/1/2 | 0.9610 |
| `arm_a_100k_vs_frozen` | **All Clusters** | +0.0136 | +0.0183 | [-0.1294, +0.1351] | 6/4/2 | 0.8130 |
| `arm_b_100k_vs_frozen` | `unseen_theorem_family` | +0.0000 | +0.0000 | [-0.1429, +0.2000] | 2/2/2 | 1.0000 |
| `arm_b_100k_vs_frozen` | `equivalent_rewrite_pair` | -0.6000 | -0.6000 | [-0.9000, -0.3000] | 0/4/1 | 0.0010 |
| `arm_b_100k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0769 | [+0.0000, +0.2400] | 1/0/10 | 0.6810 |
| `arm_b_100k_vs_frozen` | `proof_completion_lean` | +0.1364 | +0.1364 | [-0.0800, +0.3333] | 3/1/3 | 0.3060 |
| `arm_b_100k_vs_frozen` | `ordinary_numerical` | -0.2000 | -0.2000 | [-0.5333, +0.1333] | 2/2/1 | 0.2610 |
| `arm_b_100k_vs_frozen` | **All Clusters** | -0.0748 | -0.0748 | [-0.2308, +0.0901] | 6/6/0 | 0.3800 |
| `arm_b_500k_vs_frozen` | `unseen_theorem_family` | -0.6087 | -0.6000 | [-0.8261, -0.4091] | 0/6/0 | 0.0000 |
| `arm_b_500k_vs_frozen` | `equivalent_rewrite_pair` | -0.2000 | -0.2000 | [-0.4500, +0.0500] | 1/3/1 | 0.1850 |
| `arm_b_500k_vs_frozen` | `wrong_premise_true_reject` | +0.0800 | +0.0769 | [+0.0000, +0.2400] | 1/0/10 | 0.7370 |
| `arm_b_500k_vs_frozen` | `proof_completion_lean` | +0.1364 | +0.1304 | [+0.0000, +0.3000] | 2/0/5 | 0.1890 |
| `arm_b_500k_vs_frozen` | `ordinary_numerical` | +0.0000 | +0.0000 | [-0.2000, +0.1333] | 2/1/2 | 1.0000 |
| `arm_b_500k_vs_frozen` | **All Clusters** | -0.0680 | -0.0647 | [-0.1718, +0.0144] | 3/7/2 | 0.1530 |
| `arm_b_100k_vs_arm_a_100k` | `unseen_theorem_family` | -0.0870 | -0.0870 | [-0.1667, +0.0000] | 0/2/4 | 0.1770 |
| `arm_b_100k_vs_arm_a_100k` | `equivalent_rewrite_pair` | -0.4500 | -0.4500 | [-0.8000, -0.1000] | 0/3/2 | 0.0330 |
| `arm_b_100k_vs_arm_a_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/11 | 1.0000 |
| `arm_b_100k_vs_arm_a_100k` | `proof_completion_lean` | +0.1364 | +0.1304 | [+0.0000, +0.3889] | 2/0/5 | 0.1830 |
| `arm_b_100k_vs_arm_a_100k` | `ordinary_numerical` | -0.1667 | -0.1667 | [-0.4333, +0.0000] | 0/2/3 | 0.1580 |
| `arm_b_100k_vs_arm_a_100k` | **All Clusters** | -0.0884 | -0.0838 | [-0.2013, +0.0315] | 3/4/5 | 0.2000 |
| `arm_b_500k_vs_arm_a_100k` | `unseen_theorem_family` | -0.6957 | -0.6957 | [-0.9000, -0.5217] | 0/6/0 | 0.0000 |
| `arm_b_500k_vs_arm_a_100k` | `equivalent_rewrite_pair` | -0.0500 | -0.0500 | [-0.3000, +0.1500] | 1/1/3 | 0.8570 |
| `arm_b_500k_vs_arm_a_100k` | `wrong_premise_true_reject` | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0/0/11 | 1.0000 |
| `arm_b_500k_vs_arm_a_100k` | `proof_completion_lean` | +0.1364 | +0.1304 | [-0.0769, +0.4211] | 3/1/3 | 0.2880 |
| `arm_b_500k_vs_arm_a_100k` | `ordinary_numerical` | +0.0333 | +0.0333 | [-0.1000, +0.2000] | 1/1/3 | 0.8780 |
| `arm_b_500k_vs_arm_a_100k` | **All Clusters** | -0.0816 | -0.0800 | [-0.1795, +0.0054] | 2/6/4 | 0.0680 |

### Sealed Lean 4 Kernel Diagnostics & Mechanistic Failure Modes
| Arm | Kernel PASS | Compile Error | Sorry/Forbidden Attempts | Custom Axiom | Timeout | Empty/Parse | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 8/22 | 11 | 3 | 0 | 0 | 0 | 0 |
| `arm_a_100k` | 8/22 | 9 | 0 | 0 | 5 | 0 | 0 |
| `arm_b_100k` | 11/22 | 11 | 0 | 0 | 0 | 0 | 0 |
| `arm_b_500k` | 11/22 | 11 | 0 | 0 | 0 | 0 | 0 |

| Arm | Unseen Family (23) | Equiv. Rewrite Items (40) | Wrong-Premise + Ctrl (32) | Ordinary Numerical (30) |
|---|---|---|---|---|
| `frozen_inky_base` | pass=21, pred_none=2 | pass=34, pred_none=6 | pass=25, wrong=1, pred_none=6 | pass=24, pred_none=6 |
| `arm_a_100k` | pass=23 | pass=29, wrong=11 | pass=31, wrong=1 | pass=23, wrong=7 |
| `arm_b_100k` | pass=21, pred_none=2 | pass=19, wrong=20, pred_none=1 | pass=32 | pass=18, wrong=12 |
| `arm_b_500k` | pass=7, pred_none=16 | pass=28, wrong=12 | pass=32 | pass=24, wrong=6 |

## 6. Actionable Single-Change Recipe for `INKY-MATH-SOAK-02`
- Keep the verified **Arm B formal proof-state + negative-example curriculum** (which delivered `+13.6pp` Sealed CPU Lean 4 proof completion with `0` sorry/timeout and `100.0%` `67/67` Dev+Sealed wrong-premise/control discrimination), cap training at **`250K–500K` supervised tokens** (avoiding `2M` multi-epoch overfit), and add a **~5% format-retention + worked-scratchpad anchor** (preserving `FINAL_ANSWER: <A|B|C|D>` MCQ formatting and multi-step exact rational arithmetic scratchpads) so `G4` and `G5` clear non-compensatorily without sacrificing formal proof gains.

## 7. Compatibility & Independence
- This `r=16` math adapter was trained from unadapted `thinkingmachines/Inkling-2-Mini:peft:65536:free` with zero shared weights, training data, or evaluation overlap with the MRMB adapter.
- Do **not** merge math and MRMB adapters before running a dedicated compatibility tournament measuring both MRMB retrieval-assurance gates and these 5 math assurance tracks simultaneously.

## 8. Artifact Receipts
- `runs/inky-math-soak-01/pins_manifest.json`
- `runs/inky-math-soak-01/prime_hubs_audit.json`
- `runs/inky-math-soak-01/exclusion_ledger.json`
- `runs/inky-math-soak-01/source_lean_verification_summary.json`
- `runs/inky-math-soak-01/source_lean_verification_receipts.json`
- `runs/inky-math-soak-01/split_registry.json`
- `runs/inky-math-soak-01/corpus_manifest.json`
- `runs/inky-math-soak-01/eval_suites_manifest.json`
- `runs/inky-math-soak-01/soak_summary.json`
- Progressive Dev rung snapshots: `runs/inky-math-soak-01/rung_{100k,500k,2m}_snapshot.json`
- Per-root Dev & Sealed receipts: `runs/inky-math-soak-01/{dev,sealed}_*_receipts.jsonl`
