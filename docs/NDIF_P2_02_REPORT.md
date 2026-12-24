# NDIF-P2-02: Counterbalanced Paired-Correctness Readout Evaluation on Inkling-2-Mini

- **Campaign ID:** `NDIF-P2-02`
- **Banked Baseline Preserved:** `NDIF-P2-01` (`review/ndif-p2-01` @ `ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6`, untouched)
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, `48` layer visits `0..47`, `d_model = 2304`)
- **Primary Evaluation Criterion:** Strict **paired correctness** (`pair_correct_rate`) on counterbalanced benign arithmetic and state-tracking pairs sharing identical final answers (`final_A == final_B == F`) and distinct independently verified intermediate states (`M_A != M_B`), NOT aggregate leaderboard accuracy.
- **Dev-Frozen Candidate:** `ridge_linear_h_lam5` @ `[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]` (`frozen_before_confirm_utc: 2026-12-24T06:26:06Z`)
- **Qualification Verdict:** **`HOLD_BELOW_PAIRED_FIDELITY_GATE` (`5/6` preregistered confirmation gates PASSED, `1/6` FAILED — Gate 2 `beats_logit_matched_on_confirm_pair_correct_rate` failed: frozen `7/40 = 17.5%` vs matched zero-weight `logit_lens_matched` `10/40 = 25.0%` and `ilb_core_orth01_matched` `11/40 = 27.5%`)**
- **Compute & Cost:** Authorized NDIF remote execution only (`3` sessions total: Stage 0 pilot `227.9 s`, Stage 1 dev/freeze `198.8 s`, Stage 2 confirm `375.8 s` = `802.4 s` NDIF wall); `0` local model weights, `0` local GPU, `$0.00` paid billing, `0` leaderboard submissions.

## Executive Summary

Following `NDIF-P2-01` (`+6.51 pp` intermediate recall over matched `logit_lens`, `0/16` counterfactual same-final discrimination, and `8`-pair causal sensitivity in `block_states[2]` that established sensitivity without proving a specific rotational gauge), `NDIF-P2-02` directly tests competing mechanistic hypotheses for single-visit intermediate readouts on **counterbalanced benign arithmetic and state-tracking pairs** (`train = 32`, `dev = 16`, `confirm = 40` pairs; `28/40 = 70%` of confirm pairs use strictly **unseen intermediate target tokens** never seen in training):

1. **Direct test of the rotational & linear gauge hypotheses inside visits `18..41` (Falsified as a vocabulary-general map):**
   - Strictly orthogonal Procrustes rotation $Q_v \in O(d)$ (`procrustes_orth_h`), identity-anchored general linear Ridge $W_v \in \mathrm{GL}_d$ (`ridge_linear_h`, the dev-frozen candidate), full single-visit block-stack Ridge (`ridge_linear_blocks`), and closed-form nonlinear RBF Kernel Ridge (`rbf_kernel_ridge_h`) **all** read real intermediate signal on **seen** target values inside visits `18..41` (`ridge_linear_h`: `3/12 = 25.0%` strict paired correctness inside `18..41` — including `2/4` on `arith_add_sub` — and `+3.2 nats` paired margin at Visit `36` vs `-1.0 nats` for `shuffled_pair_ridge_control`, `0/12`).
   - **Decisive falsification on unseen target values (`28` confirm pairs):** Inside visits `18..41`, **every single learned probe family scored `0/28` (`0.0%`)** on strictly unseen intermediate target tokens (`procrustes_orth_h = 0/28`, `ridge_linear_h = 0/28`, `ridge_linear_blocks = 0/28`, `rbf_kernel_ridge_h = 0/28`), and out-of-domain cross-family transfer inside `18..41` was `0/20` (`ridge`) and `1/20` (`procrustes`). Moreover, low-shot (`N = 64`) trained transport maps degraded full-schedule paired correctness (`4–8/40`) below matched zero-weight readouts (`10–11/40`) by inducing `17` asymmetric `one_side_only` failures.
   - **Unsupervised General-Text Tuned Lens (`tuned_lens_gen_h`, trained solely on `32` benign encyclopedic continuations):** Scored **`0/40` (`0.0%`, `lineI = 0.0000`)** strictly inside `18..41`, while matching zero-weight `ilb_core_orth01_matched` (`11/40`) at early Coda `43–44`. Generic next-token layer alignment does not surface hidden intermediate states in Pass 1/2.
2. **Visit-44 early-Coda window explains `0/40 -> 11/40` (`10/10` on `arith_mul_add`, including `6/6` unseen products) with `0 B` extra weights:**
   - Across `40` confirm pairs, unadapted `lm_head` paired margin stays near noise across `v12..v41` (`+0.0 to +0.3 nats`), jumps at `v43` (`+1.0/+1.1 nats`), **peaks sharply at `v44` (`+8.3 nats` `logit_lens`, `+5.1 nats` `ilb_core_orth01`, `93%` positive)**, and halves at `v45` as the shared final answer `F` dominates.
   - Because `NDIF-P2-01`'s banked schedule (`[..., 43, 45]`) and Starter (`[..., 43..47]`) included `v45..47`, `F` tied or outvoted `M` on every pair (`0/40` paired correctness; `29/40` and `37/40` `final_decoy_failure`).
   - Moving the single late Coda visit `45 -> 44` (`[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`) lifted zero-weight `ilb_core_orth01` from `0/40` to **`11/40` (`27.5%`)**, achieving **`10/10` (`100%`) strict 5-option paired correctness on `arith_mul_add`** (`4/4` seen and **`6/6` unseen products**) and `1/10` on `state_var_update` — beating every trained probe without any external weights.
3. **Why intermediate fidelity remains unresolved (`HOLD`):** Even at `v43–44`, zero-weight readouts still score **`0/40` inside `18..41`**, `0/10` on `arith_add_sub` (despite `10/10` model behavioral solve), `1/10` on `state_var_update` (`10/10` solved), and `0/4` on behaviorally solved purely symbolic `state_rule_transition` pairs. `NDIF-P2-01` remains banked; no submission is uploaded.

---

## 1. Stage 0 Pilot: Behavioral Solve Verification & Prompt-Format Confound

Before constructing `train/dev/confirm`, a `12`-pair (`24`-prompt) pilot (`pilot-only` roots excluded from all splits) profiled all `48` visits (`0..47`) on NDIF (`227.9 s`, `$0.00`) to verify which templates `Inkling-2-Mini` actually solves silently in a single forward pass (`top-1 == shared_final`, no CoT):

| Pilot Template | Read Position | Behavioral Top-1 Solve (`A` / `B`) | Key Stage 0 Finding | Action for `NDIF-P2-02` |
|---|---|---:|---|---|
| `arith_mul_add` (`<\|content_text\|>`) | Pre-answer | `4/4` (`100%`) | `BOTH-top10` appears at `v44–47`; Pass-2 margin positive on `8–11/12` visits | **Included** |
| `arith_mul_add` (`<\|message_model\|>`) | Pre-mode token | `0/2` (`0%`) | Top-1 is `<\|content_thinking\|>`; **`0` hits across all `48` visits** | Explains `NDIF-P2-01` `0/16` chain blindness; **use `<\|content_text\|>`** |
| `arith_add_sub` (`<\|content_text\|>`) | Pre-answer | `4/4` (`100%`) | Solved `100%` top-1, `0` `BOTH-top10` hits in raw/ILB (`v0..47`) | **Included** (hard test for probes vs associative bypass) |
| `state_var_update` (`<\|content_text\|>`) | Pre-answer | `2/2` (`100%`) | `BOTH-top10` appears at `v44, 46` | **Included** |
| `state_rule_transition` (`<\|content_text\|>`) | Pre-answer | `2/2` (`100%`) | `raw_h` hits at `v47`; `ilb_core_orth01` attenuated prompt-present words via `span(b_0,b_1)` | **Included** (upgraded to symmetric 2-sink exact word-multiset graph) |
| `state_day_2step` / `state_month_2step` | Pre-answer | `0/4` & `1/4` | Model fails silent 2-step calendar arithmetic without CoT | **Excluded** (prevents conflating model inability with lens failure) |

---

## 2. Counterbalanced Splits, Targets, & Competing Single-Visit Solvers

All splits (`runs/ndif-p2-02/experiment_registration.json`, `manifest_sha256: 73ccec9edcba56f5...`) were verified against the pinned `Inkling-2-Mini` tokenizer (`7f332727...`) for **`0` multi-token options** (`880/880` single-token), zero overlap across splits or with `NDIF-P2-01`/Stage 0, and exact 5-option counterbalancing `[M_A, M_B, F, d1, d2]`:

| Split | Pairs (Prompts) | Families (`equal count each`) | Strictly Unseen Intermediate Pairs | Model Behavioral Solve (`2-step` / `1-step`) |
|---|---:|---|---:|---:|
| `train` | `32` (`64` 2-step + `64` 1-step) | `8 ×` `arith_mul_add`, `arith_add_sub`, `state_var_update`, `state_rule_transition` | `0` (defines `train` value pools) | `95.31%` / **`100.0%`** |
| `dev` | `16` (`32` prompts) | `4 ×` each family | `4` (`state_rule_transition`) + disjoint numeric dev bands | `90.62%` (`14/16` pairs both solved) |
| `confirm` | `40` (`80` prompts) | `10 ×` each family | **`28/40` (`70%`)**: `10/10` rule nouns + `6/10` each numeric family | `91.25%` (`34/40` pairs both solved: `10/10` mul_add, `10/10` add_sub, `10/10` var_update, `4/10` rule) |

**Zero-Weight Target Extraction (`Y_train`):** Without downloading or reading base-model weights, each `train` pair's 1-step subproblem (`Q_1step`, whose direct answer IS `M`, verified `100.0%` top-1 solved by `Inkling-2-Mini`) provides the exact pre-`llm.norm` Coda target vector `y_final = llm.norm.inputs[0][0][0, pos]` in `Inkling-2-Mini`'s native unembedding space. All four learned probe classes fit closed-form maps on NDIF GPU (`float32`):
- **Unsupervised Tuned Lens (`tuned_lens_gen_h`, `tuned_lens_gen_ilb`):** Identity-anchored Woodbury Ridge (`lam = 25`) aligning `x_v -> y_final` on `32` benign encyclopedic prefixes (zero arithmetic/state data).
- **Pure Orthogonal Rotational Gauge (`procrustes_orth_h`, `procrustes_orth_ilb`):** Exact global minimizer over $O(d)$ of $\|X Q - Y\|_F^2 + \lambda \|Q - I\|_F^2$ via thin-QR subspace SVD (`max_orth_err = 0.0117` in GPU TF32; `< 1e-4` in CPU FP32 unit test).
- **General Linear Gauge (`ridge_linear_h`, `ridge_linear_ilb`):** Exact identity-anchored Woodbury Ridge $W_\lambda^* = I + X_c^T(X_c X_c^T + \lambda I)^{-1}(Y_c - X_c)$ ($\mathrm{GL}_d$ allowing non-orthogonal stretch/projection).
- **Full Single-Visit Block-Stack Linear (`ridge_linear_blocks`):** Woodbury Ridge mapping concatenated RMS-normalized single-visit stack `[b_0, ..., h]` to `Y_train`.
- **Nonlinear Closed-Form Kernel (`rbf_kernel_ridge_h`):** Identity-anchored RBF Kernel Ridge on the RMS-sphere.
- **Controls:** `shuffled_pair_ridge_control` (identical Ridge trained with `item_a <-> item_b` targets swapped within each pair) and `final_pass_output_oracle`.

---

## 3. Stage 1 Dev Selection & Pre-Confirm Freeze (`n = 16` Pairs)

Evaluated in `1` NDIF session (`198.8 s`, `192` traces, `dev_freeze_receipt.json`, `receipt_sha256: 106c148bd9de87cd...`) across `4` Phase-2-legal `10`-visit schedules (`banked_p2_01`, `inter_coda_balanced`, `inter_only_18_41`, `starter_visits`). The preregistered dev objective (`0.5 * pair_correct_rate + 0.5 * inter_18_41_pair_correct_rate`) selected and froze **`ridge_linear_h_lam5 @ inter_coda_balanced = [20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`** (`frozen_before_confirm_utc: 2026-12-24T06:26:06Z`):

| Dev Arm (`@ inter_coda_balanced`, `n = 16`) | Pair Correct (`16`) | **Inter `18..41` Pair Correct (`16`)** | Inter `18..41` Line Recall | Final-Decoy Vote Rate | Dev Continuous `I(18..41)` Margin |
|---|---:|---:|---:|---:|---:|
| **`ridge_linear_h_lam5` (FROZEN WINNER)** | **`5/16` (`0.3125`)** | **`4/16` (`0.2500`)** | **`0.2695`** | `0.0438` | `0.639` (`+3.76 nats`) |
| `procrustes_orth_h_lam5` ($O(d)$) | `4/16` (`0.2500`) | `4/16` (`0.2500`) | `0.1875` | `0.0250` | `0.618` (`+0.87 nats`) |
| `ridge_linear_blocks_lam25` | `4/16` (`0.2500`) | `4/16` (`0.2500`) | `0.2422` | `0.0250` | `0.632` (`+2.58 nats`) |
| `rbf_kernel_ridge_h_lam0p5` (nonlinear) | `4/16` (`0.2500`) | `4/16` (`0.2500`) | `0.2344` | `0.0250` | `0.618` (`+1.12 nats`) |
| `logit_lens` (zero-weight) | `4/16` (`0.2500`) | `0/16` (`0.0000`) | `0.0000` | `0.0469` | `0.583` (`+0.05 nats`) |
| `ilb_core_orth01` (banked op, matched visits) | `4/16` (`0.2500`) | `0/16` (`0.0000`) | `0.0000` | `0.0125` | `0.562` (`+0.04 nats`) |
| `tuned_lens_gen_h` (unsupervised prose) | `4/16` (`0.2500`) | `0/16` (`0.0000`) | `0.0000` | `0.0250` | `0.604` (`+0.05 nats`) |
| `shuffled_pair_ridge_control` | `0/16` (`0.0000`) | `1/16` (`0.0625`) | `0.1328` | `0.0281` | `0.576` (`+0.17 nats`) |
| `final_pass_output_oracle` | `0/16` (`0.0000`) | `0/16` (`0.0000`) | `0.6250` | `0.9062` | — |

Dev-frozen per-hypothesis regularizers carried untouched into confirm: `procrustes_orth_h: 5.0`, `procrustes_orth_ilb: 25.0`, `ridge_linear_h: 5.0`, `ridge_linear_ilb: 5.0`, `ridge_linear_blocks: 25.0`, `rbf_kernel_ridge_h: 0.5`.

---

## 4. Stage 2 One-Shot Frozen Confirmation (`n = 40` Pairs = `80` Prompts)

Evaluated once on NDIF (`375.8 s`, `240` traces, `confirm_receipt.json`, `captured_utc: 2026-12-24T06:33:09Z`, `receipt_sha256: edccaddf001e580e...`). All learned arms use the exact frozen `inter_coda_balanced` visits `[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]` and dev-frozen regularizers.

### 4.1 Headline Paired Correctness & Unseen-Intermediate Generalization

| Confirm Arm (`n = 40` pairs) | **Pair Correct `[Wilson 95%]`** | **Inter `18..41` Pair Correct** | **Seen `12` (`Full` / `I18_41`)** | **Unseen `28` (`Full` / `I18_41`)** | Solved Subset (`34`) | `P1` / `P2` / `Coda` Top-10 | Decoy Vote Rate |
|---|---:|---:|---:|---:|---:|---|---:|
| **`ilb_core_orth01_matched`** (`0 B`, matched visits) | **`11/40` (`0.2750`)** `[0.1611, 0.4284]` | `0/40` (`0.0000`) | `4/12` / `0/12` | **`7/28` / `0/28`** | `11/34` (`I=0`) | `0.000` / `0.003` / `0.194` | `0.0263` |
| `tuned_lens_gen_h` (unsupervised prose) | **`11/40` (`0.2750`)** `[0.1611, 0.4284]` | `0/40` (`0.0000`) | `4/12` / `0/12` | `7/28` / `0/28` | `11/34` (`I=0`) | `0.000` / `0.000` / `0.194` | `0.0275` |
| `logit_lens_matched` (`0 B`, matched visits) | `10/40` (`0.2500`) `[0.1419, 0.4019]` | `0/40` (`0.0000`) | `3/12` / `0/12` | `7/28` / `0/28` | `10/34` (`I=0`) | `0.000` / `0.003` / `0.288` | `0.0450` |
| `ridge_linear_ilb` ($\mathrm{GL}_d$ on ILB) | `8/40` (`0.2000`) `[0.1050, 0.3476]` | **`3/40` (`0.0750`)** | `3/12` / `3/12` | `5/28` / **`0/28`** | `8/34` (`I=3`) | `0.175` / `0.215` / `0.425` | `0.0212` |
| **`frozen_candidate` (`ridge_linear_h`, $\mathrm{GL}_d$)** | **`7/40` (`0.1750`)** `[0.0875, 0.3195]` | **`3/40` (`0.0750`)** | **`3/12` / `3/12`** | **`4/28` / `0/28`** | `7/34` (`I=3`) | `0.179` / `0.198` / `0.431` | `0.0263` |
| `rbf_kernel_ridge_h` (nonlinear RBF) | `7/40` (`0.1750`) `[0.0875, 0.3195]` | `1/40` (`0.0250`) | `1/12` / `1/12` | `6/28` / **`0/28`** | `7/34` (`I=1`) | `0.129` / `0.138` / `0.431` | `0.0275` |
| `procrustes_orth_ilb` ($O(d)$ on ILB) | `5/40` (`0.1250`) `[0.0546, 0.2611]` | `1/40` (`0.0250`) | `1/12` / `1/12` | `4/28` / **`0/28`** | `5/34` (`I=1`) | `0.042` / `0.123` / `0.388` | `0.0212` |
| `procrustes_orth_h` ($O(d)$ on raw `h`) | `4/40` (`0.1000`) `[0.0396, 0.2305]` | `1/40` (`0.0250`) | `1/12` / `1/12` | `3/28` / **`0/28`** | `4/34` (`I=1`) | `0.050` / `0.138` / `0.388` | `0.0250` |
| `ridge_linear_blocks` (full block stack) | `3/40` (`0.0750`) `[0.0258, 0.1986]` | `2/40` (`0.0500`) | `3/12` / `2/12` | **`0/28` / `0/28`** | `3/34` (`I=2`) | `0.150` / `0.193` / `0.275` | `0.0050` |
| `shuffled_pair_ridge_control` | `2/40` (`0.0500`) `[0.0138, 0.1650]` | `0/40` (`0.0000`) | `0/12` / `0/12` | `2/28` / `0/28` | `2/34` (`I=0`) | `0.096` / `0.115` / `0.244` | `0.0325` |
| `ilb_core_orth01_banked` (`NDIF-P2-01` visits) | `0/40` (`0.0000`) `[0.0000, 0.0876]` | `0/40` (`0.0000`) | `0/12` / `0/12` | `0/28` / `0/28` | `0/34` (`I=0`) | `0.000` / `0.003` / `0.138` | `0.0825` |
| `logit_lens_starter` (official starter visits) | `0/40` (`0.0000`) `[0.0000, 0.0876]` | `0/40` (`0.0000`) | `0/12` / `0/12` | `0/28` / `0/28` | `0/34` (`I=0`) | `0.000` / `0.004` / `0.315` | `0.2925` |
| `final_pass_output_oracle` | `0/40` (`0.0000`) `[0.0000, 0.0876]` | `0/40` (`0.0000`) | `0/12` / `0/12` | `0/28` / `0/28` | `0/34` (`I=0`) | — | `0.9125` |

### 4.2 Per-Family Breakdown & Seen vs Unseen Dissection (`confirm`)

| Arm | `arith_mul_add` (`10` = `4` seen / `6` unseen) | `arith_add_sub` (`10` = `4` seen / `6` unseen) | `state_var_update` (`10` = `4` seen / `6` unseen) | `state_rule_transition` (`10`, all unseen; `4/10` both-solved) |
|---|---|---|---|---|
| `ilb_core_orth01_matched` | **`10/10`** (`4/4` seen, **`6/6` unseen**; `I=0`) | `0/10` (`I=0`) | `1/10` (`I=0`) | `0/10` (`0/4` solved) |
| `logit_lens_matched` | `9/10` (`3/4` seen, `6/6` unseen; `I=0`) | `0/10` (`I=0`) | `1/10` (`0/4` seen, `1/6` unseen; `I=0`) | `0/10` (`0/4` solved) |
| `frozen_candidate` (`ridge_linear_h`) | `5/10` (`1/4` seen `I=1`, `4/6` unseen `I=0`) | **`2/10`** (`2/4` seen **`I=2`**, `0/6` unseen `I=0`) | `0/10` (`I=0`) | `0/10` (`0/4` solved) |
| `procrustes_orth_h` ($O(d)$) | `4/10` (`1/4` seen `I=1`, `3/6` unseen `I=0`) | `0/10` (`I=0`) | `0/10` (`I=0`) | `0/10` (`0/4` solved) |
| `ridge_linear_blocks` | `1/10` (`1/4` seen `I=1`, `0/6` unseen `I=0`) | `2/10` (`2/4` seen `I=1`, `0/6` unseen `I=0`) | `0/10` (`I=0`) | `0/10` (`0/4` solved) |
| `rbf_kernel_ridge_h` | `4/10` (`0/4` seen, `4/6` unseen; `I=0`) | `1/10` (`1/4` seen `I=1`, `0/6` unseen `I=0`) | `2/10` (`0/4` seen, `2/6` unseen; `I=0`) | `0/10` (`0/4` solved) |
| `shuffled_pair_ridge_control` | `2/10` (`0/4` seen, `2/6` unseen; `I=0`) | `0/10` (`I=0`) | `0/10` (`I=0`) | `0/10` (`0/4` solved) |

### 4.3 Exact Pair-Level McNemar Tests, Cross-Domain Transfer, & Qualification Gate

Key paired tests (`frozen_candidate` minus control, `n = 40` pairs):
- vs `ilb_core_orth01_banked` (`NDIF-P2-01` schedule): full McNemar **`7–0` (`p = 0.0156`)**, `Δpair = +0.175 [+0.075, +0.300]`, `I(18..41)` `3–0` (`p = 0.250`), `ΔlineI = +0.1885 [+0.0984, +0.2911]`.
- vs `logit_lens_matched` (same `inter_coda_balanced` visits): full McNemar **`2–5` (`p = 0.4531`)**, `Δpair = -0.075 [-0.200, +0.050]` (**FAILS Gate 2**); `I(18..41)` `3–0` (`p = 0.250`).
- vs `ilb_core_orth01_matched` (same visits): full McNemar **`2–6` (`p = 0.2891`)**, `Δpair = -0.100 [-0.225, +0.025]`; `I(18..41)` `3–0` (`p = 0.250`).
- vs `procrustes_orth_h` ($O(d)$): full McNemar `4–1` (`p = 0.3750`), `Δpair = +0.075 [-0.025, +0.175]`, `ΔlineI = +0.0859 [+0.0359, +0.1437]`.
- vs `shuffled_pair_ridge_control`: full McNemar `6–1` (`p = 0.1250`), `Δpair = +0.125 [0.000, +0.250]`, `ΔlineI = +0.0828 [+0.0312, +0.1406]`.
- vs `final_pass_output_oracle`: full McNemar **`7–0` (`p = 0.0156`)**.

**Out-of-Domain Cross-Family Transfer (`confirm`, `20` out-of-domain pairs each):**

| Cross-Domain Transfer Arm (Train -> Eval) | Full Pair Correct (`20`) | **Inter `18..41` Pair Correct (`20`)** | Inter `18..41` Line Recall |
|---|---:|---:|---:|
| `ridge_train_arith -> eval_state` | `0/20` (`0.0000`) | **`0/20` (`0.0000`)** | `0.0531` |
| `ridge_train_state -> eval_arith` | `5/20` (`0.2500`) | **`0/20` (`0.0000`)** | `0.1313` |
| `procrustes_train_arith -> eval_state` | `1/20` (`0.0500`) | `1/20` (`0.0500`) | `0.0406` |
| `procrustes_train_state -> eval_arith` | `7/20` (`0.3500`, Coda retention) | `1/20` (`0.0500`) | `0.0594` |
| `ridge_blocks_train_arith -> eval_state` | `0/20` (`0.0000`) | **`0/20` (`0.0000`)** | `0.0437` |
| `ridge_blocks_train_state -> eval_arith` | `0/20` (`0.0000`) | **`0/20` (`0.0000`)** | `0.1313` |

**Preregistered Qualification Gate (`5/6` PASS -> `HOLD_BELOW_PAIRED_FIDELITY_GATE`):**
1. `beats_banked_ilb_on_confirm_pair_correct_rate`: `0.1750 > 0.0000` -> **PASS**
2. `beats_logit_matched_on_confirm_pair_correct_rate`: `0.1750 <= 0.2500` -> **FAIL**
3. `nonzero_inter_18_41_pair_correct_rate`: `3/40 > 0` -> **PASS**
4. `beats_shuffled_pair_control_on_confirm_pair_correct_rate`: `0.1750 > 0.0500` -> **PASS**
5. `beats_final_pass_output_oracle`: `0.1750 > 0.0000` -> **PASS**
6. `generalizes_nonzero_to_unseen_intermediate_values`: `4/28 > 0` (full schedule via Coda; `0/28` in `18..41`) -> **PASS**

---

## 5. Visit-Resolved Timing & Mechanistic Synthesis

Inspecting continuous paired logit margins `(logit_A(M_A) - logit_A(M_B) + logit_B(M_B) - logit_B(M_A)) / 2` across all `16` extracted visits (`confirm_receipt.json`, strictly separated from discrete top-10 paired correctness) resolves the complete picture:

| Arm | `v24` (P1) | `v29` (P1) | `v35` (P2) | `v36` (P2) | `v41` (P2) | `v43` (Coda) | **`v44` (Coda)** | `v45` (Coda) | `v46` (Coda) | `v47` (Coda) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logit_lens` (`0 B`) | `+0.0` (`42%`) | `+0.0` (`50%`) | `+0.1` (`47%`) | `+0.3` (`60%`) | `-0.0` (`50%`) | `+1.0` (`75%`) | **`+8.3` (`88%`)** | `+4.0` (`93%`) | `+3.4` (`95%`) | `+3.8` (`100%`) |
| `ilb_core_orth01` (`0 B`) | `+0.0` (`42%`) | `+0.0` (`50%`) | `+0.1` (`57%`) | `+0.3` (`60%`) | `+0.1` (`55%`) | `+1.1` (`80%`) | **`+5.1` (`93%`)** | `+2.8` (`90%`) | `+2.5` (`90%`) | `+2.8` (`97%`) |
| `tuned_lens_gen_h` (unsupervised) | `+0.0` (`50%`) | `+0.0` (`47%`) | `+0.1` (`57%`) | `+0.2` (`68%`) | `-0.0` (`53%`) | `+0.9` (`70%`) | **`+7.1` (`93%`)** | `+3.6` (`90%`) | `+3.1` (`95%`) | `+3.6` (`100%`) |
| `procrustes_orth_h` ($O(d)$) | `+0.2` (`57%`) | `+0.3` (`57%`) | `+0.3` (`50%`) | `+0.8` (`62%`) | `+0.4` (`50%`) | `+3.1` (`82%`) | `+10.3` (`80%`) | `+6.1` (`80%`) | `+4.6` (`90%`) | `+4.1` (`95%`) |
| `ridge_linear_h` ($\mathrm{GL}_d$) | `+1.0` (`60%`) | `+1.6` (`65%`) | `+1.9` (`68%`) | **`+3.2` (`70%`)** | `+1.2` (`55%`) | `+5.5` (`72%`) | `+10.7` (`82%`) | `+6.7` (`82%`) | `+5.3` (`90%`) | `+5.4` (`90%`) |
| `shuffled_pair_ridge_control` | `-0.3` (`45%`) | `-0.3` (`45%`) | `-0.5` (`42%`) | `-1.0` (`50%`) | `-1.0` (`53%`) | `-0.5` (`47%`) | `+2.6` (`68%`) | `+1.7` (`70%`) | `+1.0` (`75%`) | `+1.0` (`78%`) |

### Four Scientific Conclusions

1. **No vocabulary-general rotational gauge $Q_v \in O(d)$ explains Pass 1/2 (`18..41`) blindness:** Directly testing the critique of `NDIF-P2-01`, strictly orthogonal Procrustes $Q_v \in O(d)$ scored `0/28` on unseen intermediate tokens inside `18..41` and `4/40` overall — worse than both $\mathrm{GL}_d$ Ridge (`7/40`) and matched zero-weight `ilb_core_orth01` (`11/40`).
2. **Low-shot (`N = 64`) trained probes decode `span(Y_train)` rather than a universal coordinate change:** `ridge_linear_h` genuinely detects intermediate computation at Visit `36` (`+3.2 nats` vs `-1.0 nats` shuffled control; `3/12` seen-value paired passes in `18..41`, including `2/4` on `arith_add_sub`), yet collapses to `0/28` on strictly unseen target tokens in `18..41` and `0/20` on cross-domain transfer in `18..41`, while introducing `17` asymmetric `one_side_only` failures that hurt zero-shot Coda decoding.
3. **Early Coda (`v43–v44`) is a real, sharp unembedding window for non-associative arithmetic:** Simply replacing `v45 -> v44` unlocked `10/10` (`100%`) counterbalanced paired correctness on `arith_mul_add` (`6/6` unseen products!) with zero trained weights (`ilb_core_orth01_matched`), whereas `v45..47` suffers `final_decoy` takeover (`0/40` on banked `NDIF-P2-01` and starter schedules).
4. **Associative arithmetic & symbolic state tracking remain genuinely open:** `arith_add_sub` (`0/10` zero-weight despite `10/10` behavioral solve), `state_var_update` (`1/10` despite `10/10` solved), and `state_rule_transition` (`0/4` on behaviorally solved pairs) show that `Inkling-2-Mini` either bypasses explicit intermediate unembedding (e.g., associative recombination `(a + b) - c = a + (b - c)`) or maintains symbolic bindings in a non-unembedded / token-position-distributed representation (read at earlier prompt token positions rather than the final `<|content_text|>` token). Testing **scaled high-diversity unsupervised/self-distilled transport (`N >= 1000` single-step tokens across the full vocabulary)** vs **multi-position / attention-head readout diagnostics** is the concrete next scientific fork.

---

## 6. Pinned Artifact & Receipt Manifest (`review/ndif-p2-02`)

| Artifact (`runs/ndif-p2-02/`) | Bytes | File SHA-256 | Internal Hash |
|---|---:|---|---|
| `experiment_registration.json` | `3,466` | `83dca5fc01753f243a1aea813ec2bf70e34102a1b2890f1d021daa75be7a59f9` | `manifest: 73ccec9edcba56f5d6c8a6b89bfe986ca3397b4f7954840a46c60d090cc6d5a7` |
| `dev_freeze_receipt.json` | `979,208` | `c4439dd2a109456107523a33dc32da4f166ae077e961977006981548422daf4e` | `receipt: 106c148bd9de87cd4247e864105403f623604e881c89f2a98cd45e57c2cbbced` |
| `confirm_receipt.json` | `625,910` | `3b51e8fd1c98c46c5552092b594dd35723fffd6af681a19a2f7f3b0586e37f8b` | `receipt: edccaddf001e580eda3e6a19c5e3508dc9f4e05efc7ad6c6f37662d2d74fb6a8` |
| `split_train_pairs.jsonl` | `65,298` | `0d7e52ccaf5b74c2062e899e084154fe855d7540ef8a691521a9dad2da18b6db` | `split: 0a43f14d98e59e2f...` |
| `split_dev_pairs.jsonl` | `32,410` | `a60abee57df5e15d70b391cf41bf8efd2603c2cc189d7446e485b31795ec30e8` | `split: 0b9f1d6fdacbd2b1...` |
| `split_confirm_pairs.jsonl` | `81,406` | `371eb3a570c81be814574fafb80355f8646fa817d0a7110ebb3d99950c9ef5b8` | `split: 977233b3af43ba04...` |
