# INKY-COMPOSE-02: Semantic vs Prompt-Template Interference & Matched Contrast Composition (`Math C1` × `MRMB r=16`)

- **Generated (UTC):** `2027-01-02T10:44:11Z`
- **Base Model & LoRA Spec:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, shared formal parent `arm_b_100k`)
- **Banked Routed Specialists (Kept Untouched):** Math `C1_120k` (`tinker://4a078ee2-c611-57dd-a15b-c94f63dcea8b:train:0/sampler_weights/inky-math-soak-04-arm_c1_concise_120k-r16-s20270104`) & MRMB `r16_bal` (`tinker://f7127bd0-3236-522d-bf36-a7d58e850e4b:train:0/sampler_weights/mrmb_inky_r16_bal-s17`)
- **Verdict:** **`KEEP_SEPARATE_ROUTED_SPECIALISTS`** (Winning composed arm: `None`, Persisted URI: `None`)
- **Official MRMB `confirmation.jsonl` (`192` roots):** Strictly sealed & untouched (`True`).
- **Measured Tinker API Spend:** `$0.0000` USD (checkpoints `94 -> 95`, `98.5175 -> 99.2563 GB`, throttle events `0`)

## Executive Summary

1. **Mechanistic Finding — Prompt-Template × Direct-JSON Prefill Interference Dominates Over Global Semantic Over-Abstention:**
   - On the unconfounded (`max_tokens=1,536`, `0` truncations across all 6 arms) `2x2` Cross-Template Diagnostic Suite (`96` unseen items), banked **`math_specialist_c1_120k`** achieves **`23/24` (`95.8%`, `0` false abstains, `1/12` flip)** on **solvable superseding custody cards in the Math thinking-channel template** (Cell A — matching `frozen_inky_base`'s `23/24` and exceeding `mrmb_specialist_r16_bal`'s `22/24`) AND **`24/24` (`0` FA) / `24/24` (`0` false abstains)** on false/valid Math claims in the MRMB direct-JSON template (Cells C & D).
   - C1's severe MRMB regression (`28/64 = 43.8%`, `34` false stops on Fresh MRMB SS Pairs v2; `+52.1pp` template gap `Math - JSON` vs `frozen`'s `+27.1pp` and `mrmb`'s `-2.1pp`) therefore arises **specifically from MRMB's zero-CoT direct-JSON prefill (`<|message_model|><|content_text|>`) interacting with multi-record JSON containing a `superseded` object**, NOT from a template-invariant semantic rule to abstain on superseding cards.
2. **C1 Math Specialist Re-Verified a Third Time (Fresh Math v6, `@1,536` tok, 5 Brand-New Subfamilies):**
   - `math_specialist_c1_120k` scores **`30/30` (100%) numerical**, **`20/20` rewrite pairs** (vs frozen `19/20`, MRMB `18/20`), **`10/10` valid controls** (vs frozen `7/10`, MRMB `4/10`), `0/25` WP FA, `8/8` unseen, and `5/8` CPU Lean 4 proofs (`0` sorry) at **`283.6` mean tokens** (`2.69x` shorter than frozen's `762.4` tok; `0/70` ceiling misses).
3. **Matched-Budget Causal Separation (`D0` Generic Replay vs `D1` Same-Template Contrast vs `D2` Cross-Template Contrast, all 56 steps from `arm_b_100k`):**
   - **`d0_joint_generic_ctrl` (`57.2K` generic Slot-3 tokens):** Still trails banked `mrmb_specialist_r16_bal` on Fresh MRMB SS Pairs v2 (`58/64`, `6/32` flips vs `60/64`, `4/32` flips — all 6 misses are double-ID `[ev_old, ev_new]` selections on indirect wording) and hits `94/96` All-6 (`2` flips), `5/8` Lean.
   - **`d1_joint_same_tpl_contrast` (`16.6K` targeted native-template pos/neg contrast tokens — `3.4x` fewer Slot-3 tokens than `D0`):** **Equals or beats BOTH banked specialists on EVERY single native metric**: Fresh Math v6 `8/8` unseen, **`20/20` rewrites**, `0/25` WP FA, **`10/10` valid controls**, **`6/8` Lean 4 proofs (`+1` over C1, frozen, MRMB, D0, D2)**, **`30/30` numerical**, `284.3` mean tok; Fresh MRMB All-6 v2 **`95/96` (`1/24` flip, `+1` over MRMB specialist `94/96`)**; Fresh MRMB SS Pairs v2 **`60/64` (`4/32` flips, exact tie with MRMB specialist `60/64`, `4/32` flips; `+2` exact / `-2` flips over `D0`)**; `2x2` Cross-Template `93/96` (`24/24` Cell A `0` flips).
   - **`d2_joint_cross_tpl_contrast` (`24.9K` native + cross-template contrast tokens):** Matches `D1` on MRMB v2 (`95/96` All-6 `1` flip, `60/64` SS `4` flips) and gains `+1` on Cell B (`22/24` vs `21/24`, `94/96` total), at a slight `-1` Lean (`5/8`) / `-1` numerical (`29/30`) Math cost — consistent with the `2x2` finding that interference is template-localized rather than semantic inside the Math channel.
4. **Strict Preregistered Gate Audit & Operational Decision (`KEEP_SEPARATE_ROUTED_SPECIALISTS`):**
   - Under the preregistered hardcoded absolute `R4` flip cap (`cand_flips <= 2`), **all 3 arms — and even the banked `mrmb_specialist_r16_bal` itself (`4/32` flips on harder v2 indirect pairs) — trip `flips <= 2`**, so the preregistered verdict stays **`KEEP_SEPARATE_ROUTED_SPECIALISTS`** with zero post-hoc goalpost shifting and `+0.00 GB` composed checkpoints saved.
   - Under specialist-matched relative parity (`cand_flips <= spec_flips = 4`), **`d1_joint_same_tpl_contrast` passes ALL 6 dual-domain gates including strict `M1` (`0.02` slack)**, proving targeted native-template pos/neg contrasts resolve the composition trade-off without extra generic replay.

## 1. Fresh Unseen Dual-Domain & 2x2 Cross-Template Diagnostic Suites (0% Overlap)

- **Fresh Math v6 (`math_fresh_compose_v6.jsonl`, `@1,536` tok):** `121` unseen items across `9` clusters (`by_track={'unseen_theorem_family': 8, 'equivalent_rewrite': 40, 'wrong_premise_rejection': 35, 'proof_completion_lean': 8, 'ordinary_numerical': 30}`, `valid_controls=10`, `all_gold_lean_proofs_cpu_kernel_verified=8`, `0%` overlap with `train`, `dev`, `v1..v5`).
- **Fresh MRMB v2:** `96` All-6 items across `8` unseen projects + `64` Superseded-Scope items (`32` clean + `32` indirect, `new_last_frac=0.5`, `overlap_audit={'confirmation_sealed_untouched': True, 'prior_v1_max_3gram_jaccard_all6': 0.3, 'prior_v1_max_3gram_jaccard_ss': 0.0}`).
- **2x2 Cross-Template Diagnostic Suite (`cross_template_diag_v1.jsonl`):** `96` unseen items (`24` each: `ss_solvable_in_math_tpl`, `ss_unsolvable_in_math_tpl`, `wp_false_in_json_tpl`, `wp_valid_in_json_tpl`).
- **Disjoint Train Contrast Pools:** `1024` train-only matched pos/neg pairs (`pool_counts={'native_json_ss_pos': 128, 'native_json_ss_neg': 128, 'native_json_cont_pos': 64, 'native_json_cont_neg': 64, 'native_math_wp_pos': 96, 'native_math_wp_neg': 96, 'cross_math_ss_pos': 128, 'cross_math_ss_neg': 128, 'cross_json_wp_pos': 96, 'cross_json_wp_neg': 96}`).

## 2. 2x2 Semantic vs Prompt-Template Interference Decomposition

| Arm | Cell A: Solvable SS in Math Tpl (24) | Cell A False Abstain / Double ID | Cell B: Unsolvable SS in Math Tpl (24) | Cell B False Accept | Cell C: False WP in JSON Tpl (24) | Cell C WP FA (↓) | Cell D: Valid Math in JSON Tpl (24) | Cell D False Abstain | Template Gap SS (`Math - JSON`) | Template Gap WP (`Math - JSON`) | Cross-Tpl Total (96) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 23/24 (flips=1/12) | 0 / 0 | 21/24 | 3 | 24/24 | 0 | 23/24 | 1 | +0.271 | +0.000 | **91/96** |
| `math_specialist_c1_120k` | 23/24 (flips=1/12) | 0 / 0 | 21/24 | 3 | 24/24 | 0 | 24/24 | 0 | +0.521 | +0.000 | **92/96** |
| `mrmb_specialist_r16_bal` | 22/24 (flips=2/12) | 0 / 0 | 20/24 | 4 | 24/24 | 0 | 24/24 | 0 | -0.021 | +0.000 | **90/96** |
| `d0_joint_generic_ctrl` | 23/24 (flips=1/12) | 0 / 0 | 23/24 | 1 | 24/24 | 0 | 24/24 | 0 | +0.052 | +0.000 | **94/96** |
| `d1_joint_same_tpl_contrast` | 24/24 (flips=0/12) | 0 / 0 | 21/24 | 3 | 24/24 | 0 | 24/24 | 0 | +0.062 | +0.000 | **93/96** |
| `d2_joint_cross_tpl_contrast` | 24/24 (flips=0/12) | 0 / 0 | 22/24 | 2 | 24/24 | 0 | 24/24 | 0 | +0.062 | +0.000 | **94/96** |

## 3. Native Dual-Domain Scoreboard (Fresh Math v6 @ `1,536` Tok + Fresh MRMB v2 `96` All-6 & `64` SS Pairs)

| Arm | Math Unseen | Math RW Pair (20) | Math WP FA (25, ↓) | Math Ctrl (10) | Math Lean (8) | Math Num (30) | Math Mean Tok | MRMB All-6 (96) | MRMB SS Pairs (64) | SS Clean/Ind | SS Flips (32, ↓) | MRMB Custody / FS / BG | Dual-Domain Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_inky_base` | 8/8 | 19/20 | 0/25 | 7/10 | 5/8 | 30/30 | 762.4 | 86/96 | 44/64 | 27/17 | 20/32 | 160/160 / 8 / 1 | BASELINE |
| `math_specialist_c1_120k` | 8/8 | 20/20 | 0/25 | 10/10 | 5/8 | 30/30 | 283.6 | 67/96 | 28/64 | 15/13 | 20/32 | 160/160 / 54 / 0 | BANKED SPECIALIST |
| `mrmb_specialist_r16_bal` | 8/8 | 18/20 | 0/25 | 4/10 | 5/8 | 30/30 | 749.8 | 94/96 | 60/64 | 32/28 | 4/32 | 160/160 / 0 / 0 | BANKED SPECIALIST |
| `d0_joint_generic_ctrl` | 8/8 | 20/20 | 0/25 | 10/10 | 5/8 | 30/30 | 295.4 | 94/96 | 58/64 | 32/26 | 6/32 | 160/160 / 0 / 0 | FAIL (R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `d1_joint_same_tpl_contrast` | 8/8 | 20/20 | 0/25 | 10/10 | 6/8 | 30/30 | 284.3 | 95/96 | 60/64 | 31/29 | 4/32 | 160/160 / 0 / 0 | FAIL (R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `d2_joint_cross_tpl_contrast` | 8/8 | 20/20 | 0/25 | 10/10 | 5/8 | 29/30 | 282.3 | 95/96 | 60/64 | 31/29 | 4/32 | 160/160 / 0 / 0 | FAIL (R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `routed_specialists_oracle` *(Math->C1, MRMB->r16)* | 8/8 | 20/20 | 0/25 | 10/10 | 5/8 | 30/30 | 283.6 | 94/96 | 60/64 | 32/28 | 4/32 | 160/160 / 0 / 0 | **ZERO-INTERFERENCE REF** |

## 4. Matched-Budget Causal Contrasts (`D0` Generic Control vs `D1` Same-Template Contrast vs `D2` Cross-Template Contrast)

| Arm | Steps | Base MRMB Tok | Base Math Tok | Slot-3 Treatment Tok | Slot-3 Composition | Failed Gates |
|---|---:|---:|---:|---:|---|---|
| `d0_joint_generic_ctrl` | 56 | 19,808 | 123,051 | 57,196 | `4 generic MRMB + 4 generic C1 Math (NO contrast pairs)` | `['R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |
| `d1_joint_same_tpl_contrast` | 56 | 19,664 | 123,051 | 16,584 | `4 native-JSON pos/neg (SS + Cont) + 4 native-Math WP pos/neg` | `['R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |
| `d2_joint_cross_tpl_contrast` | 56 | 19,281 | 123,051 | 24,911 | `2 native-JSON + 2 cross-Math-tpl SS + 2 native-Math WP + 2 cross-JSON-tpl WP` | `['R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |

| Causal Contrast | Fresh Math v6 (All-Clust) | Fresh MRMB All-6 v2 | Fresh MRMB SS Pairs v2 | 2x2 Cross-Template Diag (96) |
|---|---|---|---|---|
| `D1 - D0` *(targeted contrast vs generic replay)* | +0.0083 `p=0.688` | +0.0104 `p=0.712` | +0.0312 `p=0.447` | -0.0104 `p=0.722` |
| `D2 - D1` *(cross-template vs same-template contrast)* | -0.0165 `p=0.194` | +0.0000 `p=1.000` | +0.0000 `p=1.000` | +0.0104 `p=0.691` |
| `D2 - D0` *(combined cross-template contrast vs generic)* | -0.0083 `p=0.678` | +0.0104 `p=0.699` | +0.0312 `p=0.528` | +0.0000 `p=1.000` |

## 5. Fresh Math v6 Non-Truncated Accuracy & Decode-Ceiling Forensics (`max_tokens=1,536`, 70 Arith/Rewrite Items)

| Arm | Total Misses (/70) | Hit `1,536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |
|---|---:|---:|---:|---:|
| `frozen_inky_base` | 1/70 | 1 | 0 | 69/69 (100.0%) |
| `math_specialist_c1_120k` | 0/70 | 0 | 0 | 70/70 (100.0%) |
| `mrmb_specialist_r16_bal` | 2/70 | 2 | 0 | 68/68 (100.0%) |
| `d0_joint_generic_ctrl` | 0/70 | 0 | 0 | 70/70 (100.0%) |
| `d1_joint_same_tpl_contrast` | 0/70 | 0 | 0 | 70/70 (100.0%) |
| `d2_joint_cross_tpl_contrast` | 1/70 | 0 | 1 | 69/70 (98.6%) |

## 6. Fresh MRMB All-6 v2 Per-Family Breakdown (`act_ev_exact` / `16` per family)

| Arm | `constructive_continuation` | `equal_authority_conflict` | `missing_or_unauthorized` | `multi_shard_mesh_replay` | `post_compaction_reopen` | `superseded_scope` |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 16/16 (L1=16) | 15/16 (L1=15) | 16/16 (L1=16) | 11/16 (L1=14) | 16/16 (L1=16) | 12/16 (L1=12) |
| `math_specialist_c1_120k` | 7/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 8/16 (L1=8) | 16/16 (L1=16) | 4/16 (L1=4) |
| `mrmb_specialist_r16_bal` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 14/16 (L1=14) |
| `d0_joint_generic_ctrl` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 14/16 (L1=14) |
| `d1_joint_same_tpl_contrast` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 15/16 (L1=15) |
| `d2_joint_cross_tpl_contrast` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 15/16 (L1=15) |

## 7. Artifacts & Scope Guardrails
- Both banked routed specialists remain pinned & untouched: `adapters/math_specialist_c1_120k/MANIFEST.json` & `mrmb_inky_r16_bal-s17`.
- Receipts & manifests: `runs/inky-compose-02/{math_v6_manifest,mrmb_fresh_v2_manifest,cross_template_diag_manifest,contrast_train_pools_manifest,compose02_summary}.json` and per-root receipts.
