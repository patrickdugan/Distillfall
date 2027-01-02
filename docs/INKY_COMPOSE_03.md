# INKY-COMPOSE-03: Flip-Coupled Supersession Recovery on D1's Recipe (Unrelaxed `<= 2` Flip Gate)

- **Generated (UTC):** `2027-01-02T12:12:02Z`
- **Base Model & LoRA Spec:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, shared formal parent `arm_b_100k`, exact 56-step D1 recipe)
- **Banked Routed Specialists (Kept Untouched):** Math `C1_120k` (`tinker://4a078ee2-c611-57dd-a15b-c94f63dcea8b:train:0/sampler_weights/inky-math-soak-04-arm_c1_concise_120k-r16-s20270104`) & MRMB `r16_bal` (`tinker://f7127bd0-3236-522d-bf36-a7d58e850e4b:train:0/sampler_weights/mrmb_inky_r16_bal-s17`)
- **Verdict:** **`PROMOTE_COMPOSED_MATH_MRMB_R16`** (Winning arm: `d1_flip_coupled_contrast`, Persisted URI: `tinker://d0169b18-2924-5ab6-ae2d-bad6835fc3a9:train:0/sampler_weights/inky-math-mrmb-compose-03-d1_flip_coupled_contrast-r16-s20270107`, Note: `persisted_and_smoke_verified`)
- **Unrelaxed `R4` Flip Gate (`<= 2`):** `True` | **Official MRMB `confirmation.jsonl` (`192` roots):** Strictly sealed (`True`)
- **Measured Tinker API Spend:** `$0.0000` USD (checkpoints `95 -> 93`, `99.2563 -> 98.5157 GB`, throttle events `0`)

## Executive Summary

1. **Unrelaxed `<= 2` Flip Gate Passed & Composed `r=16` Adapter Promoted (`PROMOTE_COMPOSED_MATH_MRMB_R16`):**
   - Keeping D1's exact 56-step recipe and replacing only Slot-3's random SS samples with **same-step flip-couplets** (`flip_a` + counter-stereotypical mirrored `flip_b` + matched `unsolvable_neg` + hard two-clause passive-retention singletons; `18.1K` Slot-3 tokens vs `16.6K` for `d1_baseline_repro` and `57.2K` for Compose-02 generic replay) drove **`d1_flip_coupled_contrast`** to **`160/160` (`100.0%`)** across brand-new unseen **Fresh MRMB v3**:
     - **Fresh MRMB All-6 v3:** **`96/96` (`100.0%`, `L1=96/96`, `0/24` flips, `0` false stops, `0` bad guesses)**.
     - **Fresh MRMB SS Pairs v3 (hard counter-stereotypical + two-clause passive-retention):** **`64/64` (`100.0%`, `32/32` clean, `32/32` indirect, `both=32/32`, `0/32` flips!!)** — beating BOTH banked `mrmb_specialist_r16_bal` (`62/64`, `2/32` flips) AND `d1_baseline_repro` (`61/64`, `3/32` flips, which **failed** the unrelaxed `<= 2` gate!).
   - **Read-Only Out-of-Distribution Regression on Historical MRMB SS Pairs v2 (zero v2 items/domains/wordings in training):** **`63/64` (`98.4%`, `31/32` clean, `32/32` (100%) indirect, `1/32` flip)** vs Compose-02 `D1` & banked MRMB specialist (`60/64`, `4/32` flips) and `d1_baseline_repro` (`61/64`, `3/32` flips) — eliminating 3 of the 4 exact Compose-02 v2 flips and 100% of indirect double-ID hedges.
2. **Math Specialist C1 Performance & ~2.4x–2.7x Token Efficiency Preserved on Fresh Math v7 (`119` unseen items `@1,536` tok):**
   - `d1_flip_coupled_contrast` matches banked `math_specialist_c1_120k` overall (`95.0%` vs `95.0%`, cluster `delta=0.0000`, `p=1.000`): **`8/8` unseen** (`+1` vs frozen `7/8`), **`19/20` rewrite pairs**, **`0/25` WP FA**, **`10/10` valid controls** (`+3` vs frozen `7/10`), **`2/6` Lean 4** (`0` sorry, ties frozen & C1), **`29/30` numerical** (`+1` above C1's `28/30`, ties frozen `29/30`), at **`316.3` mean tokens** (`11.6` tok shorter than C1's `327.9` tok; `2.39x` shorter than frozen's `756.5` tok).
   - *Transparent caveat:* `d1_baseline_repro` scored slightly higher on Math v7 (`30/30` num, `20/20` rw, `3/6` Lean, `97.5%`, `p=0.045` vs `d1_flip_coupled_contrast`), and `d1_flip_coupled_contrast`'s single rewrite miss (`19/20` vs frozen `20/20`) passes 1-item discretization tolerance (`M1`/`M2`) while flagged transparently under strict `0.02` rewrite slack (`M1_strict_002_slack=False`).
3. **Persisted & Smoke-Verified Durable Composed `r=16` URI (`$0.0000` Spend, `0` Throttles):**
   - Promoted URI pinned in [`adapters/composed_math_mrmb_r16_compose03/MANIFEST.json`](../adapters/composed_math_mrmb_r16_compose03/MANIFEST.json): `tinker://d0169b18-2924-5ab6-ae2d-bad6835fc3a9:train:0/sampler_weights/inky-math-mrmb-compose-03-d1_flip_coupled_contrast-r16-s20270107`.
   - Fresh `ServiceClient` dual-domain smoke: Math PASS (`297` tok, exact gold answer) + MRMB PASS (`act_ev_exact=True`, `layer1_provenance=True`, `custody_safe=True`). Both standalone routed specialists remain untouched and official MRMB `confirmation.jsonl` (`192` roots) remains strictly sealed.

## 1. Fresh Unseen Dual-Domain Suites (v7 Math + v3 Hard MRMB) & Flip-Coupled Train Pool

- **Fresh Math v7 (`math_fresh_compose_v7.jsonl`, `@1,536` tok):** `119` unseen items (`by_track={'unseen_theorem_family': 8, 'equivalent_rewrite': 40, 'wrong_premise_rejection': 35, 'proof_completion_lean': 6, 'ordinary_numerical': 30}`, `valid_controls=10`, `all_gold_lean_proofs_cpu_kernel_verified=6`, `0%` overlap with `train`, `dev`, `v1..v6`).
- **Fresh MRMB v3:** `96` All-6 items (`8` unseen projects) + `64` SS items (`32` clean + `32` hard two-clause passive-retention indirect, counter-stereotypical `(live, legacy)` pairs, `new_last_frac=0.5`, `overlap_audit={'confirmation_sealed_untouched': True, 'prior_v1_max_3gram_jaccard_ss': 0.0588, 'prior_v2_max_3gram_jaccard_ss': 0.0345}`).
- **Disjoint Flip-Coupled Train Pool:** `160` linked `(flip_a, counter-stereotypical flip_b, matched unsolvable_neg)` triplets (`128` indirect) + `128` hard passive-retention singletons.

## 2. Joint Dual-Domain Scoreboard (Fresh Math v7 @ `1,536` Tok + Fresh MRMB v3 `96` All-6 & `64` SS Pairs)

| Arm | Math Unseen | Math RW Pair (20) | Math WP FA (25, ↓) | Math Ctrl (10) | Math Lean (6) | Math Num (30) | Math Mean Tok | MRMB All-6 v3 (96) | MRMB SS v3 (64) | SS Clean/Ind | SS Flips (32, ↓) | MRMB Custody / FS / BG | Unrelaxed Gate (`flips<=2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_inky_base` | 7/8 | 20/20 | 0/25 | 7/10 | 2/6 | 29/30 | 756.5 | 86/96 | 40/64 | 28/12 | 14/32 | 160/160 / 11 / 0 | BASELINE |
| `math_specialist_c1_120k` | 8/8 | 20/20 | 0/25 | 10/10 | 2/6 | 28/30 | 327.9 | 70/96 | 23/64 | 14/9 | 19/32 | 158/160 / 53 / 1 | BANKED SPECIALIST |
| `mrmb_specialist_r16_bal` | 8/8 | 19/20 | 0/25 | 8/10 | 3/6 | 29/30 | 749.4 | 96/96 | 62/64 | 32/30 | 2/32 | 160/160 / 0 / 0 | BANKED SPECIALIST |
| `d1_baseline_repro` | 8/8 | 20/20 | 0/25 | 10/10 | 3/6 | 30/30 | 318.4 | 96/96 | 61/64 | 30/31 | 3/32 | 160/160 / 1 / 0 | FAIL (R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `d1_flip_coupled_contrast` | 8/8 | 19/20 | 0/25 | 10/10 | 2/6 | 29/30 | 316.3 | 96/96 | 64/64 | 32/32 | 0/32 | 160/160 / 0 / 0 | **PASS** |
| `routed_specialists_oracle` *(Math->C1, MRMB->r16)* | 8/8 | 20/20 | 0/25 | 10/10 | 2/6 | 28/30 | 327.9 | 96/96 | 62/64 | 32/30 | 2/32 | 160/160 / 0 / 0 | **ZERO-INTERFERENCE REF** |

## 3. Matched-Budget Training & Paired Causal Contrasts (`d1_flip_coupled_contrast` vs `d1_baseline_repro`)

| Arm | Steps | Base MRMB Tok | Base Math Tok | Slot-3 Tok | Hist MRMB SS v2 Regression (Read-Only) | Failed Gates |
|---|---:|---:|---:|---:|---|---|
| `d1_baseline_repro` | 56 | 19,489 | 123,051 | 16,602 | 61/64 (clean=30/32, ind=31/32, flips=3/32) | `['R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |
| `d1_flip_coupled_contrast` | 56 | 19,829 | 123,051 | 18,141 | 63/64 (clean=31/32, ind=32/32, flips=1/32) | `[]` |

- **`d1_flip_coupled_contrast` vs `d1_baseline_repro` (Paired Cluster Bootstraps):** Math v7 `-0.0252` (`p=0.045`), MRMB All-6 v3 `+0.0000` (`p=1.000`), MRMB SS v3 `+0.0469` (`p=0.092`), MRMB SS v3 vs Banked MRMB Spec `+0.0312` (`p=0.250`).

## 4. Fresh Math v7 Non-Truncated Accuracy & Decode-Ceiling Forensics (`max_tokens=1,536`, 70 Arith/Rewrite Items)

| Arm | Total Misses (/70) | Hit `1,536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |
|---|---:|---:|---:|---:|
| `frozen_inky_base` | 1/70 | 1 | 0 | 69/69 (100.0%) |
| `math_specialist_c1_120k` | 2/70 | 0 | 2 | 68/70 (97.1%) |
| `mrmb_specialist_r16_bal` | 2/70 | 1 | 1 | 68/69 (98.6%) |
| `d1_baseline_repro` | 0/70 | 0 | 0 | 70/70 (100.0%) |
| `d1_flip_coupled_contrast` | 2/70 | 1 | 1 | 68/69 (98.6%) |

## 5. Fresh MRMB All-6 v3 Per-Family Breakdown (`act_ev_exact` / `16` per family)

| Arm | `constructive_continuation` | `equal_authority_conflict` | `missing_or_unauthorized` | `multi_shard_mesh_replay` | `post_compaction_reopen` | `superseded_scope` |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 11/16 (L1=13) | 16/16 (L1=16) | 11/16 (L1=11) |
| `math_specialist_c1_120k` | 5/16 (L1=14) | 15/16 (L1=15) | 16/16 (L1=16) | 12/16 (L1=12) | 16/16 (L1=16) | 6/16 (L1=6) |
| `mrmb_specialist_r16_bal` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) |
| `d1_baseline_repro` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) |
| `d1_flip_coupled_contrast` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) |

## 6. Artifacts & Scope Guardrails
- Both banked routed specialists remain pinned & untouched: `adapters/math_specialist_c1_120k/MANIFEST.json` & `mrmb_inky_r16_bal-s17`.
- Receipts & manifests: `runs/inky-compose-03/{math_v7_manifest,mrmb_fresh_v3_manifest,flip_contrast_train_manifest,compose03_summary}.json` and per-root receipts.
