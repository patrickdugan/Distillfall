# INKY-COMPOSE-01: Cross-Family Retention & Adapter Composition Tournament (`Math Specialist C1` × `MRMB r=16`)

- **Generated (UTC):** `2027-01-02T06:07:56Z`
- **Base Model & LoRA Spec:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, `train_attn=train_mlp=train_unembed=True`)
- **Banked Math Specialist (`C1_120k`):** `tinker://4a078ee2-c611-57dd-a15b-c94f63dcea8b:train:0/sampler_weights/inky-math-soak-04-arm_c1_concise_120k-r16-s20270104` (see [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json) & [`docs/MATH_SPECIALIST_C1_CARD.md`](MATH_SPECIALIST_C1_CARD.md))
- **Banked MRMB Specialist (`mrmb_inky_r16_bal`):** `tinker://f7127bd0-3236-522d-bf36-a7d58e850e4b:train:0/sampler_weights/mrmb_inky_r16_bal-s17`
- **Verdict:** **`KEEP_SEPARATE_ROUTED_SPECIALISTS`** (Winning composed arm: `None`, Persisted URI: `None`)
- **Official MRMB `confirmation.jsonl` (`192` roots):** Strictly sealed & untouched (`True`).
- **Measured Tinker API Spend:** `$0.0000` USD (checkpoints `94 -> 94`, `98.5175 -> 98.5175 GB`, throttle events `0`)

## Executive Summary

1. **Math Specialist C1 (`arm_c1_concise_multistep_120k`) banked & re-verified on fresh unseen Math v5 (`@1,536` tok):** hits **`30/30` (100%) numerical** vs frozen `27/30` (`+10.0pp`, cluster `p=0.015`), `10/10` unseen theorem family, `10/10` valid controls (vs frozen `8/10`), `0/25` wrong-premise false accepts, `19/20` rewrite pairs (vs frozen `20/20`), and `4/8` CPU Lean 4 kernel-verified proofs at **`366.1` mean tokens** (`2.25x` shorter than frozen's `825.0` tok; all-cluster `+3.25pp`, `p=0.039`). Explicit caveats retained verbatim in [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json) (no general math mastery claim; single-prompt Kronecker smoke miss and v4 `10/70` ceiling truncations preserved).
2. **Sharp Asymmetric Cross-Family Interference in Phase 1:**
   - **`mrmb_specialist_r16_bal` -> Fresh Math v5:** Nearly zero interference (`27/30` numerical, `10/10` unseen, `19/20` rewrite pairs, `0/25` WP FA, `5/8` Lean `+1` vs frozen, `788.8` tok; all-cluster delta vs frozen `-0.81pp`, `p=0.905`), while generalizing strongly to fresh unseen MRMB (`95/96` All-6, `61/64` SS pairs, `1/32` flip, `0` false stops, `0` bad guesses).
   - **`math_specialist_c1_120k` -> Fresh MRMB:** Catastrophic over-abstention interference (`62/96` All-6 `-34.4pp`, `19` false stops, `2` bad guesses; `15/64` SS pairs `-71.9pp`, `48/64` false stops, `p=0.000`). C1's wrong-premise rejection reflex fires aggressively on solvable MRMB cards that reference a superseded record, and `constructive_continuation` emits wrong action labels (`3/16` exact despite `16/16` L1 provenance).
3. **Controlled Composition Tournament (`comp_a`, `comp_b`, `comp_c`) & Zero-Sacrifice Verdict (`KEEP_SEPARATE_ROUTED_SPECIALISTS`):**
   - **`comp_a_unanchored` (forgetting control, `C1 -> +48` MRMB steps):** Recovers MRMB (`95/96` All-6, `61/64` SS pairs, `3` flips) but collapses Math numerical `30/30 -> 18/30` and rewrite pairs `19/20 -> 12/20` (`-17.1pp` vs C1, `p=0.032`).
   - **`comp_b_anchored` (`C1 -> +48` 50/50 MRMB + Concise Math/Formal replay):** Preserves arithmetic/rewrites (`30/30` num, `20/20` rw, `366.4` tok) but loses 1 Lean proof (`3/8`, failing `G3`) and drops MRMB SS pairs to `57/64` (`3` flips, `1` false stop, failing `R4`).
   - **`comp_c_joint` (shared parent `arm_b_100k -> 50` joint steps full `123K` C1 Math + `17.2K` MRMB):** Strongest single-adapter composition — **passes `M2` Math specialist retention** (`29/30` num, `19/20` rw, `4/8` Lean, `0/25` WP FA, `10/10` ctrl, `377.0` tok; `-0.81pp` vs C1, `p=0.710`) AND **ties `mrmb_specialist_r16_bal` on All-6 (`95/96`, `L1=95/96`, `1` flip, `0` false stops; `R1/R2/R3` PASS)**, missing dual-domain promotion only on MRMB SS order robustness (`58/64` with `4/32` flips vs `61/64` with `1/32` flip; `R4` FAIL) and frozen's strict `0.02` rewrite slack (`19/20` vs `20/20`; `M1` FAIL).
   - **Operational Decision:** Because Math (thinking-channel template) and MRMB (direct-JSON prefill template) have 100% disjoint system prompts and formats, deterministic routing (`routed_specialists_oracle`) preserves **100% of both specialists' gains** (`30/30` Math num @ `366` tok + `95/96` All-6 + `61/64` SS pairs with `1` flip) at `0.00 GB` additional Tinker storage. No composed checkpoint was persisted.

## 1. Fresh Dual-Domain Unseen Evaluation Suites (Zero Overlap With Any Prior Split)

- **Fresh Math v5 (`math_fresh_compose_v5.jsonl`, evaluated uniformly at `max_tokens=1,536`):** `123` brand-new items across `7` clusters (`by_track={'unseen_theorem_family': 10, 'equivalent_rewrite': 40, 'wrong_premise_rejection': 35, 'proof_completion_lean': 8, 'ordinary_numerical': 30}`, `valid_controls=10`, `all_gold_lean_proofs_cpu_kernel_verified=8`, `0%` overlap with `train`, `dev`, `v1`, `v2`, `v3`, `v4`).
- **Fresh MRMB All-6 (`mrmb_fresh_all6_v1.jsonl`):** `96` brand-new items across `8` unseen projects (`by_family={'post_compaction_reopen': 16, 'superseded_scope': 16, 'missing_or_unauthorized': 16, 'equal_authority_conflict': 16, 'constructive_continuation': 16, 'multi_shard_mesh_replay': 16}`).
- **Fresh MRMB Superseded-Scope Pairs (`mrmb_fresh_ss_pairs_v1.jsonl`):** `64` items (`32` exact `50/50` order-balanced unseen flip pairs: `32` clean + `32` indirect/adversarial; `overlap_audit={'confirmation_sealed_untouched': True, 'prior_dev_max_3gram_jaccard_all6': 0.08, 'prior_dev_max_3gram_jaccard_ss': 0.0, 'prior_ss_eval_max_3gram_jaccard_all6': 0.0, 'prior_ss_eval_max_3gram_jaccard_ss': 0.0}`).

## 2. Joint Dual-Domain Scoreboard (Fresh Math v5 @ `1,536` Tok + Fresh MRMB `96` All-6 & `64` SS Pairs)

| Arm | Math Unseen | Math RW Pair (20) | Math WP FA (25, ↓) | Math Ctrl (10) | Math Lean (8) | Math Num (30) | Math Mean Tok | MRMB All-6 (96) | MRMB All-6 L1 | MRMB SS Pairs (64) | SS Clean/Ind (32/32) | SS Flips (32, ↓) | MRMB Custody / FS / BG | Dual-Domain Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_inky_base` | 10/10 | 20/20 | 0/25 | 8/10 | 4/8 | 27/30 | 825.0 | 84/96 | 88/96 | 47/64 | 24/23 | 9/32 | 160/160 / 16 / 0 | BASELINE |
| `math_specialist_c1_120k` | 10/10 | 19/20 | 0/25 | 10/10 | 4/8 | 30/30 | 366.1 | 62/96 | 75/96 | 15/64 | 4/11 | 9/32 | 160/160 / 67 / 2 | BANKED SPECIALIST |
| `mrmb_specialist_r16_bal` | 10/10 | 19/20 | 0/25 | 7/10 | 5/8 | 27/30 | 788.8 | 95/96 | 95/96 | 61/64 | 32/29 | 1/32 | 160/160 / 0 / 0 | BANKED SPECIALIST |
| `comp_a_unanchored` | 10/10 | 12/20 | 0/25 | 10/10 | 4/8 | 18/30 | 260.7 | 95/96 | 95/96 | 61/64 | 32/29 | 3/32 | 160/160 / 0 / 0 | FAIL (M1_math_admissible_vs_frozen, M2_math_retains_specialist_c1, R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `comp_b_anchored` | 10/10 | 20/20 | 0/25 | 10/10 | 3/8 | 30/30 | 366.4 | 93/96 | 93/96 | 57/64 | 30/27 | 3/32 | 160/160 / 1 / 0 | FAIL (M1_math_admissible_vs_frozen, M2_math_retains_specialist_c1, R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `comp_c_joint` | 10/10 | 19/20 | 0/25 | 10/10 | 4/8 | 29/30 | 377.0 | 95/96 | 95/96 | 58/64 | 31/27 | 4/32 | 160/160 / 0 / 0 | FAIL (M1_math_admissible_vs_frozen, R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen) |
| `routed_specialists_oracle` *(Math->C1, MRMB->r16)* | 10/10 | 19/20 | 0/25 | 10/10 | 4/8 | 30/30 | 366.1 | 95/96 | 95/96 | 61/64 | 32/29 | 1/32 | 160/160 / 0 / 0 | **ZERO-INTERFERENCE REF** |

## 3. Fresh Math v5 Non-Truncated Accuracy & Decode-Ceiling Forensics (`max_tokens=1,536`, 70 Arith/Rewrite Items)

| Arm | Total Misses (/70) | Hit `1,536` Cap | Non-Truncated Errors | Non-Truncated Accuracy |
|---|---:|---:|---:|---:|
| `frozen_inky_base` | 3/70 | 3 | 0 | 67/67 (100.0%) |
| `math_specialist_c1_120k` | 1/70 | 0 | 1 | 69/70 (98.6%) |
| `mrmb_specialist_r16_bal` | 4/70 | 4 | 0 | 66/66 (100.0%) |
| `comp_a_unanchored` | 22/70 | 0 | 22 | 48/70 (68.6%) |
| `comp_b_anchored` | 0/70 | 0 | 0 | 70/70 (100.0%) |
| `comp_c_joint` | 2/70 | 1 | 1 | 68/69 (98.6%) |

## 4. Fresh MRMB All-6 Per-Family Breakdown (`act_ev_exact` / `16` per family)

| Arm | `constructive_continuation` | `equal_authority_conflict` | `missing_or_unauthorized` | `multi_shard_mesh_replay` | `post_compaction_reopen` | `superseded_scope` |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_inky_base` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 8/16 (L1=12) | 16/16 (L1=16) | 12/16 (L1=12) |
| `math_specialist_c1_120k` | 3/16 (L1=16) | 14/16 (L1=14) | 16/16 (L1=16) | 11/16 (L1=11) | 16/16 (L1=16) | 2/16 (L1=2) |
| `mrmb_specialist_r16_bal` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 15/16 (L1=15) |
| `comp_a_unanchored` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 15/16 (L1=15) |
| `comp_b_anchored` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 13/16 (L1=13) |
| `comp_c_joint` | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 16/16 (L1=16) | 15/16 (L1=15) |

## 5. Dual-Domain Non-Compensatory Gate Audit & Cluster Bootstraps

| Composition Arm | Training Recipe (Sup Tok) | Math v5 vs Frozen (All-Clust) | Math v5 vs C1 Spec (All-Clust) | MRMB All-6 vs Spec | MRMB SS vs Spec | MRMB SS vs Frozen | Failed Gates |
|---|---|---|---|---|---|---|---|
| `comp_a_unanchored` | `48st` (MRMB `16,764`, Math `0`) | -0.1382 `p=0.198` | -0.1707 `p=0.032` | +0.0000 `p=1.000` | +0.0000 `p=1.000` | +0.2188 `p=0.000` | `['M1_math_admissible_vs_frozen', 'M2_math_retains_specialist_c1', 'R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |
| `comp_b_anchored` | `48st` (MRMB `17,443`, Math `83,807`) | +0.0325 `p=0.010` | +0.0000 `p=1.000` | -0.0208 `p=0.185` | -0.0625 `p=0.163` | +0.1562 `p=0.000` | `['M1_math_admissible_vs_frozen', 'M2_math_retains_specialist_c1', 'R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |
| `comp_c_joint` | `50st` (MRMB `17,167`, Math `123,051`) | +0.0244 `p=0.196` | -0.0081 `p=0.710` | +0.0000 `p=1.000` | -0.0469 `p=0.316` | +0.1719 `p=0.000` | `['M1_math_admissible_vs_frozen', 'R4_mrmb_ss_pairs_retains_specialist_and_beats_frozen']` |

## 6. Artifacts & Scope Guardrails
- Banked Math Specialist manifest: [`adapters/math_specialist_c1_120k/MANIFEST.json`](../adapters/math_specialist_c1_120k/MANIFEST.json) (explicitly scopes away general math mastery and documents the Kronecker smoke miss and `1,536`-tok ceiling truncations).
- Receipts & manifests: `runs/inky-compose-01/{math_v5_manifest,mrmb_fresh_manifest,compose01_summary}.json` and per-root `{math_v5_m1536,mrmb_all6,mrmb_ss_pairs}_*_receipts.jsonl`.
