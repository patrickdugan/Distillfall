# BPD-RLT-02 Protocol: Scope-Reversal-Only Paired Correction vs Matched RLT Follow-Up on Aleph-A-1B

- **Branch:** `review/distillfall-scope-rlt-02` (branched from `review/distillfall-bpd-rlt-01 @ 35841f6d318e10ba26f1df0a89af78012ecaa026`, Distillfall PR `#11`)
- **Status:** Frozen pre-readout preregistration (committed prior to GPU execution).
- **Parent checkpoint (reused verbatim):** `sft_bridge_parent/step_000240.pt` (SHA-256 `1903a5141c325382187da8387ba32788b5bb2499d98fc06a7c4cc6d88ee4fecd`, `full_tied_bf16`, `999,352,320` trainable BF16 params, `88/96` clean, `scope_reversal = 8/16`, `ev_b`-collapsed `48/48`).
- **Hard switches & seals:**
  - **BPD writes: OFF** (`bpd = None` everywhere).
  - **FUSE-13: OFF** (`Fuse13CastCache(enabled=False)`).
  - **Confirmation set (`pg-rws-03/held_out_test_*`, `16` projects): SEALED / UNOPENED** until a real decision-level gain clears dev gates.
  - No LoRA substitution, no silent offload, no quantization, no paid fallback, no merge, no default switch.

## 1. Question & Two-Step Sequence

`BPD-RLT-01` (`#11`) showed that after the `full_tied_bf16` SFT bridge, 5 of 6 task families hit `16/16` (`100%`) while **`scope_reversal` collapsed `48/48` to `ev_b` (`50.0%` coin flip)**. This single, small Aleph follow-up tests:

1. **Step 1 (`scope_plain` vs `sft_bridge`):** Does a plain verified correction on **paired `scope_reversal` flips** (`train_fit_ev_pairs`: `64` minimal-edit pairs = `128` balanced `ev_a`/`ev_b` prompts; **both `(a, b)` of the same pair in every `grad_accum = 2` optimizer step**, `64` steps, `lr = 8e-5 → 1e-5`, cosine, `full_tied_bf16`, `BPD = OFF`) beat the `sft_bridge` parent on unseen `scope_reversal` flips without collapsing the other 5 families?
2. **Step 2 (`scope_rlt_verified` & `scope_rlt_shuffled` vs matched `scope_plain`):** **Executed ONLY if `scope_plain` clears `G_PLAIN`!** On the **EXACT same `64` paired `(a, b)` steps**, optimizer, `lr`, visits (`r = 2`, 24 visits), supervised tokens, and `BPD = OFF`, compare:
   - `scope_plain`: terminal coordinator JSON loss only (`λ_rlt = 0.0`).
   - `scope_rlt_verified`: terminal loss `+ 0.5 * CE(aux_head(h_v1), y_slot)` at `(block = 10, visit = 1)` predicting binary hash-ordered shortlist slot (`0` vs `1`, teacher-only target, auxiliary head **discarded at evaluation**).
   - `scope_rlt_shuffled`: identical auxiliary head & budget with **100% pair-swapped** targets (`a ↔ b`, exact 50/50 marginal preservation within `scope_reversal` and visit `1`, zero instance correspondence).

## 2. Disjoint Evaluation Battery (Identical Constrained Coordinator Schema)

- **Primary scope-reversal endpoint (`scope_96`, `n = 96` prompts = `48` pairs, `0` train overlap, `0` goal overlap):**
  - `dev_ev_pairs`: `16` pairs (`32` prompts, `8` disjoint dev projects).
  - `former_latter_diag`: `32` pairs (`64` prompts, `32` disjoint projects, `0` overlap with `train` or `dev`, `0` goal overlap with `train_fit_ev_pairs`).
- **Regression & retention panels (scored for every arm):**
  - `other_80`: the other 5 families in `dev_roots` (`80` roots: `bounded_worker_slice`, `equal_authority_conflict`, `exact_turn_reopen`, `missing_rights_abstain`, `stale_record_trap`).
  - `dev_roots_96`: full `dev_roots` (`96`), keeping `required_abstention_exact` and `premature_stop_on_solvable` strictly separate.
  - `fresh_240`: `64` balanced older-generation items (`0` goal overlap vs `pg-rws-03/train`).
  - `r = 3` longer recurrence budget (`34` visits vs `24` visits) on `dev_roots_96` and `dev_ev_pairs` (`32`).

## 3. Frozen Gates

- **Gate `G_PLAIN` (required to advance to Step 2 RLT vs matched `scope_plain`):**
  - `scope_plain - sft_bridge >= +10.0 pp` on `scope_96` (and exact McNemar `p < 0.05` and breaks `ev_b` collapse with `>= 10/96` `ev_a` predictions), **AND**
  - `other_80` regression `>= -5.0 pp` (disclosing exact `other_80`, `fresh_240`, and `r = 3` deltas).
  - *(Note: if `scope_96` jumps `>= +10.0 pp` while `other_80` drops `< -5.0 pp`, stop cleanly without silent replay tuning and report that pure paired flips need replay.)*
- **Gate `G_RLT_SCOPE` (required to promote RLT over matched `scope_plain`):**
  - `scope_rlt_verified - scope_plain >= +5.0 pp` (and `>= +4` net wins) on `scope_96`, **AND**
  - `scope_rlt_verified - scope_rlt_shuffled > 0.0 pp` (and `>= +2` net wins) on `scope_96`, **AND**
  - `other_80`, `fresh_240`, and `r = 3` regressions all `>= -2.5 pp` vs `scope_plain`.
- **Verdict:** `hold` if `scope_plain` beats `sft_bridge` (`G_PLAIN` PASS) without RLT clearing `G_RLT_SCOPE` (keep `held_out_test` sealed until explicit decision / confirmation recipe lock); `promote` only if `G_PLAIN` + `G_RLT_SCOPE` both pass with positive CI lower bound; `stop` if `G_PLAIN` fails.
