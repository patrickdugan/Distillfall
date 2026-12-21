# BPD-RLT-03 Protocol: Decision-Token-Only Scope-Reversal Retry on Aleph-A-1B

- **Branch:** `review/distillfall-scope-rlt-03` (stacked on `review/distillfall-scope-rlt-02 @ c0a9cf55778b21900e26e37ac3335bf120adacd2`, Distillfall PR `#12`)
- **Status:** Frozen pre-readout preregistration (committed prior to GPU execution).
- **Parent checkpoint (reused verbatim):** `sft_bridge_parent/step_000240.pt` (SHA-256 `1903a5141c325382187da8387ba32788b5bb2499d98fc06a7c4cc6d88ee4fecd`, `full_tied_bf16`, `999,352,320` trainable BF16 params).
- **Hard switches & seals:** `BPD = OFF`, `FUSE-13 = OFF`, **`held_out_test` (`16` projects) CLOSED/SEALED**, no LoRA substitution, no silent offload/quantization, no paid fallback, no merge, no default switch.

## 1. Exact Delta vs `BPD-RLT-02` (`#12`)

Every single `(a, b)` pair in `train_fit_ev_pairs` (`64` pairs) has target length `47` tokens and differs in **exactly one token position (`idx = 36`: `81='a'` vs `82='b'`)**.

- **ONLY change:** Replace `47`-token mean CE with **loss strictly on target token index `36`** (full-vocab CE at the single decision token position, `sum(loss_mask) == 1`).
- **Identical:** starting checkpoint, `64` paired `(a, b)` optimizer steps (`grad_accum = 2`), `lr = 8e-5 → 1e-5` (cosine), `grad_clip = 1.0`, `weight_decay = 0.01`, `r = 2` (`24` visits), seed `20261222`.
- **Direct `ln(2)` scoring:** Log **both** full-vocab decision-token CE (`vs ln(2) = 0.693147`) **and** binary `a`-vs-`b` CE on `train_fit` (training trajectory) and `scope_96` (`dev_ev_32 + former_latter_diag_64`), separating: (i) failure to fit `train_fit` vs (ii) `train_fit` memorization without OOD scope binding vs (iii) genuine scope binding.

## 2. Frozen Gates

- **Gate `G_PLAIN_DECTOK` (Step 1, required to run Step 2 RLT):**
  - `scope_96` **`both_exact >= 18/48` (`37.5%`)** (exceeds `0.25` uncoupled chance, `0/48` bridge, and `4/48` `#12`), **AND**
  - `scope_96` paired gain vs `sft_bridge >= +15.0 pp` (exact McNemar `p < 0.05`), **AND**
  - Retention intact vs `sft_bridge`: `other_80 >= -5.0 pp`, `fresh_240 >= -5.0 pp`, `r = 3` (`96`) `>= -5.0 pp`.
  - Also log an `8`-root greedy unconstrained schema check (`greedy_schema_ok`) to verify the other 46 un-supervised JSON tokens did not drift.
- **Step 2 (`RLT`, executed ONLY if `G_PLAIN_DECTOK` passes):**
  - Compare `scope_dectok_rlt_verified` (2-class hash-ordered slot `0/1` aux head at `(block=10, visit=1)`, `λ_rlt = 0.5`, head discarded at eval) and `scope_dectok_rlt_shuffled` (`100%` pair-swapped `a ↔ b` targets, exact 50/50 marginals) strictly against the matched `scope_dectok_plain` control.
  - **Gate `G_RLT_DECTOK`:** `verified - plain >= +5.0 pp` (`>= +4` net wins AND `both_exact` strictly higher), `verified - shuffled > 0.0 pp` (`>= +2` net wins), and `other_80`, `fresh_240`, `r = 3` all `>= -2.5 pp` vs `plain`.
- **Verdict:** If `scope_dectok_plain` still cannot bind scope (`G_PLAIN_DECTOK = FAIL`), skip RLT immediately and report `stop` (leaving `held_out_test` sealed).
