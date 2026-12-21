# BPD-RLT-02 Report: Scope-Reversal-Only Paired Correction on Aleph-A-1B (`stop`)

- **Branch:** `review/distillfall-scope-rlt-02` (branched from `review/distillfall-bpd-rlt-01 @ 35841f6d318e10ba26f1df0a89af78012ecaa026`, Distillfall PR `#11`)
- **Pre-readout frozen commit:** `b7eea608f5d5d450fed8d90fb45bbd56dcf338fc` (`PROTOCOL.md`, `run_scope_rlt02.py`, `2/2` tests OK)
- **Switches & seals:** `BPD = OFF`, `FUSE-13 = OFF`, `full_tied_bf16` (`999,352,320` trainable params, zero offload/quant/LoRA), **`held_out_test` (`16` projects) SEALED/UNOPENED**, reused verified `sft_bridge_parent/step_000240.pt` (SHA-256 `1903a5141c325382187da8387ba32788b5bb2499d98fc06a7c4cc6d88ee4fecd`).
- **Verdict:** **`stop`** (`G_PLAIN = FAIL`, **Step 2 `RLT` = `SKIPPED_G_PLAIN_FAILED`**, `promote = false`, no merge, no default switch).

---

## 1. Results (`64` paired `(a, b)` steps, `grad_accum = 2`, `lr = 8e-5 → 1e-5`, `520.76 s` total)

| Arm | `scope_96` (`dev_ev + fl`) | `dev_ev_32` | `fl_64` | `both_exact` (`48` pairs) | Pred Suffix (`a` / `b`) | `other_80` | `fresh_240` (`64`) | `r=3` (`96`) | `r=3 ev` (`32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_bridge` (parent) | `47/96` (`48.96%`) | `16/32` | `31/64` | `0/48` | `1 / 95` | `80/80` | `32/64` | `90/96` | `16/32` |
| `scope_plain` (`64` pairs) | `51/96` (`53.12%`) | `16/32` | `35/64` | `4/48` | `43 / 53` | `79/80` | `32/64` | `86/96` | `16/32` |

- **Paired `scope_plain - sft_bridge` (`scope_96`, `40` disjoint projects):** `23` wins / `19` losses / `54` ties, **`+4.17 pp` (`net = +4`)**, exact McNemar **`p = 0.643969`**, project-bootstrap 95% CI **`[0.0, +9.18] pp`**.
- **Paired `other_80` (`8` dev projects):** `0` wins / `1` loss / `79` ties (`-1.25 pp`, `p = 1.0`, `bounded_worker_slice 15/16`, all other 4 families `16/16`).
- **Frozen `G_PLAIN`:** **FAIL** (`scope_gain = 4.17 pp < 10.00 pp`, `mcnemar_p = 0.643969 >= 0.05`, even though `ev_a` collapse broke `1 → 43`).
- **Step 2 (`scope_rlt_verified` / `scope_rlt_shuffled`):** **`SKIPPED_G_PLAIN_FAILED`** (per user instruction and frozen protocol).
- **EvalMath@64108859 `--report --strict` (SHA `9b6ce098...`):** raw exit **`2`** preserved (`TARGET_BELOW_EFFECT_FLOOR`, `mean_pilot_effect = 0.05`, `confirmation_authorized = false`).

---

## 2. Exact Mechanistic Diagnosis: `47×` Loss Dilution at `ln(2) / 47`

- Every `scope_reversal` target JSON string is **exactly `47` tokens** long (`min = mean = max = 47`).
- `46` of those `47` tokens are constant JSON/prefix boilerplate already memorized (`CE ≈ 0.000`) by `sft_bridge`.
- **Only 1 token (`a` vs `b`) distinguishes the paired flip:**
  - Chance loss averaged over `47` tokens = **`ln(2) / 47 = 0.01475`**.
  - Observed `scope_plain` training loss stayed completely flat at chance: **`first_ce = 0.01497 → last_ce = 0.01509` (`mean_last8_ce = 0.01486`, `mean_grad_norm = 0.1109`)**, even though `40.14%` of sampled BF16 parameters moved (`param_l2_delta = 2.276`).
- **Conclusion:** Putting `(a, b)` in the same optimizer step cleanly removed the marginal `ev_b` prior (`1/95 → 43/53`), but **token-averaged CE over `47` JSON tokens diluted the single `a`/`b` decision gradient by `47×`**, leaving `scope_plain` at `4/48` both-exact (`p = 0.644`) while drifting `r=3` down `90 → 86`.

---

## 3. Next Decision (`stop`)

Do **not** scale `BPD-RLT-02`, do **not** enable BPD/RLT, and keep `held_out_test` sealed. If running one more tiny Aleph test later, replace `1/47` mean JSON CE with a **decision-token-weighted CE or direct paired `log P(ev_a) − log P(ev_b)` margin loss** (verifying `train_fit` loss actually drops below `ln(2)/47` first) before testing RLT against that matched control.
