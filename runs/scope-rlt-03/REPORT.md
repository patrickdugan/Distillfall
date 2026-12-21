# BPD-RLT-03 Report: Decision-Token-Only Scope-Reversal Retry on Aleph-A-1B (`stop`)

- **Branch:** `review/distillfall-scope-rlt-03` (stacked on `review/distillfall-scope-rlt-02 @ c0a9cf55778b21900e26e37ac3335bf120adacd2`, Distillfall PR `#12`)
- **Pre-readout frozen commit:** `be4af54` (`PROTOCOL.md`, `run_scope_rlt03.py`, `2/2` tests OK)
- **Switches & seals:** `BPD = OFF`, `FUSE-13 = OFF`, `full_tied_bf16` (`999,352,320` trainable params, zero offload/quant/LoRA), **`held_out_test` (`16` projects) CLOSED/SEALED**, reused verified `sft_bridge_parent/step_000240.pt` (SHA-256 `1903a5141c325382187da8387ba32788b5bb2499d98fc06a7c4cc6d88ee4fecd`).
- **Verdict:** **`stop`** (`G_PLAIN_DECTOK = FAIL`, **Step 2 `RLT` = `SKIPPED_G_PLAIN_DECTOK_FAILED`**, `promote = false`, no merge, no default switch).

---

## 1. Exact Delta vs `#12` & `ln(2)` Decision-Token Readout (`639.98 s`, `64` paired steps)

Every `(a, b)` pair in `train_fit_ev_pairs` (`64` pairs) has length `47` tokens and differs strictly at target index `36` (`81='a'` vs `82='b'`). Only change vs `#12`: `loss_mask` supervises **strictly index `36`** (`sum(loss_mask) == 1`). Training `dectok_ce` moved `0.7004 → 0.4423` (`mean_last8 = 0.6262`, `mean_grad_norm = 11.09` vs `0.11` in `#12`, `48.7%` of sampled BF16 params moved, `param_l2_delta = 2.93`).

| Arm | `train_fit` `dectok_ce` / `bin_ce` / `bin_acc` | `scope_96` `dectok_ce` / `bin_ce` / `bin_acc` | `scope_96` Exact | `both_exact` (`48`) | `other_80` | `fresh_240` | `r=3` (`96`) | Greedy `8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_bridge` | `0.7082 / 0.7003 / 50.00%` (`64/128`) | `0.7090 / 0.7010 / 47.92%` (`46/96`) | `47/96` (`48.96%`) | `0/48` | `80/80` | `32/64` | `90/96` | `8/8` |
| `dectok_plain` | `0.5905 / 0.5904 / 67.19%` (`86/128`) | `0.6711 / 0.6710 / 51.04%` (`49/96`) | **`0/96` (`0.00%`)** | **`0/48`** | `52/80` | `32/64` | `52/96` | **`3/8`** |

*(Reference: `ln(2) = 0.69315`. `dectok_plain` `train_fit` dropped `-0.1027` nats below `ln(2)`, while fresh `scope_96` dropped only `-0.0221` nats and stayed near chance `49/96 = 51.04%`.)*

---

## 2. Two Separate Failure Modes Established

1. **Loss weighting did NOT cause the OOD scope-binding failure:** Un-diluting the `idx=36` gradient clearly broke chance on **`train_fit` (`50.0% → 67.2%`, `CE 0.7003 → 0.5904`)**, yet **fresh `scope_96` binary `a`-vs-`b` accuracy barely moved (`47.92% → 51.04%`, `+3` items, `CE 0.6710`)** — memorizing `train_fit` wording without binding unseen `scope_reversal` / `former_latter` flips.
2. **Dropping supervision on the other 46 JSON tokens broke schema & non-scope tasks:** Pushing raw full-vocab logits toward tokens `81 ('a')` / `82 ('b')` corrupted JSON generation (`greedy 8/8 → 3/8`, e.g., `{"decision":"select","ranked_evidence_ids":["pgws03_dev_a"],"recommended_module":"b"]...`), collapsed **`scope_96` `96/96` to `abstain`**, dropped `stale_record_trap` `16/16 → 0/16`, `bounded_worker_slice` `16/16 → 4/16` (`12` premature stops), `other_80` `80/80 → 52/80` (`-35.00 pp`), and `r=3` `90/96 → 52/96` (`-39.58 pp`).

---

## 3. Gates, EvalMath & Verdict (`stop`)

- **`G_PLAIN_DECTOK`:** **FAIL** (`both_exact=0<18`, `scope_gain=-48.96pp<15.00pp`, `other_80=-35.00pp`, `r3=-39.58pp`).
- **Step 2 (`RLT`):** **`SKIPPED_G_PLAIN_DECTOK_FAILED`** (BPD off, `held_out_test` sealed).
- **EvalMath@64108859 `--report --strict` (SHA `9b6ce098...`):** raw exit **`2`** (`NO_POSITIVE_PILOT_SIGNAL`, `mean_pilot_effect = -0.49375`, `confirmation_authorized = false`).
- **Decision:** **`stop`** — do not spend more compute on RLT or BPD for this Aleph `scope_reversal` setup. Any future Aleph retry would need genuinely richer, varied scope-binding training data (not loss reweighting on `64` template-repetitive pairs) while keeping full-schema supervision intact.
