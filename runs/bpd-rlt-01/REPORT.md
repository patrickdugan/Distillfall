# Distillfall Native BPD Steering + RLT Pilot Report (`BPD-RLT-01`)

- **Branch:** `review/distillfall-bpd-rlt-01` (branched from `review/distillfall-posttrainer-01 @ 0edae2cf5de1094c1e8394e45e298d4d7dc17f7f`)
- **Pre-readout frozen commits:** `77a3fa2` (protocol, separate 04F BPD & RLT switches, balanced flip pairs, retention panels, `52/52` unit tests) → `7a9cd7b` (`torch.cuda.set_device` pre-readout fix) → `bd66241` (streaming SHA-256 + retry `os.replace` + `1.91 GiB` weights-only low-disk checkpoint policy)
- **Verdict:** **`stop`** (`promote = false`, **`G_BPD = FAIL`**, **`G_RLT = FAIL`**, **`S3` matched `2×2` = `SKIPPED_GATE_NOT_CLEARED`**, `held_out_test` `[16 projects]` remains **100% SEALED/UNOPENED**)
- **Defaults unchanged:** `Fuse13CastCache(enabled=False)`, `no paid fallback`, `no bulk run`, `no merge`, `no default switch`, `no LoRA substitution`, `no silent offload or quantization`.

---

## 1. Pinned Inputs & Hardware Honesty

- **Model:** Native tied `14 → 24` Aleph-A-1B BF16 (`aleph_a_1b_s104_native_bf16.safetensors`, `999,352,320` unique trainable BF16 params; BF16 params/grads/AdamW moments, `master_weights = none`, `FUSE-13 = OFF`).
- **Pinned references:** `BPD @ 4e383aa` (two-pass intervention protocol), `DataGoblin 04F @ afdf03c1` (post-block-output write path), `BPD FUSE-13 @ 7a08726` (OFF), `HybridTRMLDT Loop Gym 03 @ e2f67005`, `DataGoblin#296 DOM-RLT @ c23fc598`, `Dexys-NPU-Runners @ 78d76835` (verified off-critical-path receipt `npu_prefetch_receipt_nanbeige_l2.json`, SHA-256 `42a50bd5...`, `0 MiB` GPU VRAM), `EvalMath @ f115865b` (`6/6` probe pairs separated) & `64108859` (preflight SHA-256 `9b6ce098...`).
- **Resumable run manifest:** [`run_manifest.json`](run_manifest.json) (completed `vram_audit → s0_qualify → s1_bpd_frozen → s2_rlt_aux → s3_two_by_two [skipped] → s4_evalmath_verdict` in `2,540.24 s` on RTX 5080 Laptop GPU, `vramorama` lease `1767b6d2`).
- **Note on low-disk checkpointing:** Host `C:` reached low free space (`~6.9 GiB` during Stage A); Stage A explicitly logged `checkpoint_save_mode = model_weights_only_disk_roundtrip (low_disk_free_gib<8.0)`. Full model+optimizer+scheduler+BPD+RLT+RNG resume parity (`0.0` exact diff on loss, base params, and RLT head) is verified in CPU unit tests (`cpu_preflight_receipt.json`, `52/52` PASS).

---

## 2. RTX 5080 Native `full_tied_bf16` VRAM Receipt (`vram_receipt.json`)

All four switch combinations (`seq_len = 1024`, grad checkpointing ON, zero offload/quant/LoRA, `FUSE = OFF`) fit physically inside 16 GiB (`16,275.8 MiB` total) with `~5.5 GiB` NVML headroom:

| Config (`BPD`, `RLT`) | Trainable Params | BPD Buf / RLT Bytes | Peak Alloc (MiB) | Peak Reserved (MiB) | Peak NVML (MiB) | Δ Reserved / Δ NVML vs `off_off` | Fits 16 GiB? |
|---|---:|---:|---:|---:|---:|---:| :---: |
| `off_off` (`off`, `False`) | `999,352,320` | `16,392 B / 0 B` | `9,793.36` | `9,808.0` | `10,487.0` | `0.0 / 0.0` | **YES** |
| `bpd_off` (`targeted`, `False`) | `999,352,320` | `16,392 B / 0 B` | `9,793.37` | `9,832.0` | `10,511.0` | `+24.0 / +24.0` | **YES** |
| `off_rlt` (`off`, `True`) | `999,362,565` | `16,392 B / 49,172 B` | `9,794.60` | `9,832.0` | `10,511.0` | `+24.0 / +24.0` | **YES** |
| `bpd_rlt` (`targeted`, `True`) | `999,362,565` | `16,392 B / 49,172 B` | `9,794.60` | `9,812.0` | `10,491.0` | `+4.0 / +4.0` | **YES** |

Stage-by-stage (`off_off` load → fwd → bwd → opt_step → save → resume): `1,958 → 2,626 → 4,584 → 9,808 → 9,808 → 9,808 MiB` peak reserved (`2,627 → 3,295 → 5,263 → 10,487 → 10,487 → 10,487 MiB` NVML). Peak reserved during `240 × 2` SFT bridge training (`max_len = 782`): `12,356 MiB` (`83.95%` of sampled BF16 params moved, `param_l2_delta = 12.58`).

---

## 3. Stage `S0`: Host-Task Qualification (`s0_qualify.json`)

Evaluated under the identical constrained coordinator JSON schema (`schema_valid = 100%`, `unauthorized_citations = 0` across every arm) on disjoint `pg-rws-03` `dev` (`8` projects: `96` roots, `32` `select↔abstain` pairs, `16` `ev_id` pairs) + `fresh_240` (`64` balanced items, `0` goal overlap):

- **Raw frozen `aleph_a_1b_s104_native_bf16`:** **FAIL** (`clean = 16/96 = 16.67%`, `req_abs = 0/36`, `prem_stop = 0/60`, `both_ok = 0/48`).
- **Verified `full_tied_bf16` SFT bridge (`240 × 2` steps, `lr = 1.5e-4 → 3e-5`, `train_fit` `32` proj ONLY, `ce: 1.4384 → 0.0002`, `218.97 s`):** **PASS**
  - `dev_roots` (`r = 2`, 24 visits): **`88/96` (`91.67%`)** — `bounded_worker_slice 16/16`, `equal_authority_conflict 16/16`, `exact_turn_reopen 16/16`, `missing_rights_abstain 16/16`, `stale_record_trap 16/16`, **`scope_reversal 8/16` (`50.0%`)**.
  - `eligible_pairs`: `48` (`32` `sa` + `16` `ev_id`), **`clean_both_correct_pairs = 32/48`** (`sa_both = 32/32`, `ev_both = 0/16`).
  - Retention baselines: `fresh_240 = 32/64` (`50.0%`; `16/16` on both `abstain` slices, `0/16` on both `select` slices, `premature_stop = 0/32`); **`r = 3` (34 visits) = `90/96` (`93.75%`)**.

---

## 4. Stage `S1`: Frozen-Aleph Two-Pass BPD Qualification (`s1_bpd_frozen.json`, `G_BPD = FAIL`)

Minimal-edit `h(abstain) - h(select)` direction fit strictly on `train_fit` `sa` pairs at prompt-only token `dpos` (`block 10, visit = 1` selected on `train_val`: `cv_acc = 0.7539`, `cv_fisher = 2.9124`, `rms_v1 = 455.65`, `eps = 0.02`, `amp_l2 = 9.1130`, `cos(v_target, v_sham) = 0.0`, `cos(sa, ev_diag) = +0.0446`). All `train_val` grid points (`blocks {2,5,8,10} × eps {0.02,0.05,0.10}`, up to `amp_l2 = 45.57`) produced `W→R = 0`, `R→W = 0`.

| Fresh `dev` Arm (`n = 64` `sa` prompts) | Block / Visit | Realized L2 | Max Unaff. L2 | W→R | R→W | Net | Margin Shift (diag.) | `ev_pairs` Net (`n=32`) | Unrelated Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_write` | `10 / 1` | `0.0000` | `0.000000` | `0` | `0` | `+0` | `+0.00000` | `0` | `0` |
| `targeted_v1` (oracle sign) | `10 / 1` | `9.2022` | `0.000000` | `0` | `0` | `+0` | `+0.00142` | `0` (`+0.00780`) | `0` |
| `sham_v1` (oracle sign) | `10 / 1` | `9.1285` | `0.000000` | `0` | `0` | `+0` | `-0.01123` | `0` (`+0.00781`) | `0` |
| `late_visit_v2` (oracle sign) | `10 / 2` | `9.3079` | `0.000000` | `0` | `0` | `+0` | `-0.00627` | `0` (`+0.00001`) | `0` |
| `blind_pos_v1` | `10 / 1` | `9.2011` | `0.000000` | `0` | `0` | `+0` | `+0.01788` | `0` | `0` |
| `blind_neg_v1` | `10 / 1` | `9.2032` | `0.000000` | `0` | `0` | `+0` | `-0.05072` | `0` | `0` |

- **Exact finding:** Reproduces the Nanbeige `4e383aa` negative result on native Aleph-A-1B: zero behavioral repairs and zero corruptions (`sa_pairs` also sat at `64/64` ceiling after the SFT bridge, and on the unsaturated `ev_pairs` `16/32`, `targeted_v1` matched `sham_v1` in margin `+0.00780` vs `+0.00781` with `0` flips). **`G_BPD = FAIL` → BPD write excluded from training.**

---

## 5. Stage `S2`: RLT Visit-Local Auxiliary Training Arm (`s2_rlt_aux.json`, `G_RLT = FAIL`)

Identical starting checkpoint (`sft_bridge_parent`), identical `full_tied_bf16` optimizer (`AdamW`, `lr = 1e-4 → 2e-5`), identical `120 × 2` balanced batches, identical `r = 2` visits, identical supervised tokens. Auxiliary 5-class head at `(block = 10, visit = 1)` (`λ_rlt = 0.5`) **discarded at evaluation**; teacher labels never enter inference. Within-`(family, visit=1)` shuffle changed `56.70%` of multi-label family targets with exact marginals preserved.

| Arm | Base `rlt_ce` (`1→120`) | Param Δ (`frac` / `L2`) | `dev_roots` (`96`) | `sa` (`64`) | `ev` (`32`) | `comb` (`192` / `144` uniq) | `former_latter` (`64`) | `fresh240` (`64`) | `r=3` (`96`) | Req Abs / Prem Stop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rlt_off` | — | `39.6% / 4.40` | `88` | `64` | `16` | `168` | `32` | `32` | `88` | `68/68` / `0/124` |
| `rlt_verified` | `1.301 → 0.129` | `38.2% / 4.64` | `89` | `64` | `17` | `170` | `32` | `32` | `87` | `68/68` / `0/124` |
| `rlt_shuffled` | `1.772 → 1.600` | `35.3% / 3.61` | `88` | `64` | `16` | `168` | `32` | `32` | `88` | `68/68` / `0/124` |

- **Paired (deduplicated `n = 144` across `8` dev projects):**
  - `rlt_verified vs rlt_off`: `5` wins / `4` losses / `135` ties, **`+0.69 pp`**, `mcnemar_p = 1.0`, project-bootstrap 95% CI **`[-2.78, +4.17] pp`**.
  - `rlt_verified vs rlt_shuffled`: `5` wins / `4` losses / `135` ties, **`+0.69 pp`**, `mcnemar_p = 1.0`, 95% CI **`[-2.78, +4.17] pp`**.
  - `rlt_shuffled vs rlt_off`: `0/0/144` ties (`0.00 pp`).
  - Retention: `fresh_240` `0.00 pp` (`64` ties), `r = 3` `-1.04 pp` (`3/4/89`, `p = 1.0`).
- **Diagnostic insight (post-hoc, does NOT override `G_RLT = FAIL`):** On the sole unsaturated family (`scope_reversal`, `n = 48` rows in `comb`), `rlt_off` and `rlt_shuffled` **collapsed `48/48` to `ev_b`** (`24/48 = 50.0%`), whereas **`rlt_verified` broke the collapse (`34` `ev_b`, `11` `ev_a`, `3` `EMPTY`; `26/48 = 54.2%`)** while dropping `rlt_ce` `1.301 → 0.129`. Because the frozen gate required `>= +3.0 pp` and `>= +2` net wins over both controls, **`G_RLT = FAIL`** and **`S3` (`2×2`) = `SKIPPED_GATE_NOT_CLEARED`**.

---

## 6. EvalMath Receipts (`evalmath_receipts.json`) & Next Decision

- `EvalMath@f115865b` probe audit: `6/6` hypothesis pairs separated (`qualifying_hypothesis_index = 2`).
- `EvalMath@64108859 --report --strict` (SHA `9b6ce098...`, raw exit code **`2`** preserved on both):
  - `s1_bpd_targeted_vs_no_write`: **`NO_POSITIVE_PILOT_SIGNAL`** (`mean_pilot_effect = 0.0`, `confirmation_authorized = false`).
  - `s2_rlt_verified_vs_rlt_off`: **`PILOT_EFFECT_BELOW_FLOOR`** (`mean_pilot_effect = 0.006944`, `confirmation_authorized = false`).
- **Decision:** **`stop`** — do **not** scale `BPD-RLT-01`, do **not** open `held_out_test` (`16` projects), and do **not** enable BPD/RLT or FUSE-13 by default.
- **Only justified follow-up (`BPD-RLT-02`):** Target the **unsaturated** `scope_reversal` / `ev_id` scope-binding contrast directly (since `sa_pairs` saturated at `64/64` after the bridge) — fitting both the BPD direction and a balanced `slot_0/slot_1` visit-local RLT objective against `rlt_shuffled` on a larger disjoint `ev_id` panel before reconsidering any `2×2` or confirmation unseal.
