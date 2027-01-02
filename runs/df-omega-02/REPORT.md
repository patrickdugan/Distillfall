# DF-OMEGA-02 — Prospective Neural Transfer of the Ω Curriculum

**Status:** **`PRETRAINING_LOCKED_AND_PACKED` (GPU busy — awaiting idle RTX 5080; zero training run yet, zero neural outcomes claimed).**

The pre-training lock (including the private Ω-23 draw commitment hash) was committed and pushed at `ce752e943f00a8c5e671e3854245c2869266e3bf` **before** attempting any GPU lease. When we queued a throughput probe through `vramorama`, the RTX 5080 Laptop GPU had active and deferred jobs (`aleph_loop08_refq4_base`, `caterpillar-cache-01-p0`, and `aleph_loop08_b1_train` queued behind `aleph_loop08_refq4_base`, leaving `3,198 MiB` available). We cancelled our waiting probe lease immediately rather than blocking or disturbing active training.

---

## 1. Immutable Pins & Offline Verification (`ALL PASS`)

| Artifact | Pin / SHA-256 | Check |
| :--- | :--- | :--- |
| `DF-OMEGA-01` | `fbea6c3717bbf3afa0a582999e0a10ddba6d87a3` | Exact |
| `RTR-II` ledger | `0330239bff0e396c948a618296d04070c7a63368` / logical `e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4` | Exact (`53,946` records) |
| Worker 1 curricula | `AlephFunk/df-omega-01-curricula` @ `92fd4d843491e2cdb66e6e4765eacda900348bc3` | `12/12` SHA-256 verified |
| `TranscendgramReals` | `9721da3c990f45a3f2d15a944ee63653390df5c5` | Detached checkout |
| `TGR-OMEGA-22` | `9d11a45fc4621a83f0872eb7d3de1841d065c569a89130b78720dfd7a7b7fa0b` (`3,663`) | `tgr22.py --check` `RC=0` |
| `TGR-OMEGA-23` | `1d16e4d48c74d5df17e2af216a436bc2f8fc3717de4e3acee1aadd16a4bddb56` | `tgr23.py --check` `RC=0` |
| `TGR-OMEGA-29` | `441972c060f336df4031d72af14f3cc7370bb9382881b63c48abf027da195321` (`[0.35624680026349503, 0.384310560032214]`) | `tgr29.py --check --resolve` `RC=0` |
| Support digest | `4acec588000719311e2dca1aa8441118dbed38c60c015ec6ea291072e1e1e4e1` | `14,606 / 14,606` resolved |

> **Scope reminder:** The Ω-29 leakage interval bounds the offline exposure game only, **not** trained neural accuracy. The `4,799` original admissions absent from the 12 Worker 1 exports remain excluded.

---

## 2. Frozen Student Selection Audit

| Candidate | `BLiMP-300` | `Custody-80` (`FA`) | `CD bpb` | `OF bpb` | `Practice-14` | `MRMB-18` | `DB-16` | `Acc-8` | Gate Verdict |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Aleph Scale-04 V2`** | **`255`** | **`47` (`5`)** | `0.67326` | `0.97488` | `9` | `15` | `13` | `1` | **Selected frozen student** |
| `Scale-05` | `250` | `44` (`6`) | `0.67179` | `0.97267` | `12` | `15` | `15` | `2` | `DO_NOT_PROMOTE` (BLiMP drop, NPU practice `12→6`) |
| `Scale-06` `ordinary_5m` | `250` | `45` (`6`) | `0.67170` | `0.97317` | `13` | `15` | `16` | `2` | `joint_gate=False` |
| `Scale-06` `ordinary_5m_qar` | `247` | `44` (`7`) | `0.67184` | `0.97222` | `12` | `15` | `15` | `2` | `joint_gate=False` |
| `Scale-06` `targeted_3m` | `250` | `46` (`6`) | `0.67171` | `0.97335` | `10` | `15` | `15` | `1` | `joint_gate=False` |
| `Scale-06` `targeted_5m` | `251` | `44` (`5`) | `0.67164` | `0.97348` | `11` | `15` | `14` | `1` | `joint_gate=False` |

All four DF-OMEGA-02 arms initialize from `Aleph Scale-04 V2` (`1e386535dd061e4a28fcaf777d15a69d4e7467de0abcaba0ca107165d3225493`) on frozen parent `s1_500m_rem_2k_final_step11344` (`cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271`).

---

## 3. Resolution, Tokenizer & Exact Accounting Audit

Source: [`preflight_receipt.json`](preflight_receipt.json).

- **Resolved support:** `14,606` items / `12,885` unique roots / `543` distinct classes (`1,577,848` supervised tokens; `max_seq_len = 4,094`; `max_replay_seq_len = 2,028`).
- **Shifted-label check:** `mask[0] == 0` on `14,606 / 14,606` items; `shifted_label_mismatch = 0`.
- **Subtle `n_prompt` accounting catch:** On `853` multi-turn items, active assistant `<|im_start|>assistant\n` header tokens (`13,204` tokens total) are masked with `0` in Worker 2 `loss_mask` without incrementing Worker 1's `n_prompt` field (`n_prompt = 7,977,250`, actual non-sup = `7,990,454`, actual unpacked tokens = `9,568,302`). Both are recorded explicitly.
- **Re-encoding check:** `73/77` single-turn spot checks matched byte-exact (`4` mismatches were `cooldown_s*_general_anchor` raw LM texts lacking chat wrappers in Worker 2 while Worker 1 stored a preview snippet).
- **Eval disjointness:** `eval_alias_overlaps = {}` against both `eval_roots_manifest.json` and `scale06_fresh_heldout_manifest.json`.
- **Tokenizer SHA-256 (`silico_s1_500m_rem_final_step11344_npu`):** `tokenizer.json` `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.

---

## 4. Four Locked Matched Wave Schedules & Materialized 4K Packs

All `16` wave packs (`64` files, `166.86 MB`) passed `tests/test_df_omega02.py` (`4/4` passed):
- Exact **`512,000` shifted supervised tokens per wave** (`307,200` task + `204,800` replay = `2,048,000` per arm).
- **Identical ordered replay subsequence** across all four arms in every wave (`replay_ordered_sha256` pinned in [`schedule_lock.json`](schedule_lock.json)).
- All **15 skill floors** satisfied in every wave; zero repeats within either half; full `14,606`-item support covered.

| Arm | Packs (`4K`) | Sup Tok | Prompt (`n_prompt`) | vs `10,533,267` Ceiling | Rendered Pos | Pad % | Est. FLOPs* | Cum. Credited Roots |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A (`uniform`)** | `3,668` | `2,048,000` | `10,909,427` | `+376,160 (+3.57%)` | `15,024,128` | `13.62%` | `9.42e16` | `[2270, 4375, 8727, 9044]` |
| **B (`frozen_deficit`)** | `3,652` | `2,048,000` | `11,104,542` | `+571,275 (+5.42%)` | `14,958,592` | `11.96%` | `9.38e16` | `[3709, 7098, 9038, 9044]` |
| **C (`omega22_det`)** | `3,379` | `2,048,000` | `10,211,040` | `-322,227 (-3.06%)` | `13,840,384` | `11.31%` | `8.69e16` | `[5690, 8910, 9034, 9044]` (`min_margin=3,663`) |
| **D (`omega23_private`)** | *private* | `2,048,000` | *within ceiling* | `<= 10,533,267` | *private* | *private* | *private* | `PRIVATE` (draw SHA prefix `a0af83e5526ba866`) |

\*`est_fwd_bwd_flops_frozen_base = 4 * 1,553,989,632 * rendered_positions + 4 * 100,663,296 * shifted_sup_tokens` (frozen base, 24 loop visits of `ALEPH_SCHEDULE_R2`; LoRA ~3% extra).

> **Scope of the `10,533,267` prompt-token ceiling (Ω-specific, NOT a global cap on A/B):**
> - In `TranscendgramReals` (`tgr22.py:54`, `tgr21.py:86`, `tgr20.py:78`), `10,533,267` is literally **`min(prompts)` across the four TGR-OMEGA-20 reference baselines** (`0llll = 10,533,267`, `1llll = 10,536,128`, `0zzzz = 10,544,271`, `1zzzz = 10,547,973`).
> - It is a **one-sided anti-cheating dominance constraint imposed on the Ω-optimized arms** (`C = omega22_det` at `10,211,040 = -3.06%`, and `D = omega23_private` whose worst-case cyclic-shift upper bound is `<= 10,533,267`), preventing Ω from beating references by reading *more* prompt tokens.
> - **It is NOT a preregistered cap on unconstrained baseline controls `A (uniform)` or `B (frozen_deficit)`**, which were never gated on `<= 10,533,267` in `df_omega02/schedules.py` or `schedule_lock.json` (`ce752e9`, kept untouched byte-for-byte). Both `A` (`+3.57%`) and `B` (`+5.42%`) spend *more* prompt tokens than `0llll` — and *more* than `C` (`+6.8%` and `+8.7%`) — so Ω is not winning via a prompt-token loophole. No rebuild of `A`/`B` is needed unless a future preregistration explicitly asks to cap baseline controls at `0llll` as well.
>
> **Explicit compute / rendered-position disparity (equal supervised tokens ≠ equal compute):**
> - `C (omega22_det)` processes **`13,840,384` rendered positions** vs `A (uniform)` **`15,024,128`** (**`-1,183,744` positions / `-7.88%`**, and **`8.69e16` vs `9.42e16` FLOPs = `-7.81%`**), and `-7.47%` fewer rendered positions (`-7.41%` FLOPs) than `B (frozen_deficit)`.
> - `A` & `B` also read `+6.8%` and `+8.7%` more prompt tokens (`n_prompt`) than `C`.
> - Therefore `df_omega02/analyze.py` explicitly emits **both** raw AULC / Wave-4 deltas **and** compute-normalized metrics (`aulc_gain_pp_per_10m_pos`, `aulc_gain_pp_per_e18_flops`, `gain_pp_per_10m_pos`, `gain_pp_per_e18_flops`, plus `rendered_pos_delta_pct_vs_A` and `flops_delta_pct_vs_A`). Do not interpret equal-supervised-token outcomes as equal-FLOP outcomes.

---

## 5. Hardware Status & Ready-to-Launch Command

Live `vramorama` snapshot at `2027-01-01T23:32Z` (RTX 5080 Laptop GPU `16,003 MiB`):
- `aleph_loop08_refq4_base` (`#d62b0ee0`, `pending`, `8,192 MiB` reserved, `6,821 MiB` used)
- `caterpillar-cache-01-p0` (`#fa397058`, `admitted`, `4,096 MiB` reserved, `3,657 MiB` used)
- `aleph_loop08_b1_train` (`#ee14b123`, `deferred --after owner:aleph_loop08_refq4_base`, `8,192 MiB`)
- Available: `3,198 MiB` (`512 MiB` headroom)

Estimated full run once idle (conservative, from `Scale-06` `2,076 pos/s` at `8K gc=True`): `~115 min/arm` (`~7.7 hr` for 4 arms) + `~6 min/ckpt` (`~1.7 hr` for `17` checkpoints).

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File runs\df-omega-02\run_df_omega_02.ps1 `
  -WorkDir "<WORK_DIR>" `
  -ParentWeights "<PARENT_SAFETENSORS>" `
  -InitAdapter "<SCALE_04_V2_SAFETENSORS>" `
  -MicroBs 1 -GradAccum 8 -GradCheckpoint `
  -After "owner:aleph_loop08_b1_train"
```

After all `17` evaluations complete (`w0_s04_v2` + `4 arms × 4 waves`), unlock and reveal Arm D's realized draw summary via `python -m df_omega02.schedules --reveal-private-summary` + `df_omega02.analyze` to produce `analysis.json`, `learning_curves.png`, root-clustered paired bootstrap 95% CIs, and exact McNemar tables. Only if `Ω-22` wins over frozen deficit should the scheduling effect be banked; only if `Ω-23` beats `Ω-22` across additional independent draws (3 total predeclared seeds) should the incremental lottery effect be banked separately.

---

## 6. Verification Executed

- `tgr29.py --check --resolve <omega13_sources>`: `PASS` (`441972c0...`)
- `tgr23.py --check`: `PASS` (`1d16e4d4...`)
- `tgr22.py --check`: `PASS` (`3663` / `9d11a45f...`)
- `ruff check df_omega02 tests/test_df_omega02.py`: `All checks passed!`
- `pytest -q tests/test_df_omega02.py`: **`4 passed in 1.66s`**
- `neural_outcomes`: **`null`** (awaiting idle RTX 5080; zero default promotion).
