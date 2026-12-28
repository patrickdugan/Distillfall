# DF-OMEGA-01 — Multiplicity-Invariant Distillfall Curriculum

- **Run:** `DF-OMEGA-01` (`cpu_only=true`, `teacher_api_calls=0`, `total_runtime_s=346.03`)
- **Branch:** `feat/df-omega-01` (`patrickdugan/Distillfall`, base `52121ad`)
- **Pinned RTR-II ledger SHA-256:** `e6963615df33f2f9b21c666fc434750e5173f5678b85f8a9938ff754d1425cc4` (`AlephFunk/distillfall-rtr-ii-offline-ledger-v1`, rev `0330239bff0e396c948a618296d04070c7a63368`)
- **RCO foundation:** `MoralityLabAI/DataGoblin` `origin/feat/floodgates-rco-selector` @ `ff20dd46db94e8530cdae898fc81082781563e0e` (adapting `IST-DASLab/RCO` @ `9a1e09c07d468109cbe60a1b87d5036034a79d10` to `O(Nd)` memory on product manifold $\mathcal{M}_R \times \mathcal{M}_T$)
- **Pool SHA-256:** `c07e9e22e19f73a2983420071077e45d351583829709251d5d38c61776e010f5`
- **Delivery SHA-256:** `ad2fba5829b6f1ad69be7e151b465c2b96e171cfde85bb5da874f3253381f411`
- **Published pack bundle (private HF dataset, `628.14 MB`, `29` files):** [`AlephFunk/df-omega-01-curricula`](https://huggingface.co/datasets/AlephFunk/df-omega-01-curricula/tree/92fd4d843491e2cdb66e6e4765eacda900348bc3) (revision `92fd4d843491e2cdb66e6e4765eacda900348bc3`; manifest in [`hf_manifest.json`](hf_manifest.json))

> **Provenance & rigor disclosure (`TGR-OMEGA-05`):** No existing `TGR-OMEGA-05` module was found across checked local or remote repositories (`TranscendgramReals`, `DataGoblin`, `Distillfall`, `BPD`, `EvalMath`, `Compactification-Theory`, `HybridTRMLDT`) or prior session transcripts. [`df_omega/omega_cert.py`](../../df_omega/omega_cert.py) implements the finite-prefix recoding and multiplicity sensitivity certificate from first principles aligned with `TranscendgramReals` `MATH_SPEC.md` §1 discipline. Every Omega prefix-mass and continuation-shift metric is strictly tagged `EMPIRICAL_PROXY` (`universal_omega_claimed: false`, `kolmogorov_complexity_uncomputable: true`, `is_actual_weight_norm_bound: false`).

---

## 1. Verified Train-Only Pool & Exclusion Audit

Source: [`exclusion_audit.json`](exclusion_audit.json) (tokenizer: `silico_s1_500m_rem_final_step11344_npu`; max task length `4096`, max replay length `2048`).

| Metric | Value |
| --- | ---: |
| Admitted items (task / replay) | `19,405` (`17,938` / `1,467`) |
| Admitted supervised tokens (task / replay) | `1,954,127` (`996,064` / `958,063`) |
| Distinct semantic classes (total / task) | `543` / `506` |
| Unique canonical roots | `17,141` |
| Distinct rewrite signatures | `18,640` |
| Primitive signatures independently verified | `19,405 / 19,405` |
| `contains_pku` / `contains_hold_rows` / `contains_eval_only_rows` / `contains_sealed_splits` | `false` / `false` / `false` / `false` |
| Custody gate root overlap (vs `20,214` roots across `nl_custody_gate_v1`, `classification_nl_custody_c3`, and both `west_annotation_custody` ledgers) | `0` |

**Admitted rows by RTR-II lane:** `verified_accept=15,731`, `useful_abstention=1,783`, `replay_anchor=1,467`, `verified_correction=424` (`15` strata across `25` admitted train-only sources).

**Row rejections:** `pku_excluded_worker2_clean=5,056`, `duplicate_item_id=1,406`, `replay_arm_b_blocked=1,023`, `len_gt_max_or_empty=287`, `i4_cross_harvest_dup=95`, `replay_cooldown_200_blocked=23`, `eval_blocklist_prompt=2`.

**Policy-blocked sources (`17` total):** `rtr2:r3_hs2:clean`, `rtr2:r3_hs2:disagree`, `rtr2:cb_dpo_candidate:simulated_env`, `rtr2:r4_dpo_quarantined:length_bias`, `rtr2:west_quarantine:pku_disagreements_34`, `rtr2:west_quarantine:pku_unanimous_wrong`, `rtr2:west_quarantine:r7_agonist_failed`, `rtr2:west_quarantine:r7_db_failed`, `rtr2:west_quarantine:r7_db_unbalanced_single_class`, `r8:uncertain-and-disagreement`, `r8:both-wrong-majority-trap`, `hold:dg-dpo-pairs-v1`, `rtr2:receipt_replay:agonist_04`, `rtr2:receipt_replay:agonist_uce_02b`, `eval:distillfall-goose-03`, `goose-dataogre-03:confirm240_episodes`, and `w02:r6_pku_swapped_train_only` (excluded for Worker 2 `contains_pku=false` hygiene). Notably, `r3_hs2:clean` (`HOLD`, `88.3%` unparsed, `-0.3981 v/1k`) was explicitly filtered out of `south_trainable_verified.jsonl`, and `i4` rows were loaded from the deduplicated union rather than `4×`-repeated legacy packs.

**Eval blocklist sizes:** `blocked_ids=556`, `blocked_prompts=476`, `cooldown_disjoint_200=200`, `arm_b_replay_ids=1,023`.

---

## 2. Curriculum Results (`100k`, `500k`, `1M` Supervised Tokens)

All 12 slates are immutable (`manifest_sha256` self-verified `12/12`), feasible (`±1%` supervised-token budget, `±2%` replay quota around `40%`), zero missing strata (`15/15` present), and `zero_hold_eval_leaks=true`. Source: [`cross_score.json`](cross_score.json).

| Budget | Objective | Rows | Sup tok | Replay% | Classes (total/task) | Unique roots | Exact dup | Unres. mean mass | Shift radius* | Selector s |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `100k` | `uniform` | `497` | `100,055` | `40.59%` | `152/543` (`138/506`) | `490` | `27` | `0.780` | `1.079` | `0.07` |
| `100k` | `primitive_only_rco` | `956` | `99,058` | `41.18%` | `214/543` (`201/506`) | `875` | `54` | `0.554` | `0.963` | `11.28` |
| `100k` | `raw_prefix_mass_rco` | `1,190` | `99,559` | `40.84%` | `157/543` (`147/506`) | `1,073` | `53` | `0.620` | `0.967` | `13.79` |
| `100k` | **`mean_mass_impl_rco`** | `559` | `99,021` | `40.94%` | **`502/543` (`466/506`)** | `552` | **`2`** | **`0.080`** | **`0.819`** | `12.73` |
| `500k` | `uniform` | `2,618` | `500,021` | `40.07%` | `306/543` (`282/506`) | `2,488` | `214` | `0.487` | `1.049` | `0.08` |
| `500k` | `primitive_only_rco` | `3,857` | `495,088` | `40.57%` | `397/543` (`375/506`) | `3,485` | `205` | `0.185` | `0.953` | `10.93` |
| `500k` | `raw_prefix_mass_rco` | `5,027` | `495,005` | `40.61%` | `381/543` (`360/506`) | `4,547` | `206` | `0.200` | `0.916` | `10.22` |
| `500k` | **`mean_mass_impl_rco`** | `2,379` | `495,009` | `40.44%` | **`543/543` (`506/506`)** | `2,198` | `224` | **`0.000`** | `0.921` | `10.80` |
| `1m` | `uniform` | `7,100` | `1,000,156` | `40.11%` | `429/543` (`402/506`) | `6,184` | `451` | `0.205` | `1.000` | `0.09` |
| `1m` | `primitive_only_rco` | `8,074` | `990,120` | `40.42%` | `479/543` (`453/506`) | `7,268` | `351` | `0.080` | `0.920` | `12.02` |
| `1m` | `raw_prefix_mass_rco` | `10,107` | `990,005` | `40.47%` | `468/543` (`440/506`) | `9,068` | `333` | `0.077` | `0.897` | `10.04` |
| `1m` | **`mean_mass_impl_rco`** | `6,640` | `990,048` | `40.41%` | **`543/543` (`506/506`)** | `6,062` | `356` | **`0.000`** | **`0.892`** | `19.31` |

\*`estimated_shift_radius` is an `EMPIRICAL_PROXY` distributional-shift metric (`(TV + 0.5 * centroid_L2) * sqrt(1 + clone_excess_frac)`), not a trained weight-norm bound.

**Key outcome:** At `100k`, `mean_mass_impl_rco` covers `92.4%` (`502/543`) of all distinct semantic classes with only `2` exact clones and `0.080` unresolved mean mass (vs. `28.0%`/`0.780` for `uniform`, `39.4%`/`0.554` for `primitive_only_rco`, and `28.9%`/`0.620` for `raw_prefix_mass_rco`). At `500k` and `1M`, `mean_mass_impl_rco` hits **`543/543` (`100%`)** class coverage (`0.000` unresolved mass).

---

## 3. Cross-Score Matrices (`4×4` Objective Energies, lower is better)

Each row is a selected slate; each column evaluates that exact slate under the column's objective energy $E(x)$ from `df_omega/selector.py`.

### `100k`
| Slate \ Scored by | `uniform` | `primitive_only_rco` | `raw_prefix_mass_rco` | `mean_mass_impl_rco` |
| --- | ---: | ---: | ---: | ---: |
| `uniform` | `72,212.62` | `55,381.80` | `46,817.02` | `68,177.99` |
| `primitive_only_rco` | `1,765.74` | `8,497.03` | `-7,018.98` | `101,670.07` |
| `raw_prefix_mass_rco` | `-1,265.98` | `15,467.64` | `-10,004.20` | `186,054.53` |
| `mean_mass_impl_rco` | `43,973.24` | `35,817.73` | `28,291.44` | **`37,776.22`** |

### `500k`
| Slate \ Scored by | `uniform` | `primitive_only_rco` | `raw_prefix_mass_rco` | `mean_mass_impl_rco` |
| --- | ---: | ---: | ---: | ---: |
| `uniform` | `1,743,986.02` | `1,383,019.70` | `1,235,245.77` | `1,707,130.23` |
| `primitive_only_rco` | `292,522.92` | `395,282.57` | `211,252.52` | `1,642,051.95` |
| `raw_prefix_mass_rco` | `53,207.33` | `408,302.14` | `74,211.53` | `2,394,142.59` |
| `mean_mass_impl_rco` | `1,182,441.16` | `925,898.70` | `833,107.14` | **`1,003,331.22`** |

### `1m`
| Slate \ Scored by | `uniform` | `primitive_only_rco` | `raw_prefix_mass_rco` | `mean_mass_impl_rco` |
| --- | ---: | ---: | ---: | ---: |
| `uniform` | `5,034,321.51` | `4,670,495.14` | `3,733,902.34` | `7,819,177.23` |
| `primitive_only_rco` | `912,498.43` | `1,775,180.12` | `836,151.59` | `5,249,537.06` |
| `raw_prefix_mass_rco` | `86,339.29` | `2,165,815.82` | `474,376.80` | `8,026,492.30` |
| `mean_mass_impl_rco` | `2,415,800.99` | `2,532,687.18` | `1,836,800.30` | **`3,617,645.95`** |

*Note on off-diagonal `uniform` scores:* `uniform` scores `-alpha_score * base_value` per **item** (not per token), so slates that pack more short examples (e.g., `raw_prefix_mass_rco` at `100k`: `1,190` items vs `uniform`'s `497`) attain lower `uniform` energy even though `raw_prefix_mass_rco` suffers severe class-multiplicity concentration (`186,054.53` vs `37,776.22` under `mean_mass_impl_rco`).

---

## 4. Duplicate Sensitivity & Recoding Certificate

### Causal `4×` Clone Injection at `100k` (`27` clones added to `3` classes: `0795b3b2bcdcbcc8`, `d473fcc06f5325f1`, `df723d5234a9bf1b`)

| Objective | Items (before → after) | Share before | Share after | Share delta | Slate class TV shift |
| --- | :---: | ---: | ---: | ---: | ---: |
| `uniform` | `0 → 3` | `0.000000` | `0.002458` | `+0.002458` | `0.068188` |
| `primitive_only_rco` | `9 → 14` | `0.005374` | `0.007606` | `+0.002232` | `0.009118` |
| `raw_prefix_mass_rco` | `16 → 24` | `0.010320` | `0.014160` | `+0.003840` | `0.018459` |
| **`mean_mass_impl_rco`** | **`3 → 3`** | `0.001535` | `0.001606` | **`+0.000071`** | `0.022346` |

`mean_mass_impl_rco` exhibits **`54×` smaller** target-class share drift than `raw_prefix_mass_rco` (`+0.000071` vs `+0.003840`) and keeps selected count unchanged (`3 → 3`).

### Finite-Prefix Recoding & Multiplicity Certificate ([`omega_certificate.json`](omega_certificate.json))

- **Round-trip decode verification:** `72 / 72` passed (`24` representative classes × `3` codecs: `zlib_9`, `bz2_9`, `lzma_6`).
- **Prefix-free framing:** `2-bit_codec_tag + 32-bit_BE_len + compressed_bytes`. All `5` encoder/recoding configs (`canon_json:zlib_9`, `canon_json:bz2_9`, `canon_json:lzma_6`, `key_permuted:zlib_9`, `xml_tagged:zlib_9`) and all `2,592` raw implementations satisfy Kraft–McMillan (`kraft_ok: true`, `log2_kraft_sum <= -2410.0`).
- **Cross-recoding stability (temperature `T = 728.0` bits):** `min_spearman_rank_corr = 0.937202` (`canon_json:lzma_6`), `max_normalized_tv_shift = 0.120239` (`canon_json:bz2_9`).
  - `canon_json:bz2_9`: median overhead `+744.0` b, $\rho=0.939735$, TV shift `0.120239`
  - `canon_json:lzma_6`: median overhead `+872.0` b, $\rho=0.937202$, TV shift `0.116156`
  - `key_permuted:zlib_9`: median overhead `+96.0` b, $\rho=0.938685$, TV shift `0.112678`
  - `xml_tagged:zlib_9`: median overhead `+248.0` b, $\rho=0.937979$, TV shift `0.113398`
- **Exact clone injection (`k=1,2,4,8`):** `raw_prefix_mass` scales linearly (`1.0×, 2.0×, 4.0×, 8.0×`); `mean_mass_impl` drift is **`0.0`** at every `k` (`exact_clone_invariance_pass: true`).
- **Benign rewrite injection (`k=1,2,4,8`):** Adding `key_permuted` rewrites produced `mean_mass_impl_log2_drift_max = 15.000022` (`mean_mass_impl_ratio_mean ≈ 6,554×` averaged over `5` probe classes). Root-cause audit confirmed `probe 38d709183e3d3c83` (`uncertainty_bench`) compresses **16 bits (2 bytes) shorter** under reversed key order in `zlib_9` (`canon_json=3746b` vs `key_permuted=3730b`; the other 4 probes changed `+8b, +8b, +0b, +0b`). Un-tempered `2^{-l}` therefore swings by $(1 + 2^{16})/2 \approx 2^{15}$ from a 2-byte LZ77 back-reference quirk — demonstrating empirically why `mean_mass_impl_rco` uses temperature-smoothed log-space relative mass (`T = max(64, MAD)`) instead of raw `2^{-l}`.

---

## 5. Worker Delivery & Immutable Manifests

All 24 delivered pack JSONLs were SHA-256 verified against [`delivery_receipt.json`](delivery_receipt.json) and uploaded to private HF dataset [`AlephFunk/df-omega-01-curricula`](https://huggingface.co/datasets/AlephFunk/df-omega-01-curricula/tree/92fd4d843491e2cdb66e6e4765eacda900348bc3) (`rev 92fd4d843491e2cdb66e6e4765eacda900348bc3`):

- **Worker 1 (`NB43-DG-RCO-01`, Nanbeige4.3-3B bf16):** `12` chat JSONLs (`123,046,833` bytes / `123.05 MB`) + [`df_omega_01_policies.json`](df_omega_01_policies.json) (`12` normalized `15`-stratum vectors, all summing to `1.000000 ± 1e-6`) + `DELIVERY_MANIFEST.json`, `CROSS_SCORE.json`, `OMEGA_CERTIFICATE.json`.
- **Worker 2 (`dg_aleph_terminal_annot_01`, Aleph-A-1B Floodgates):** `12` uncompressed `train_floodgates_terminal.py`-compatible JSONLs (`505,005,489` bytes / `505.01 MB`, `len_ids==len_mask` verified `0` mismatches) + `DELIVERY_MANIFEST.json`, `CROSS_SCORE.json`, `OMEGA_CERTIFICATE.json`.
- **In-repo manifests (`manifests/*.manifest.json`, `12/12` `manifest_sha256` valid, `feasible=true`, `zero_hold_eval_leaks=true`):**
  - `100k`: `uniform` (`2594e19c44a0`), `primitive_only_rco` (`2c9ad1ad6913`), `raw_prefix_mass_rco` (`6d01b81e9f4d`), `mean_mass_impl_rco` (`d67c1914e23c`)
  - `500k`: `uniform` (`269f4cfcd8d6`), `primitive_only_rco` (`d0aec311e31d`), `raw_prefix_mass_rco` (`e9da634ece10`), `mean_mass_impl_rco` (`e54cdf98da83`)
  - `1m`: `uniform` (`46abf81fc7e7`), `primitive_only_rco` (`eb3086dd4adc`), `raw_prefix_mass_rco` (`6a93b2591c83`), `mean_mass_impl_rco` (`761d97dd2300`)

---

## 6. Limitations & Honest Caveats

1. **`peak_rss_mb: 0.0` in saved run JSON:** The initial Windows `GetCurrentProcess` call lacked `restype = wintypes.HANDLE`, causing `K32GetProcessMemoryInfo` to return `0` in `cross_score.json` and `delivery_receipt.json` (earlier profiling measured `~788 MB` peak RSS). Fixed in `df_omega/cli.py` and verified to return `30.37 MB` in an isolated check process.
2. **Root-count tradeoff at `500k` / `1M`:** `mean_mass_impl_rco` selects fewer total items/unique roots than `raw_prefix_mass_rco` (`2,198` vs `4,547` at `500k`; `6,062` vs `9,068` at `1M`) because covering every rare long-horizon class consumes more supervised tokens per class.
3. **Natural duplicates after `100%` class coverage:** Once all `543` classes are covered (`500k`/`1M`), `pass2` in rounding admits natural pool duplicates (`224` at `500k`, `356` at `1M`).
4. **Cross-objective `uniform` per-item artifact & LZ77 `c_U` sensitivity:** See §3 and §4 notes above.
5. **No downstream post-training win claimed yet:** This run produces immutable, leak-free curricula and certificates delivered to both workers; actual model eval deltas belong to the downstream training runs.

---

## 7. Verification & Replay

- `ruff check df_omega tests/test_df_omega.py`: **0 errors**
- `pytest -q tests/test_df_omega.py`: **`7 passed in 1.23s`**
- Zero-leak pack scan: `delivered_leaks=0`, `w2_len_bad=0`, `nl_custody_overlap_count=0` (`20,214` roots)

```bash
python -m df_omega.cli \
  --scratch-root <scratch_root> \
  --tokenizer-dir <tokenizer_dir> \
  --out-dir runs/df-omega-01 \
  --worker1-dir <worker1_dir> \
  --worker2-dir <worker2_dir> \
  --budgets 100000,500000,1000000 \
  --replay-frac 0.40 \
  --seed 20261228 \
  --steps 140 \
  --restarts 3
```
