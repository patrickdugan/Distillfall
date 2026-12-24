# NDIF-P2-04: Measurement-Control Study on Fresh Benign Roots (Aggregation Rule vs Tested Single-Position Lenses)

- **Campaign ID:** `NDIF-P2-04-MC` (`review/ndif-p2-04-measurement-control`)
- **Upstream Branches Preserved Untouched:**
  - `review/ndif-p2-01` @ `ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6`
  - `review/ndif-p2-02` @ `8f27f43da28071dc43edec5ae0d18203f32be646`
  - `review/ndif-p2-03` @ `5fbb581cf17c4cb8652d15c66119d92f3d55dba6`
  - `review/ndif-p2-03-multiobj` @ `6b242d42297aee597b6975d9614a47e670388c9d`
- **Official Contest Scorer Status:** **UNCHANGED** (`ndif-team/looped-lens-challenge@59aa1a30`, `README.md#scoring` layer-blind unweighted 1-visit = 1-vote plurality with ties failing). All construct-specific and layer-blind Borda controls are reported strictly separately with `official_contest_score = False`.
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`)
- **Fresh Root Guarantee:** `184` brand-new pair roots (`368` unique prompts: `32+32` dev, `60+60` confirm), verified **`0` prompt overlap** across all `990` unique prompts from `P2-01`, `P2-02`, `5fbb581`, and `6b242d4`, and **`0` multi-token options** across `1,840/1,840` option instances (`experiment_registration.json`, `manifest_sha256: 825e68fc...`).
- **Dev-Frozen Protocol (`dev_freeze_receipt.json`, `2026-12-24T08:30:26Z`):** `primary_op = logit_clean`, construct-specific visit windows `v_sfdi = [44]` (`19/32` dev) and `v_sidf = [47]` (`27/32` dev), pre-Coda control `v_pre = [36]`.
- **Authorized NDIF Cost:** `347.92 s` total NDIF wall (`133.03 s` dev + `214.89 s` one-shot confirm); `0` local GPU, `0` local weights, `\$0.00` paid billing, `0` automatic leaderboard uploads.

---

## 1. Executive Summary

This prospective measurement-control study directly isolates **two distinct failure modes** on completely fresh benign roots using the **exact same single-position `read_pos` activation traces**:

1. **Failure Mode 1 — Pure Evaluator Aggregation Elimination (Confirmed at $p_{\text{Holm}} < 10^{-9}$):**
   - Under the **separate construct-specific visit-indexed measurement control** (`v44` for `SFDI`, `v47` for `SIDF`, `official_contest_score = False`), the exact same frozen `logit_clean` single-position traces **simultaneously** achieve:
     - **`SFDI` = `34/60 (56.7%, CP95 [0.432, 0.694], one-sided LCB_0.01 = 0.4094)`** (`15/15` `arith_mul_sub`, `13/15` `state_var_mul_sub`, `6/15` `arith_sub_add`),
     - **`SIDF` = `45/60 (75.0%, CP95 [0.621, 0.853], one-sided LCB_0.01 = 0.5978)`** (`15/15` on all three numeric/register families),
     - **`93.3%` decisive coverage**, and **`2/4` families clearing `>= 50%` on BOTH constructs simultaneously** (with `0/60` false positives on both `orth_sham` and `final_pass_output_oracle`!).
   - Under the **unchanged official contest scorer** on the **exact same traces**, **`0/4` families clear `>= 50%` on both constructs under EVERY tested schedule**:
     - `coda_dual` (`[24..44, 46, 47]`): eliminates **`34/34 (100%, CP95 [0.897, 1.000])`** of recoverable `SFDI` pairs via `active_error_decoy` (`MC1`: `34–0`, $\Delta = +0.5667$, $p_{\text{Holm}} < 10^{-9}$).
     - `early_coda` (`[20..44]`): eliminates **`42/45 (93.3%, CP95 [0.817, 0.986])`** of recoverable `SIDF` pairs (`37` `active_error_decoy`, `4` abstentions, `1` contrast flip; `MC2`: `45–3`, disc `42:0`, $\Delta = +0.7000$, $p_{\text{Holm}} < 10^{-12}$).
     - `coda_bridge` (`[24..44, 46]`): eliminates **`34/34 (100%)` of recoverable `SFDI` pairs** (`MC3`: `34–0`, $p_{\text{Holm}} < 10^{-9}$) AND **`40/45 (88.9%, CP95 [0.760, 0.963])` of recoverable `SIDF` pairs** (`MC4`: `45–5`, disc `40:0`, $p_{\text{Holm}} < 10^{-11}$) — **`100%` of these `74` eliminations are `abstain_tie_unresolved` (1–1 `v44` vs `v46` ties)**!
   - **Layer-blindness itself — not merely unweighted ties — is the structural cause (`MC5`):** Replacing unweighted plurality with a **still layer-blind reciprocal-rank Borda control** (`1/rank`, `official_contest_score = False`) on `coda_bridge` yields `SFDI = 1/60` vs `0/60` (`MC5`: `1–0`, $\Delta = +0.0167$, $p_{\text{Holm}} = 1.000$) and `SIDF = 15/60`, and on `coda_dual` / `starter` still yields **`SFDI = 0/60`** (`SIDF = 43/60`). Removing ties without visit indexing still collapses distinct computational stages into one vote.
2. **Failure Mode 2 — Tested-Method Unreadability (Explicitly NOT an Information-Theoretic Ceiling):**
   - On `state_sym_lookup` (`confirm_sfdi`: `10/15 = 66.7%` model both-solved, `[0.384, 0.882]`), all four tested single-position zero-weight lenses (`logit_clean`, `final_input_clean`, `ilb_core_clean`, `visit_adaptive_clean`) score **`0/10` on solved pairs (`0/15 [0.000, 0.218]` overall)** even under the construct-specific visit control and across all `16` extracted single visits. Similarly, `9/15` solved `arith_sub_add` pairs and `60/60` strictly pre-Coda `v36` pairs remain unreadable under these tested linear/unembedded readouts (`0/60`).
   - **Epistemic boundary:** A null readout under these four zero-weight unembedding methods proves a **limitation of those tested readout methods**, NOT proof of an information-theoretic ceiling at `read_pos` (indeed, sibling `5fbb581` already proved non-unembedded causal intermediates exist at `read_pos` during loops `v6..41` on numeric/register tasks despite `0%` weight-free readability).

---

## 2. Official Contest Scorer vs Separate Measurement Controls (`confirm`, `n = 60` SFDI + `n = 60` SIDF)

### 2.1 Same Frozen `logit_clean` Traces Scored Under Three Scorers

| Scorer (`primary_op = logit_clean`, `0 B` weights) | Official Contest Score? | Schedule / Window | `SFDI` ($n=60$) `[CP95]` | `SIDF` ($n=60$) `[CP95]` | Families `>= 50%` on BOTH (`n=4`) | Decisive Coverage (`n=120`) |
|---|---|---|---:|---:|---:|---:|
| **Construct-Specific Visit-Indexed Control** | **No (`False`)** | `v44` (`SFDI`), `v47` (`SIDF`) | **`34/60` `0.567`** `[0.432, 0.694]` | **`45/60` `0.750`** `[0.621, 0.853]` | **`2/4`** (`[0.068, 0.932]`) | **`0.933`** (`112/120`) |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `early_coda` `[20..44]` | `34/60` `0.567` `[0.432, 0.694]` | `3/60` `0.050` `[0.010, 0.139]` | `0/4` `[0.000, 0.602]` | `0.850` |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `coda_bridge` `[24..44,46]` | `0/60` `0.000` `[0.000, 0.060]` | `5/60` `0.083` `[0.028, 0.184]` | `0/4` `[0.000, 0.602]` | `0.192` |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `coda_dual` `[24..44,46,47]` | `0/60` `0.000` `[0.000, 0.060]` | `45/60` `0.750` `[0.621, 0.853]` | `0/4` `[0.000, 0.602]` | `0.975` |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `starter` `[12..47]` | `0/60` `0.000` `[0.000, 0.060]` | `42/60` `0.700` `[0.568, 0.812]` | `0/4` `[0.000, 0.602]` | `0.892` |
| Layer-Blind Borda Rank Control (`1/rank`) | **No (`False`)** | `coda_bridge` `[24..44,46]` | `1/60` `0.017` `[0.000, 0.089]` | `15/60` `0.250` `[0.147, 0.379]` | `0/4` `[0.000, 0.602]` | `0.475` |
| Layer-Blind Borda Rank Control (`1/rank`) | **No (`False`)** | `coda_dual` `[24..44,46,47]` | `0/60` `0.000` `[0.000, 0.060]` | `43/60` `0.717` `[0.586, 0.826]` | `0/4` `[0.000, 0.602]` | `0.967` |
| Pre-Coda Control (`v36` only) | **No (`False`)** | `[36]` | `0/60` `0.000` `[0.000, 0.060]` | — | — | `0.000` |
| Negative Control: `orth_sham` (Visit-Indexed) | **No (`False`)** | `v44`, `v47` | **`0/60`** `[0.000, 0.060]` | **`0/60`** `[0.000, 0.060]` | `0/4` | `0.000` |
| Negative Control: `final_pass_output_oracle` (VI) | **No (`False`)** | `v44`, `v47` | **`0/60`** `[0.000, 0.060]` | `47/60` `0.783` `[0.658, 0.879]` | `0/4` | `1.000` |

### 2.2 Per-Family Breakdown & 4-Way Pair-Level Attribution (`logit_clean`, `n = 15` / family)

| Family (`n = 15` / cell) | Construct | Behavioral Solved ($B_p$) `[CP95]` | Visit-Indexed Control (`v44`/`v47`) `[CP95]` | Official `early` / `bridge` / `dual` / `starter` | **Pure Agg. Eliminated** (`dual` on SFDI; `early` on SIDF) | **Pure Tie Eliminated** (`bridge`) | **Tested-Method Unreadable** (given $B_p=1$) |
|---|---|---:|---:|---|---:|---:|---:|
| `arith_mul_sub` | `SFDI` | `15/15` `[0.782, 1.000]` | **`15/15`** `[0.782, 1.000]` | `15` / `0` / `0` / `0` | **`15/15`** (`15` decoy) | **`15/15`** (`15` ties) | `0/15` |
| `arith_mul_sub` | `SIDF` | `15/15` `[0.782, 1.000]` | **`15/15`** `[0.782, 1.000]` | `0` / `0` / `15` / `12` | **`15/15`** (`15` decoy) | **`15/15`** (`15` ties) | `0/15` |
| `state_var_mul_sub` | `SFDI` | `15/15` `[0.782, 1.000]` | **`13/15`** `[0.595, 0.983]` | `13` / `0` / `0` / `0` | **`13/13`** (`13` decoy) | **`13/13`** (`13` ties) | `2/15` (`2` decoy) |
| `state_var_mul_sub` | `SIDF` | `15/15` `[0.782, 1.000]` | **`15/15`** `[0.782, 1.000]` | `0` / `0` / `15` / `15` | **`15/15`** (`15` decoy) | **`15/15`** (`15` ties) | `0/15` |
| `arith_sub_add` | `SFDI` | `15/15` `[0.782, 1.000]` | `6/15` `[0.163, 0.677]` | `6` / `0` / `0` / `0` | **`6/6`** (`6` decoy) | **`6/6`** (`6` ties) | `9/15` (`5` dec, `3` abst, `1` cflip) |
| `arith_sub_add` | `SIDF` | `15/15` `[0.782, 1.000]` | **`15/15`** `[0.782, 1.000]` | `3` / `5` / `15` / `15` | **`12/15`** (`7` dec, `4` abst, `1` cflip) | **`10/15`** (`10` ties) | `0/15` |
| `state_sym_lookup` | `SFDI` | `10/15` `[0.384, 0.882]` | `0/15` `[0.000, 0.218]` | `0` / `0` / `0` / `0` | `0` | `0` | **`10/10`** solved (`7` dec, `3` abst) |
| `state_sym_lookup` | `SIDF` | `2/15` `[0.017, 0.405]` *(2-syllable nouns)* | `0/15` `[0.000, 0.218]` | `0` / `0` / `0` / `0` | `0` | `0` | `2/2` solved (`2` cflip) |

*(Consistency across all 4 tested single-position operators under Visit-Indexed Control: `final_input_clean` `33/60` SFDI & `45/60` SIDF, `cov = 0.958`; `logit_clean` `34/60` & `45/60`, `cov = 0.933`; `ilb_core_clean` `27/60` & `46/60`, `cov = 0.808`; `visit_adaptive_clean` `27/60` & `45/60`, `cov = 0.850`; ALL four score `0/60` at pre-Coda `v36` and `0/15` on `state_sym_lookup` `SFDI`.)*

### 2.3 Six Prospectively Registered Holm-Adjusted Exact Rational McNemar Contrasts (`n = 60` pairs)

| Contrast ID | Comparison (Identical `logit_clean` Traces) | Pass Counts | Discordant (`A:B`) | $\Delta$ | Exact $p$ | Holm-Adj $p$ |
|---|---|---:|---:|---:|---:|---:|
| `MC1_sfdi_visit_indexed_vs_official_dual` | Visit-Indexed (`v44`) vs Official `coda_dual` (`SFDI`) | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` | **`< 1e-9`** |
| `MC2_sidf_visit_indexed_vs_official_early` | Visit-Indexed (`v47`) vs Official `early_coda` (`SIDF`) | `45` vs `3` | `42 : 0` | **`+0.7000`** | `< 1e-12` | **`< 1e-11`** |
| `MC3_sfdi_visit_indexed_vs_official_bridge` | Visit-Indexed (`v44`) vs Official `coda_bridge` (`SFDI`) | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` | **`< 1e-9`** |
| `MC4_sidf_visit_indexed_vs_official_bridge` | Visit-Indexed (`v47`) vs Official `coda_bridge` (`SIDF`) | `45` vs `5` | `40 : 0` | **`+0.6667`** | `< 1e-11` | **`< 1e-11`** |
| `MC5_sfdi_borda_layer_blind_vs_official_bridge` | Layer-Blind Borda vs Official Plurality on `coda_bridge` (`SFDI`) | `1` vs `0` | `1 : 0` | `+0.0167` | `1.000000` | `1.000000` |
| `MC6_sfdi_visit_indexed_vs_orth_sham_specificity` | Visit-Indexed `logit_clean` vs `orth_sham` (`SFDI`) | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` | **`< 1e-9`** |

*(Additional specificity check: Visit-Indexed `logit_clean` vs `final_pass_output_oracle` on `SFDI` = `34–0`, exact $p = 1 / 2^{33} \approx 1.16 \times 10^{-10}$.)*

---

## 3. Pinned Artifact & Receipt Manifest (`runs/ndif-p2-04-mc/`)

| Artifact (`runs/ndif-p2-04-mc/`) | Bytes | SHA-256 |
|---|---:|---|
| `experiment_registration.json` | `5,182` | `409c8c886adabafbea9618662024c533380df34144221c96d6078138c7897847` |
| `split_dev_sfdi_pairs.jsonl` | `44,496` | `4a5c7f947982ad7565270e0f1b54f10d5b431eb466f274b92172b8d7cf33cfa3` |
| `split_dev_sidf_pairs.jsonl` | `44,199` | `a3befa422628aeab78794c328ba2e52604feffc960f640c0f52f5f11e353fd62` |
| `split_confirm_sfdi_pairs.jsonl` | `83,652` | `c73cd46098d0c3ba9456868bea60b38a10b3a3ce902d48db1935538d905fb5bf` |
| `split_confirm_sidf_pairs.jsonl` | `82,893` | `eedfd413a42fd9e2cf0ab3439af46417fcb9d47b42071c307962cf55ab2f3479` |
| `dev_freeze_receipt.json` | `7,340` | `bebe5b4eb69854e0ead5dae2445f86af31ea1359702af8d87f4e543301e4101e` |
| `confirm_measurement_control_receipt.json` | `737,613` | `e1c140b2466131a9265c6fc60d48ba82f18618542c127962405a6ca53298536e` |
