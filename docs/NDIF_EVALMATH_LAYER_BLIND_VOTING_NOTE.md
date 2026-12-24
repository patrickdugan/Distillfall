# Research Note (NDIF / EvalMath): Layer-Blind Token-Vote Metrics Can Systematically Mismeasure Temporally Staged Computation

- **Date:** `2026-12-24`
- **Primary Empirical Anchor:** [`NDIF-P2-04` Measurement-Control Study](https://github.com/patrickdugan/Distillfall/blob/ddf43c2a847efccb2635f3daeef644af41976bb4/docs/NDIF_P2_04_MEASUREMENT_CONTROL_REPORT.md) (`patrickdugan/Distillfall@ddf43c2`)
- **Supporting Pinned Anchors:**
  - Multi-objective floor audit: `NDIF-P2-03-MAM` (`patrickdugan/Distillfall@6b242d42297aee597b6975d9614a47e670388c9d`)
  - Separate causal/all-position track: `NDIF-P2-03` (`patrickdugan/Distillfall@5fbb581cf17c4cb8652d15c66119d92f3d55dba6`)
  - Evaluation & metric specifications: `EvalMath MAM-01` (`MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18`), `BPD–PKNT-GAUGE-03` (`MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1`), and official Looped Lens Phase 2 scoring rules (`ndif-team/looped-lens-challenge@59aa1a3038aea47f30c37bd6b146395f754531c6`, `README.md#scoring`)
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, authorized NDIF remote execution, `0` local weights, `$0.00` paid API, `0` leaderboard uploads)

---

## 1. Thesis & Explicit Scope Qualifications

When a looped model stages an intermediate result and its final answer in distinct, narrow layer-visit windows, a **layer-blind token-vote aggregation rule** can systematically mismeasure whether intermediate computation is readable — eliminating one recoverable construct whenever both windows are inspected, or forcing tie collapse between them.

**Scope boundaries (what this note does and does NOT claim):**
1. **Scoped strictly to the tested task families, model, and scoring rules:** The confirmation evidence below holds on `Inkling-2-Mini` across four benign two-step families (`arith_mul_sub`, `state_var_mul_sub`, `arith_sub_add`, `state_sym_lookup`) under Phase 2's layer-blind unweighted plurality scorer (`tie fails`) and a matched layer-blind reciprocal-rank Borda control (`1/rank`). It does **not** establish a universal limitation of all layer-blind metrics, all models, all tasks, or all readout classes.
2. **Official contest scorer preserved unchanged:** All construct-specific visit-indexed scores (`official_contest_score = False`) serve exclusively as scientific measurement controls; they are not official leaderboard results and do not alter any historical `HOLD` verdict.
3. **Unresolved symbolic family is a separate scientific question:** The `0/10` readability on behaviorally solved `state_sym_lookup` pairs under the four tested zero-weight single-position lenses is evidence of a **limitation of those tested readout methods**, not proof of an aggregation defect and **not** proof of an information-theoretic ceiling.
4. **No causal, gauge, or hidden-dataset overclaims:** Observational decodability alone does not identify a causal circuit or $\mathrm{GL}_d$ gauge (`GAUGE-03`); no hidden contest dataset content is inferred from public telemetry.

---

## 2. Why Layer-Blind Voting Collides with Temporally Staged Computation

In `NDIF-P2-03-MAM` (`6b242d4`, diagnostic-only cohort), continuous paired logit margins at `read_pos` flipped sign cleanly between **Visit 44** and **Visit 45** (`SFDI` $M - F$: **`+9.12 nats -> -10.66 nats`**; `SIDF` $F - M$: **`-8.61 nats -> +9.12 nats`**). At the same time, five structurally opposite readouts — ranging from a `0%`-coverage pre-Coda-only schedule (`ilb_clean_inter_only`) to an early-Coda intermediate schedule (`56.7%` `SFDI`, `11.7%` `SIDF`) to a late-Coda final-answer schedule (`0%` `SFDI`, `80.0%` `SIDF`) — all scored an identical **`0.60 (6/10)`** on the descriptive public practice set, giving an empirical witness to `EvalMath MAM-01`'s nonidentifiability proposition.

To isolate **evaluator aggregation failure** from **tested-lens readability** prospectively without reusing any prior roots, `NDIF-P2-04` (`ddf43c2`) generated **`184` fresh counterbalanced pair roots (`368` unique prompts; `32+32` dev, `60+60` confirm)** with **`0` prompt overlap across all `990` unique prompts** from `P2-01`, `P2-02`, `5fbb581`, and `6b242d4` (`0` multi-token options across `1,840` instances). Each split pairs:
- **`SFDI` (Same Final / Different Intermediate, $F_A = F_B$, $M_A \neq M_B$):** tests paired intermediate recovery against the shared final decoy $F$ (both members must pass strict 5-option plurality).
- **`SIDF` (Same Intermediate / Different Final, $M_A = M_B$, $F_A \neq F_B$):** tests paired final-answer recovery against the shared intermediate decoy $M$.

Development calibration (`32+32` pairs) froze `primary_op = logit_clean` (`0 B` weights) and construct-specific control visits `v_sfdi = [44]` and `v_sidf = [47]` BEFORE opening confirmation (`dev_freeze_receipt.json`, SHA-256 `bebe5b4e...`).

---

## 3. Fresh-Root Confirmation: Identical Traces, Disjoint Outcomes (`n = 60` SFDI + `n = 60` SIDF)

On the **exact same single-position `read_pos` traces** of frozen `logit_clean` (`confirm_measurement_control_receipt.json`, SHA-256 `e1c140b2...`, outward two-sided Clopper–Pearson 95% brackets `[L, U]`):

| Scorer (Identical `logit_clean` Traces) | Official Score? | Schedule / Window | `SFDI` ($n=60$) `[CP95]` | `SIDF` ($n=60$) `[CP95]` | Families `>=50%` on BOTH (`n=4`) | Decisive Coverage (`n=120`) |
|---|---|---|---:|---:|---:|---:|
| **Visit-Indexed Construct Control** | **No (`False`)** | `v44` (`SFDI`), `v47` (`SIDF`) | **`34/60` `56.7%`** `[0.432, 0.694]` | **`45/60` `75.0%`** `[0.621, 0.853]` | **`2/4`** `[0.068, 0.932]` | **`93.3%`** |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `early_coda` `[20..44]` | `34/60` `56.7%` | **`3/60` `5.0%`** | `0/4` `[0.000, 0.602]` | `85.0%` |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `coda_bridge` `[24..44,46]` | **`0/60` `0.0%`** | **`5/60` `8.3%`** | `0/4` `[0.000, 0.602]` | **`19.2%`** |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `coda_dual` `[24..44,46,47]` | **`0/60` `0.0%`** | `45/60` `75.0%` | `0/4` `[0.000, 0.602]` | `97.5%` |
| Official Contest Plurality (UNCHANGED) | **Yes (`True`)** | `starter` `[12..47]` | **`0/60` `0.0%`** | `42/60` `70.0%` | `0/4` `[0.000, 0.602]` | `89.2%` |
| Layer-Blind Borda Control (`1/rank`) | **No (`False`)** | `coda_bridge` `[24..44,46]` | **`1/60` `1.7%`** | `15/60` `25.0%` | `0/4` `[0.000, 0.602]` | `47.5%` |
| Layer-Blind Borda Control (`1/rank`) | **No (`False`)** | `coda_dual` `[24..44,46,47]` | **`0/60` `0.0%`** | `43/60` `71.7%` | `0/4` `[0.000, 0.602]` | `96.7%` |
| Negative Controls (Visit-Indexed): `orth_sham` / `oracle` | **No (`False`)** | `v44`, `v47` | **`0/60`** / **`0/60`** | `0/60` / `47/60` | `0/4` / `0/4` | `0.0%` / `100%` |

**Six prospectively registered Holm-adjusted exact rational McNemar contrasts (`MC1`–`MC6`, $n = 60$):**
- **Decoy-vote elimination (`MC1`, `MC2`):** Official `coda_dual` eliminates **`34/34` (`100%`, `[0.897, 1.000]`)** of recoverable `SFDI` pairs (`34–0`, $\Delta = +0.5667$, $p_{\text{Holm}} < 10^{-9}$, all `active_error_decoy`); official `early_coda` eliminates **`42/45` (`93.3%`, `[0.817, 0.986]`)** of recoverable `SIDF` pairs (`45–3`, discordant `42:0`, $\Delta = +0.7000$, $p_{\text{Holm}} < 10^{-11}$, `37` `active_error_decoy`).
- **Tie-collapse elimination (`MC3`, `MC4`):** Official `coda_bridge` (`+v46`) eliminates **`34/34` (`100%`)** of recoverable `SFDI` pairs (`34–0`, $p_{\text{Holm}} < 10^{-9}$) AND **`40/45` (`88.9%`, `[0.760, 0.963]`)** of recoverable `SIDF` pairs (`45–5`, discordant `40:0`, $p_{\text{Holm}} < 10^{-11}$) — **`74/74` (`100%`) via `abstain_tie_unresolved` (1–1 `v44` vs `v46` ties)**.
- **Rank weighting without visit indexing does not rescue the failure (`MC5`):** Replacing unweighted plurality with a still layer-blind reciprocal-rank Borda rule (`1/rank`) on `coda_bridge` moves `SFDI` only from `0/60` to `1/60` (`1–0`, $\Delta = +0.0167$, $p_{\text{Holm}} = 1.000$) and keeps `coda_dual`/`starter` at `0/60` `SFDI`. **Layer-blindness itself** — pooling distinct temporal stages into one undifferentiated vote — is the structural mechanism behind the elimination.
- **Specificity (`MC6`):** Under the same visit-indexed control, both norm-matched `orth_sham` and `final_pass_output_oracle` score **`0/60`** on `SFDI` (`34–0`, $p_{\text{Holm}} < 10^{-9}$), confirming the control does not inflate false positives.

---

## 4. Separating the Two Failure Modes Across Families

| Family (`n = 15` / cell) | Model Solved (`SFDI` / `SIDF`) | Visit-Indexed Control (`SFDI` / `SIDF`) | Official `early` / `bridge` / `dual` (`SFDI` / `SIDF`) | Dominant Failure Mode on Fresh Roots |
|---|---:|---:|---|---|
| `arith_mul_sub` | `15/15` / `15/15` | **`15/15` / `15/15`** | `15/0` · `0/0` · `0/15` | **Pure aggregation elimination** (`15/15` lost to decoy or `15/15` ties on every joint schedule). |
| `state_var_mul_sub` | `15/15` / `15/15` | **`13/15` / `15/15`** | `13/0` · `0/0` · `0/15` | **Pure aggregation elimination** on `13/13` recoverable `SFDI` & `15/15` `SIDF` pairs (`2/15` `SFDI` decoy under `logit_clean`). |
| `arith_sub_add` | `15/15` / `15/15` | `6/15` / `15/15` | `6/3` · `0/5` · `0/15` | **Mixed:** `6/6` recoverable `SFDI` & `12/15` `SIDF` eliminated by aggregation; `9/15` `SFDI` unreadable under tested unembedded lens. |
| `state_sym_lookup` | `10/15` / `2/15` | **`0/15` / `0/15`** | `0/0` · `0/0` · `0/0` | **Separate scientific question:** `0/10` on solved `SFDI` pairs across all 4 tested zero-weight lenses & all 16 visits (`v12..v47`), plus `0/60` at pre-Coda `v36`. |

**Why `state_sym_lookup` (and pre-Coda `v36`) must remain separated:** Changing the aggregation rule recovers `0` pairs on `state_sym_lookup` (`0/10` solved, `[0.000, 0.309]`) and `0/60` at `v36`. That null readout isolates a limitation of the **tested unembedded single-position readout methods**, not proof that intermediate information is absent from `read_pos` (indeed, sibling `5fbb581` proved via matched-sham causal patching that non-associative numeric/register intermediates are already causally stored at `read_pos` during loops `v6..41` in a non-unembedded form despite `0%` weight-free readability). Distinguishing non-unembedded latent presence at `read_pos` vs earlier-position mediation on `state_sym_lookup` requires matched-sham causal patching across prompt orderings and non-linear/frozen-Coda unpacking tests on fresh roots — a separate line of inquiry from the aggregation finding above.

---

## 5. Evaluation-Design Implications & Provenance

1. **Preserve official contest metrics unchanged, and pair them with construct-specific measurement controls:** Whenever a benchmark evaluates models that stage intermediate and final computations across distinct layer visits, reporting a separate visit-indexed measurement control alongside the official layer-blind score immediately separates *aggregator-induced cancellation* from *readout failure*.
2. **Enforce `MAM-01` anti-compensation floors rather than scalar votes alone:** A single aggregate or layer-blind vote can hide a `0%` intermediate failure behind `75–80%` final-answer recovery (or `0.60` descriptive practice parity).
3. **Scope null readouts strictly to the tested readout class:** Report null single-position unembedded results as method-specific bounds, reserving information-theoretic or causal claims for explicit intervention or capacity-controlled tests.

### Pinned Provenance Index
- `NDIF-P2-04` fresh confirmation receipt: `runs/ndif-p2-04-mc/confirm_measurement_control_receipt.json` (SHA-256 `e1c140b2466131a9265c6fc60d48ba82f18618542c127962405a6ca53298536e`, commit `ddf43c2a847efccb2635f3daeef644af41976bb4`)
- `NDIF-P2-04` dev freeze receipt: `runs/ndif-p2-04-mc/dev_freeze_receipt.json` (SHA-256 `bebe5b4eb69854e0ead5dae2445f86af31ea1359702af8d87f4e543301e4101e`)
- `NDIF-P2-04` registration & zero-overlap audit: `runs/ndif-p2-04-mc/experiment_registration.json` (SHA-256 `409c8c886adabafbea9618662024c533380df34144221c96d6078138c7897847`)
- `NDIF-P2-03-MAM` multi-objective audit: `patrickdugan/Distillfall@6b242d42297aee597b6975d9614a47e670388c9d` (`docs/NDIF_P2_03_MAM_REPORT.md`)
- `NDIF-P2-03` causal/all-position diagnostic: `patrickdugan/Distillfall@5fbb581cf17c4cb8652d15c66119d92f3d55dba6` (`docs/NDIF_P2_03_REPORT.md`)
