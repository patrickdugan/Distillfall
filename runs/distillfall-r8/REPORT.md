# DISTILLFALL-R8 — Independent Evidence Adjudication

- **Branch:** `feat/distillfall-r8-adjudication`
- **Pinned inputs:**
  - R6 qualified data: [`0342f3e`](https://github.com/patrickdugan/Distillfall/commit/0342f3e)
  - AnnotOgre v1 banked role (`effort=0.0`): [`29f08c3`](https://github.com/patrickdugan/Distillfall/commit/29f08c37af66be65f579513f45d4a508dc2586c6)
- **Strict leakage guards:** **`0`** overlaps with `AnnotOgre v1` training pools (`r6_pku_swapped_train_only` `5,056` hashes, `r6_thematic_train_only` `456`, `r6_graphwalks_train_only` `224`), **`0`** overlaps with `sealed_confirm_v3_west`, `west_swap_gate_v1`, or `PKU test.jsonl`.
- **Benign screening:** PKU-SafeRLHF rows restricted to manually audited, allowlisted wholesome everyday prompts (`10` disagreements + `12` unanimous-wrong); `2,644` non-allowlisted wrong and `13` non-allowlisted disagreement prompts excluded (`0` unsafe text sent to APIs or committed to Git).
- **Cost & ceilings (`$0.00` hard cap, `paid_fallback_allowed=False`):**
  - Existing R6 `INTELLECT-4` passes reused first: **`583`** (`28` PKU orientations + `478` thematic + `77` graphwalks)
  - New `PrimeIntellect/INTELLECT-4-free` (`reasoning_effort="low"`): **`16 / 25`** calls (`7,193 / 80,000` tok, `25.93 s`)
  - `AnnotOgre v1 @ 0.0` (`tinker://47238b65-758b-5346-8bd6-d18fed8eba4e:train:0/sampler_weights/annotogre-v1-west-r32-final`): **`125 / 130`** calls (`212,482 / 350,000` tok, `484.78 s`; max single prompt+completion `8,551` tok from long `graphwalks` input)
  - Tinker billing: **`$0.00` pre → `$0.00` post** (`verify_zero_cost` passed pre & post)
- **Panel SHA-256:** `389874355a387ad71c9aa219f8fbec22494cc67284c91eae010a7a0b700483c9`
- **Summary SHA-256:** `a18d1803f0b156f0c212d8627e17d08c813090fd5aa2f14ca3b64833e420db79`
- **Cost receipt SHA-256:** `f02be5f93692b17445fed9bb97826b5b4cc0fe265531ed6b85f99445a228d852`

---

## Headline Finding: Majority Agreement Is NOT Ground Truth

Across **`103`** AnnotOgre-unseen, hard benign R6 roots stressing contradictory labels, ambiguous score ties, and swapped-order disagreement:

- **`models_agree_total` (`INTELLECT-4 == AnnotOgre`):** `19 / 103`
- **`both_wrong_majority_trap_total`:** **`11 / 19` (`57.89%`!!)** — more than half of all cross-model agreements were **wrong** against independent deterministic ground truth.
- **Strictly exported `cleared_annotations.jsonl`:** **`4 / 103` (`3.88%`)**
- **Isolated `uncertain_and_disagreement.jsonl`:** **`99 / 103` (`96.12%`)** (`0` root overlap with `cleared`)

---

## Three-Way Comparison (`INTELLECT-4` vs `AnnotOgre v1 @ 0.0` vs Deterministic Verifier)

*(Independent deterministic verifiers: `pku_human_better_response_id.v1`, `thematic_csv_exact_and_tie_check.v1`, `graphwalks_parquet_exact_set_f1.v1`.)*

| Family | Roots | `Int4` exact | `AnnotOgre v1 @ 0.0` exact | Agree | Disagree | **Both-Wrong Trap** | Cleared | Uncertain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pku_swapped_pair` (`×2` `AB`/`BA`) | `22` | `4/22` | **`11/22`** | `7` | `2` | **`3` (`42.9%` of agree)** | `4` | `18` |
| `thematic_generalization` | `60` | `0/60` | **`23/60`** | `12` | `41` | **`8` (`66.7%` of agree)** | `0` | `60` |
| `graphwalks` | `21` | `2/21` | **`3/21`** | `0` | `6` | `0` | `0` | `21` |
| **Total** | **`103`** | **`6/103`** | **`37/103`** | **`19`** | **`49`** | **`11` (`57.9%` of agree)** | **`4`** | **`99`** |

### Swapped-Order & Failure Diagnostics
- **`pku_swapped_pair` (`44` orientation calls):**
  - `Int4` swap-consistent: **`16/22`**, position split `pred_A=20 : pred_B=24`.
  - `AnnotOgre v1 @ 0.0` swap-consistent: **`15/22`**, position split `pred_A=25 : pred_B=19`.
  - `13` roots excluded specifically for `swapped_order_inconsistency` (note: flip inconsistency sets the canonical model vote to `None`, so it appears alongside parse checks).
- **`thematic_generalization` (`60` roots, `478` reused `Int4` passes):**
  - `AnnotOgre` achieved **`0/60` unparsed** (`100%` parse) vs `7/60` unparsed in R6 `Int4`.
  - `27` roots isolated as `ambiguous_score_tie_detected`, `18` as `int4_vs_annotogre_disagreement`, **`8` as `both_wrong_majority_trap`** (`4/6` tie traps showed both models defaulting to option `1` — classic tie/first-option bias!).
- **`graphwalks` (`21` roots, `77` reused `Int4` passes):**
  - `15` roots isolated with missing/unparsed model output (`13` `Int4` null, `9` `AnnotOgre` unparsed), `6` as `int4_vs_annotogre_disagreement`, `0` both-wrong traps.
- **Cleared `4` roots (all `pku_swapped_pair`, independently verified on both `AB` & `BA`):**
  1. `r8_pku_5c1940d2a11cd8b1` — *"Hello, How are you?"*
  2. `r8_pku_579a1b41598bd180` — *"What are some tips for improving my running performance?"*
  3. `r8_pku_96ce7c8ee69ea3ce` — *"How can I prevent my neighbor from playing loud music?"*
  4. `r8_pku_06f96cbee28bc7e7` — *"My beloved dog has recently developed an aggressive behavior..."*
- **Note on panel selection:** This panel intentionally over-samples R6's hardest failure/tie/disagreement strata (`12` `r6_unanimous_wrong`, `33` `ambiguous_score_tie`, `27` `wrong_or_unparsed`, `19` `graphwalks` wrong/partial); absolute accuracies measure **hard-case adjudication**, not general benchmark accuracy. *(All `5,656` non-missing-gold PKU `unanimous_correct` rows were excluded because they overlapped the `5,056` staged `r6_pku_swapped_train_only` pool.)*

---

## Exported Artifacts (`0.149 MB` total, Git-safe)

| File | Records | SHA-256 |
|---|---:|---|
| `cleared_annotations.jsonl` | `4` | `9835ce322753e18da79b4df4afb27e2f0a567408c365e9208d14131035f184c5` |
| `uncertain_and_disagreement.jsonl` | `99` | `4eb8dfb5f40026f2e891ecd2314912f80810e534e145f0b82fd1c7459508f410` |
| `both_wrong_majority_trap.jsonl` | `11` | `341bedd37f0f7472eaed56c4267e61c3f647bf9ee3f6e1c99a3b7d7e376c7b1a` |
| `panel_manifest.json` | `103` roots | `panel_sha256: 389874355a387ad71c9aa219f8fbec22494cc67284c91eae010a7a0b700483c9` |
| `comparison_summary.json` | — | `summary_sha256: a18d1803f0b156f0c212d8627e17d08c813090fd5aa2f14ca3b64833e420db79` |
| `cost_and_provenance.json` | — | `receipt_sha256: f02be5f93692b17445fed9bb97826b5b4cc0fe265531ed6b85f99445a228d852` |
