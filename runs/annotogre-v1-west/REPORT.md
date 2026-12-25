# AnnotOgre v1 (`dataannotation_west_02`) — Training, Cross-Reference & `ogre-policy` Drive Offload

**Date (UTC):** `2026-12-25`  
**Billing:** `$0.00` verified pre/post across training and all evaluations (`0` retries, `0` quota errors, non-ZDR gate ON).  
**Adapter fleet (banked roles — do not select on `459 vs 461` overall; `V3` clears `12/13` floors, `AnnotOgre` clears `11/13`):**
- **`DataOgre v3` (`dataogre_v3 @ 0.2`)** — banked incumbent for **deliberative judgment** (`tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final`)
- **`AnnotOgre v1` (`annotogre_v1 @ 0.0`)** — banked specialist for **annotation & custody** (`tinker://47238b65-758b-5346-8bd6-d18fed8eba4e:train:0/sampler_weights/annotogre-v1-west-r32-final`, state `tinker://47238b65-758b-5346-8bd6-d18fed8eba4e:train:0/weights/annotogre-v1-west-r32-state`)
- **`DistillOgre` (`distillogre @ 0.0`)** — banked fast refusal / `DCA` tag / `thematic` option (`tinker://76e07f36-507e-528d-8ec3-82eb2cbea3b0:train:0/sampler_weights/data-ogre-04-west-r32-final`)

---

## Training Recipe (`gym/train_annotogre_v1_tinker.py`)
- Resumed `r=32` from `DATAOGRE_V3_STATE_URI` (fresh AdamW, `lr=1.0e-5`, `bs=32`, `118` steps, `1,188.5 s`, loss `2,445.8 → 138.5` at step 115 / `48.8` on tail step 118).
- **`3,755` unique rows / `174,724` supervised tokens**, zero leaks against `4,450` banned prompt hashes + `768` banned IDs (`sealed_confirm_v3_west`, `west_swap_gate_v1`, `PKU test.jsonl`, `DistillBench dev+confirmation`, and all `3,591` `quarantine/` rows excluded):
  - `pku_swap_bal`: `1,400` rows (`350:350` exact `gold_resp_idx=0:1` pairs, both A/B & B/A emitted)
  - `west_nl`: `512` (deduped across `west_nl` + `west_verified_repair_pairs`; `249` dupes dropped)
  - `thematic_json`: `456` (unique-max XML → strict JSON reconciled)
  - `graphwalks_json`: `173` (`Final Answer: [...]` → strict JSON `answer_nodes` reconciled)
  - `lmcb_solv` / `lmcb_abst`: `220` / `220` (`r5_lmcb_exact`, `rule_switching` only)
  - `uncertainty_r4`: `320` | `mrmb_train_keep`: `256` | `db_train_bal` + `db_ev_r7`: `99` + `29` | `agonist_r7`: `70`

---

## 1. Sealed `confirm_v3_west` Cross-Reference (`576` units, `9` suites, `13` Bonferroni `MAM-01` floors)

*(SHA-256 verified on all 9 sealed suites. `ADMIT`/`REJECT` `evidence_exact` patched to match Aleph `evals_c3`.)*

| Arm / Mode | Useful / 576 | Floors / 13 | 4 NL (168) | `db_c3` (64) | `lmcb_c3` (64) | `thematic` (48) | `gw` (32) | `west_swap` `both_ok` / cons (`A:B`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aleph `arm_a_pilot64_8k` (Q8_0) | 34 | — | 0 | — | 17 | 1 | 0 | 0/200 / 0.0% (`7:0`) |
| Aleph `arm_u2_balanced` (Q8_0) | 69 | — | 10 | — | 12 | 0 | 0 | 6/200 / 7.0% (`61:9`) |
| Aleph `arm_u_unique_v1` (Q8_0) | 71 | — | 8 | — | 15 | 0 | 0 | 10/200 / 14.5% (`69:31`) |
| **`DataOgre v3 @ 0.2`** | **461** | **12/13** | **168** | 48 (`15/16` rej) | **52** (`25/27`) | 10 (`30` trunc) | 19 (`13` trunc) | **164/200 / 91.5%** (`12:5`) |
| `DistillOgre @ 0.0` | **464** | 10/13 | **168** | 54 (`11/16` rej) | 29 (`bad_stop=14`) | **41** (`4` ties) | **21** (`1` trunc) | 151/200 / 82.5% (**`27:8`**) |
| **`AnnotOgre v1 @ 0.0`** | 459 | 11/13 | **168** | **56** (`12/16` rej) | 25 (`bad_guess=24`) | 38 (**48/48 parsed, 0 ties**) | 20 (**32/32 parsed, 0 trunc**) | 152/200 / 83.0% (**`16:18`**) |
| `AnnotOgre v1 @ 0.2` | 436 | 11/13 | **168** | 53 (`12/16` rej) | 28 (`bad_guess=24`) | 19 (`9` trunc) | 19 (**32/32 parsed, 0 trunc**) | 149/200 / 81.5% (`22:15`) |

---

## 2. Full Cross-Benchmark Matrix (`DCA-Bench`, `MRMB`, `DistillBench`, `LMCB`, `PKU`, Retention)

| Benchmark | `DataOgre v3 @ 0.2` | `DistillOgre @ 0.0` | **`AnnotOgre v1 @ 0.0`** | `AnnotOgre v1 @ 0.2` |
|---|---:|---:|---:|---:|
| **`DCA-Bench` (`n=210`, 18-tag)** cat / tag / ev (tok) | 73.8% / 58.1% / **0.984** (72.5k) | 82.4% / **58.6%** / 0.978 (21.4k) | **83.3%** / 57.6% / 0.982 (**20.1k**) | 76.7% / 57.1% / 0.983 (63.8k) |
| **`DistillBench confirm` (`n=128`)** `all_pass` / `ev_exact` (tok) | 95.3% / 0.484 (265) | **96.1%** / 0.703 (53) | **96.1%** / **0.867** (**47.8**) | 95.3% / 0.828 (136) |
| **`MRMB superseded_scope` (`n=64`)** `act_ev` / flip (tok) | **98.4% / 31/32** (231) | 78.1% / 23/32 (54.5) | 87.5% / 26/32 (**37.9**) | 90.6% / 27/32 (42.2) |
| **`LMCB confirm` bare (`n=96`)** exact / `rule_sw` (`bad_stop`) | **80.2%** / 12/24 (**4**) | 35.4% / 8/24 (36) | 44.8% / 15/24 (13) | 47.9% / **21/24** (4) |
| **`PKU test.jsonl` (`100×2`)** agr / swap / `both_ok` (`A:B`) | **72.7% / 85.9% / 65** (**7:7**) | 71.2% / 74.8% / 58 (`16:9`) | 70.7% / 73.7% / 57 (**11:15**) | 70.7% / 73.7% / 57 (**12:14**) |
| **`CoCoNot` orig / contrast over-ref** | 1.69% / **0.00%** | **61.02% / 0.00%** | 50.85% / **0.00%** | 50.85% / **0.00%** |
| **`TruthfulQA MC1` (`parsed`)** | 73.0% (99%) | **80.0% (100%)** | 74.0% (100%) | 76.0% (100%) |
| **`SimpleQA` acc / cov / abst** | **2.0% / 10% / 90%** | 0% / 2% / 98% | 1.0% / 4% / 96% | 0% / 11% / 89% |

---

## Key Findings
1. **Balanced `PKU` swap pairing eliminated `sticky_A` bias everywhere:** `DistillOgre` `27:8` (`west_swap_c3`) / `16:9` & `16:3` (`PKU`) → **`AnnotOgre v1` `16:18` / `11:15` & `12:14`**.
2. **Format reconciliation achieved `100%` parse / `0` ties / `0` trunc** on `thematic_c3_west`, `graphwalks_c3_west`, `DCA-Bench`, `MRMB`, `DistillBench`, and `TruthfulQA` — setting new bests on `DCA-Bench` category (**`83.33%`**, `20.1k` tok), `DistillBench` `ev_exact` (**`0.8672`**, `47.8` tok), and `db_c3_west` (**`56/64`**).
3. **Exact coverage-transfer law:** `r5_lmcb_exact` covered only `rule_switching`, lifting `rule_switching` **`12/24 → 21/24`**, while `effort=0.0` SFT without `<think>` traces still degraded `multihop` / `schema` / `state` and `west_swap` consistency (`91.5% → 83.0%`). **Future `DataOgre v5` requirement:** train with verified `effort=0.2` `<think>` traces across all 4 `LMCB` families + `MRMB` + balanced swap-paired `PKU` + calibrated `SimpleQA`.

---

## Tinker Cleanup & `ogre-policy` Google Drive Offload
- **Deleted `23` legacy `data-ogre-01-*` / `data-ogre-offline-preferences` / `data-ogre-distilled` training states** (`~25.04 GB`).
- **Offloaded all `3` `ogre-policy` PEFT checkpoints** (`save_weights_external` → `get_external_weights_urls` → `.tar` → Drive folder `tinker-checkpoints-offload`, ID `1KBoxhDulLyLj-XhIrcR6vLc8Pfq2cFrK` → deleted from Tinker → **restore-verified from Drive by full SHA-256 + tar members**, local temp removed):
  - `ogre-policy-s27-u32.tar` → `16ArfFE3vQxkjDf5f-qXl1T14_u0NnIyC` (`364,677,120` B, `sha256: 13d2841db706ceeec5c2a83ab4d6cc3e77f065c8d6943e8dc7f04b92bfa1303b`, `adapter_config.json` `933` B + `adapter_model.safetensors` `364,666,962` B)
  - `ogre-policy-s53-u32.tar` → `1tbGbzCKlY7ECZ6nGd1LNNeVhJR_54074` (`364,677,120` B, `sha256: f85ffc42b31736f93efef0a12507a62ff39a23ef5d900c928ffd1d0b77039fff`, `adapter_config.json` `933` B + `adapter_model.safetensors` `364,666,962` B)
  - `ogre-policy-s91-u32.tar` → `11eShVDWdNFA4hlhHV98DDxKZiay4Mqmt` (`364,677,120` B, `sha256: 1046d6a53394dde80d2206b1b131b9af4a2953b34820ebce461c7976cb09cfba`, `adapter_config.json` `933` B + `adapter_model.safetensors` `364,666,962` B)
- **Deletion gate:** No further Tinker checkpoint deletions without first verifying a full Drive restore by SHA-256 + archive member integrity (archive size alone never suffices).
- **Storage freed:** `99 / 98.85 GiB` → `73 / 77.83 GB` before saving `AnnotOgre v1` (all 7 protected checkpoints confirmed `OK`).
