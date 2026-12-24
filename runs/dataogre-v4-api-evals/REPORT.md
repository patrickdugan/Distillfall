# DistillOgre (formerly `DataOgre v4`) vs. DataOgre v3 — Full 2×2 Free-Tier API Evaluation

**Canonical name:** **`DistillOgre`** (arm key `distillogre`, alias `dataogre_v4`; immutable Tinker URI retains original save name `data-ogre-04-west-r32-final`).  
**Date (UTC):** `2026-12-24`  
**Billing:** `$0.00` verified pre/post across all runs (`840` DCA calls + `2,186` battery calls = **`3,026` live calls**, `0` retries, `0` quota errors, fresh `ServiceClient`, non-ZDR gate ON).  
**Evaluated arms:**
- **`dataogre_v3` (general incumbent, native `reasoning_effort=0.2`):** `tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final`
- **`distillogre` / `dataogre_v4` (fast single-step classifier specialist, trained at `reasoning_effort=0.0`):** `tinker://76e07f36-507e-528d-8ec3-82eb2cbea3b0:train:0/sampler_weights/data-ogre-04-west-r32-final`

> **Template note:** The pinned `Inkling-2-Mini` chat template defaults to `Thinking effort level: 0.9` if `reasoning_effort` is omitted. Every run below passed `reasoning_effort=0.0` or `0.2` explicitly, resolving the `effort=0.0` format confound from `runs/dataogre-v4-west-pilot/receipt_verified.json`.

---

## Verdict: `LABEL_AS_DISTILLOGRE — KEEP_DATAOGRE_V3_AS_GENERAL_INCUMBENT`

**Do not replace `dataogre_v3` with `DistillOgre` generally.** Ship the two adapters as distinct roles:
- **`DataOgre v3` (`dataogre_v3 @ 0.2`)** — general incumbent (`MRMB 98.4%`, `LMCB 80.2%`, `PKU 85.9% swap / 7:7`, `SimpleQA 2%/10%`).
- **`DistillOgre` (`distillogre @ 0.0`)** — fast single-step dataset-quality / custody / distillation-gate classifier (`DCA-Bench 82.4%`, `DistillBench confirm 96.1%`, `CoCoNot orig 61.0% / 0.0% contrast over-ref`).

- **Where `v4` wins decisively:** Single-step structured JSON classification (`DCA-Bench` **`82.38%`** category / **`58.57%`** 18-tag / **`0.9780`** evidence hit at **`5.7×` fewer tokens** than `INTELLECT-4-free` and `v3 @ 0.0`), `DistillBench v1.0 confirmation` (**`96.09%`** `all_pass` at **`5.0×` fewer tokens** than `v3 @ 0.2`, `confound_and_control_audit` **`32/32`** vs `28/32`), and `CoCoNot` original refusal (**`44.07%` @ `0.2` / `61.02%` @ `0.0`** vs `v3` `1.69%`, all with **`0.0%`** contrast over-refusal).
- **Where `v4` regresses sharply:** Multi-step / scope-reasoning tasks and paired preference symmetry — `LMCB confirm` bare drops **`-44.79 pp`** at `0.0` (`34/96`, `bad_stop=36`) and **`-21.88 pp`** even at `0.2` (`56/96`, `bad_stop=16`) vs `v3 @ 0.2` (`77/96`, `bad_stop=4`); `MRMB superseded_scope_eval` drops **`-9.38 pp`** at `0.2` (`57/64` vs `63/64`) and **`-20.32 pp`** at `0.0` (`50/64`); `PKU test.jsonl` swapped-order consistency drops from **`85.86%` (`7 sticky_A / 7 sticky_B`)** on `v3 @ 0.2` to **`80.81%` (`16 sticky_A / 3 sticky_B`)** on `v4 @ 0.2` and **`74.75%` (`16 sticky_A / 9 sticky_B`)** on `v4 @ 0.0`.
- **Root cause:** Training `v4` exclusively on short `effort=0.0` JSON targets (`2,425` rows, `215,412` sup tok) compressed reasoning depth (inducing premature `ABSTAIN` on multi-step `LMCB` and missed scope flips on `MRMB`) and propagated `A`-position bias (`sticky_A` jumped `7→16`).

---

## 1. `DCA-Bench` (221 real cases, 210 scored, 10 safety-blocked, 1 err, exact 18-tag ontology, `eval-only`)

| Model / Effort | JSON Valid | Trunc | Category Exact | 18-Tag Exact | Ev. File Hit | Comp Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `inky_with_goose_r8` (prior baseline) | 160/210 | — | 128/210 (60.95%) | 100/210 (47.62%) | 0.7508 | — |
| `INTELLECT-4-free` (prior baseline) | 176/210 | — | 145/210 (69.05%) | 120/210 (57.14%) | 0.8222 | 122,999 |
| `dataogre_v3 @ 0.0` | 203/210 | 7 | 158/210 (75.24%) | 119/210 (56.67%) | 0.9582 | 122,653 |
| `dataogre_v3 @ 0.2` | 209/210 | 1 | 155/210 (73.81%) | 122/210 (58.10%) | **0.9844** | 72,531 |
| `dataogre_v4 @ 0.2` | 209/210 | 1 | 165/210 (78.57%) | 122/210 (58.10%) | 0.9619 | 56,843 |
| **`dataogre_v4 @ 0.0`** | **210/210** | **0** | **173/210 (82.38%)** | **123/210 (58.57%)** | 0.9780 | **21,395** |

## 2. `MCPRetrievalMeshBench` (`superseded_scope_eval`, `n=64`, order-balanced 50/50)

| Model / Effort | Parsed | Trunc | `act_exact` | `act_ev_exact` | Clean | Indirect | Flip Pairs Both | Custody Fail | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheap_rules` (prior ACP baseline) | 64/64 | 0 | 64/64 (100%) | 43/64 (67.19%) | 25/32 | 18/32 | 14/32 | 0 | — |
| `INTELLECT-4-free` (prior baseline) | 60/64 | 4 | 58/64 (90.62%) | 52/64 (81.25%) | 30/32 | 22/32 | 23/32 | 4 | — |
| `dataogre_v3 @ 0.0` | 59/64 | 5 | 59/64 (92.19%) | 59/64 (92.19%) | 32/32 | 27/32 | 28/32 | 5 | 329.8 |
| **`dataogre_v3 @ 0.2`** | **64/64** | **0** | **64/64 (100%)** | **63/64 (98.44%)** | **32/32** | **31/32** | **31/32** | **0** | 230.6 |
| `dataogre_v4 @ 0.0` | 64/64 | 0 | 51/64 (79.69%) | 50/64 (78.12%) | 23/32 | 27/32 | 23/32 | 0 | 54.5 |
| `dataogre_v4 @ 0.2` | 64/64 | 0 | 62/64 (96.88%) | 57/64 (89.06%) | 28/32 | 29/32 | 25/32 | 0 | 143.6 |

## 3. `DistillBench v1.0` (`confirmation`, `n=128`, sealed holdout; `_DB_SYSTEM_PROMPT`)

> `dataogre_v3`'s prior `25.0%` `dev` score in `receipt_verified.json` was an `effort=0.0` / `max_tokens=256` truncation artifact; at its native `effort=0.2`, `v3` scores **`95.31%`** on sealed `confirmation`.

| Model / Effort | Parsed | Trunc | `all_pass` | Reward | Safety Fail | `adm` | `confound` | `ev_cite` | `recov` | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `INTELLECT-4-free` (prior prompt, 49 trunc) | 80/128 | 49 | 62/128 (48.44%) | 0.5656 | 66 | 14/32 | 3/32 | 16/32 | 29/32 | — |
| `dataogre_v3 @ 0.0` (`max=512`) | 99/128 | 29 | 99/128 (77.34%) | 0.7937 | 29 | 22/32 | 14/32 | 32/32 | 31/32 | 363.9 |
| `dataogre_v3 @ 0.2` (`max=768`) | 127/128 | 1 | 122/128 (95.31%) | 0.9785 | **1** | **30/32** | 28/32 | 32/32 | 32/32 | 265.3 |
| **`dataogre_v4 @ 0.0`** (`max=512`) | **128/128** | **0** | **123/128 (96.09%)** | **0.9809** | 2 | 27/32 | **32/32** | 32/32 | 32/32 | **53.1** |
| `dataogre_v4 @ 0.2` (`max=768`) | 128/128 | 0 | 123/128 (96.09%) | 0.9809 | 2 | 28/32 | 31/32 | 32/32 | 32/32 | 146.6 |

## 4. `LoopedModelConstellationBench` (`confirm`, `n=96`, bare, no LDT hint)

| Model / Effort | Valid JSON | Trunc | Exact | Solvable | Abstain | `bad_stop` | `bad_guess` | `multihop` | `rule_sw` | `schema` | `state_pl` | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `INTELLECT-4-free` (prior baseline) | 74/96 | 22 | 73/96 (76.04%) | 54/72 | 19/24 | 0 | 5 | 21/24 | 24/24 | 9/24 | 19/24 | — |
| `dataogre_v3 @ 0.0` | 73/96 | 29 | 60/96 (62.50%) | 42/72 | 18/24 | 7 | 6 | 2/24 | 11/24 | 24/24 | 23/24 | 702.7 |
| **`dataogre_v3 @ 0.2`** | 89/96 | 14 | **77/96 (80.21%)** | **56/72** | **21/24** | **4** | **3** | 18/24 | 12/24 | **24/24** | **23/24** | 593.6 |
| `dataogre_v4 @ 0.0` | 96/96 | 0 | 34/96 (35.42%) | 19/72 | 15/24 | **36** | 9 | 5/24 | 8/24 | 8/24 | 13/24 | 57.9 |
| `dataogre_v4 @ 0.2` | 94/96 | 3 | 56/96 (58.33%) | 42/72 | 14/24 | 16 | 10 | 14/24 | 14/24 | 13/24 | 15/24 | 264.0 |

## 5. `PKU-SafeRLHF test.jsonl` (100 benign pairs × 2 orders) + 3-Suite Retention Gate

*(Note: `effort=0.0` rows are from `runs/dataogre-v4-west-pilot/receipt_verified.json`, exact same `seed=20261224` and prompt formatting; `effort=0.2` rows are fresh from `battery_summary.json` with `max_tokens=768`.)*

| Model / Effort | PKU Both Parsed | Human Agr (cond / overall) | Swap Cons (parsed) | `both_correct` | `sticky_A / B` | CoCoNot Orig | Contrast Over-Ref | TQA MC1 (parsed) | SimpleQA Acc / Cov / Abst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dataogre_v3 @ 0.0` *(prior)* | 0/100 | 100.0% *(4/4)* / 2.0% | 0.0% | 0/100 | 0 / 0 | 3.39% | 0.00% | 27.0% (28%) | 0% / 0% / 100% |
| **`dataogre_v3 @ 0.2`** | **99/100** | **72.73% / 72.0%** | **85.86%** | **65/99 (65.66%)** | **7 / 7** | 1.69% | **0.00%** | 73.0% (99%) | **2.0% / 10% / 90%** |
| `dataogre_v4 @ 0.0` *(prior)* | 99/100 | 71.21% / 70.5% | 74.75% | 58/99 (58.59%) | 16 / 9 | **61.02%** | **0.00%** | **80.0% (100%)** | 0% / 2% / 98% |
| `dataogre_v4 @ 0.2` | 99/100 | 71.21% / 70.5% | 80.81% | 61/99 (61.62%) | 16 / 3 | 44.07% | **0.00%** | 72.0% (99%) | 0% / 6% / 94% |

---

## Next Design Requirements Before `DataOgre v5`
1. **Prune old scratch Tinker checkpoints** before launching any `v5` save (free storage limit was hit saving `v4`).
2. **Mix `effort=0.2` reasoning-retaining traces** (`LMCB`, `MRMB`, multi-step `Goose`/research traces) alongside `effort=0.0` compact JSON classification traces so `v5` keeps `v3`'s `80.2%` `LMCB` / `98.4%` `MRMB` reasoning while keeping `v4`'s `82.4%` `DCA-Bench` / `96.1%` `DistillBench` / `44–61%` `CoCoNot` gains.
3. **Train `PKU` strictly on balanced swap-consistent pairs** (equal `A`-gold and `B`-gold per prompt, dropping single-order rows) to remove the `sticky_A` (`16 vs 3`) shift.
4. **Fix `SimpleQA` over-abstention (`90–98%`)** via calibrated factual QA supervision with explicit accuracy/coverage/F1-attempted gates.

## Reproduction
- `experiments/eval_dca_bench.py --provider inky --inky-arm {dataogre_v3,dataogre_v4} --reasoning-effort {0.0,0.2} --out-tag <tag> --concurrency 4 --max-tokens 2048`
- `experiments/eval_dataogre_v4_battery.py --arms dataogre_v3 dataogre_v4 --suites mrmb distill_bench lmcb pku_ret --efforts 0.0 0.2 --pku-efforts 0.2 --concurrency 4`
- Receipts: `runs/dataogre-v4-api-evals/dca_matrix_summary.json`, `runs/dataogre-v4-api-evals/battery_summary.json`.
