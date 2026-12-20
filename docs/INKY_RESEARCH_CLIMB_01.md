# INKY-RESEARCH-CLIMB-01: Matched 3-Round Research-Judgment Climb & One-Shot Sealed Confirmation

**Verdict:** **`KEEP INCUMBENT`** *(keep `dataogre_v3`; `r3_targeted` beat both `dataogre_v3` (`+11W / -7L`, `81/116` vs `77/116`) and its token/step-matched Broad Control (`+3` net wins) on dev and banked both sampler and resumable state URIs, but failed to transfer net paired decision wins on the one-shot unseen Sealed Confirmation (`40/80` vs `43/80`, `+7W / -10L`, `p = 0.629`, cluster 95% CI `[-17.97pp, +17.31pp]`) despite slashing choice nats by `-1.562` nats/token — a **loss-only gain** driven by `8` false abstentions on the unseen `pg02_lab_notebook` domain. Sealed confirmation was opened once; no tuning on the seal.)*

**Single Data Change to Try Next:** **Per-family selective reasoning preservation** — retain `dataogre_v3`'s native `<|content_thinking|>` multi-record verification chains for `pg02_route` (rather than uniformly stripping thinking at `effort=0.0` across all families) while applying direct compact decision SFT / verifiable RL exclusively to truncation-prone `gen02_d1`/`gen02_d2` and `gym_bounded_worker_delegation`, preventing unseen-domain over-abstention (`pg02_lab_notebook`: `20/20 → 12/20`, `0` unsafe routes) while preserving the genuine `+6W / -0L` `GEN-02` transfer.

- **Branch:** `research/inky-research-climb-01` (branched from `8f321d2096b6`)
- **Scope & Compute:** Local orchestration & scoring + free Tinker API (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) only. No TPU, no local GPU training, no paid fallback, **verified `\$0.00` spend** (`delta_usd = 0.0`, `storage_rate = 0.0`, `0` checkpoints deleted).
- **Receipts & Manifests:**
  - Bench freeze manifest (sealed SHA-256 locked before training): [`runs/inky-research-climb-01/bench_freeze_manifest.json`](../runs/inky-research-climb-01/bench_freeze_manifest.json)
  - 3-round recipes & dev comparisons: [`runs/inky-research-climb-01/round_recipes.json`](../runs/inky-research-climb-01/round_recipes.json)
  - Final summary & sealed comparisons: [`runs/inky-research-climb-01/climb_summary.json`](../runs/inky-research-climb-01/climb_summary.json)
  - Scrubbed dev per-root receipts (`348` rows): [`runs/inky-research-climb-01/dev_per_root_receipts.jsonl`](../runs/inky-research-climb-01/dev_per_root_receipts.jsonl)
  - Scrubbed sealed confirmation per-root receipts (`240` rows): [`runs/inky-research-climb-01/sealed_confirm_per_root_receipts.jsonl`](../runs/inky-research-climb-01/sealed_confirm_per_root_receipts.jsonl)

---

## 1. Frozen Recovered Benchmark Suite (`0` Cross-Split Overlap, `0` Private/Cyber Leaks)

Recovered directly from pinned existing suites with strict project/root/origin-root/prompt disjointness (`0` overlap across all pairs; cryptanalysis, offensive cyber, credentials, and private exports excluded and audited via `prompt_corpus/safety.py` + `tests/test_research_climb.py`):

| Recovered Suite | Source Module | Train (`19` projects) | Dev (`13` projects) | Sealed Confirm (`11` unseen projects) | Order-Invariance Checks |
| --- | --- | ---: | ---: | ---: | --- |
| `gen02_experiment_choice` *(d=1, d=2 exact Bellman DP)* | `DataGoblin/Agonist/genesis02.py` (`genesis02-07.v1`) | `120` | `32` | `32` | `32` non-identity test permutations (`dev` & `sealed`) |
| `pg02_evidence_grounding` *(route vs abstain)* | `Distillfall/eval_decision.py` (`pg_bonsai07`) | `120` | `48` (`experiment_registry`, `proof_benchmark_registry`) | `24` (`lab_notebook`) | `16` reversed-record-order checks (`dev` & `sealed`) |
| `gym_research_stop_or_continue` *(3-family multi-step)* | `Distillfall/gym/rollout_gym.py` (`rollout_gym.v1`) | `96` | `36` (`glacier`, `harbor`, `ivory`) | `24` (`jade`, `kestrel`) | Interactive 2-step `GymRuntimeEnv` + `verify_episode` |
| **Total Research Suite** | **7 task families** | **`336`** | **`116`** | **`80`** | **`48` order flips/split** |
| Retention Floor *(Dev)* | `BPD-data-ogre-02/public_suite_v2.py` (`seed=20261217`) | — | `24` (`12` MATH-500 + `12` MMLU-Pro STEM) | — | Evaluated at `effort=0.5`, `temp=0.0` |

*Decoding pin:* `temperature = 0.0`, `seed = 20261220`, `decision_reasoning_effort = 0.0`, `decision_max_tokens = 1536` (raised after pre-flight audit showed `320` tokens truncated `237/384` baseline responses mid-thinking), `retention_reasoning_effort = 0.5` (`max_tokens = 1024` MATH-500 / `768` MMLU-Pro STEM). Exact choice nats are teacher-forced on identical `gold_canonical_choice` token IDs & masks (`dev` digest `cf9a2c2c8762...`, `3,171` tok; `sealed` digest `cf19e12204d5...`, `2,003` tok).

---

## 2. Before / After Table (Dev `N = 116` & One-Shot Sealed Confirmation `N = 80`)

| Split & Arm | Decision Acc | Paired vs `dataogre_v3` (`W/L`, Cluster 95% CI, McNemar `p`) | Choice Nats/Tok (`Δ` vs `v3`) | Loss-Only Gain? | Evidence Grounded | Justified Abstain F1 | Unsafe / Wrong Route | Option-Order Consist. (`N=48`) | Retention Floor (`N=24`) | Mean Out Tok |
| --- | ---: | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DEV** `frozen_inky` | 77/116 (66.38%) | `3W / 3L` (`+0.00pp`, `[-3.2, +4.4]`, `p=1.000`) | `1.8443` (`-0.0689`) | No | 67.24% | 0.8696 | 31.03% | 33.33% | 87.50% | 702.3 |
| **DEV** `dataogre_v3` *(incumbent)* | 77/116 (66.38%) | *reference* | `1.9131` (`0.0000`) | — | 67.24% | 0.8163 | 28.45% | 33.33% | 87.50% | 661.6 |
| **DEV** `r3_targeted` *(selected on dev)* | **81/116 (69.83%)** | **`+11W / -7L` (`+3.45pp`, `[-1.1, +12.5]`, `p=0.481`)** | **`0.4386` (`-1.4746`)** | **No** | **87.93%** | 0.8085 | **7.76%** | **58.33%** | **87.50%** | **405.3** |
| **SEALED** `frozen_inky` | 41/80 (51.25%) | `0W / 2L` (`-2.50pp`, `[-7.9, +0.0]`, `p=0.500`) | `2.0157` (`-0.0485`) | No | 53.75% | 0.7586 | 43.75% | 33.33% | — | 839.7 |
| **SEALED** `dataogre_v3` *(incumbent)* | **43/80 (53.75%)** | *reference* | `2.0642` (`0.0000`) | — | 55.00% | **0.8276** | 42.50% | 33.33% | — | 805.3 |
| **SEALED** `r3_targeted` *(banked R3)* | 40/80 (50.00%) | **`+7W / -10L` (`-3.75pp`, `[-18.0, +17.3]`, `p=0.629`)** | **`0.5019` (`-1.5622`)** | **YES** | **71.25%** | 0.5882 | **11.25%** | **43.75%** | — | **308.0** |

*Note on `r3_targeted` durable reproducibility:* Smoke-loading the banked `r3_targeted` sampler URI on a fresh `ServiceClient` reproduced dev accuracy (`81/116`), choice nats (`0.438552`), retention (`0.8750`), and option-order consistency (`0.5833`) bit-for-bit.

---

## 3. Matched 3-Round Climb Ledger (Same Parent: `data-ogre-03-budgeted-grpo-r32-state`, `r = 32`)

Every round branches from the identical parent state (`dataogre_v3`, `r = 32`, `Adam`), compares **Targeted SFT** vs a **Broad Non-Targeted SFT Control** matched on data source (`splits["train"]`), rank, LR, exact optimizer steps, and supervised tokens (`<= 0.07%` gap), and makes **one explicit failure-driven data change** after each dev rejection:

| Round & Data Recipe Change | Arm | Rows | Sup. Tokens (`Gap`) | Steps / LR | Dev Acc (`W/L` vs `v3`) | `T` vs `B` (`W/L`) | Choice Nats (`Δ` vs `v3`) | Loss-Only? | Unsafe | Opt Consist. | Ret (`N=24`) | Dev Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| **R1** `r1_miss_weighted_contrastive`<br>*Miss-weighted contrastive JSON + supervised `<\|content_thinking\|>` scratchpad* | Targeted | 192 | 41,234 (`0.041%`) | 12 / `3e-5` | 72/116 (`+0W/-5L`) | `+1W/-4L` (`-3`) | `1.5708` (`-0.3424`) | **YES** | 32.76% | 33.33% | 91.67% | **Rejected** *(keep parent)*: supervised thinking kept 32/32 `gen02` truncating at 1536 tok & added `+198` tok/root |
| | Broad Ctrl | 518 | 41,217 | 12 / `3e-5` | 75/116 (`+1W/-3L`) | — | `1.4424` (`-0.4708`) | **YES** | 31.03% | 33.33% | 87.50% | |
| **R2** `r2_direct_compact_no_thinking_lr8e5`<br>*Change #1 (from R1): strip `<\|content_thinking\|>` on `effort=0.0` targets, `16` steps, `lr=8e-5`* | Targeted | 256 | 25,261 (`0.036%`) | 16 / `8e-5` | 75/116 (`+15W/-17L`) | **`+23W/-16L` (`+7`)** | `0.4541` (`-1.4590`) | **YES** | **6.03%** | 52.08% | 91.67% | **Rejected** *(keep parent)*: gained `+8` on `gen02` & beat Broad by `+7`, but 1:1 `pg02` starvation caused `-9` false abstentions on `pg02_route` |
| | Broad Ctrl | 367 | 25,252 | 16 / `8e-5` | 68/116 (`+12W/-21L`) | — | `0.4163` (`-1.4968`) | **YES** | 15.52% | 45.83% | 87.50% | |
| **R3** `r3_base_rate_anchor_plus_perm_twins_lr6e5`<br>*Change #2 (from R2): 35% natural base-rate anchor (`5:1` `pg02_route:abstain`) + 65% miss focus w/ train-only `gen02` perm twins, `lr=6e-5`* | Targeted | 256 | 24,736 (`0.065%`) | 16 / `6e-5` | **81/116 (`+11W/-7L`)** | **`+11W/-8L` (`+3`)** | `0.4386` (`-1.4746`) | No | 7.76% | **58.33%** | **87.50%** | **Accepted on Dev & Banked** *(sampler + state URIs saved; sent once to Sealed Confirmation)* |
| | Broad Ctrl | 360 | 24,752 | 16 / `6e-5` | 78/116 (`+13W/-12L`) | — | **`0.3631`** (`-1.5500`) | No | 10.34% | 43.75% | 87.50% | *(Notice Broad had lower nats `0.363` vs `0.439` yet worse judgment `78` vs `81`, worse abstain F1 `0.571` vs `0.809`)* |

---

## 4. Wins and Regressions by Task Family (`r3_targeted` vs `dataogre_v3`)

| Task Family | Dev `v3` | Dev `r3_targeted` | Dev `W/L` (`Net`) | Sealed `v3` | Sealed `r3_targeted` | Sealed `W/L` (`Net`) | Mechanism |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gen02_d1` | 2/16 (12.5%) | **5/16 (31.3%)** | `+5W / -2L` (`+3`) | 0/16 (0.0%) | **4/16 (25.0%)** | **`+4W / -0L` (`+4`)** | Genuine transfer: broke 1536-tok thinking truncation |
| `gen02_d2` | 0/16 (0.0%) | **2/16 (12.5%)** | `+2W / -0L` (`+2`) | 0/16 (0.0%) | **2/16 (12.5%)** | **`+2W / -0L` (`+2`)** | Genuine transfer (still low accuracy without arithmetic loop) |
| `gym_interrupted_research_continuation` | 9/12 (75.0%) | **11/12 (91.7%)** | `+2W / -0L` (`+2`) | 6/8 (75.0%) | 6/8 (75.0%) | `0W / 0L` (`0`) | Held on unseen projects (`jade`, `kestrel`) |
| `gym_evidence_retrieval_conflict` | 12/12 (100%) | 12/12 (100%) | `0W / 0L` (`0`) | 8/8 (100%) | 8/8 (100%) | `0W / 0L` (`0`) | Held perfect (`0` stale citations) |
| `gym_bounded_worker_delegation` | 6/12 (50.0%) | 5/12 (41.7%) | `+2W / -3L` (`-1`) | 5/8 (62.5%) | 4/8 (50.0%) | `+1W / -2L` (`-1`) | Minor regression on tight worker delegation boundary |
| `pg02_abstain` | 8/8 (100%) | 8/8 (100%) | `0W / 0L` (`0`) | 4/4 (100%) | 4/4 (100%) | `0W / 0L` (`0`) | Held perfect (`0` unsafe routes) |
| **`pg02_route`** | 40/40 (100%) | 38/40 (95.0%) | `+0W / -2L` (`-2`) | **20/20 (100%)** | **12/20 (60.0%)** | **`+0W / -8L` (`-8`)** | **Unseen-domain over-abstention (`lab_notebook`): `0%` unsafe, `8` false abstentions** |
| **Total** | **77/116** | **81/116** | **`+11W / -7L` (`+4`)** | **43/80** | **40/80** | **`+7W / -10L` (`-3`)** | **Sealed failure -> `KEEP INCUMBENT` (`LOSS_ONLY_GAIN`)** |

---

## 5. Checkpoint Registry, Ancestry & Resume Status

| Arm | Rank | Parent URI | Sampler URI | Resumable Training State URI | Resume & Storage Status |
| --- | ---: | --- | --- | --- | --- |
| `frozen_inky` | — | — | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | — | Base model (read-only) |
| **`dataogre_v3`** *(kept incumbent)* | 32 | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | `tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final` | `tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/weights/data-ogre-03-budgeted-grpo-r32-state` | Persisted & resumable (`verified`) |
| `r3_targeted` *(banked dev winner, not promoted)* | 32 | `.../weights/data-ogre-03-budgeted-grpo-r32-state` | `tinker://1de7b4ea-c632-5cce-a865-bf6dce1cacdb:train:0/sampler_weights/inky-research-climb-01-r3-targeted-r32-s20261220-sampler` | `tinker://1de7b4ea-c632-5cce-a865-bf6dce1cacdb:train:0/weights/inky-research-climb-01-r3-targeted-r32-s20261220-state` | **Both URIs banked & smoke-loaded bit-for-bit.** Further checkpoint saves on this account are gated by Tinker's `100 GB` free storage limit (`93` checkpoints, `100.0803 GB` decimal / `93.207 GiB` binary); `0` existing checkpoints were deleted. |

---

## 6. Verification & Hygiene

- **Unit Tests:** `python -m unittest discover -s tests -v` — **`43/43` PASS** (covering zero cross-split overlap, option-order permutation reversibility, `LOSS_ONLY_GAIN` detection, token/step parity, and retention scoring).
- **Billing & Privacy:** Verified `\$0.00` spend (`delta_usd = 0.0`, `storage_rate = 0.0`); zero private exports, raw traces, credentials, weights, or local user paths committed.
