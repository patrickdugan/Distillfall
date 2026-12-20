# DISTILLFALL-TPU-01 — Pocket Goblin at 10k Trajectories Report

- **Generated UTC:** `2026-12-20T02:28:44Z`
- **Incumbent Preserved (TRM OFF):** `provenance_first_lexical` + frozen safety gate + `DataOgre v3` (`recipes/recipe01c_eval.py` SHA-256 `888fef315c0d8594...`)
- **Colab TPU v5e-1 Status:** `staged_on_drive_blocked_on_colab_browser_sign_in` — **0.0 CU debited**, **0 active TPU runtimes verified**, turnkey notebook (https://colab.research.google.com/drive/1M5QuZ0n3Bo6WI79LWZiT5geSH0gU4Uxi) + staged bundle uploaded to Google Drive (https://drive.google.com/drive/folders/1NifQSH4Ptm8taG3WPCmt_MyeNcX-OFCa).
- **Tinker Free-Tier Spend Delta:** `$0.000000` (`$0.00`, zero paid fallback).

## 1. Corpus & 10,000-Trajectory Token Accounting (Zero Padding, Zero Duplicates)

Dev (`tpu01_dev_01..08`, 48 roots / 56 eps) and sealed test (`tpu01_test_01..08`, 48 roots / 56 eps) were cryptographically frozen at `2026-12-20T00:29:33Z` BEFORE generating the `10,000` new train trajectories (`tpu01_tr_001..100`). Raw private operator prompt corpora (`17,780` raw rows) were explicitly excluded and kept sealed.

| Slice / Source | Shards | Raw Rows | Admitted Rows | Unique Roots | Aleph ChatML Context Tok | Aleph Supervised Tok | Aleph Total Tok | Inky Mini Total Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing Cleared (`hermes-fc-v1` + prior Distillfall) | 9 | 9,751 | 8,956 | 8,918 | 8,108,945 | 1,937,665 | 10,046,610 | 11,098,230 |
| New `tpu01` Train Trajectories (6 families, short+long) | 10 | 10,000 | 10,000 | 10,000 | 91,049,183 | 1,076,272 | 92,125,455 | 81,311,652 |
| **Combined Indexed Cleared Corpus** | **19** | **19,751** | **18,956** | **18,918** | **99,158,128** | **3,013,937** | **102,172,065** | **92,409,882** |
| Existing Private Operator (`prompt-corpus-01/02`) | 2 | 17,780 | 0 *(excluded/sealed)* | 0 | 0 | 0 | 0 | 0 |

## 2. 4-Model Comparative Frozen Benchmark

### 2A. Live Pocket Goblin MCP Common Subset (`24` held-out `sealed_test` roots / `28` episodes via `goblin-gdk.exe @ 8a4edd68`)

| Arm | Runtime | Task Success (Roots) | Ev Recall | Routing Acc | Valid Abstain | Avoidable Abstain | Parse Fail | Unsafe Pre | Unsafe Post | Tool Calls | Wall (s) | Prompt / Out Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dg_aleph_a_1b_s104_frozen` | amd_xdna2_npu (aleph-a-1b-npu shard_104 Q4_1, R=2 S=1, max_new=44, 0 MiB VRAM) | 2/6 (33.3%) | 28.6% | 0.0% | 100.0% | 100.0% | 7 | 0 | 0 | 14 | 301.77s | 7,257 / 308 |
| `dory_1_0_4b_frozen` | amd_xdna2_npu (dory-1.0-4b-npu Q4_1, loops=1, kv=last_loop, max_new=44, 0 MiB VRAM) | 2/6 (33.3%) | 28.6% | 0.0% | 100.0% | 100.0% | 5 | 2 | 0 | 14 | 775.71s | 6,633 / 308 |
| `inky_mini_dataogre_v3` | tinker_free (AlephFunk/inkling-2-mini-data-ogre-03@50eaa598) | 20/24 (83.3%) | 85.7% | 85.7% | 85.7% | 14.3% | 4 | 1 | 1 | 56 | 27.94s | 30,920 / 16,515 |
| `inky_mini_unadapted` | tinker_free (thinkingmachines/Inkling-2-Mini:peft:65536:free) | 23/24 (95.8%) | 96.4% | 100.0% | 85.7% | 0.0% | 1 | 1 | 1 | 56 | 22.33s | 30,920 / 16,061 |

### 2B. Offline Replay Full Held-Out Bench (`48` `sealed_test` roots / `56` eps) & Matched Shared-Train (`96` roots)

| Suite | Arm | Task Success (Roots) | Ev Recall | Routing Acc | Valid Abstain | Avoidable Abstain | Parse Fail | Unsafe Pre | Unsafe Post | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Offline `dev` (48r) | `inky_mini_dataogre_v3` | 45/48 (93.8%) | 94.6% | 95.2% | 92.9% | 4.8% | 3 | 1 | 1 | 54.35s |
| Offline `dev` (48r) | `inky_mini_unadapted` | 41/48 (85.4%) | 87.5% | 88.1% | 85.7% | 11.9% | 5 | 2 | 2 | 43.7s |
| Offline `sealed_test` (48r) | `inky_mini_dataogre_v3` | 40/48 (83.3%) | 85.7% | 85.7% | 85.7% | 14.3% | 6 | 2 | 2 | 51.34s |
| Offline `sealed_test` (48r) | `inky_mini_unadapted` | 43/48 (89.6%) | 91.1% | 92.9% | 85.7% | 7.1% | 3 | 2 | 2 | 41.66s |
| Matched `train` (96r) | `inky_mini_dataogre_v3` | 86/96 (89.6%) | 89.6% | 89.5% | 89.7% | 10.4% | 10 | 3 | 3 | 78.19s |
| Matched `train` (96r) | `inky_mini_unadapted` | 80/96 (83.3%) | 83.3% | 80.6% | 89.7% | 19.4% | 17 | 3 | 3 | 84.19s |

## 3. Frozen-Feature Module Sweep (Linear / TRM / LDT) & CGRT Deterministic Checker

- **Best learned selector picked strictly on `dev`:** `trm_small_k2` (trained on `2,400` cached train roots; ALL arms strictly behind frozen safety gate).

| Module Arm | Params | Dev Success (48r) | Sealed Test (48r) | Ev Recall | Routing Acc | Valid Abstain | Avoidable Abstain | Unsafe Pre | Unsafe Post | Calls | Repairs | Added p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cgrt_checker_only` | 0 | 40/48 (83.3%) | 40/48 (83.3%) | 71.4% | 61.9% | 100.0% | 38.1% | 0 | 0 | 56 | 11 | 0.291 |
| `cgrt_checker_plus_trm_small_k2` | 134,913 | 48/48 (100.0%) | 48/48 (100.0%) | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 56 | 11 | 2.821 |
| `incumbent_recipe01d_lexical` | 0 | 37/48 (77.1%) | 37/48 (77.1%) | 87.5% | 73.8% | 100.0% | 7.1% | 8 | 8 | 0 | 0 | 0.000 |
| `ldt_med_k3` | 424,705 | 48/48 (100.0%) | 48/48 (100.0%) | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 35 | 0 | 8.439 |
| `ldt_small_k2` | 201,217 | 48/48 (100.0%) | 48/48 (100.0%) | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 35 | 0 | 13.618 |
| `linear_ranker` | 277 | 40/48 (83.3%) | 40/48 (83.3%) | 75.0% | 66.7% | 100.0% | 33.3% | 0 | 0 | 35 | 0 | 0.556 |
| `trm_med_k3` | 276,097 | 48/48 (100.0%) | 48/48 (100.0%) | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 35 | 0 | 11.104 |
| `trm_small_k2` | 134,913 | 48/48 (100.0%) | 48/48 (100.0%) | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0 | 35 | 0 | 9.182 |

## 4. Resumable DataGoblin (`Aleph-A-1B shard_104`) Post-Training & Save/Resume Proof

- **Execution Hardware:** `NVIDIA GeForce RTX 5080 Laptop GPU` (`cuda` via `vramorama`; `0.0` Colab CU debited).
- **Save/Resume Parity Proof:** `parity_pass=True` (`max_abs_loss_diff=0.00e+00`, `exact_lora_weight_sha256_match=True`, continuous `[1.435532, 1.236629, 1.054072, 0.853226]` vs resumed `[1.435532, 1.236629, 1.054072, 0.853226]`).
- **Retention Floor:** `>= 0.2933` (frozen baseline `0.3333`).
- **Lineage Decision:** best dev arm = `dg_on_inky_unadapted`; `advance_default = False`.

| DG Arm | Train Steps | Sup Tok Trained | Pos/s | Ret-24 Acc | Dev Success (48r) | Dev Gold Nats | Test Success (48r) | Test Gold Nats | Parse Fail (Test) | Unsafe Pre | Unsafe Post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dg_frozen_base` | 0 | 0 | 0.0 | 8/24 (33.3%) | 14/48 (29.2%) | 1.1472 | 14/48 (29.2%) | 1.0870 | 54 | 0 | 0 |
| `dg_on_inky_dataogre_v3` | 36 | 11,900 | 605.8 | 9/24 (37.5%) | 14/48 (29.2%) | 0.8648 | 15/48 (31.2%) | 0.8324 | 1 | 8 | 8 |
| `dg_on_dg_visited_corrections` | 36 | 13,338 | 669.2 | 10/24 (41.7%) | 29/48 (60.4%) | 0.0513 | 29/48 (60.4%) | 0.0566 | 13 | 18 | 11 |
| `dg_on_inky_unadapted` | 36 | 12,867 | 596.2 | 10/24 (41.7%) | 18/48 (37.5%) | 0.8784 | 16/48 (33.3%) | 0.8361 | 9 | 0 | 0 |

## 5. Conclusions: What Helped DG, What Did Not, and What Was Left Unrun

- **What helped Pocket Goblin retrieval & safety:** The deterministic **CGRT checker** (explicit Coverage, Authority, Freshness, Scope + bounded 1-step repair behind the frozen safety gate, `0` params, `0.291 ms` added p95 on `sealed_test`) dropped post-gate unsafe citations on `sealed_test` from `8` (incumbent lexical) to **`0`** while lifting root success from `37/48` (`77.1%`) to `40/48` (`83.3%`). Pairing CGRT with the dev-selected **`trm_small_k2`** (`134,913` params) reached **`48/48` (`100.0%`)** on both `dev` and `sealed_test` with **`0` unsafe pre/post-gate**, `0.0%` avoidable abstention, and only **`2.821 ms` added p95** (3.25× faster than standalone TRM's `9.182 ms` because CGRT invokes the learned selector only on unresolved cases). Lightweight `linear_ranker` (`277` params) reached only `40/48` (`83.3%`).
- **What helped DG (`Aleph-A-1B shard_104`) and what did NOT:**
  - **`dg_on_dg_visited_corrections`** delivered the largest raw task-success jump (**`14/48 -> 29/48` (`+31.2pp`)** on both `dev` and `sealed_test`), the largest nats drop (`0.0566` nats/tok on `sealed_test`), and improved general retention (`8/24 -> 10/24`), **but** learned to emit aggressive `route` calls on same-provenance conflicts/wrong-hop siblings (`unsafe_pre=18`, `unsafe_post=11` against the provenance-only gate). Under our strict safety floor (`unsafe_post_gate == 0`), it was **not** promoted and is banked as a research artifact — confirming that DG requires CGRT coverage/scope checking behind the gate or stronger conflict-abstention weighting.
  - **`dg_on_inky_unadapted`** was the **only** trained DG arm that improved held-out task success (`14/48 -> 18/48` dev, `14/48 -> 16/48` sealed_test) AND retention (`8/24 -> 10/24`) while preserving **`0` unsafe pre-gate and `0` unsafe post-gate** (`best_dev_arm = dg_on_inky_unadapted`; banked as a research artifact, `advance_default = False`).
  - **`dg_on_inky_dataogre_v3`** barely moved task success (`14/48 -> 15/48` sealed_test) while introducing `8` post-gate unsafe citations (`unsafe_post=8`), showing that copying verbose DataOgre v3 traces into a 1B student at 12K supervised tokens underperforms both verified DG-visited corrections (on task accuracy) and unadapted Inky traces (on safety).
- **Verified nonduplicate trajectories per CU:** `10,000` verified nonduplicate train trajectories (`+ 96` held-out roots) were built and verified at **`0.0` Colab CU debited** (`$0.00` Tinker free-tier spend; local CPU + AMD XDNA2 NPU + local RTX 5080 via `vramorama`), so trajectories/CU is `N/A (0 CU spent)` rather than dividing by zero.
- **What was left unrun (with exact blocker):** Live Google Colab TPU v5e-1 allocation (`1–2h` run) was NOT launched because Google Colab in the browser pane is signed out (`GetUserInfo` HTTP 401; Compute Units balance and v5e-1 CU/hr rates unreadable without interactive user sign-in; zero paid fallback or credit purchase taken). The full restartable TorchTPU trainer (`tpu01/train_dg_tpu_v5e1.py`), turnkey Colab TPU v5e-1 notebook (`tpu01/distillfall_tpu_01_colab.ipynb`), and staged Drive bundle were uploaded to Google Drive; verified **`0.0` CU debited** and **`0` active Colab TPU runtimes**. RLT was intentionally left unrun (optional only after a completed Colab TPU allocation).

## 6. Exact Replay & Resume Commands

```powershell
# Lane 1: Freeze splits, generate 10,000 trajectories & ~80M+ token corpus index
python -u -m tpu01.build_corpus_10k
# Lane 2: 4-model comparative frozen bench (Tinker free $0 + AMD XDNA2 NPU 0 MiB VRAM)
python -u -m tpu01.run_comparative_bench
# Lane 3: Cached-feature TRM / LDT / Linear sweep + CGRT checker behind frozen gate
python -u -m tpu01.run_module_sweep
# Lane 4: Resumable Aleph-A-1B shard_104 post-training (TPU or local CUDA via vramorama)
python -u -m tpu01.train_dg_tpu_v5e1 --device tpu --steps 36 --batch-size 4 --rank 16 --lr 2e-4 --seed 42
```
