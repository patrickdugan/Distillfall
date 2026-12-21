# Distillfall Post-Trainer Pilot Report (`POSTTRAIN-01`)

- **Branch / Base:** `review/distillfall-posttrainer-01` branched from `patrickdugan/Distillfall @ ebbc76b0e904e846649120636b5915faf6daccec`
- **Verdict:** **`HOLD`** *(infrastructure, real NPU prefetch, real `full_tied_bf16`, Floodgates 04E/04F, FUSE-13 parity, and resume parity all **qualified**; BPD steering promotion **held** — did not beat `bpd_off` in our pilot or in sibling `step1-bpd-iso-v2`; confirmation cohort remains **sealed**)*
- **Defaults unchanged:** `Fuse13CastCache(enabled=False)` (default OFF), `asyncCoordinatorDefault=false`, no paid fallback, no bulk training, no public data upload, no merge, no default switch.

## 1. Pinned Sources & Supersession Ledger

Full machine-readable pins live in [`run_manifest.json`](run_manifest.json) (all SHAs verified directly via `git rev-parse` / `git ls-remote`).

| Component | Repository & Exact Pinned Commit | License / Status | Role & Supersession Note |
|---|---|---|---|
| Base Distillfall | `patrickdugan/Distillfall @ ebbc76b0e904e846649120636b5915faf6daccec` | Repo license | Base standalone curation repo; sibling RLT/PG branches: `matched-path-rlt-01 (a2727407)`, `paired-qualification (0a189948)`, `hidden-path-rlt-02 (ebd281b9)`, `random-key-rlt-03 (9f7a897e)`, `clustered-key-rlt-04 (6b52c5e9)`, `pg-rws-03 (de667cca)`, `pg-rws-04 (5e2d91b0)` |
| Moonshiner corrections | `greghavens/moonshiner @ 9443e3e5ec64acf7e98882996c97a708f982bc4f` | `Apache-2.0` (`posttrain/NOTICE_MOONSHINER.txt`) | Adapted `CorrectionQueue`, `correction_delta`/`validate_correction_delta`, `validate_tool_pairs`, isolated companion store & append-only JSONL receipts only (runner/publisher excluded) |
| Dexy's NPU Runners | `patrickdugan/Dexys-NPU-Runners @ 78d76835aff7d357a2640a87bd9b264780913ec8` | Exact `origin/HEAD` | Background XDNA2 (`aie2p`, `0 MiB` GPU VRAM) repair prefetch ONLY (not live `<=4s` retrieval per `PG-RWS-03`) |
| Floodgates `DG-CUDA-04E` | `MoralityLabAI/DataGoblin @ 35dbee7866d937a3fba14cb97337da4fb4bcc8ce` | Primary Aleph observer | Ported `FloodgatesSpectralCollector` (read-only, bounded calibration only, `loss_diff = 0.0`) |
| Floodgates `DG-CUDA-04F` | `MoralityLabAI/DataGoblin @ afdf03c1de49e8535688e561f95d2a8ae0671612` | Primary Aleph write path | Ported `VisitWrite`/`InterventionPlan`/eligibility mask/zero-write parity; new directions fit strictly from verified `train` decision contrasts (not old NLL quartiles) |
| BPD `FUSE-13` (PR #187) | `MoralityLabAI/BPD @ 7a0872632e345501bce81733db30800b2d7079ea` | Optional, **DEFAULT OFF** | Superseded in BPD by `FUSE-14 @ d83175486d9c1cd44b62d55ef26ddb1056c2366d` and native-parity repair `3910869c773833e50767f2803caebe491dab860e` |
| BPD `DORY-RLT-GPU-04` | `MoralityLabAI/BPD @ a258ffab752daf667b44ec1e2f223a21ffae5242` | Fixed/sham/RLT controls | Followed by `NR01 @ b8e928e6 / 047df32e`; sibling `MAXIMIN-04 @ a0b445dd` retired (`+1.76 pp` vs `+10 pp` floor); newer semantic routing `NAN-THETA-04 @ 58c18cb0 / c4f6bdc8` |
| BPD `Cyborg #431` | `MoralityLabAI/BPD @ 027cdb3c6185498ea0b33b4b11b318d3e3804eec` | Dev evidence only (confirmation unopened) | Archived on `BPD/main` via PR `#432 @ 814d24950d798a23ed74cc22c28b75c81acf15fd`; `main` HEAD is PR `#433 @ f0b81303995b429b9d60b3f73bf88cec59145df2` |
| Aleph SFT/RLVR receipts | `MoralityLabAI/DataGoblin @ f466694bde43b85665cb9aed224821564c40dd6a` | Receipt reference | Phase 2B 16K RoPE ABF + Phase 3 `nano-rlm` SFT/RLVR + PG-RWS-03 frozen evals |
| PG-RWS-03 NPU results | `patrickdugan/Distillfall @ de667cca4dbfb8b4a40c7b3b0a46859bc9a66945` | Receipt reference | `nanbeige-4.2-3b-npu` missed every live `4s` deadline (`45-50s/call`) |
| Pocket Goblin / EvalMath | `MCPApps @ 2888ad7720a38ea83763f068946de681bceed952` · `EvalMath @ f115865b1bf8cdaca59cae97ff66fcda60e348a2` | Local compiled/verified | Real Rust `goblin-gdk.exe` compaction + ACP gate; `spiral_ln.evaluation_bpd` (`6/6` pairs separated) |

### Model Checkpoint Pins
- `aleph_a_1b_s104_native_bf16.safetensors` (`14` physical blocks → `24` visits, `999,352,320` unique BF16 params, `1,906.1 MiB` on disk)
- `stage1_v5_abf16k_s2_16m_final_adapter.safetensors` (`4e0799f44de2...`)
- `nrlm_sft_on_abf16k_adapter.safetensors` (`8200dc10593c...`) — pinned SFT parent
- `nrlm_rlvr_v2_on_abf16k_adapter.safetensors` (`77768305849b...`) — banked tool-use comparator (not default)

## 2. Replay, Real Pocket Goblin Compaction, Repair Queue & XDNA2 NPU Prefetch

- **Replay & Compaction:** `6/6` rights-cleared `PG-RWS-03` `train` failures compacted via real compiled Rust `goblin-gdk.exe --compact-context` and verified via real `goblin-gdk.exe --acp`.
- **Schema-only repair FIRST:** `1/6` recovered purely syntactically (fenced JSON + trailing comma, unchanged decision) before invoking any teacher; `5/6` queued into `MinimalRepairQueue`.
- **Separate append-only receipts:** `failures.jsonl`, `repairs.jsonl`, `backends.jsonl`, `verifier_receipts.jsonl`, `token_accounting.jsonl`, `admitted_repairs.jsonl` (`is_on_policy_rlvr: false`, never mixed into RLVR), and `rejected_repairs.jsonl`.
- **Contamination / near-duplicate guard (`SplitGuard`):** Explicitly blocked `pgws03_dev_000_scope_reversal_000` (`blocked_root_id`). Also flagged `2/6` `train` boilerplate goals matching `dev`/`held_out_test` `active_goal` text (`j=1.000` shingle Jaccard) even though `project_id`/`root_id`/evidence IDs were disjoint — documented as a real dataset-diversity limitation.

### Live AMD Ryzen AI XDNA2 NPU Dispatch Matrix (`0 MiB` Discrete GPU VRAM)

| Model (`Dexys @ 78d76835`) | Loops | Status | Boot | Prefill / Decode | Calls (Valid/Total) | Valid Ex/Hr | Server RSS (MiB) | GPU VRAM |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `aleph-1b-npu` (`shard_104` raw) | 2 | **Unqualified as repair teacher** | `7.28 s` | `94.2–117.4` / `0.52–0.59 tok/s` | `0/1` (`+9,409` NPU dispatches, HTTP `180s` timeout at `185.7s`, degenerate prose) | `0.0` | `501.8 -> 1,317.8` | `0 MiB` |
| `nanbeige-4.2-3b-npu` | 1 | **Dispatched, half-depth degenerate** | `7.26 s` | `71.5–85.6` / `2.63–3.88 tok/s` | `0/4` (`+9,118` dispatches/call, quote-loop gibberish, `93.54` raw ex/hr) | `0.0` | `5,051.4–5,319.3` | `0 MiB` |
| **`nanbeige-4.2-3b-npu`** | **2** | **Qualified background teacher** | **`10.68 s`** | **`38.5` / `1.91 tok/s`** | **`1/1`** (`+13,468` dispatches, `60.37 s/call`, exact `ev_b` + rationale, ACP-verified) | **`59.43`** | **`5,148.6–5,215.2`** | **`0 MiB`** |

*Non-blocking learner decoupling verified:* `nanbeige` `loops=2` ran concurrently alongside the RTX 5080 BF16 pilot; learner polls never blocked (`learner_hits=1`, `learner_misses=122`, `peak_queue_depth=1`).

## 3. RTX 5080 Native BF16 VRAM Audit, Floodgates 04E/04F & FUSE-13 Parity

All GPU runs executed via `vramorama run --vram 13G --owner distillfall-posttrain-01 --max-commit 92 --guard-power 60 --restart 2` (`0` evictions, `0` resets, `559.5 s` total).

### 3.1 Peak VRAM (Allocator vs Device-Wide NVML, MiB — No Silent Quantization/Offload/Substitution)

| Mode (`seq_len`, BPD, FUSE) | Trainable Params | BPD GPU Buf / Params | Load (Res / NVML) | Fwd | Bwd | Opt Step | Save | Resume (Res / NVML) | Fits 16 GiB? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`full_tied_bf16`** (`1024`, off, off) | **`999,352,320`** | `16,392 B / 0` | `1,938 / 2,156` | `2,624 / 2,852` | `4,588 / 4,826` | `9,832 / 10,070` | `9,832 / 10,070` | **`11,740 / 11,978`** | **YES** (`4,026` free) |
| `adapter_bf16` (`2048`, off, off) | `17,678,336` | `16,392 B / 0` | `3,324 / 3,562` | `4,024 / 4,262` | `4,190 / 4,428` | `4,394 / 4,632` | `4,394 / 4,632` | `4,394 / 4,632` | YES (`11,372` free) |
| `adapter_bf16` (`2048`, targeted, off) | `17,678,336` | `16,392 B / 0` | `3,324 / 3,562` | `4,024 / 4,262` | `4,190 / 4,428` | `4,394 / 4,632` | `4,394 / 4,632` | `4,394 / 4,632` | YES (`+0.02 MiB` alloc) |

*Key finding:* Earlier unrolled-24L `full_weight_bf16` audits hit `16,102 MiB` (WDDM spill) only because they duplicated the 14 physical blocks into 24 unique layers (`1.65B` params). Keeping Aleph's native tied `14→24` weights (`999.4M` params, BF16 params + FP32 AdamW moments, no separate FP32 master copy) fits natively in **`11,978 MiB` NVML peak** through save and resume. (Separate FP32 master weights would add `~3.81 GiB` and approach the 16 GiB ceiling.)

### 3.2 Floodgates 04E Calibration & FUSE-13 Parity Gate (Exact Same Aleph Step + 04F BPD Steering)

- **04E bounded calibration (real Aleph-A-1B BF16, 4 `train` prompts):** `max_abs_loss_diff = 0.0` (`loss_exact = true`), `24/24` `(physical_block, visit)` sites (`96` visit records), `overhead_ratio = 2.511×` (`0.312 s` vs `0.784 s`) — confirms calibration-only use, not every step.
- **FUSE-13 parity (real Aleph-A-1B BF16 tied `14→24`, frozen base + FP32 LoRA `r=8`, `s=512`, identical 04F write on `(5,1)+(5,2)`):**
  - CPU parity test initially **caught & blocked** a trainable-weight gradient drop (`98` missing block grads, `max_diff = 0.256`), fixed by enforcing FUSE-13's frozen-weights-only rule (`bypasses = 169` in full-weight mode).
  - Real CUDA BF16 adapter parity: `loss_diff = 0.0`, `bpd_loss_diff = 0.0`, `logit_tail_diff = 0.0`, `336/336` grad tensors compared, `0` missing, **`grad_max_abs_diff = 3.48e-4` (`passed = true`)**, `write_receipts_match = true`.
  - Step time `650.28 -> 499.52 ms` (`1.30×` faster), peak VRAM `2,580 / 2,820 MiB` (`off`) vs `2,628 / 2,868 MiB` (`on`, **`+48 MiB`** — native BF16 frozen weights do not have FP32→BF16 autocast copies to collapse, so FUSE-13's synthetic `3.27 GiB` saving does **not** carry over here). **Default remains OFF.**
- **Checkpoint/resume exact parity (CPU `TiedAlephModel` + 04F BPD + optimizer/scheduler/RNG/cursor):** `max_loss_abs_diff = 0.0`, `max_param_abs_diff = 0.0`, `cursor_match = true`, `supervised_tokens_match = true` (`passed = true`).

## 4. Controlled Experiments & EvalMath Gate

### 4.1 Our RTX 5080 Fixed-Batch 04F BPD Trio (`tied_14_to_24_bf16`, `r=8` LoRA `8.82M` params, `24` steps, `FUSE=OFF`, `n=24` dev subset)
Direction fit strictly on `train` verified decision contrasts (selected `b10_v2`, Fisher `10.1334`, `cos(target,sham)=0.0`, unit L2 `norm=1.0`; note activation-projection `rms_ratio = 0.06072`, documented per `nulls.py`).

| Arm | Loss (`1 -> 24`) | Dev Exact | Req Abstain (`12`) | Premature Stops (`12`) | Peak NVML (MiB) |
|---|---:|---:|---:|---:|---:|
| `bpd_off` | `0.8542 -> 0.2856` | `12/24` (`50.0%`) | `12/12` (`100%`) | `12/12` (`100%`) | `3,238` |
| `bpd_targeted` | `0.8582 -> 0.2823` | `12/24` (`50.0%`) | `12/12` (`100%`) | `12/12` (`100%`) | `3,290` (`+52`) |
| `bpd_sham` | `1.1100 -> 0.2181` | `12/24` (`50.0%`) | `4/12` (`33.3%`) | `4/12` (`33.3%`) | `3,290` (`+52`) |

- Paired: `targeted vs off` = `0/0` ties (`p = 1.0`); `targeted vs sham` = `8/8` ties (`p = 1.0`, project-bootstrap 95% CI `[-12.5, +12.5] pp`).
- Sibling session `step1-bpd-iso-v2` (unrolled merged parent, `60` steps, `n=96` dev behind real ACP gate): `bpd_off = 53/96` (`55.2%`), `bpd_targeted = 42/96` (`43.8%`), `bpd_sham = 21/96` (`21.9%`). Although `targeted` beat a collapsed `sham` (`+6.25 pp`, `p = 0.549`), **`targeted` lost to `bpd_off` by `0–11` (`-22.9 pp`, `p = 0.000977`)**. Our `decide_promotion()` now explicitly enforces `bpd_vs_off > 0` so beating a collapsed sham cannot trigger promotion.

### 4.2 Not Run / Sealed Status
- **Clean-only vs clean+verified-repair SFT pair:** Staged; not scaled yet because only `2` repairs (`1` schema-only + `1` live NPU `loops=2`) were generated in this bounded pilot (no bulk harvest authorized).
- **RLT allocation vs best fixed arm:** Not run because no fixed BPD arm beat `bpd_off`.
- **Optional RLVR stage:** Implemented and unit-tested (`assert_on_policy_rlvr_group` blocks teacher repairs; `0/G` all-fail groups always return `None` as `missing_reward_signal` even with `-1.0` format penalties); not run on GPU.
- **Retention panels (`curation-53`, `math/code-70`, `NIAH-16K`, `TB-20`) & sealed confirmation (`confirm_96`):** **Unopened / not run** (`HOLD`).

## 5. Tests & Exact Launch Commands

- **Unit tests:** **`python -m unittest discover -s tests -v`** — `43/43` PASS (`OK`).
- **Single CLI entry point:** `python -m posttrain.cli {manifest|cpu-qualify|vram-audit|launch-cmd}`.
- **Note on scrubbed receipts:** Local paths and raw prompt/audit logs (`npu_server.log`, `*.jsonl` raw compaction text) are excluded from Git; scrubbed JSON summaries and the pinned manifest are committed under `runs/posttrain-01/`.

```powershell
# 1. Build pinned manifest + CPU qualification (04E/04F/FUSE-13/resume parity/EvalMath)
python -m posttrain.cli manifest
python -m posttrain.cli cpu-qualify

# 2. Live replay + real Pocket Goblin compaction + XDNA2 NPU background prefetch (0 MiB GPU VRAM)
python -u -m posttrain.qualify_end_to_end --out runs\posttrain-01\nanbeige_npu_l2 --run-npu --npu-model nanbeige --npu-loops 2 --npu-port 18360 --npu-items 2

# 3. RTX 5080 BF16 pilot & FUSE-13 parity (strict VRAMorama FIFO, never evicts other jobs)
vramorama.exe run --vram 13G --owner distillfall-posttrain-01 --max-commit 92 --guard-power 60 --restart 2 -- C:\path\to\cuda-venv\Scripts\python.exe -u -m posttrain.pilot_runner --out runs\posttrain-01
```
