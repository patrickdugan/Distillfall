# Micro-PrimeRL (RLVJ, DPO-First) & Permanent Competency Scoreboard

- **Branch:** `feat/micro-rlvj-scoreboard` (`patrickdugan/Distillfall`, base `feat/distillfall-eval-suite-01` @ `4ca4ecf`)
- **Audit Receipt SHA-256:** `48b9fa9a2c453c0cc17da0528514ef54aeea540324cc8dc29ec1af1c2bc59112` ([`ruler_audit_receipt.json`](ruler_audit_receipt.json))
- **Orchestrator Plan SHA-256:** `7dcda457b197033801da3017f3c0afbad2465e1047faa5e7dacce284ed84afb5` ([`orchestrator_plan.json`](orchestrator_plan.json))
- **Cost & Hardware:** **`$0.00`**, **`0.0` RTX 5080 GPU seconds**, `33.34 s` wall (`PrimeIntellect/INTELLECT-4-free` free tier)

## 1. Permanent Distillfall Scoreboard

Wired directly to `eval_suite.runner` receipts via append-only SHA-verified JSONL ([`scoreboard_history.jsonl`](../distillfall-eval-suite-01/scoreboard_history.jsonl)):

- **Markdown:** [`SCOREBOARD.md`](../distillfall-eval-suite-01/SCOREBOARD.md)
- **Air-Gap HTML:** [`scoreboard.html`](../distillfall-eval-suite-01/scoreboard.html) (zero external assets)
- **Seeded rows (`4`):** `noop_control` (`0/58`), `oracle_control` (`58/58`), `intellect4_free_v1` (`55/58`, `94.8%`), `inky_2_mini_free_v1` (`56/58`, `96.6%`).
- **Rerun command (after any checkpoint finishes):**
  ```bash
  python -m eval_suite.scoreboard --ingest <receipt.json> --label <ckpt_name> --lineage <aleph|nanbeige|inky|int4>
  ```

## 2. Three-Plane Micro-PrimeRL Architecture (ART/RULER-Style, DPO-First)

| Plane | Hardware | Runtime / Tool | Status |
| --- | --- | --- | --- |
| **Rollout** | AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` GPU VRAM, `<1` CPU core) | `Dexy's NPU Runners` (`npu_deli.openai_server --mode fast`) | Template wired (`logprobs_qualified: false`) |
| **Judge** | Free remote API (`0 MiB` GPU VRAM, `$0.00` cap) | `micro_rlvj.ruler_judge` (groupwise `[0,1]` + reversed-order swap + `eval_suite.graders` cross-check) | **Live verified** |
| **Trainer** | RTX 5080 (`16 GiB` VRAM) | `vramorama run --vram 6G --owner micro-rlvj-dpo --max-commit 92 --guard-power 60 --restart 3` | **DPO-only** (template; `auto_launched: false`) |

**GRPO-Readiness Gate (fail-closed):** Blocks `grpo` and locks `unlocked_mode = "dpo_from_judged_prefs_only"` until all 4 checks pass: `policy_version_match`, `sampled_token_logprobs_missing` resolved, `tokenizer_eos_match`, and `logprob_kl_sanity_unqualified` resolved (`max |Δ logprob| <= 0.10` vs PyTorch BF16 reference).

## 3. Live Free RULER Swapped-Order Audit (`12` Groups × `2` Orders = `24` Calls)

| Metric | Value |
| --- | ---: |
| Verifier vs judge agreement (parsed) | **`22 / 22 (100.0%)`** |
| Swapped-order consistency (`|fwd - rev| <= 0.35`) | **`22 / 22 (100.0%)`** |
| Judge false accepts / false rejects | **`0 / 0`** |
| Judge parse failures (cleanly fell back to `EXECUTABLE_VERIFIED`) | `1` group (`2` candidates) |
| Tier counts (`24` candidates) | `DUAL_VERIFIER_AND_JUDGE: 22`, `EXECUTABLE_VERIFIED: 2`, `CONFLICT_QUARANTINED: 0` |
| Admitted DPO pairs ([`admitted_dpo_pairs.jsonl`](admitted_dpo_pairs.jsonl)) | **`8`** |
| Quarantined length-ratio bias pairs ([`quarantined_pairs.jsonl`](quarantined_pairs.jsonl)) | **`4`** (`3.52×`, `4.70×`, `5.39×`, `6.69×`) |
| Judge tokens (prompt / completion / total) | `8,306` / `3,316` / **`11,622`** |
| Cost / GPU seconds | **`$0.00` / `0.0 s`** |

## 4. Prior Art & Honest Caveats

- **Prior art alignment:** Borrows groupwise relative judging from OpenPipe ART/RULER, separated rollout/update planes from HF TRL AsyncGRPO & OpenClaw-RL, and independent remote judges alongside executable verifiers from PrimeRL/Verifiers.
- **DPO trainer entrypoint:** `micro_rlvj.dpo_step` inside `orchestrator_plan.json` is a planned target command template; no GPU training job was executed in this CPU-only delivery.
- **Calibration scope:** The live audit used `oracle` vs `noop` candidates across `12` `evsuite01` dev groups to calibrate the judge + quarantine + length-ratio machinery (`4/12` caught by `[0.5, 2.0]` ratio guard!). Next step is feeding live XDNA2 NPU `G=4` student rollouts on fresh train-only roots into `micro_rlvj.ruler_judge` and running the resulting DPO batch under `vramorama run`.
