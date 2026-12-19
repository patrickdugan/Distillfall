# DISTILLFALL-DATAOGRE-02: Free Tinker Rank-8 DataOgre Pilot Report

**Verdict:** `NEGATIVE_RESULT_AUDIT_GATE_HOLD` — On the cleared 120-root Pocket Goblin routing batch, one preregistered pass of rank-8 assistant-only SFT on `thinkingmachines/Inkling-2-Mini:peft:65536:free` reduced held-out `dev` teacher-forced next-decision nats by **`-1.6676` nats/tok** (`2.1040 -> 0.4364`, improved on `48/48` roots), **yet degraded generated routing/abstention behavior** (`wrong_route_rate` `0.0000 -> 0.1667` native, `0.0000 -> 0.1042` at matched coverage `40/48`; `exact_evidence` `1.0000 -> 0.8750` at matched coverage; McNemar exact `p = 0.0078`). Because the preregistered dev gate failed, the **24 `random_audit` roots remained untouched**, and no downstream DataGoblin distillation run was initiated.

This is a direct empirical confirmation of [`docs/TEACHER_CASCADE.md`](TEACHER_CASCADE.md) §4: **lower held-out next-decision nats is not sufficient when answer-only SFT collapses deliberation and class-imbalanced routing destroys abstention.**

## 1. CPU Scorer Fixes & Verification

Updated [`eval_decision.py`](../eval_decision.py) and [`tests/test_eval_decision.py`](../tests/test_eval_decision.py) prior to running any Tinker calls:

- `evaluate_at_coverage()` ranks **only valid `route` predictions** when matching route counts; abstentions (regardless of confidence) and malformed outputs cannot consume a routing slot.
- `score_predictions()` rejects duplicate `root_id`s in gold or predictions and rejects unexpected `root_id`s in predictions.
- Missing nats scores are never silently dropped (`nats_complete: false`, `held_out_next_decision_nats: null`); paired nats deltas require `nats_complete == true` and identical gold `target_token_ids` + `target_mask` (`target_tokens_sha256`) on every eval root.
- Added paired bootstrap 95% CIs, exact two-sided McNemar/sign tests, and per-family / per-task-family breakdowns.
- Full unit test suite: `python -m unittest discover -s tests -v` -> **24/24 PASS** (`2.149s`).

## 2. Staged Batch Integrity & Tinker Clearance

- Reused the privately staged Pocket Goblin batch from [`runs/distillfall-dataogre-01/staging_receipt.json`](../runs/distillfall-dataogre-01/staging_receipt.json): all **10/10** SHA-256 digests verified locally before sending any tokens.
- Verified strict family/root disjointness and exact supervised token counts with the pinned `thinkingmachines/Inkling-2-Mini` tokenizer (`tokenizer.json` SHA-256 `7f332727...`, `trust_remote_code=False`, `reasoning_effort=0.0`, shared schema `SYSTEM_PROMPT` SHA-256 `8653dbb0...`):
  - **Train:** `120` roots (`5` domains: `financial_ledger`, `game_state_archive`, `inventory_register`, `sensor_archive`, `simulation_log`; `100` `route` / `20` `abstain`), **`7,706`** accepted supervised assistant mask tokens (`104,638` total tokens including shared system prompt).
  - **Dev:** `48` roots (`2` unseen domains: `experiment_registry`, `proof_benchmark_registry`; `40` `route` / `8` `abstain`), **`3,102`** supervised assistant mask tokens.
  - **Random Audit:** `24` roots (`1` unseen domain: `lab_notebook`; `20` `route` / `4` `abstain`), **`1,532`** supervised assistant mask tokens — **untouched (`audit_executed: false`)**.
- **External Tinker Free-Tier Clearance:** Source shards live in the public GitHub repository `MoralityLabAI/HybridTRMLDT @ 49aaf4d06fee5a56248287d2a377bc7897c50789` (verified via anonymous `git ls-remote`). Content is 100% first-party deterministic synthetic Pocket Goblin fixture v2 records with zero PII, zero confidential material, zero secrets, and **zero Fable sources**.

## 3. Synthetic Capability Check & Preregistered Training Pass

Machine-readable receipt: [`runs/distillfall-dataogre-02/pilot_receipt.json`](../runs/distillfall-dataogre-02/pilot_receipt.json).

- **Endpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` exclusively (no paid fallback, no local GPU lease).
- **Synthetic capability check (`24.387 s`):**
  - Fresh `rank=8` `TrainingClient` (`af0fad2e-7179-5fb2-a646-6d9c63dee979:train:0`, `AdamW`).
  - Zero-update `tc.forward` gold NLL (`45.128627` nats over `40` tokens) matched `SamplingClient(base_model=FREE_MODEL).compute_logprobs` (`45.128627` nats) to **`0.000000`** absolute difference.
  - Synthetic greedy sample succeeded (`160` tokens).
- **Preregistered 1-pass training (`81.243 s`):**
  - Started from unadapted post-trained `Inkling-2-Mini` (not an old DataOgre merge).
  - `rank=8`, `lora_alpha=32`, `target_modules="all-linear"` (`434` F32 LoRA A/B tensors including `144` 3D MoE tensors).
  - `optimizer=AdamW` (`lr=1e-4`, `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.0`, `grad_clip_norm=1.0`), `seed=20261219`, `epochs=1`, `minibatch_size=12`, **`10` update steps**.
  - Assistant-token-only cross-entropy over `7,706` supervised tokens (`104,638` total tokens; `1,287.97` total tok/s, `94.85` supervised tok/s).
  - Step mean nats decreased monotonically from `2.1195` (step 1) to `0.4481` (step 10).
- **Unmerged Checkpoints (Kept Outside Git):**
  - Tinker sampler URI (smoke-verified: `41` tokens, `valid_json=True`): `tinker://af0fad2e-7179-5fb2-a646-6d9c63dee979:train:0/sampler_weights/distillfall-dataogre-02-r8-ep1`
  - Tinker external PEFT export URI: `tinker://af0fad2e-7179-5fb2-a646-6d9c63dee979:train:0/external_weights/distillfall-dataogre-02-r8-ep1-peft`
  - Bundle size: **`371,174,629` B (`353.98 MiB`, exceeds 50 MiB Git cap)** — not committed to Git.
    - `adapter_model.safetensors`: `371,173,696` B, SHA-256 `077b095148f408d87ebae02d83ed8030fd526ec2135cd5bb2f47a2d3922db2ee`
    - `adapter_config.json`: `933` B, SHA-256 `93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d` (`base_model_name_or_path: null`)

## 4. Paired Dev Evaluation (`n = 48` Roots, `3,102` Supervised Tokens)

Identical prompt rendering (`reasoning_effort=0.0`), identical gold target token IDs & masks on all `48/48` roots (`paired_nats.eligible = true`), and identical greedy decoding (`temperature=0.0`, `max_tokens=1024`, `seed=20261219`).

### Aggregate Headline Comparison

| Metric | Frozen `Inkling-2-Mini` | Adapted `r=8` LoRA | Paired Delta (LoRA − Frozen) | Uncertainty / Notes |
| --- | ---: | ---: | ---: | --- |
| Teacher-forced next-decision nats | `2.104035` | **`0.436423`** | **`-1.667612`** | 95% CI `[-1.7167, -1.6164]`, `48/48` improved (`p = 0.0`) |
| Native exact decision rate | `1.0000` (`48/48`) | `0.8333` (`40/48`) | `-0.1667` | 95% CI `[-0.2708, -0.0625]`, McNemar `p = 0.0078` (`8` vs `0`) |
| Native exact evidence recovery | `1.0000` (`40/40`) | `1.0000` (`40/40`) | `0.0000` | Routeable roots preserved |
| Native wrong-route rate | `0.0000` (`0/48`) | `0.1667` (`8/48`) | `+0.1667` | 95% CI `[+0.0625, +0.2917]`, McNemar `p = 0.0078` |
| Native abstention F1 (`n=8` gold) | `1.0000` (`8/8`) | `0.0000` (`0/8`) | `-1.0000` | Routed on all 8 `conflict`/`missing` roots |
| Format error rate | `0.0000` (`0/48`) | `0.0000` (`0/48`) | `0.0000` | `48/48` valid JSON on both arms |
| **Matched-coverage routed count** | **`40/48`** | **`40/48`** | `0` | Top-40 valid routes ranked by mean sequence logprob |
| **Matched-coverage exact evidence** | **`1.0000`** (`40/40`) | `0.8750` (`35/40`) | **`-0.1250`** | Gate FAIL (`< 0.0`) |
| **Matched-coverage wrong-route** | **`0.0000`** (`0/48`) | `0.1042` (`5/48`) | **`+0.1042`** | Gate FAIL (`> 0.0`) |
| **Matched-coverage abstention F1** | **`1.0000`** | `0.3750` | **`-0.6250`** | Only 3/8 false routes ranked in bottom 8 |
| Mean output tokens / thinking chars | `390.19` / `1,046.85` | `55.83` / **`0.0`** | `-334.36` / `-1,046.85` | **Thinking completely collapsed** |
| Sample throughput (wall / out TPS) | `46.69 s` / `401.17` | `35.75 s` / `74.97` | — | `7.0×` fewer output tokens |
| Logprobs throughput (wall / total TPS) | `33.34 s` / `1,271.86` | `78.25 s` / `541.91` | — | `42,406` prompt+target tokens |

### Per-Family Breakdown (Held-Out Dev Projects)

| Project Family | `n` | Frozen Nats | LoRA Nats | Paired Δ Nats | Matched Frozen Exact Ev / Wrong Rt | Matched LoRA Exact Ev / Wrong Rt |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `experiment_registry` | 24 | `2.1074` | `0.4264` | `-1.6810` | `1.0000` / `0.0000` (`20/24` routed) | `0.8500` / `0.1250` (`20/24` routed) |
| `proof_benchmark_registry` | 24 | `2.1007` | `0.4464` | `-1.6543` | `1.0000` / `0.0000` (`20/24` routed) | `0.9000` / `0.0833` (`20/24` routed) |

Per-task-family results show `100%` exact evidence recovery on all 10 routeable task families (`difference`, `lookup`, `maximum`, `minimum`, `product`, `revoked`, `stale`, `sum`, `units`, `unknown`; LoRA nats `0.31–0.47`) paired with `0/4` abstention on `conflict` (LoRA nats `0.797`, `wrong_route=1.0`) and `0/4` abstention on `missing` (LoRA nats `0.782`, `wrong_route=1.0`).

## 5. Diagnostic Mechanism & Next-Iteration Guidance

1. **Answer-only SFT collapsed Inkling-2-Mini's reasoning block (`1,046.85` -> `0.0` thinking chars):** Frozen Inkling-2-Mini used ~`1,047` chars of `<|content_thinking|>` even at `reasoning_effort=0.0` and achieved `48/48` (`100%`) exact decisions. Supervising direct `<|content_text|>` JSON with zero thinking suppressed deliberation completely, preserving record filtering (`40/40`) while destroying exhaustive absence/conflict verification (`0/8`).
2. **`5:1` Route/Abstain Class Imbalance (`100` vs `20` in train):** Amplified the direct-answer bias toward routing on every dev root (`48/48` routed).
3. **Ceiling Note on Current Dev Split:** Frozen Inkling-2-Mini is already at `48/48` (`100%`) behavioral accuracy on the Pocket Goblin fixture v2 dev split; future DataOgre pilots should (a) preserve verified thinking or use verifier-rewarded RL (GRPO) rather than answer-only SFT, (b) balance `route`/`abstain` supervision (`1:1`), and (c) target harder multi-hop / conflicting-receipt routing tasks where frozen Inkling-2-Mini is below ceiling.

## 6. Audit Gate, Throttling, Wall Time & Verified Spend

- **Random-audit gate (`24` roots):** **`FAILED -> NOT EXECUTED`** (`audit_executed: false`; `24` `lab_notebook` roots remain clean and untouched).
- **Throttling:** `0` retry/429 events, `0.0 s` backoff.
- **Total pilot wall time:** `380.893 s` (`6m 21s`), local GPU used: `false` (`0 MiB` VRAM, `0` leases).
- **Verified spend (`AdminClient` preflight & postflight):**
  - Preflight (`[2026-12-18, 2026-12-20)`): `51` billing events, **`$0.00`**, storage rate `$0.00/GB-month`, monthly storage `$0.00`.
  - Postflight (`[2026-12-18, 2026-12-20)`): `53` billing events, **`$0.00`** (`delta = $0.00`), storage rate `$0.00/GB-month`, monthly storage `$0.00` -> **`verified_zero_spend: true`**.
