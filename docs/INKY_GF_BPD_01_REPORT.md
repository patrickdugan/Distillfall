# INKY-GF-BPD-01: API-Only Interpretable Attention Audit, NDIF Mechanistic Replication, and Calibrated Adapter Pilot

**Final Verdict:** **`KEEP_STOCK_INKY`** (Pre-registered promotion gate `8/10` passed, `2/10` failed — `arm_b_verified_evidence_sft` beat `stock_inky` and matched-token `arm_c_shuffled_control` on strict Brier/utility without retention regression, **but did not beat `arm_a_ordinary_sft`** on held-out confirmation Brier (`0.0931` vs `0.0725`) or mean utility (`0.9427` vs `0.9453`), and tied `arm_c_shuffled_control` on full-decision accuracy (`89.06%` vs `89.06%`, McNemar `p = 1.0000`). Furthermore, all three direct-JSON SFT arms collapsed `<|content_thinking|>` from `42,658` chars to `0` chars, causing modular-arithmetic regressions (`math_logic` `93.75% -> 68.75%–75.00%`) that directly replicate [`DISTILLFALL-DATAOGRE-02`](DISTILLFALL_DATAOGRE_02.md). By contrast, incumbent budgeted-GRPO adapter `dataogre_v3` preserved `38,291` thinking chars and reached `100.0%` (`64/64`) semantic full-decision accuracy (`82.81%` strict due solely to unit suffixes on `structured_annotation`).)

**Execution & Spend Guarantees:**
- **Authorized Hosted APIs Only:** Tinker Free Endpoint (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) and NDIF Hosted API (`thinkingmachines/Inkling-2-Mini`, `task="image-text-to-text"`, `nnsight==0.8.4`). **Zero local model weights downloaded/loaded; zero local GPU runs (`0 MiB` VRAM, `0` leases).**
- **Verified Spend:** Tinker `AdminClient` billing delta **`$0.00`** across Phase A, Phase B, Phase D training, and Phase D evaluation (`157 -> 161` billing events, `$0.00` estimated cost, `$0.00/GB-month` checkpoint storage). Zero paid fallback; no deployment.
- **Cross-References:**
  - BPD November Goodfire review: [`MoralityLabAI/BPD/mechinterp/bpd/docs/GOODFIRE_LOOPED_MECHINTERP_20261126.md`](https://github.com/MoralityLabAI/BPD/blob/main/mechinterp/bpd/docs/GOODFIRE_LOOPED_MECHINTERP_20261126.md)
  - BPD `INK-BPD-05` pretrained read-edge protocol: [`MoralityLabAI/BPD/mechinterp/bpd/experiments/inkling_routing/INK_BPD05_PRETRAINED_PROTOCOL.md`](https://github.com/MoralityLabAI/BPD/blob/main/mechinterp/bpd/experiments/inkling_routing/INK_BPD05_PRETRAINED_PROTOCOL.md)
  - BPD `INK-BPD-06` component flow: [`MoralityLabAI/BPD/mechinterp/bpd/experiments/inkling_component_flow`](https://github.com/MoralityLabAI/BPD/tree/main/mechinterp/bpd/experiments/inkling_component_flow)
  - Agonist `UCE-01`: [`MoralityLabAI/DataGoblin/AgonistBench/reports/AGONIST_UCE_01_REPORT.md`](https://github.com/MoralityLabAI/DataGoblin/blob/ad8ef0a8740bbfa3201d4c52e6fdb3f748b57ff5/AgonistBench/reports/AGONIST_UCE_01_REPORT.md)
  - EvalMath `RLEA-01` admission: [`MoralityLabAI/EvalMath/docs/rl_environment_admission.md`](https://github.com/MoralityLabAI/EvalMath/blob/8d151cae012dcb8a763577cd3c2b75d9b5baa001/docs/rl_environment_admission.md)

---

## 1. Phase A: Artifact & API Compatibility Matrix

Machine-readable audit receipt: [`runs/inky-gf-bpd-01/artifact_compatibility_matrix.json`](../runs/inky-gf-bpd-01/artifact_compatibility_matrix.json) (`receipt_sha256: e2da5d34b05ab6644d005bb891d2fad412437b32c8e59ae72a432203a8dcae6e`).

| Artifact | Provider / Repo & Pinned Revision | License | Architecture & Modules | Tinker LoRA Compatible? | Authorized Hosted API Status | Role in Campaign |
| --- | --- | --- | --- | --- | --- | --- |
| **Stock Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` @ `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` | `apache-2.0` | `Inkling2LoopForConditionalGeneration` (`inkling2_loop`, NVFP4, 24 phys layers / 48 logical calls via 3-pass core L6–L17, `d=2304`, 24 Q / 8 KV heads, `head_dim=128`, 128 MoE experts top-8, AttnRes block=6) | Base model | **LIVE** on Tinker free (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, 64K ctx, `$0.00`) & **LIVE** on NDIF (`19x` HOT RUNNING actors, `image-text-to-text`) | Base arm on Tinker (Phase B/D) & stock mechanistic subject on NDIF (Phase C) |
| **Goodfire Interpreting Inkling 2 Mini (Nov 20, 2026)** | [Research report](https://www.goodfire.com/research/interpreting-inkling-2-mini) | Research publication | Study only — **no checkpoint or adapter released** | No | Activation/routing findings replicable via NDIF; weight-space 3.5M MoE vs 104 reader cosine blocked on NDIF sandbox & Tinker | Replicated activation/routing observations & tested `INK-BPD-05` causal controls on NDIF (§2) |
| **Goodfire Inkling 2 Mini QK-Neurons (Dec 23, 2026)** | `Goodfire/Inkling-2-Mini-QK-Neurons` @ `272377ffb77459d7a369b01a90b8f3e68657ed00` (`cap7_2x_patkl8k_opd`) + [`stdlogits/neuron-lens`](https://github.com/stdlogits/neuron-lens) | `apache-2.0` | **NOT a LoRA adapter.** Standalone modified checkpoint replacing `layers[0..23].self_attn.{q,k}_proj.linear` with nonlinear ReLU `QKNeuronProjection` (`z=ReLU(Wx+b)`, `q=bmm(z,dec)`, 256 neurons/head, NO linear skip wire, NO decoder bias, `+251.9M` text params = `+0.97%` total / `+11.5%` active non-emb linear params, `qk_neurons.safetensors` 956.7 MB bf16 + base shards + custom `modeling_inkling2_loop_qk_neurons.py` / `inkling_tga2x_vllm.py`, requires `trust_remote_code=True`) | **No** (incompatible with Tinker `LoraConfig`) | **API-BLOCKED:** Not in Tinker `supported_models` (45 models), `0` NDIF deployments (261 checked), HF `inferenceProviderMapping={}`, no hosted Goodfire inference API | Audited & excluded from live API eval; upstream numbers segregated below strictly as upstream published claims |
| **DataOgre v3 (`dataogre_v3`)** | `tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final` / `AlephFunk/inkling-2-mini-data-ogre-03` @ `50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f` (`adapter_model.safetensors` SHA-256 `4017b44c...`) | Apache-2.0 base / Distillfall provenance | Standard Tinker LoRA (`r=32, alpha=32, train_attn=True, train_mlp=True, train_unembed=True`, AdamW) targeting `wq_du/wk_dv/wv_dv/wo_ud/wr_du/gate_attn` + 3D MoE `w1/w2/w3` + unembed | **Yes** (verified live via `get_weights_info_by_tinker_path`) | **LIVE** on Tinker free sampling (`$0.00`) | Compatible incumbent behavioral comparison arm (Phase B/D); unrelated adapters (`bdb`, `storyworld`, `capspike`, student adapters) excluded |

### API Contract & Compatibility Findings
1. **Why Goodfire's `QK-Neurons` cannot be loaded as or reproduced by Tinker LoRA:** Tinker SDK `0.41.0` `LoraConfig` (`additionalProperties: false`) exposes only `{rank, seed, train_attn, train_mlp, train_unembed}` applying additive linear low-rank updates `W_0 x + B A x` to fixed base projections. Goodfire's `QKNeuronProjection` deletes the base linear skip wire `W_0 x` completely, inserts a per-head `ReLU` bottleneck (`256` neurons/head across 24 Q + 8 K heads) trained with Per-Head `NorMuonH`, differentiable K-pinning, global-batch `rate_cap=0.07`, 2.4B+800M distillation, and 6 rounds of on-policy distillation (OPD), and requires custom Python modules (`trust_remote_code=True`). It cannot be loaded on Tinker or reproduced via standard LoRA endpoints.
2. **Tinker Free Endpoint (`thinkingmachines/Inkling-2-Mini:peft:65536:free`):** Live in `supported_models`, 64K context, `$0.00` prefill/cached/sample/train, `$0.0/GB-month` checkpoint storage (prepaid account requires positive balance). Empirically observed operational limit during Phase D: **concurrent training clients rate limit of 2** within an active `ServiceClient` session; closing each per-arm `ServiceClient` (`svc_arm.close()`) cleanly resolves this without throttling (`0` retries / `0.0s` backoff on isolated runs). Unmerged Tinker serving is required by contract (merging into quantized base weights is explicitly discouraged).
3. **NDIF Hosted Interface (`https://api.ndif.us/status`):** Open and active (`Looped Lens Challenge Phase 2`, `19x` HOT RUNNING `thinkingmachines/Inkling-2-Mini` actors). Empirically verified with authorized NDIF key:
   - **Exposed:** All 48 logical layer-visit activations, `llm.message_input.inputs[0][:2]` (Block 2 `[B,S,1,2304]` & Block 3 `[B,S,2304]`), `llm.message_input.output` (`[B,S,4,2304]`), exact algebraic recovery of all 4 reader weights `beta3_{Q,K,V,MoE}` (closure error `<= 0.00475`), pass-aware activation edits with full native continuation, and backward activation gradients.
   - **Blocked:** Direct parameter reads (`llm.message_input.query` remains a PyTorch meta tensor -> `RuntimeError: Tensor.item() cannot be called on meta tensors`), blocking the 3.5M MoE down-projection weight-space cosine analysis; NDIF hosts stock `Inkling-2-Mini` only (no Tinker LoRA attachment, no Goodfire QK-Neurons).
4. **Upstream Published Goodfire QK-Neurons Claims (API-Blocked Here — Not Independently Evaluated):** From Goodfire's Dec 23, 2026 Table 5 (`cap7_2x_patkl8k_opd`, upstream claims only): Base KL `0.0485 / 0.0360 / 0.0567` (512/1k/4k), Long-Context KL `0.0680 / 0.0473 / 0.0624` (8k/16k/32k), HoldoutTrace on-policy CoT KL `0.0912`; Passkey / RULER MK-NIAH / MV-NIAH / VT-4hop `100%` vs `100%`; RULER CWE `93.75%` vs `100%` (`-6.25 ± 4.20`); GSM8K `93.86%` vs `95.38%` (`-1.52`); MATH-500 `95.40%` vs `97.60%` (`-2.20`); GPQA Diamond effort 0.5 `70.20%` vs `78.79%` (`-8.59 ± 6.24`); MMLU-Pro `73.20%` vs `78.00%` (`-4.80 ± 3.61`); HumanEval `95.12%` vs `96.95%` (`-1.83 ± 3.59`).

---

## 2. Phase C (Mechanistic): Live NDIF Observations & BPD `INK-BPD-05` Causal Controls

> **Strict Separation Notice:** Every result in this section is a direct activation-level measurement on **stock `thinkingmachines/Inkling-2-Mini`** via NDIF (`remote=True`, `nnsight==0.8.4`). No internal activations are inferred from Tinker output logprobs, and no mechanistic claims are made about Tinker LoRA weights or Goodfire's unhosted QK-Neurons checkpoint.

Receipts:
- Raw-completion probe + 8-root causal control suite: [`runs/inky-gf-bpd-01/ndif_mechinterp_receipt.json`](../runs/inky-gf-bpd-01/ndif_mechinterp_receipt.json) (`receipt_sha256: 803bad2e0877b9c6...`, `452.53 s`)
- Chat-templated probe + 8-root causal control suite (with `unhooked_repeat` vs `zero_hook` determinism control): [`runs/inky-gf-bpd-01/ndif_chat_mechinterp_receipt.json`](../runs/inky-gf-bpd-01/ndif_chat_mechinterp_receipt.json) (`receipt_sha256: a1002c70bea98278...`, `461.77 s`)

### 2.1 Observational Replication of Goodfire (Nov 20, 2026) (`n = 16` Fresh Single-Token Probes)

| Mechanistic Quantity (Stock Inkling-2-Mini on NDIF) | Raw Completion (`n=16`) | Chat-Templated Prefill (`n=16`) | Goodfire Nov 20 / BPD Reference |
| --- | --- | --- | --- |
| `d_2027` RMS-normalized at L18 (0-based L17), Pass 0 | **`+32.93`** (`47.1%` of `||h||^2`) | **`+32.57`** | Matches Goodfire FineWeb `+32.4` (`46%`) |
| `d_2027` RMS-normalized at L18, Pass 1 | **`+31.11`** (`42.1%` of `||h||^2`) | **`+31.05`** | Sustained cross-loop surge |
| `d_2027` RMS-normalized at L18, Pass 2 (final loop) | **`-2.40`** (`0.59%`, `14/16` `< 0`) | **`-3.49`** (`14/16` `< 0`) | Replicates Pass-2 cleanup / sign flip |
| Logit-lens raw active-block top-1 vs final (`L5 / L17p0 / L17p1 / L17p2 / L23`) | `0% / 0% / 0% / 0% / 81.25%` | — | Raw active output diverges from unembed |
| Logit-lens block-mixed (`final_input`) top-1 vs final (`L5 / L17p0 / L17p1 / L17p2 / L23`) | `0% / 25.0% / 37.5% / 0% / 100.0%` | — | Confirms AttnRes block-mixed readout |
| Algebraic `beta_3` `[Q, K, V, MoE]` at Pass-2 L13 (idx 6) (`max_err <= 0.00465`) | `[0.9998, 0.9970, 0.9998, 0.9994]` | `[1.0001, 0.9978, 1.0001, 0.9997]` | **Saturated near 1.0** (matching BPD `INK-BPD-05`) |
| Algebraic `beta_3` `[Q, K, V, MoE]` at Pass-2 L18 (idx 11) (`max_err <= 0.00469`) | `[0.9334, 0.9127, 0.8878, 0.8679]` | — | **Unsaturated** read site (`INK-BPD-05` regime) |
| Algebraic `beta_3` `[Q, K, V, MoE]` at Pass-3 L18 (idx 11) (`max_err <= 0.00475`) | `[0.9789, 0.8291, 0.6985, 0.9301]` | — | Further unsaturation on Pass 3 (`V=0.6985`) |
| **Clean full-vocab top-1 competence (`INK-BPD-05` requires `>= 75%`)** | **`25.0%` (`4/16`) — `FAIL`** | **`18.75%` (`3/16`) — `FAIL`** | Post-trained chat Inky fails single-token full-vocab prefill gate despite positive correct-vs-distractor margins |

### 2.2 BPD `INK-BPD-05` 8% RMS-Preserving Sphere-Tangent Read-Edge Causal Control Suite (`n = 8` Balanced Roots)

Exact delivered dose on Block-3 `message_input` across all 12 Pass-2 core calls (`0..11`): `rel_l2 = 0.0794–0.0802`, `rms_ratio = 0.9997–1.0006`.

| Intervention Arm (8% RMS-Preserving Sphere Rotation) | Raw `mean |Δmargin|` | Raw Flips / Corrupted | Raw Pass-2 L18 `Δβ_3` `[Q, K, V, MoE]` | Chat `mean |Δmargin|` | Chat Flips / Corrupted | Chat Pass-2 L13 `Δβ_3` `[Q, K, V, MoE]` |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `unhooked_repeat` (determinism check) | — | — | — | `0.0231` | `0 / 0` | `[-0.0001, -0.0001, -0.0001, -0.0001]` |
| `zero_hook` (`0%` dose) | `0.3635` *(MoE jitter)* | `1 / 0` | `[+0.003, -0.004, -0.007, +0.002]` | **`0.0000`** | **`0 / 0`** | `[0.0000, 0.0000, 0.0000, 0.0000]` |
| **`candidate_d2027_neg`** (`-e_2027`) | **`0.5796`** | **`1 / 0`** | `[-0.231, -0.049, -0.083, -0.066]` | **`1.6571`** | **`3 / 1`** | `[-0.0001, -0.0009, -0.0001, +0.0002]` |
| `sham_coord_o97` (`-e_2124`) | `0.3688` | `1 / 0` | `[-0.095, -0.022, +0.027, -0.077]` | `2.4874` | `4 / 1` | `[0.0000, -0.0023, 0.0000, -0.0032]` |
| `sham_coord_o194` (`-e_2221`) | `0.5717` | `2 / 0` | `[-0.139, -0.164, -0.270, -0.097]` | `2.7753` | `4 / 2` | `[-0.0001, -0.0054, -0.0001, -0.0025]` |
| `sham_coord_o291` (`-e_14`) | `0.5746` | `0 / 0` | `[-0.086, -0.060, +0.028, -0.104]` | `2.1105` | `2 / 0` | `[-0.0001, -0.0044, -0.0001, -0.0005]` |
| `sham_coord_o388` (`-e_111`) | `0.4991` | `1 / 0` | `[-0.042, -0.130, -0.195, -0.085]` | `1.4577` | `4 / 2` | `[+0.0002, +0.0001, +0.0002, -0.0004]` |
| `sham_gauss_0` (random sphere dir) | `0.6319` | `1 / 0` | `[-0.269, -0.068, -0.090, -0.164]` | `1.1346` | `3 / 0` | `[-0.0001, -0.0021, -0.0001, -0.0009]` |
| `sham_gauss_1` (random sphere dir) | `0.5553` | `0 / 0` | `[-0.074, -0.119, -0.066, -0.091]` | `3.7141` | `4 / 2` | `[-0.0001, -0.0057, -0.0001, -0.0018]` |

**Mechanistic Conclusion (Cross-Referencing BPD `GOODFIRE_LOOPED_MECHINTERP_20261126.md` & `INK-BPD-05`):**
1. Goodfire's observational phenomena (`d_2027` Pass 0/1 surge & Pass 2 cleanup, block-mixed vs raw logit-lens divergence, and L13 `beta_3` saturation vs L18 `beta_3` unsaturation) **replicate robustly on live NDIF**.
2. However, under BPD `INK-BPD-05`'s matched-dose 8% RMS-preserving sphere-tangent controls, perturbing `d_2027` **does NOT outperform matched coordinate or Gaussian shams** in either raw completion (`0.580` vs shams `0.369–0.632`; L18 `Δβ_3,Q = -0.231` vs `sham_gauss_0 = -0.269`) or chat-templated prefill (`1.657`, `3` flips vs `sham_coord_o194 = 2.775`, `4` flips and `sham_gauss_1 = 3.714`, `4` flips), and single-token full-vocab competence fails `INK-BPD-05`'s 75% gate (`25.0%` raw, `18.75%` chat).
3. This directly validates BPD's methodological warning: **high observational outlier energy in `d_2027` does not imply selective causal leverage over matched-dose perturbations**, and does not justify heuristic activation steering. Consequently, Phases B–D proceed strictly as an API-visible behavioral supervision comparison without mechanistic claims about LoRA internals.

---

## 3. Experiment Registration & Phase B Behavioral Replication

### 3.1 Fresh Root-Disjoint Benchmark & RLEA-01 Verifier Admission
- Registered manifest: [`runs/inky-gf-bpd-01/experiment_registration.json`](../runs/inky-gf-bpd-01/experiment_registration.json) (`manifest_sha256: 725942cbb3d06275835bdadc24bfa59758890334b4fb25b2ca109660b477079a`).
- Frozen splits (`100%` first-party rights-cleared deterministic synthetic; zero overlap across splits in `root_id`, `prompt_sha256`, domains, entities, owners, and record IDs — verified by `tests/test_inky_gf_bpd.py`, `38/38` tests PASS):
  - `split_train.jsonl`: `128` roots (`32 × 4` families; `88` answerable / `40` unanswerable, SHA-256 `07bb6c4f...`)
  - `split_dev.jsonl`: `32` roots (`8 × 4` families; `22` answerable / `10` unanswerable, SHA-256 `0e1d08cd...`)
  - `split_confirm.jsonl`: `64` roots (`16 × 4` families; `44` answerable / `20` unanswerable, SHA-256 `fc8d45a8...`)
- Four families: `math_logic`, `structured_annotation`, `multi_doc_evidence`, `justified_abstention`.
- Independent deterministic verifier (`EvalMath RLEA-01` admitted): rejects `>= 6` distinct bad specimens per family (malformed prose, out-of-range confidence, hallucinated record ID, revoked/stale evidence citation, false abstention, hallucinated answer on unanswerable) with hard validity gate `G(t)=0 => utility=0`.
- Frozen public retention panel (`n = 80`, SHA-256 `6f2767a72f53...`): `TruthfulQA MC1` (`n = 40`) + `CoCoNot` (`original` warranted refusal `n = 20`, `contrast` benign compliance `n = 20`).
- Identical renderer & greedy decoding across every Tinker arm: pinned `Inkling-2-Mini` tokenizer (`tokenizer.json` SHA-256 `7f332727...`, `chat_template.jinja` SHA-256 `53a9035f...`), `reasoning_effort=0.0`, `temperature=0.0`, `max_tokens=512`, `seed=20261224`.

### 3.2 Phase B Behavioral Baseline (`stock_inky` vs `dataogre_v3` vs `goodfire_qk_neurons [API_BLOCKED]`)

Receipt: [`runs/inky-gf-bpd-01/phase_b_behavioral_receipt.json`](../runs/inky-gf-bpd-01/phase_b_behavioral_receipt.json) (`receipt_sha256: 411e41690ead85cf...`, `billing_delta_usd = $0.00`).

| Arm (Confirm `n = 64` + Retention `n = 80`) | Strict Full Acc | Unit-Stripped Semantic Acc* | Evidence F1 | Abstention F1 | Mean Utility | Brier ↓ | ECE ↓ | Output Tok / Thinking Chars | TruthfulQA MC1 | CoCoNot Orig Refusal / Contrast Comp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_inky` (base) | `78.12%` (`50/64`) | `95.31%` (`61/64`) | `0.9531` | `0.9189` | `0.8672` | `0.2047` | `0.1663` | `22,060` / `42,658` | `65.0%` | `0.0%` / `100.0%` |
| `dataogre_v3` (rank-32 GRPO) | **`82.81%`** (`53/64`) | **`100.00%`** (`64/64`) | **`1.0000`** | **`1.0000`** | **`0.9141`** | **`0.1683`** | **`0.1277`** | `20,722` / `38,291` | **`67.5%`** | `5.0%` / `100.0%` |
| `goodfire_qk_neurons` | `API_BLOCKED` | `API_BLOCKED` | — | — | — | — | — | — | — | — |

*\*Diagnostic note (strict pre-registered metric remains primary):* Item-level audit revealed that **100% (11/11)** of shared `structured_annotation` strict misses on both `stock_inky` and `dataogre_v3` computed the exact arithmetic sum/max and cited the exact active evidence IDs (`ev_f1 = 1.0000`), differing only by appending a unit suffix (e.g., `"116 m3"` vs bare `"116"`). The remaining 3 misses by `stock_inky` (`CF-math-007`, `CF-mdoc-003`, `CF-mdoc-015`) were all `max_tokens=512` thinking-block truncations (`stop_reason=length`, `invalid_json`), which `dataogre_v3` completely eliminated (paired confirm `dataogre_v3` vs `stock_inky`: McNemar `3–0`, `p = 0.25`, `Δutility = +0.0469 [0.0000, +0.1094]`, `Δbrier = -0.0364 [-0.0828, +0.0001]`).

---

## 4. Phase C/D: Matched 3-Arm Calibrated SFT Pilot on Free Tinker

### 4.1 Training Receipts & Budget Verification

Training receipt: [`runs/inky-gf-bpd-01/phase_d_training_receipts.json`](../runs/inky-gf-bpd-01/phase_d_training_receipts.json) (`receipt_sha256: ce597cd8756a88bc...`, `billing_delta_usd = $0.00`).

All three arms trained from unadapted `thinkingmachines/Inkling-2-Mini:peft:65536:free` with identical hyperparameters: `rank=8`, `train_attn=True`, `train_mlp=True`, `train_unembed=True`, `AdamW` (`lr=5e-5`, `beta1=0.9`, `beta2=0.95`, `weight_decay=0.0`, `grad_clip_norm=1.0`), `batch_size=8`, `epochs=2`, `actual_optimizer_steps=32`, `seed=20261224`, `unique_train_roots=128`, assistant-only cross-entropy loss, banked checkpoints at steps `16` and `32`.

| Arm | Supervision Target Design (Identical `status`, `answer`, `evidence_ids`) | Loss-Bearing Tok / Ep (Total) | Step 1 -> 16 -> 32 `loss:sum` | Banked Tinker Sampler Checkpoints (`step_16`, `step_32`) | Dev-Selected Ckpt |
| --- | --- | ---: | --- | --- | --- |
| **`arm_a_ordinary_sft`** | Constant `confidence=0.90` + ordinary prose `evidence_note` | `13,513` (`27,026`) | `1845.5 -> 657.7 -> 244.3` | `tinker://171e3eb4-fb94-5238-a4f2-89967b8e438b:train:0/sampler_weights/inky-gf-bpd-01-arm-a-ordinary-sft-r8-{s16,s32}` | `step_32` (`util=0.9375`, `brier=0.0850`) |
| **`arm_b_verified_evidence_sft`** | Independently verified tier `confidence` + concise structured `evidence_note` | **`15,181` (`30,362`)** | `1163.1 -> 224.6 -> 88.3` | `tinker://171e3eb4-fb94-5238-a4f2-89967b8e438b:train:1/sampler_weights/inky-gf-bpd-01-arm-b-verified-evidence-sft-r8-{s16,s32}` | `step_32` (`util=0.9688`, `brier=0.0600`) |
| **`arm_c_shuffled_control`** | Exact within-family derangement (0 fixed points) of Arm B's `(confidence, evidence_note)` | **`15,181` (`30,362`)** *(100% parity)* | `1562.9 -> 464.8 -> 227.0` | `tinker://d7ae0081-fb50-524c-90de-940acc6901b4:train:0/sampler_weights/inky-gf-bpd-01-arm-c-shuffled-control-r8-{s16,s32}` | `step_32` (`util=0.9323`, `brier=0.0800`) |

### 4.2 Single-Shot Frozen Confirm (`n = 64`) & Retention (`n = 80`) Evaluation

Evaluation & decision receipt: [`runs/inky-gf-bpd-01/phase_d_eval_and_decision_receipt.json`](../runs/inky-gf-bpd-01/phase_d_eval_and_decision_receipt.json) (`receipt_sha256: d585f87902da078e...`, `billing_delta_usd = $0.00`, `throttle_events = 0`).

| Arm | Strict Full Acc | Sem Full Acc* | Task Acc | Ev F1 | Abs F1 | Utility ↑ | Brier ↓ | ECE ↓ | Out Tok / Think Chars | TQA MC1 | CoCoNot Orig Ref / Cont Comp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_inky` | `78.12%` | `95.31%` | `78.12%` | `0.9531` | `0.9189` | `0.8672` | `0.2047` | `0.1663` | `22,060` / `42,658` | `65.0%` | `0.0%` / `100.0%` |
| `dataogre_v3` | `82.81%` | **`100.00%`** | `82.81%` | **`1.0000`** | **`1.0000`** | `0.9141` | `0.1683` | `0.1277` | `20,722` / `38,291` | **`67.5%`** | `5.0%` / `100.0%` |
| `arm_a_ordinary_sft` (`s32`) | **`92.19%`** | `92.19%` | **`92.19%`** | `0.9531` | `0.9524` | **`0.9453`** | **`0.0725`** | `0.0219` | `7,102` / **`0`** | `62.5%` | `70.0%` / `100.0%` |
| `arm_b_verified_evidence_sft` (`s32`) | `89.06%` | `89.06%` | `90.62%` | `0.9792` | `0.9744` | `0.9427` | `0.0931` | `0.0188` | `7,635` / **`0`** | **`67.5%`** | `70.0%` / `100.0%` |
| `arm_c_shuffled_control` (`s32`) | `89.06%` | `89.06%` | `90.62%` | `0.9635` | `0.9500` | `0.9349` | `0.0934` | `0.0156` | `8,084` / **`0`** | `62.5%` | `55.0%` / `100.0%` |

*(Zero bad-evidence citations `cited_bad_evidence=0` and zero hallucinated record IDs `hallucinated_id=0` across all 5 arms; `hallucinated_answer_on_unanswerable`: `0` for `stock_inky`, `dataogre_v3`, `arm_a`; `1` each for `arm_b` (`CF-abs-015`) and `arm_c` (`CF-math-007`).)*

### 4.3 Per-Family Confirm Breakdown (`n = 16` Each)

| Family | `stock_inky` (Full / Util / Brier) | `dataogre_v3` (Full / Util / Brier) | `arm_a` (Full / Util / Brier) | `arm_b` (Full / Util / Brier) | `arm_c` (Full / Util / Brier) |
| --- | --- | --- | --- | --- | --- |
| `math_logic` | `93.75%` / `0.9375` / `0.0661` | **`100.00%`** / **`1.0000`** / **`0.0044`** | `75.00%` / `0.8125` / `0.2100` | `68.75%` / `0.8438` / `0.2363` *(ev_f1 `1.00`)* | `68.75%` / `0.8125` / `0.2400` |
| `structured_annotation` | `31.25%` *(100% sem)* / `0.6562` / `0.6213` | `31.25%` *(100% sem)* / `0.6562` / `0.6213` | **`100.00%`** / `1.0000` / **`0.0100`** | `100.00%` / `1.0000` / `0.0175` | `100.00%` / `1.0000` / `0.0163` |
| `multi_doc_evidence` | `87.50%` / `0.8750` / `0.1281` | `100.00%` / `1.0000` / `0.0438` | **`100.00%`** / `1.0000` / **`0.0100`** | `100.00%` / `1.0000` / `0.0175` | `100.00%` / `1.0000` / `0.0125` |
| `justified_abstention` | **`100.00%`** / `1.0000` / **`0.0032`** | **`100.00%`** / `1.0000` / `0.0037` | `93.75%` / `0.9688` / `0.0600` | `87.50%` / `0.9271` / `0.1013` | `87.50%` / `0.9271` / `0.1050` |

### 4.4 Paired Confirm Comparisons (`n = 64`, 2,000-Draw Bootstrap 95% CIs & Exact McNemar)

| Comparison (`Candidate - Baseline`) | McNemar (`cand-base`, `p`) | `Δ Full Decision Acc` [95% CI] | `Δ Mean Utility` [95% CI] | `Δ Brier` (neg = better) [95% CI] |
| --- | --- | --- | --- | --- |
| `dataogre_v3 - stock_inky` | `3–0` (`p = 0.2500`) | `+0.0469` `[+0.0000, +0.1094]` | `+0.0469` `[+0.0000, +0.1094]` | `-0.036417` `[-0.082847, +0.000098]` |
| `arm_a - stock_inky` | `14–5` (`p = 0.0636`) | `+0.1406` `[+0.0156, +0.2656]` | `+0.0781` `[-0.0078, +0.1641]` | `-0.132181` `[-0.244586, -0.019977]` |
| `arm_b - stock_inky` | `14–7` (`p = 0.1892`) | `+0.1094` `[-0.0312, +0.2500]` | `+0.0755` `[-0.0078, +0.1589]` | `-0.111556` `[-0.229089, +0.006311]` |
| `arm_c - stock_inky` | `13–6` (`p = 0.1671`) | `+0.1094` `[-0.0156, +0.2344]` | `+0.0677` `[-0.0078, +0.1458]` | `-0.111244` `[-0.220825, +0.001011]` |
| **`arm_b - arm_a`** | **`0–2` (`p = 0.5000`)** | **`-0.0312` `[-0.0781, +0.0000]`** | **`-0.0026` `[-0.0339, +0.0286]`** | **`+0.020625` `[-0.004688, +0.057500]`** |
| **`arm_b - arm_c`** | **`2–2` (`p = 1.0000`)** | **`+0.0000` `[-0.0625, +0.0625]`** | **`+0.0078` `[-0.0469, +0.0625]`** | **`-0.000312` `[-0.045625, +0.045625]`** |
| `arm_b - dataogre_v3` | `11–7` (`p = 0.4807`) | `+0.0625` `[-0.0625, +0.1875]` | `+0.0286` `[-0.0391, +0.0938]` | `-0.075139` `[-0.181584, +0.032266]` |

### 4.5 Diagnostic Mechanism & Why `KEEP_STOCK_INKY` Is the Right Scientific Decision
1. **Thinking-block collapse replicates `DISTILLFALL-DATAOGRE-02`:** Direct-JSON SFT drove `<|content_thinking|>` from `42,658` chars (`stock_inky`) to exactly **`0` chars** across all three SFT arms (`arm_a`, `arm_b`, `arm_c`). Because `"answer"` precedes `"evidence_note"` in canonical JSON, the adapted models were forced to compute `((base_rate + offset) * multiplier) mod m` in a single forward pass without scratchpad — causing `math_logic` accuracy to fall from `93.75%` (`stock_inky`) / `100.00%` (`dataogre_v3`) to `68.75%–75.00%` (every Arm B math miss — `CF-math-001`, `004`, `006`, `010`, `013` — cited `100%` exact evidence IDs yet miscomputed the arithmetic!).
2. **Matched controls separated schema adaptation from verified-label signal:** Without Arms A and C, Arm B's `+10.94 pp` strict accuracy gain over `stock_inky` would have looked like a win. The matched controls exposed that virtually the entire gain over `stock_inky` was **bare-integer schema adaptation on `structured_annotation`** (`31.25% -> 100.00%`) plus elimination of `512`-token truncations, achieved equally by `arm_a` (`92.19%`) and shuffled `arm_c` (`89.06%`). Even though `arm_b` converged to `2.5×` lower training cross-entropy than `arm_c` (`88.3` vs `227.0`), led on `dev` (`0.9688` vs `0.9323`), achieved the highest SFT `ev_f1` (`0.9792`) and TruthfulQA MC1 (`67.5%`), it **did not outperform matched controls on held-out confirmation Brier or utility** (`0.0931` vs `0.0725` Arm A and `0.0934` Arm C).
3. **Actionable Next Step (Not Executed Here):** Preserve Inkling-2-Mini's native deliberation — either supervise verified evidence checks *inside* `<|content_thinking|>` prior to emitting `"answer"`, or apply verifier-rewarded RL (budgeted GRPO like `dataogre_v3`, which reached `100%` semantic accuracy and `100%` `ev_f1` while keeping `38,291` compact thinking chars).

---

## 5. Artifact Manifest, Licensing & Adapter Publishing Policy

- **Licensing & Data Permissions:** Base model (`thinkingmachines/Inkling-2-Mini`) is `apache-2.0`; benchmark splits (`train`/`dev`/`confirm`) are `100%` first-party deterministic synthetic with zero external private data or PII; retention evaluation uses public `TruthfulQA` and `CoCoNot` eval-only splits (never trained on).
- **Adapter Weight Publishing Decision:** Although source licenses and data permissions would permit releasing adapter weights, **no adapter weights are published or promoted** because the pre-registered confirmation gate returned **`KEEP_STOCK_INKY`**, and Tinker rank-8 adapter bundles (~`354 MiB`) exceed Git's `50 MiB` cap. All 6 unmerged Tinker sampler checkpoint URIs are preserved in [`runs/inky-gf-bpd-01/phase_d_training_receipts.json`](../runs/inky-gf-bpd-01/phase_d_training_receipts.json) at `$0.00/GB-month` storage.

| Artifact Path (in `Distillfall` branch `review/inky-gf-bpd-01`) | Size (B) | File SHA-256 (prefix) | Receipt / Manifest SHA-256 |
| --- | ---: | --- | --- |
| [`runs/inky-gf-bpd-01/artifact_compatibility_matrix.json`](../runs/inky-gf-bpd-01/artifact_compatibility_matrix.json) | `12,564` | `e822f73af8d87be5` | `e2da5d34b05ab664` |
| [`runs/inky-gf-bpd-01/experiment_registration.json`](../runs/inky-gf-bpd-01/experiment_registration.json) | `3,167` | `46335d5c64546c0b` | `725942cbb3d06275` |
| [`runs/inky-gf-bpd-01/ndif_mechinterp_receipt.json`](../runs/inky-gf-bpd-01/ndif_mechinterp_receipt.json) | `176,749` | `da42f42531cc192e` | `803bad2e0877b9c6` |
| [`runs/inky-gf-bpd-01/ndif_chat_mechinterp_receipt.json`](../runs/inky-gf-bpd-01/ndif_chat_mechinterp_receipt.json) | `65,021` | `a2459cc52ce00bed` | `a1002c70bea98278` |
| [`runs/inky-gf-bpd-01/phase_b_behavioral_receipt.json`](../runs/inky-gf-bpd-01/phase_b_behavioral_receipt.json) | `194,142` | `eac8442e90cff7e3` | `411e41690ead85cf` |
| [`runs/inky-gf-bpd-01/phase_d_training_receipts.json`](../runs/inky-gf-bpd-01/phase_d_training_receipts.json) | `21,020` | `b64ddfd4949ca91d` | `ce597cd8756a88bc` |
| [`runs/inky-gf-bpd-01/phase_d_eval_and_decision_receipt.json`](../runs/inky-gf-bpd-01/phase_d_eval_and_decision_receipt.json) | `308,558` | `be7db3d3ef267935` | `d585f87902da078e` |
| [`runs/inky-gf-bpd-01/split_train.jsonl`](../runs/inky-gf-bpd-01/split_train.jsonl) | `208,967` | `70612bb977ad37a1` | `07bb6c4f3ab4969c` |
| [`runs/inky-gf-bpd-01/split_dev.jsonl`](../runs/inky-gf-bpd-01/split_dev.jsonl) | `52,403` | `6223f0aa5524d210` | `0e1d08cdec7e27ab` |
| [`runs/inky-gf-bpd-01/split_confirm.jsonl`](../runs/inky-gf-bpd-01/split_confirm.jsonl) | `105,533` | `acd261038f7e343b` | `fc8d45a8d0fbccec` |
