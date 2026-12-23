# UCE-DISTILLFALL-01: Evaluating Universal Concept Encoders for Distillfall & MyLittlePreTrain

**Verdict (short):** **Conditionally useful as an optional, continuous-score, non-certifying indexing & domain-discovery layer — NOT a drop-in zero-shot tagger, NOT a verifier, NOT a replacement for stratified sampling, and NOT "10,000× faster" on CPU.** Keep `klpeng/uce-gemma` strictly optional and sidecar-based before scaling it.

- **Date:** 2026-12-23
- **Branch:** `review/uce-annotation-01` (branched from `origin/main`, no merge, zero paid compute)
- **Pinned UCE Release:** `klpeng/uce-gemma@250b1e7efac4fc1ff47532fa998bb753738daa73` (Apache-2.0, 28/28 `SHA256SUMS` verified)
- **Pinned Shard Index:** `MoralityLabAI/DataGoblin@156066e34861d3498c70b85f87aa24d976885073` (`papers/pretraining/data/shard_gain_index.json`, SHA-256 recorded in [`manifests/shard_gain_index_pin.json`](manifests/shard_gain_index_pin.json))
- **Hardware:** AMD Ryzen AI 9 365 (10 physical / 20 logical cores, AVX-512, 47.1 GB RAM); CPU-only (`0 MiB` GPU VRAM; local RTX 5080 Laptop GPU had an active holder plus 5 queued `vramorama` leases, left undisturbed).

---

## 1. Release Pin, Architecture & Verification of Efficiency Claims

### 1.1 Exact Pinned Specifications ([`manifests/uce_release_pin.json`](manifests/uce_release_pin.json))

| Property | Measured / Verified Value |
|---|---|
| Release & commit | `klpeng/uce-gemma` @ `250b1e7efac4fc1ff47532fa998bb753738daa73` (`lastModified: 2026-12-21T15:37:16Z`) |
| License | **Apache-2.0** (runtime, concept head, dictionary, bundled `google/embeddinggemma-2` rev `914f7f89142e33e77833254d9c9b90c3cef7303b`) |
| Text embedder | `EmbeddingGemma2TextModel`: 24 layers (5:1 sliding:full attention, window 512), hidden 512, output 768, vocab 262,144 — **271,002,648 BF16 params** (`542,050,256 B`, 413 tensors) |
| Concept head | Single affine linear layer `768 -> 62,311` (`top_k=128`) — **47,917,159 F32 params** (`191,668,820 B`, 2 tensors) |
| Total model size | **318,919,807 params** (~318.9M), `807,117,148 B` (807.1 MB) total package |
| Concept vocabulary | **62,311** retained (37,463 `semantic` `[0,37463)`, 20,884 `lexical` `[37463,58347)`, 3,964 `language_structure` `[58347,62311)`); filtered from 80,513 labeled units of a 131,072-wide Gemini SAE at F1 >= 0.70 (mean `0.8893`, median `0.9091`, excluding orig ID 34355 / feature 55853) |
| Binary threshold | `sigmoid > 0.92278` (**leakage caveat:** `MODEL_CARD.md` §4.4 notes the threshold was tuned on aggregate counts from the 3M *test* split; our study calibrates strictly on a separate `cal` split) |
| Input limits | Prompt `"title: none | text: "` + text, **max 8,192 tokens**; raises `ValueError` above limit (explicit chunking required); mean pooling incl. prompt; placeholder IDs `[258880, 258884, 258881]` masked to PAD |
| Score semantics | Uncalibrated weighted-BCE sigmoid (`w_j = clip(sqrt((N-n_j)/n_j), 1, 100)`) |
| Parity check | **5/5 Jaccard = `1.0000`** vs upstream `example_outputs.json` (`diff_only_ref=[]`, `diff_only_got=[]`, max top-10 diff `0.00265`) on `torch 2.15.0+cpu` + `transformers 5.24.1` (without `sentencepiece`) |

**Why sibling releases were not selected:**
- `klpeng/llama-nemotron-uce@b45a1b83...`: 7.77B params, 16.12 GB, 256-token causal limit, **non-commercial** NVIDIA + Built with Llama terms.
- `klpeng/uce-gemini@502edae1...` and `klpeng/uce-gemini-80k@348ad563...`: require external `gemini-embedding-2` 3,072-d API calls (paid, sends raw data off-machine).

### 1.2 Backend Compatibility Matrix

| Backend | Compatible? | Status | Notes |
|---|:---:|---|---|
| PyTorch CPU `bfloat16` | Yes | **Benchmarked** | `torch 2.15.0+cpu`, MKL-DNN v3.13.3, AVX-512, `sdpa` |
| PyTorch CPU `float32` | Yes | Micro-benchmarked | 1.48× slower and ~800 MB higher RSS than `bfloat16` at `bs=8` |
| PyTorch CUDA | Yes | Not run | RTX 5080 had active holder + 5 queued `vramorama` leases |
| ONNX Runtime (`1.32.0`) | No (CPU only) | Checked | Only `['AzureExecutionProvider', 'CPUExecutionProvider']`; no VitisAI/QNN/DirectML EP |
| AMD XDNA2 NPU (`Dexy-s-NPU-Runners`) | **No** | Checked | No `EmbeddingGemma2TextModel` runner or `768->62,311` FP32 head; `nemotron-3.5-embed-1b-npu` uses an incompatible embedding space |
| Apple MPS | Yes (upstream) | N/A | Windows host |

### 1.3 Auditing the Authors' ">10,000× Token Efficiency" Claim

`https://kennypeng.me/uce` states: *"They can run on your laptop, and are more than 10,000 times more token efficient than language models and decision models on the same task."* Neither the project page, `evaluation.html`, `MODEL_CARD.md`, nor `github.com/kennylpeng/UCE` includes a measured wall-clock throughput or \$/M-input-token table backing that ratio.

- **What holds:** If the task is emitting **62,311 independent Yes/No judgments** per document via separate LLM calls (as `MODEL_CARD.md` §5.2 did with `gpt-6-luna`), one UCE forward pass avoids repeating the document and generating 62,311+ decision tokens — legitimately `>10,000×` fewer *generated/repeated* tokens.
- **What does NOT hold:** Equating generated-token savings with wall-clock throughput per input token. On our 10-core laptop CPU (`results/throughput_benchmark.json`), **`uce-gemma` averages `484.7 input tok/s` (`0.99 doc/s`)** across 2,000 real docs (`981,672` input tokens, `2,025.29s = 33.8 min`). **The `768 -> 62,311` concept head accounts for only `0.22%–0.54%` of latency; `99.5%+` is the 271M `EmbeddingGemma-2` backbone.**

| Run (`device=cpu`, 10 threads) | Dtype | Batch | Sorted | Input tok/s | Docs/s | Head % | Peak RSS (MB) | VRAM (MiB) | \$/1M in-tok (elec. only) | \$/1M in-tok (amort. laptop) |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Micro (`n=16`, 9,357 tok) | `bfloat16` | 1 | No | 386.6 | 0.66 | 0.54% | 1,636 | 0 | \$0.0048 | \$0.2204 |
| Micro (`n=16`, 9,357 tok) | `bfloat16` | 8 | No | 347.3 | 0.59 | 0.24% | 1,903 | 0 | \$0.0054 | \$0.2454 |
| Micro (`n=16`, 9,357 tok) | `bfloat16` | 16 | No | 312.8 | 0.53 | 0.25% | 2,058 | 0 | \$0.0060 | \$0.2724 |
| Micro (`n=16`, 9,357 tok) | `bfloat16` | 16 | Yes | 348.2 | 0.60 | 0.36% | 2,031 | 0 | \$0.0054 | \$0.2447 |
| Micro (`n=16`, 9,357 tok) | `bfloat16` | 32 | No | 333.1 | 0.57 | 0.25% | 2,088 | 0 | \$0.0056 | \$0.2558 |
| Micro (`n=16`, 9,357 tok) | `float32` | 8 | No | 235.3 | 0.40 | 0.22% | 2,699 | 0 | \$0.0080 | \$0.3621 |
| **Full 2,000 docs (981,672 tok, 2,115 chunks)** | **`bfloat16`** | **16** | **Yes** | **484.7** | **0.99** | **~0.3%** | **2,870** | **0** | **\$0.0039** | **\$0.1758** |

*Cost sensitivity assumes 45 W average wall draw @ \$0.15/kWh and \$1,800 laptop amortized over 6,000 hours (`\$0.00` API fee).* At `484.7 tok/s`, **1M input tokens take `~34 min` on one laptop CPU**, and **one 100M-token pretraining shard takes `~57 hours`** unless offloaded to GPU or distributed across contributor machines.

*(Note: in an isolated low-load synthetic `seq=256, bs=16` check, CPU reached `741.3 tok/s`; real mixed-length runs with concurrent background activity sustained `484.7 tok/s`.)*

![CPU Throughput and Latency Breakdown](plots/01_throughput_and_efficiency.png)

---

## 2. Local Annotation Adapter & Non-Certification Guarantees

Implemented in [`src/uce_adapter/adapter.py`](src/uce_adapter/adapter.py) and [`schemas/uce_annotation.v1.schema.json`](schemas/uce_annotation.v1.schema.json):
- Explicit token-aware chunking (`chunk_max_tokens=1024`, `chunk_stride_tokens=896`) with **exact `[char_start, char_end)` and `[token_start, token_end)` offsets** plus `chunk_sha256` validated against the local source text. Across the 2,000 real documents, **115 documents exceeded 1,024 tokens** (`2,115` total chunks), all passing exact slice-hash verification.
- Max-pools sparse top-128 concepts across chunks while recording `best_chunk_index`.
- Pins `source_sha256`, `text_sha256`, `model_pin` (`repo_id`, `revision`, `encoder_sha256`, `embedder_sha256`, `labels_sha256`, `dtype`, `device`, `adapter_version`), and frozen `existing_labels_preserved` + `existing_labels_sha256`.
- **Refuse-to-overwrite** guard blocks writing over source files or existing sidecars.
- **Hard non-certification invariant:** `certification_flags.{certifies_correctness, certifies_rights, certifies_safety, certifies_provenance}` are permanently `false` (schema `const: false`, runtime assertion, unit test).

---

## 3. 2,000-Record Lineage-Disjoint Benchmark

### 3.1 Sample & Bonus Data-Hygiene Finding

Exact **2,000 unique, rights-cleared records** (`500` × 4 strata: `shard`, `native_gym`, `external_reasoning`, `verified_repair`) drawn locally from `babygoblin_mix_10m_v2` (CC-BY-4.0 LibreTexts + first-party), `bpd_dg_gym`, `distillfall_prime_extract_02`, `distillfall_r4_envs`, `distillfall_r3_external`, and `distillfall_r5_300m`. Split into **1,384 unique lineage groups** (`book_url`, `root_id`, HotpotQA hex ID, UncertaintyBench subject, seed-bucketed parametric families): **`train=978`**, **`cal=415`**, **`test=607`**, with **zero overlap** verified on `lineage_key`, `text_sha256`, and `relaxed_text_sha256` ([`manifests/sample_2000_manifest.json`](manifests/sample_2000_manifest.json)).

> [!WARNING]
> **Data-hygiene finding (dedup caught before UCE even ran):** In `distillfall_prime_extract_02/hf_snap/shards/`, four shards contain severe exact `(prompt, content, reasoning)` duplication: `agonist_train_0000` (`46 / 9,860` unique; 214 empty `content`), `distill_bench_train_0000` (`16 / 5,228` unique; 1,307 empty), `mrmb_train_0000` (`88 / 11,276` unique), and `prime_rlm_0000` (`10 / 4,834` unique; **4,834 / 4,834 empty `content`**). In contrast, `cf_families_0000`, `constellation_train_0000`, and `wiki_compact_cited_0000` were 100% unique.

### 3.2 Classification, Coverage & Calibration ([`results/classification_results.json`](results/classification_results.json))

All learned classifiers used L2 `LogisticRegression` on `train`, **single-scalar temperature scaling strictly on `cal`** (`SHA-256: 839ee01b...`), and untouched evaluation on `test` (`n=607`).

| Task | Method | Coverage | Macro-F1 (all) | Macro-F1 (cov) | Prec (all) | Rec (all) | ECE (10-bin) | Brier | NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4-way `stratum`** | `existing_rule_tagger` | 0.6557 | 0.7119 | 0.9097 | 0.9052 | 0.6054 | 0.0767 | 0.3465 | 1.0845 |
| 4-way `stratum` | `uce_only_zeroshot` | 0.3987 | 0.3088 | 0.5262 | 0.6090 | 0.2226 | 0.1777 | 0.7891 | 3.5015 |
| 4-way `stratum` | `uce_binary_plus_logreg` | 1.0000 | 0.9150 | 0.9150 | 0.9189 | 0.9156 | 0.0220 | 0.1160 | 0.2141 |
| 4-way `stratum` | `uce_scores_plus_logreg` | 1.0000 | 0.9734 | 0.9734 | 0.9740 | 0.9738 | 0.0125 | 0.0379 | 0.0712 |
| 4-way `stratum` | `tfidf_lexical_plus_logreg` | 1.0000 | **0.9834** | **0.9834** | 0.9837 | 0.9838 | **0.0069** | **0.0271** | **0.0514** |
| 4-way `stratum` | `dense_gemma768_plus_logreg` | 1.0000 | 0.9784 | 0.9784 | 0.9784 | 0.9787 | 0.0206 | 0.0440 | 0.0972 |
| **11-way `domain`** | `existing_rule_tagger` | 0.9687 | 0.5693 | 0.5763 | 0.6520 | 0.6004 | 0.1683 | 0.5311 | 3.0215 |
| 11-way `domain` | `uce_only_zeroshot` | 0.6277 | 0.2786 | 0.3417 | 0.4104 | 0.2525 | 0.2411 | 0.9696 | 4.7709 |
| 11-way `domain` | `uce_binary_plus_logreg` | 1.0000 | 0.7261 | 0.7261 | 0.8009 | 0.7352 | **0.0171** | 0.1620 | 0.3864 |
| 11-way `domain` | **`uce_scores_plus_logreg`** | 1.0000 | **0.8569** | **0.8569** | 0.9095 | **0.8453** | 0.0262 | 0.0777 | 0.1481 |
| 11-way `domain` | `tfidf_lexical_plus_logreg` | 1.0000 | 0.7816 | 0.7816 | 0.7647 | 0.8035 | 0.0215 | 0.0706 | 0.1603 |
| 11-way `domain` | `dense_gemma768_plus_logreg` | 1.0000 | 0.8376 | 0.8376 | **0.9206** | 0.8397 | 0.0217 | **0.0694** | **0.1249** |

**Key findings:**
1. **Zero-shot UCE-only fails** on mixed technical corpora (`0.3088` / `0.2786` Macro-F1; `39.9%` / `62.8%` coverage). Supervised linear heads are mandatory.
2. **Continuous sigmoid scores (`binary=False`) massively outperform the `0.92278` binary cutoff:** `+0.0584` Macro-F1 on 4-way stratum (`0.9150 -> 0.9734`) and **`+0.1308` Macro-F1 on 11-way domain (`0.7261 -> 0.8569`)** — discarding sub-threshold logit information severely hurts fine-grained routing.
3. **Positive result:** On 11-way domain classification, **`uce_scores_plus_logreg` (`0.8569`) beats every baseline**, including `dense_gemma768` (`+0.0193`), `tfidf` (`+0.0753`), and `existing_rule_tagger` (`+0.2876`), while retaining interpretable sparse concept weights.
4. **Negative result (stratum):** On coarse 4-way format/stratum detection, cheap `TF-IDF + LogReg` (`0.9834`) beats both UCE (`0.9734`) and dense 768-d (`0.9784`) at a tiny fraction of compute.
5. **Calibration works:** `cal`-split temperature scaling cuts ECE sharply (`uce_binary` stratum `0.0468 -> 0.0220`, domain `0.0527 -> 0.0171`; `dense_gemma768` domain `0.1436 -> 0.0217`; `tfidf` domain `0.1049 -> 0.0215`).

![Method Comparison F1 and Coverage](plots/02_method_comparison_f1_coverage.png)
![Calibration Reliability](plots/03_calibration_reliability.png)

### 3.3 Negative Finding: UCE Cannot Predict Verifier Correctness

On `n=725` records with objective binary verifier outcomes (`test=230`), pooled `uce_scores_plus_logreg` appears to reach `0.8146` AUROC (`0.7652` acc, vs `0.6783` majority). **Controlling for the task-family positive-rate shortcut (`agonist=0.0%`, `smoldata=98.2%`, `mrmb=89.5%`, `prime_rlm=20.0%`) exposes the illusion** ([`results/within_source_verifier_ablation.json`](results/within_source_verifier_ablation.json)):

| Verifier Source | `n_train` | `n_test` | Test Pos Rate | `uce_scores` AUROC | `dense_768` AUROC |
|---|---:|---:|---:|---:|---:|
| `hotpot_score.em` | 60 | 36 | 0.528 | **0.5325** | 0.4923 |
| `sql_score.parsed` | 49 | 25 | 0.640 | **0.4375** | 0.6111 |
| `smoldata_score.exact_substr` | 87 | 56 | 0.982 | 0.5636 *(1 neg)* | 0.7455 |
| `constellation_verifier.exact` | 40 | 26 | 0.654 | 0.6405 | 0.6797 |
| `mrmb_verifier.act_ev_exact` | 29 | 19 | 0.895 | 0.9412 *(2 neg)* | 0.8824 |
| `uncertainty_score.correct` | 41 | 44 | 0.659 | 0.7977 *(subject prior)* | 0.8207 |

Factual EM (`0.5325`) and SQL parsing (`0.4375`) are **chance / sub-chance**. UCE cannot substitute for executable verifiers.

### 3.4 Adversarial & Stress Diagnostics ([`results/diagnostic_results.json`](results/diagnostic_results.json))

- **Negation minimal pairs (10 pairs):** **`100%` (10/10) false activation** of the negated target concept above `0.92278` (mean `pos - neg` score drop only **`0.01517`**; e.g., healthcare `0.99863 -> 0.99916`, citation `0.99958 -> 0.99978`, approval `0.97263 -> 0.99043`). In `90%` (9/10) of negated cases, UCE *also* co-activates an absence/negation concept — i.e., **bag-of-topics plus a separate negation bit, not compositional negation.**
- **Misleading surface vocabulary (10 probes):** **`60%` (6/10)** triggered active distractor concepts above `0.92278` (note: excluding `surf_02` where matched labels were legitimately linear-algebra matrix terms rather than movie terms, **`5/10` are clear cross-domain false positives**):
  - `surf_01` (*"surgical dead-code removal... patient server recovered its pulse"*) → `Surgery and surgical procedures` (`0.99999`), `Healthcare and medical topics` (`0.99978`).
  - `surf_04` (*"automated judge sentenced the leaky split... custody verdict"*) → `Law and the legal system` (`0.99996`), `Child custody law` (`0.96136`).
  - `surf_07` (*"pruning dead leaves in the decision tree / random forest"*) → `Plant pruning` (`0.99502`), `Tree care and arboriculture` (`0.92391`).
- **Real-corpus stress slices (`uce_binary + LogReg` 11-way domain accuracy, `test=607`):**
  - `all_test`: **`0.8830`** (`n=607`)
  - `no_negation_cue`: **`0.9205`** (`n=302`) vs `contains_negation_cue`: **`0.8459`** (`n=305`, **−7.46 pp**)
  - `rare_corpus_concepts_ge2`: **`0.7284`** (`n=243`, **−15.46 pp**)
  - `high_active_count_q4`: **`0.7669`** (`n=163`, **−19.39 pp** vs `low_active_count_q1`: `0.9608`)
- **Active vocabulary utilization:** Only **3,852 / 62,311 (6.18%)** concepts activated >=1 time across the 2,000 docs (mean `7.91`, median `7.0` active/doc; `453` concepts >=5 docs; `134` >=20 docs; `1,091` historically rare concepts `<1e-4` fired at least once).
- **Rare technical probes (10/10):** Strong specific concept recall on technical jargon — e.g., `Finite automata and DFA/NFA theory` (`0.99998`, hist prev `1.36e-4`), `Epigenetics` (`0.99908`, `3.16e-5`), `Isotope fractionation` (`0.99992`, `2.35e-5`), `Cave formations` (`0.99872`, `2.44e-5`). (Note `rare_08` *"temperature scaling"* falsely fired `Temperature and thermal regulation` at `0.99989` alongside `Calibration` at `0.99952`.)

![Adversarial Diagnostics](plots/04_adversarial_diagnostics.png)

---

## 4. Per-Shard Concept Histograms & Confound-Controlled Shard Gain Analysis

### 4.1 Real Local Shard Profiles ([`results/shard_profiles.json`](results/shard_profiles.json))

Selected buckets across our 2,000 encoded records (Shannon entropy `H` and effective concepts `2^H`):

| Local Shard Bucket | `n` | Tokens | Uniq Active | `H` (bits) | `2^H` eff. | Top Concept (prevalence) |
|---|---:|---:|---:|---:|---:|---|
| `bg_general_libretexts` | 200 | 125,268 | 1,538 | **9.89** | **949.6** | Long-form informational prose (0.49) |
| `r4_uncertainty_bench` | 120 | 22,612 | 880 | 8.65 | 402.6 | Quiz & multiple-choice assessment (0.85) |
| `r4_hotpotqa_multihop` | 120 | 81,324 | 710 | 8.36 | 328.6 | Long-form informational prose (0.96) |
| `r3_prefclean_helpsteer2_clean` | 34 | 15,123 | 336 | 8.30 | 315.9 | "User" and compound forms (0.15) |
| `r4_skyrl_sql` | 100 | 76,982 | 285 | 6.77 | 109.4 | SQL and relational databases (0.99) |
| `bg_custom_research` | 150 | 38,362 | 69 | 5.52 | 45.8 | Recreational math & logic puzzles (0.25) |
| `r5_smoldata_audit` | 174 | 206,909 | 134 | 5.28 | 38.8 | Explaining quantitative calculations (0.80) |
| `bg_procedural` | 150 | 21,902 | 37 | 4.44 | 21.8 | JSON format and basic use (0.84) |
| `bg_verified_formal` | 120 | 52,131 | 37 | 3.47 | 11.1 | "fact" (0.93), "rule" (0.93) |
| `bg_failure_directed_repair` | 180 | 30,958 | 20 | 3.31 | 9.9 | Recreational math & logic (1.00) |
| `df_constellation_train` | 80 | 44,596 | **11** | **2.91** | **7.5** | "rule" / "rules" (1.00) |

Concept entropy immediately separates **open-domain prose** (`bg_general_libretexts`: `949.6` effective concepts) from **template-heavy synthetic gyms** (`df_constellation_train`: `7.5` effective concepts — a **127× gap**!).

### 4.2 Confound-Controlled Cross-Reference of Historical `shard_gain_index.json`

**Observational boundary:** Raw documents for private/offloaded `AlephFunk/aleph-next-6b-v1` shards `32..103` returned HTTP 401 unauthenticated, so **no UCE histograms were fabricated for unseen historical shards**. Instead, [`src/uce_adapter/shard_index.py`](src/uce_adapter/shard_index.py) provides an optional, backward-compatible `distillfall.shard_uce_sidecar.v1` extension (tested with `coverage_status: "unavailable_raw_text"` for `aleph_shard_78_private`), and we run Frisch-Waugh-Lovell partial correlations on all **66 matched shard observations** (`40` direct unmerged→unmerged + `26` anchor-normalized Leg-1 excess) controlling for shard order (`s`, `s^2`), token count (`total_positions_M`), worker class (`GPU`/`TPU`), transition kind, `log10(end_lr)`, and training stage (`regime` fixed effects) ([`results/shard_gain_confounded.json`](results/shard_gain_confounded.json)).

Controls alone explain **`49.36%`** of `rt+tc` variance (`61.75%` of `rt`, `31.32%` of `tc`).

| Source (`N=66` matched) | `n>0` | Unadj `r` (`rt+tc`) | Basic controls partial `r` (`p`) | **Full + Regime FE partial `r` (`p`)** | `R^2` on controls | **VIF** |
|---|---:|---:|---:|---:|---:|---:|
| `personal_sieve_prose` | 5 | +0.254 (`p=0.039`) | +0.364 (`p=0.011`) | **+0.009 (`p=0.948`)** | 0.961 | **25.7** |
| `personal_sieve_lean` | 4 | +0.245 (`p=0.048`) | +0.385 (`p=0.006`) | **+0.037 (`p=0.730`)** | 0.962 | **26.3** |
| `open_swe_traces` | 66 | +0.298 (`p=0.015`) | +0.166 (`p=0.179`) | +0.034 (`p=0.789`) | 0.955 | 22.0 |
| `goedel_pset` | 60 | -0.417 (`p=0.001`) | -0.460 (`p=0.001`) | -0.166 (`p=0.153`) | 0.882 | 8.5 |
| `common_pile_pes2o` | 64 | -0.363 (`p=0.003`) | -0.162 (`p=0.198`) | +0.233 (`p=0.061`) | 0.985 | **67.3** |
| `intellect3_science` | 64 | -0.361 (`p=0.003`) | -0.159 (`p=0.202`) | +0.197 (`p=0.118`) | 0.986 | **72.0** |
| `wikipedia_en` | 66 | +0.136 (`p=0.276`) | +0.167 (`p=0.175`) | +0.230 (`p=0.049`) | 0.855 | 6.9 |
| `numinamath_lean_trajs` | 43 | -0.149 (`p=0.232`) | +0.084 (`p=0.476`) | +0.191 (`p=0.087`, `rt` +0.304) | 0.809 | 5.3 |
| `open_math_reasoning` | 66 | -0.026 (`p=0.839`) | -0.010 (`p=0.934`) | +0.073 (`p=0.561`) | 0.998 | **503.4** |

**Negative / caution finding:** Within the constant-LR slice (`s54..s91`, `n=33`), `personal_sieve_prose` (`+0.534`, `p=0.003`) and `personal_sieve_lean` (`+0.561`, `p=0.001`) survive order/token/worker/kind controls. Across the full `s32..s103` dataset with `regime` fixed effects, **both collapse to ~0 (`+0.009` / `+0.037`) with VIF > 25** — confirming extreme block collinearity (`>96%` of their variance is explained by regime/LR/order). **All shard-level associations remain hypotheses pending controlled ablations, never causal attribution.**

![Shard Concept Profiles and Confound-Controlled Gains](plots/05_shard_concept_profiles_and_gains.png)

---

## 5. Equal-Budget Retrieval & Diverse Sample Selection ([`results/selection_retrieval_results.json`](results/selection_retrieval_results.json))

### 5.1 Evidence Retrieval (`599` same-`source_family` queries, untouched `test` pool)

| Method | Hit@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Random | 0.0250 | 0.0270 | 0.0266 | 0.0720 | 0.0263 |
| `uce_binary_cosine` | 0.6260 | 0.5679 | 0.5583 | 0.7121 | 0.5644 |
| `dense_gemma768_cosine` | 0.7679 | 0.6832 | 0.6796 | 0.8340 | 0.6864 |
| `uce_continuous_cosine` | 0.7880 | 0.6927 | 0.6970 | 0.8472 | 0.7003 |
| **`lexical_tfidf`** | **0.7963** | **0.7193** | **0.7486** | **0.8473** | **0.7411** |

Continuous UCE beats `dense_gemma768` across every retrieval metric and ties `TF-IDF` on MRR@10 (`0.8472` vs `0.8473`), while `TF-IDF` still wins nDCG@10 (`0.7411`) and Recall@10 (`0.7486`) at near-zero compute. **Binary UCE drops −0.136 nDCG@10 vs continuous UCE.**

### 5.2 Equal-Budget Diverse Selection (`B ∈ {25, 50, 100, 200, 400}` from `train=978`)

| Budget `B` | Method | Unique Families (/91) | Unique UCE Concepts | Rare Hist Concepts | Test F1 (shared 768d clf) | Test F1 (UCE clf) |
|---:|---|---:|---:|---:|---:|---:|
| 100 | `uce_max_coverage` | 39 | **1,205** | **289** | 0.1870 | 0.1505 |
| 100 | `uce_kcenter_diversity` | 45 | 893 | 202 | 0.5051 | 0.4085 |
| 100 | `dense_gemma768_kcenter` | 35 | 937 | 231 | 0.1837 | 0.1847 |
| 100 | `lexical_tfidf_kcenter` | **48** | 841 | 172 | 0.5032 | 0.5278 |
| 100 | **`random_5seed_mean`** | 44.4 ± 2.2 | 487.0 ± 31.1 | 100.6 ± 10.0 | **0.6609 ± 0.0305** | **0.5623 ± 0.0343** |
| 400 | `uce_max_coverage` | 75 | **2,386** | **602** | 0.7075 | 0.6454 |
| 400 | `uce_kcenter_diversity` | **79** | 2,285 | 569 | 0.6966 | **0.7063** |
| 400 | `dense_gemma768_kcenter` | 73 | 2,295 | 576 | 0.6024 | 0.6036 |
| 400 | `lexical_tfidf_kcenter` | **79** | 2,248 | 564 | 0.6837 | 0.5873 |
| 400 | **`random_5seed_mean`** | 71.2 ± 3.2 | 1,310.6 ± 52.6 | 296.6 ± 12.1 | **0.7860 ± 0.0301** | 0.6836 ± 0.0119 |

**Sharp negative finding:** `UCE max-coverage` covers **2.47× more unique concepts** and **2.87× more rare concepts** than random at `B=100` — ideal for **rare-concept discovery & blind-spot auditing**. Yet **every pure diversity selector underperforms simple random sampling on downstream 11-way domain Macro-F1** across `B=50..200` (and `UCE max-cover`/`Dense k-center` collapse to `0.187`/`0.184` at `B=100`!). Unsupervised diversity oversamples high-entropy outlier prose and starves low-entropy structured domains. **Never replace stratified sampling with unstratified diversity selection.**

![Equal-Budget Retrieval and Diverse Selection](plots/06_equal_budget_selection_retrieval.png)

---

## 6. BYOK/BYOC Incremental Corpus Index (1,000–2,000 Researchers)

Full design in [`ARCHITECTURE_BYOK_BYOC.md`](ARCHITECTURE_BYOK_BYOC.md); working prototype in [`src/uce_adapter/corpus_index.py`](src/uce_adapter/corpus_index.py) ([`results/byok_index_benchmark.json`](results/byok_index_benchmark.json)):
- **2,000-doc / 40-contributor local prototype:** ingested in **`11.54s` (`173.3 docs/s`)**, automatically flagged **`253` SimHash near-duplicates** (Hamming `<= 3`), JSON export manifest **`1,803 B/doc`** (no raw text/keys), uncompacted SQLite index **`5,386 B/doc`**, mean ACL-filtered concept query latency **`1.52 ms`**, instant contributor revocation (`50` docs hidden immediately).
- **Scale sizing (compressed delta-varint postings):** `2,000 contributors × 50,000 docs = 100M docs` → **`52.75 GiB` total** (`39.34 GiB` postings + `13.41 GiB` metadata) — single-NVMe footprint, zero centralized encoding spend.

---

## 7. Recommendations Before Scaling

1. **Adopt UCE only as an optional, continuous-score sidecar (`binary=False`)** — never overwrite existing verified labels, never rely on zero-shot dictionary voting, and never let UCE certify correctness, rights, safety, or provenance.
2. **Use cheap hash dedup + TF-IDF first** (it caught 99%+ duplication bugs in `extract_02`, beat UCE on coarse stratum routing `0.9834 vs 0.9734`, and won same-family nDCG@10 retrieval `0.7411 vs 0.7003` at near-zero compute).
3. **Do not encode 100M-token shards on a single CPU** (`~57 hours/shard` at `484.7 tok/s`). Run either on leased/idle GPU (`vramorama`), distributed contributor CPUs (BYOK/BYOC), or wait for a native XDNA2/ONNX NPU port of `EmbeddingGemma2TextModel`.
4. **Use UCE max-coverage for auditing & gap discovery, NOT unstratified training selection.** Combine with stratum quotas if labeling for downstream classifiers.
5. **Test hypotheses causally.** Before trusting shard-level concept correlations for data mixing, run raw-text profiling on approved shards and execute controlled checkpoint-fork ablations (not observational regressions with `VIF > 25`).
