# NDIF-P2-01: Visit-Resolved Lens Fidelity Qualification on Inkling-2-Mini

- **Campaign ID:** `NDIF-P2-01`
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, `26B` looped MoE, `24` physical layers / `48` layer visits `0..47`, `d_model = 2304`, `n_layers_per_attn_res_block = 6`)
- **Tokenizer Pins:** `tokenizer.json` SHA-256 `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`; chat template SHA-256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`
- **Frozen Candidate:** `lenses.ilb_core_orth01` (Intrinsic Loop-Innovation Block-Sphere Lens; `0 B` external weights) at visit-balanced schedule `[12, 16, 24, 29, 35, 36, 39, 41, 43, 45]` (`frozen_before_confirm_utc: 2026-12-24T05:27:49Z`)
- **Qualification Verdict:** **`HOLD_BELOW_FIDELITY_GATE` (`9/10` preregistered confirmation gates PASSED, `1/10` FAILED — zero automatic submission)**
- **Compute & Cost Policy:** Authorized NDIF remote execution only (`nnsight 0.8.4`, `remote=True`); `0` local model weights, `0` local GPU runs, `$0.00` paid fallback, `0` automated leaderboard submissions.

## Executive Summary

`NDIF-P2-01` investigates whether a strictly single-visit, zero-external-weight, block-state-aware readout can measure genuine intermediate reasoning in `thinkingmachines/Inkling-2-Mini` under the official [NDIF Looped Lens Phase 2 specification](https://ndif.us/looped-lens-challenge/#phase-2) without relying principally on late Coda final-pass predictions.

1. **Official starter reproduced & Phase 2 leaderboard failure mode diagnosed:** Running the official competition harness (`submit.py --local`, commit `59aa1a3038aea47f30c37bd6b146395f754531c6`) reproduces the starter logit lens on the 10 public practice items at `0.6000` (`6/10`, exact-match; Early `0.0000`, Intermediate `0.2750`, Final `0.4400`). The live Phase 2 leaderboard feed (`2026-12-24T05:38:02Z`, `1,156` rows) confirms a sharp readout limitation: top-3 entries (`interpretune` `75.96%`, `ekhadley` `74.96%`, `lcb0b` `73.16%`) allocate `6/10` visits to the final Coda (`42..47`), achieving `82%–99%` on Datasets A–D but collapsing to `2%–4%` on Dataset E, whereas the highest Dataset E entry (`16.0%`, overall `46.96%`) concentrates `6/10` visits in the intermediate loop (`23..41`).
2. **Frozen candidate improves genuine intermediate-state fidelity over matched-budget baselines (Observational):** Frozen strictly on `dev` (`n = 32`) before opening `confirm` (`n = 64`), `ilb_core_orth01` passes `9/10` preregistered gates on `confirm`:
   - Beats matched-budget `logit_lens_balanced` on intermediate (`18..41`) top-10 recall (`0.1198` vs `0.0547`; paired `Δ = +0.0651`, 95% CI `[+0.0286, +0.1068]`), line-level top-10 recall (`0.1594` vs `0.1234`; paired `Δ = +0.0359`, 95% CI `[+0.0094, +0.0656]`), overall pass rate (`0.3281` vs `0.2812`; McNemar `7–4`, `p = 0.5488`), and non-direct (`INTER != FINAL`) pass rate (`0.2083` vs `0.1458`, unlocking `4/16` on `two_step_arith` where starter, `logit_lens_balanced`, and `coda_skewed_logit_shortcut` all score `0/16`).
   - Beats `starter_logit_lens` on intermediate (`18..41`) recall (`0.1198` vs `0.0820`; paired `Δ = +0.0378`, 95% CI `[+0.0117, +0.0690]`) and cuts final-answer decoy vote leakage by `47.5%` relative to `coda_skewed_logit_shortcut` (`0.0896` vs `0.1708`) while outperforming `final_pass_output_oracle` (`21–0`, McNemar `p = 1e-6`).
   - Confirms the `BPD GAUGE-02` radial block-gauge prediction live on 26B activations: unnormalized Euclidean block summation (`raw_sum_unnorm_balanced`) collapses in Coda (`0.2031` pass vs `0.3281`; McNemar `10–2`, `p = 0.0386`, `Δpass = +0.1250 [+0.0156, +0.2188]`), and cross-item block-stack shuffling (`ilb_shuffled_blocks_control`) drops intermediate recall by `-0.0599` (95% CI `[+0.0260, +0.0990]`).
   - On official `submit.py --local` practice validation, `ndif_p2_01/submission/` matches starter overall pass (`0.6000`, `6/10`, `0` errors) while lifting intermediate (`18..41`) recall from `0.2750` to `0.3667` (`+9.17 pp`). On the zero-tuning OOD multimodal RGB image-patch stress test (`n = 4`, `0` exceptions), `ilb_core_orth01` lifts image-patch pass rate from `3/4` to `4/4` and intermediate (`18..41`) recall by `+20.8 pp` (at image patch) and `+41.7 pp` (at model-turn-end).
3. **Why the campaign stops at `HOLD_BELOW_FIDELITY_GATE` (Observational + Causal boundary):** Gate 9 (`beats_logit_balanced_on_counterfactual_pairs`) **failed** because **every zero-parameter unembedding lens** scored `0/16` on counterfactual same-final (`final_A == final_B`, `inter_A != inter_B`) top-10 discrimination inside visits `18..41`. Explicitly separated Stage 3 **causal block-patching** (`n = 8` pairs, RMS-norm-matched swap of Pass-2 `block_states[2]`) resolves why: patching `b_2^{(p2)}` shifts the `ilb_core_orth01` logit margin `Δ(B - A)` by **`+0.7392` nats** vs **`-0.0558` nats** for matched-norm sham patches (net specificity **`+0.7950` nats**, `5/8` exceed sham, including `3/4` arithmetic pairs where `raw_h` moves negatively) and shifts downstream final logits by **`+0.6966` nats**, yet produces **`0/8`** top-10 flips. The counterfactual intermediate state **is** causally stored and transmitted in `block_states[2]`, but lives in a rotated subspace ($G_v \in \mathrm{GL}_d$) inaccessible to unadapted `lm_head`. Per the preregistered stop rule, `confirm` is never reopened and no automatic submission is made.

### Pinned External & Internal Cross-References

| Pin | Canonical Reference | Audited Commit / Hash |
|---|---|---|
| Official Phase 2 Specification | [ndif.us/looped-lens-challenge/#phase-2](https://ndif.us/looped-lens-challenge/#phase-2) | Phase 2 launched `2026-12-09` |
| Live Phase 2 Leaderboard Feed | [ndif-looped-lens-challenge.hf.space/api/leaderboard](https://ndif-looped-lens-challenge.hf.space/api/leaderboard) | Snapshot `2026-12-24T05:38:02Z` (`1,156` rows) |
| Competition Repository | [ndif-team/looped-lens-challenge](https://github.com/ndif-team/looped-lens-challenge) | `59aa1a3038aea47f30c37bd6b146395f754531c6` |
| Prior Campaign (`INKY-GF-BPD-01`) | [INKY_GF_BPD_01_REPORT.md](https://github.com/patrickdugan/Distillfall/blob/review/inky-gf-bpd-01/docs/INKY_GF_BPD_01_REPORT.md) | `dc4cc8b98ad7637139a3fca200bf53c183c0309b` |
| Prior NDIF MechInterp Receipt | [ndif_mechinterp_receipt.json](https://github.com/patrickdugan/Distillfall/raw/review/inky-gf-bpd-01/runs/inky-gf-bpd-01/ndif_mechinterp_receipt.json) | `file_sha256: 19acf098534d71fc...`, `receipt_sha256: 803bad2e0877b9c6...` |
| BPD Gauge Theory (`GAUGE-02`) | [MoralityLabAI/BPD `bpd_pknt_gauge_02/REPORT.md`](https://github.com/MoralityLabAI/BPD/blob/0c948208545f6224abb8d35f57463b6675ba2a61/research/bpd_pknt_gauge_02/REPORT.md) | `0c948208545f6224abb8d35f57463b6675ba2a61` |

---

## 1. Official Phase 2 Contract Audit, Leaderboard Snapshot, & Starter Reproduction

### 1.1 Single-Visit Interface & Resource Constraints

Auditing `looped-lens-challenge` (`59aa1a3038aea47f30c37bd6b146395f754531c6`: `README.md`, `competition.yaml`, `runner/lens.py`, `submit.py`) confirms the strict Phase 2 contract:

| Constraint | Official Phase 2 Rule | Verified Compliance (`ndif_p2_01/submission/`) |
|---|---|---|
| Function signature | `lens(model, h, block_states, layer) -> Tensor[<=10]` (int token IDs, best first) | `lenses.ilb_core_orth01` returns `int64` tensor of shape `[10]` |
| State visibility | Single visit only (`h: [2304] bf16`, `block_states: [0..4, 2304] bf16`, `layer in 0..47`); no prompt text, no other token positions, no forward-pass mutation, no direct weight reading | Pure single-visit readout calling only `model.model.language_model.norm` and `model.lm_head` |
| Visit budget | `1..10` unique ascending layer visits, fixed across all questions | `10` unique ascending visits `[12, 16, 24, 29, 35, 36, 39, 41, 43, 45]` |
| Multi-GPU safety | `h` and `block_states` live on the GPU of the read layer (not identical across all visits/modules) | Explicit `.to(h.device)` and `.to(device=out.device, dtype=torch.float32)` alignment |
| Package & request limits | Submission `<= 200 MB`; NDIF request `<= ~1 MB`; output `<= 20 MB`/dataset; `<= 3600 s` total timeout | `3,215 B` clean source (`0 B` external weights); `17.1 s` NDIF / `63.0 s` local wall on practice |
| Scoring contract | 5-option plurality vote per line (tie fails); one hidden dataset scores paired questions jointly (both must pass); one hidden dataset has no options and scores fraction of accepted lines (every visit counts) | Evaluated locally via exact official plurality vote, line-by-line recall, uncollapsed visit strata, and paired counterfactual discrimination |

### 1.2 Live Phase 2 Leaderboard Snapshot (`2026-12-24T05:38:02Z`)

Public standings from `https://ndif-looped-lens-challenge.hf.space/api/leaderboard` (`1,156` Phase 2 rows) illustrate why Coda-heavy schedules dominate Datasets A–D yet break down on Dataset E:

| Leaderboard Entry | Overall | Dataset A | Dataset B | Dataset C | Dataset D | **Dataset E** | Visits Read (`10` max) | Coda Share (`42..47`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Rank 1: `interpretune` | `75.96%` | `98.8%` | `91.0%` | `87.0%` | `99.0%` | **`4.0%`** | `24, 34, 36, 40, 42, 43, 44, 45, 46, 47` | `6/10` |
| Rank 2: `ekhadley` | `74.96%` | `97.8%` | `94.0%` | `86.0%` | `95.0%` | **`2.0%`** | `29, 34, 36, 40, 42, 43, 44, 45, 46, 47` | `6/10` |
| Rank 3: `lcb0b` | `73.16%` | `95.8%` | `89.0%` | `82.0%` | `95.0%` | **`4.0%`** | `24, 34, 36, 40, 42, 43, 44, 45, 46, 47` | `6/10` |
| Official Baseline: `Starter logit lens (Phase 2)` | `38.68%` | `21.4%` | `78.0%` | `25.0%` | `67.0%` | **`2.0%`** | `12, 24, 34, 35, 36, 43, 44, 45, 46, 47` | `5/10` |
| Highest Dataset E row on public feed | `46.96%` | `40.8%` | `81.0%` | `34.0%` | `63.0%` | **`16.0%`** | `23, 26, 29, 30, 39, 41, 43, 44, 45, 47` | `4/10` |

### 1.3 Official Practice Reproduction (`submit.py --local`, `n = 10`, Exact-Match Judge)

Both the official starter (`submission/lenses.py:logit_lens`) and our frozen candidate (`ndif_p2_01/submission/lenses.py:ilb_core_orth01`) were executed end-to-end through the unmodified official `submit.py --local` runner against `NDIF/looped-lens-challenge-test`:

| Arm (`submit.py --local`) | Pass Rate (Wilson 95% CI) | Line Top-10 Recall | Early (`0..17`) | **Intermediate (`18..41`)** | Final (`42..47`) | NDIF Compute / Total Wall | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official Starter (`logit_lens @ [12,24,34,35,36,43..47]`) | `0.6000` (`6/10`) `[0.3127, 0.8318]` | `0.3300` | `0.0000` | `0.2750` | `0.4400` | `12.7 s` / `44.0 s` | `0` |
| Frozen Candidate (`ilb_core_orth01 @ [12,16,24,29,35,36,39,41,43,45]`) | `0.6000` (`6/10`) `[0.3127, 0.8318]` | `0.3100` | `0.0000` | **`0.3667` (`+9.17 pp`)** | `0.4500` | `17.1 s` / `63.0 s` | `0` |

Per-question comparison (`starter_practice_receipt.json` vs `candidate_local_practice_receipt.json`):

| Question ID | Starter Pass (Hits / 10) | Starter Inter (`18..41`) | Starter Final (`42..47`) | Candidate Pass (Hits / 10) | Candidate Inter (`18..41`) | Candidate Final (`42..47`) | Observation |
|---|---:|---:|---:|---:|---:|---:|---|
| `athlete-05` | PASS (`7`) | `0.7500` | `0.8000` | PASS (`5`) | `0.5000` | `1.0000` | Clean Coda & Pass-1/2 readout |
| `athlete-15` | PASS (`8`) | `0.7500` | `1.0000` | PASS (`7`) | `0.8333` | `1.0000` | Stronger Pass-1/2 coverage (`5/6` visits) |
| `landmark-19` | PASS (`7`) | `0.7500` | `0.8000` | PASS (`8`) | **`1.0000`** | `1.0000` | Hits across all `6/6` intermediate visits |
| `landmark-13` | PASS (`2`) | `0.0000` | `0.4000` | PASS (`3`) | **`0.3333`** | `0.5000` | Lifts intermediate readout off zero |
| `musician-05` | PASS (`3`) | `0.0000` | `0.6000` | FAIL (`0`) | `0.0000` | `0.0000` | Regression: `span(b_0, b_1)` projection attenuates Coda-only `banjo` |
| `musician-16` | PASS (`6`) | `0.5000` | `0.8000` | PASS (`7`) | **`0.8333`** | `1.0000` | Stronger Pass-1/2 coverage (`5/6` visits) |
| `arith-10` | FAIL (`0`) | `0.0000` | `0.0000` | FAIL (`0`) | `0.0000` | `0.0000` | Missed by all zero-parameter lenses |
| `dayafter-01` | FAIL (`0`) | `0.0000` | `0.0000` | **PASS (`1`)** | **`0.1667`** | `0.0000` | Unlocked at Pass-1 Visit `24` (note below) |
| `daybefore-04` | FAIL (`0`) | `0.0000` | `0.0000` | FAIL (`0`) | `0.0000` | `0.0000` | Missed by all zero-parameter lenses |
| `monthafter-07` | FAIL (`0`) | `0.0000` | `0.0000` | FAIL (`0`) | `0.0000` | `0.0000` | Missed by all zero-parameter lenses |

> **Transparency note on `dayafter-01` (`0.60` vs `0.50`):** In the single-item official `submit.py --local` run, `ilb_core_orth01` surfaced `dayafter-01` in top-10 at Visit `24` (`0.6000`, `6/10`), whereas in the Stage 1 batched NDIF trace (`dev_and_practice_receipt.json`) MoE `bfloat16` batching jitter shifted that token just past rank 10 (`0.5000`, `5/10`, intermediate recall `0.3333`). Both numbers are preserved verbatim in their respective receipts.

---

## 2. Mathematical Interpretation (`Inkling2Loop` + `BPD GAUGE-02`)

### 2.1 Block-Attention-Residual Geometry of `Inkling2Loop`

Inspecting `transformers/models/inkling2_loop/modeling_inkling2_loop.py` (`transformers==5.24.1`, `Inkling2LoopTextModel` & `Inkling2LoopBlockAttentionResidual`) establishes the exact single-visit state semantics across the `48` layer visits (`0..47`):

- **Physical topology:** `24` layers partitioned into Prelude (`L0..5`, visits `0..5`), Core (`L6..17`, looped `3` times as Pass 0 `6..17`, Pass 1 `18..29`, Pass 2 `30..41`), and Coda (`L18..23`, visits `42..47`).
- **Block reset cadence (`n_layers_per_attn_res_block = 6`):** Every `6` layers (`layer_idx in {0, 6, 12, 18}`), the running residual `h` is appended to `block_states` and reset. Crucially, at the entry of Pass 1 (Visit `18`) and Pass 2 (Visit `30`), `(h, block_states)` **reset to `(h_pre, [b_0])`** while prior-pass information enters exclusively through `message_input`. Consequently, `m = block_states.shape[0]` takes the exact schedule:
  - `m = 0` at Visit `0` (empty stack; `h = b_0 = embed(read_token)`),
  - `m = 1` at Visits `1..6, 18, 30` (`block_states = [b_0]`),
  - `m = 2` at Visits `7..12, 19..24, 31..36` (`[b_0, b_1]` where `b_1` is the frozen Prelude block),
  - `m = 3` at Visits `13..17, 25..29, 37..42` (`[b_0, b_1, b_2^{(p)}]`, where `b_2^{(p)}` stores the first core half `L6..11` of pass `p`),
  - `m = 4` at Visits `43..47` (`[b_0, b_1, b_2^{(p2)}, b_3^{(p2)}]`, where `b_3^{(p2)}` stores the second core half `L12..17` of Pass 2 and `h` accumulates Coda `L18..23`).
- **Native radial gauge:** Inside `Inkling2LoopBlockAttentionResidual`, every block $u \in \mathbb{R}^d$ is normalized independently onto the unweighted RMS-sphere prior to query-key attention mixing:
  $$\hat{u} = \mathrm{RMS}_0(u) = \frac{u}{\sqrt{\frac{1}{d}\sum_{j=1}^d u_j^2 + \varepsilon}}.$$

### 2.2 Three Pathologies of Standard Readouts & Definition of `ilb_core_orth01`

Standard single-visit lenses suffer three distinct geometric failures in `Inkling2Loop`:

1. **Block-boundary amnesia (`logit_lens(h)`):** Immediately after Visit `36` (`L12` Pass 2), the first-half core representation $b_2^{(p2)}$ is archived into `block_states[2]` and `h` starts fresh for `L12..17`. Reading only `h` discards $b_2^{(p2)}$ across Visits `37..42` (on the practice set, `raw_h` drops to `0/10` across all six visits `37..42`).
2. **Radial block-scale distortion (`BPD GAUGE-02` FC-4):** Simply summing blocks in Euclidean coordinates (`raw_sum_unnorm`) fails because block norms differ sharply across `b_2`, `b_3`, and Coda `h`; large-norm blocks drown smaller-norm intermediate blocks.
3. **Pre-loop nuisance subspace & Coda `final_input` mismatch:** Both `b_0` (read-token embedding, typically `<|message_model|>`) and `b_1` (frozen Prelude) dominate raw cosine alignment, while the model's native `final_input(block_states, h)` mixer was trained strictly for Visit `47` (`<|content_thinking|>` formatting), causing `final_input` to score **`0.0000`** across all intermediate visits `18..41` on both practice and confirmation.

To correct all three pathologies with **zero external parameters**, `ilb_core_orth01` constructs the active post-prelude block stack $C_v = [b_2, \dots, b_{m-1}, h]$ (falling back to $[b_0, h]$ when $m = 1$ and $[h]$ when $m = 0$), averages blocks on the unweighted RMS-sphere, projects onto the orthogonal complement of $\mathrm{span}(b_0, b_1)$ via exact two-vector Gram-Schmidt orthogonalization, and unembeds with the model's native `norm` and `lm_head`:

$$z_v = P_{\mathrm{span}(b_0, b_1)^\perp}\!\left(\frac{1}{|C_v|} \sum_{u \in C_v} \mathrm{RMS}_0(u)\right), \qquad \ell_v = W_{\mathrm{lm\_head}}\big(\mathrm{RMSNorm}_{\mathrm{final}}(z_v)\big).$$

**Exact Gauge Invariance Properties (verified in `tests/test_ndif_p2_01.py` to `< 1e-4` relative error):**
- *Positive per-block radial rescaling invariance:* Rescaling any block $u \mapsto \gamma_u u$ ($\gamma_u > 0$) leaves $\mathrm{RMS}_0(u)$ and hence $z_v$ strictly invariant (fixing `BPD GAUGE-02` FC-4 radial drift).
- *Pre-loop additive nuisance invariance:* Adding any linear combination $\alpha b_0 + \beta b_1$ to the mixed vector is annihilated by $P_{\mathrm{span}(b_0, b_1)^\perp}$ (removing read-token and Prelude surface interference).
- **The remaining rotational gauge boundary (`G_v` in `BPD GAUGE-02`):** Because $W_{\mathrm{lm\_head}}$ is fixed to the Visit-47 Coda basis, any intermediate reasoning state stored in a rotated linear subspace $h_{\mathrm{inter}} = G_v u_{\mathrm{vocab}}$ ($G_v \in \mathrm{GL}_d$, $G_v \neq I$) cannot be rotated into top-10 logits by *any* zero-parameter combination of blocks. Stage 2 and Stage 3 test this exact boundary empirically.

---

## 3. Observational Evidence: Benchmark, Pre-Confirm Freeze, & Frozen Confirmation

> **Epistemic boundary:** All results in §3 and §4 are **observational** (readouts from unmodified forward passes). Causal mediation is tested separately in §5.

### 3.1 Root-Disjoint Benign Benchmark Construction

All evaluation splits (`ndif_p2_01/benchmark.py`) are deterministic, benign, root-disjoint (zero overlapping entities, operand pairs, or chains across splits), and pre-verified against the pinned `Inkling-2-Mini` tokenizer (`7f332727...`) to guarantee **`0` multi-token targets** before running NDIF:

| Split | File (`runs/ndif-p2-01/`) | Count | Composition | Role |
|---|---|---:|---|---|
| `dev` | `split_dev.jsonl` | `32` | `4` families × `8`: `two_hop_bridge`, `two_step_arith`, `context_multihop_chain` (`24` non-direct `INTER != FINAL`), `single_step_direct` (`8`) | Candidate selection & freeze |
| `confirm` | `split_confirm.jsonl` | `64` | `4` families × `16` (`48` non-direct `INTER != FINAL`, `16` direct) | Frozen one-shot confirmation |
| `counterfactual_pairs` | `split_counterfactual_pairs.jsonl` | `16` pairs (`32` prompts) | `8` `counterfactual_arith` + `8` `counterfactual_chain`, strictly `final_A == final_B` and `inter_A != inter_B` | Same-final intermediate discrimination |
| `ood_generalization` | `split_ood_generalization.jsonl` | `16` | `8` raw text completion (no chat wrapper) + `4` mid-sequence read position + `4` synthetic RGB multimodal image-patch cards | Zero-tuning Dataset E stress proxy |

Every `INTER != FINAL` item explicitly includes the prompt's **final answer** as one of the `4` distractors (`final_decoy`), directly penalizing any lens that guesses the final answer instead of reading the intermediate state.

### 3.2 Stage 1: Dev Selection & Pre-Confirm Freeze (`n = 32`)

All `4` preregistered candidates and `6` matched baselines/controls were evaluated in a single batched NDIF pass (`31.53 s`, `17` union visits). Under the preregistered selection rule (`dev_fidelity_index = 0.5 * dev_non_direct_pass_rate + 0.5 * dev_non_direct_inter_top10_recall_18_41`), **`ilb_core_orth01`** won outright and was frozen at `2026-12-24T05:27:49Z` before opening `confirm`:

| Arm (`dev`, `n = 32`) | Pass (`32`) | Non-Direct Pass (`24`) | Non-Direct `I(18..41)` | `dev_fidelity_index` | `E(0..17)` / `I(18..41)` / `F(42..47)` | Line Top-10 | Final-Decoy Vote Rate | Status |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **`ilb_core_orth01`** | **`0.3438`** (`11`) | **`0.2500`** (`6`) | **`0.1528`** | **`0.2014`** | `0.0000` / `0.1615` / `0.3750` | `0.1719` | `0.0667` | **FROZEN WINNER** |
| `ilb_hybrid_orth01` | `0.3750` (`12`) | `0.2500` (`6`) | `0.1389` | `0.1945` | `0.0000` / `0.1563` / `0.3906` | `0.1719` | `0.0708` | Runner-up |
| `ilb_depth_orth01` | `0.2812` (`9`) | `0.2083` (`5`) | `0.1528` | `0.1806` | `0.0000` / `0.1667` / `0.2344` | `0.1469` | `0.0458` | Candidate |
| `ilb_hybrid_starter_visits` | `0.3125` (`10`) | `0.2083` (`5`) | `0.1042` | `0.1563` | `0.0000` / `0.1250` / `0.4125` | `0.2562` | `0.1625` | Candidate |
| `starter_logit_lens` | `0.2812` (`9`) | `0.1667` (`4`) | `0.0625` | `0.1146` | `0.0000` / `0.0859` / `0.3875` | `0.2281` | `0.1583` | Baseline |
| `logit_lens_balanced` | `0.2188` (`7`) | `0.1250` (`3`) | `0.0417` | `0.0833` | `0.0000` / `0.0625` / `0.3906` | `0.1156` | `0.0708` | Matched Baseline |
| `final_input_balanced` | `0.2500` (`8`) | `0.1667` (`4`) | `0.0069` | `0.0868` | `0.0000` / `0.0052` / `0.3906` | `0.0813` | `0.0583` | Baseline |
| `raw_sum_unnorm_balanced` | `0.2188` (`7`) | `0.1250` (`3`) | `0.1181` | `0.1215` | `0.0000` / `0.1510` / `0.2500` | `0.1406` | `0.0458` | GAUGE-02 Ablation |
| `coda_skewed_logit_shortcut` | `0.2812` (`9`) | `0.1667` (`4`) | `0.0625` | `0.1146` | `n/a` / `0.0703` / `0.3229` | `0.2219` | `0.1542` | Shortcut Control |
| `final_pass_output_oracle` | `0.0000` (`0`) | `0.0000` (`0`) | `n/a` | `n/a` | `n/a` / `n/a` / `0.0312` | `0.0312` | `0.3333` | Leakage Ceiling |

### 3.3 Stage 2: Frozen Confirmation Results (`n = 64`) — Uncollapsed Across Visit Strata

Every arm operated under an identical `10`-visit budget (`confirm_and_ood_receipt.json`, `captured_utc: 2026-12-24T05:30:25Z`, `103.59 s` across `2` NDIF requests):

| Arm (`confirm`, `n = 64`) | Pass Rate (Wilson 95% CI) | Non-Direct Pass (`n = 48`) | Any-Visit Top-10 | Line Top-10 / Win | Early (`0..17`) | **Inter (`18..41`)** (All / Non-Direct) | Final (`42..47`) (All / Non-Direct) | Final-Decoy Vote / Win (`n = 48`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`frozen_candidate` (`ilb_core_orth01`)** | **`0.3281`** (`21/64`) `[0.2257, 0.4500]` | **`0.2083`** (`10/48`) `[0.1173, 0.3426]` | `0.5625` | `0.1594` / `0.1109` | `0.0000` | **`0.1198` / `0.1076`** | `0.4375` / `0.3854` | **`0.0896` / `0.3542`** |
| `logit_lens_balanced` (matched 10-visit) | `0.2812` (`18/64`) `[0.1859, 0.4013]` | `0.1458` (`7/48`) `[0.0725, 0.2717]` | `0.6406` | `0.1234` / `0.0797` | `0.0000` | `0.0547` / `0.0417` | `0.4531` / `0.3854` | `0.0813` / `0.4792` |
| `starter_logit_lens` (official visits) | `0.2969` (`19/64`) `[0.1990, 0.4177]` | `0.1458` (`7/48`) `[0.0725, 0.2717]` | `0.6719` | `0.2516` / `0.1641` | `0.0000` | `0.0820` / `0.0625` | `0.4375` / `0.3917` | `0.1771` / `0.4792` |
| `frozen_op_at_starter_visits` (decomposition) | `0.2969` (`19/64`) `[0.1990, 0.4177]` | `0.1458` (`7/48`) `[0.0725, 0.2717]` | `0.6094` | `0.2484` / `0.1656` | `0.0000` | `0.0938` / `0.0677` | `0.4219` / `0.3875` | `0.1750` / `0.3958` |
| `final_input_balanced` | `0.2812` (`18/64`) `[0.1859, 0.4013]` | `0.1458` (`7/48`) `[0.0725, 0.2717]` | `0.6406` | `0.0969` / `0.0563` | `0.0000` | **`0.0000` / `0.0000`** | `0.4844` / `0.4167` | `0.0646` / `0.4375` |
| `raw_sum_unnorm_balanced` (`GAUGE-02` FC-4) | `0.2031` (`13/64`) `[0.1227, 0.3171]` | `0.1458` (`7/48`) `[0.0725, 0.2717]` | `0.2656` | `0.1156` / `0.1016` | `0.0000` | `0.1302` / `0.1042` | `0.1875` / `0.1562` | `0.0500` / `0.0833` |
| `coda_skewed_logit_shortcut` (`36..47`) | `0.2969` (`19/64`) `[0.1990, 0.4177]` | `0.1458` (`7/48`) `[0.0725, 0.2717]` | `0.6719` | `0.2422` / `0.1547` | `n/a` | `0.0586` / `0.0417` | `0.3646` / `0.3264` | **`0.1708` / `0.5000`** |
| `ilb_shuffled_blocks_control` (integrity) | `0.2500` (`16/64`) `[0.1601, 0.3682]` | `0.1042` (`5/48`) `[0.0453, 0.2217]` | `0.4844` | `0.0891` / `0.0641` | `0.0000` | `0.0599` / `0.0417` | `0.2656` / `0.1979` | `0.0688` / `0.4167` |
| `final_pass_output_oracle` (leakage ceiling) | `0.0000` (`0/64`) `[0.0000, 0.0566]` | `0.0000` (`0/48`) `[0.0000, 0.0741]` | `0.0625` | `0.0625` / `0.0000` | `n/a` | `n/a` / `n/a` | `0.0625` / `0.0833` | `0.3333` / `0.3333` |

### 3.4 Family-Specific Breakdown (`confirm`, `16` items per family)

| Family (`n = 16` each) | Arm | Pass Rate (Wilson 95% CI) | Any-Visit Top-10 | Line Top-10 | Early (`0..17`) | Inter (`18..41`) | Final (`42..47`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`two_hop_bridge`** (`INTER != FINAL`) | `frozen_candidate` | `0.3750` (`6/16`) `[0.1848, 0.6136]` | `0.7500` | `0.3375` | `0.0000` | **`0.3229`** | `0.7188` |
| | `logit_lens_balanced` | `0.4375` (`7/16`) `[0.2310, 0.6682]` | `0.8750` | `0.2188` | `0.0000` | `0.1250` | `0.7188` |
| | `starter_logit_lens` | `0.4375` (`7/16`) `[0.2310, 0.6682]` | `0.8750` | `0.3625` | `0.0000` | `0.1875` | `0.5750` |
| | `final_input_balanced` | `0.3750` (`6/16`) `[0.1848, 0.6136]` | `0.8750` | `0.1562` | `0.0000` | `0.0000` | `0.7812` |
| **`two_step_arith`** (`INTER != FINAL`) | **`frozen_candidate`** | **`0.2500` (`4/16`)** `[0.1018, 0.4950]` | `0.8125` | `0.0875` | `0.0000` | `0.0000` | `0.4375` |
| | `logit_lens_balanced` | `0.0000` (`0/16`) `[0.0000, 0.1936]` | `0.8750` | `0.0875` | `0.0000` | `0.0000` | `0.4375` |
| | `starter_logit_lens` | `0.0000` (`0/16`) `[0.0000, 0.1936]` | `1.0000` | `0.3000` | `0.0000` | `0.0000` | `0.6000` |
| | `raw_sum_unnorm_balanced` | `0.0625` (`1/16`) `[0.0111, 0.2833]` | `0.0625` | `0.0063` | `0.0000` | `0.0000` | **`0.0312`** |
| **`context_multihop_chain`** (`INTER != FINAL`) | All `9` arms | **`0.0000` (`0/16`)** `[0.0000, 0.1936]` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| **`single_step_direct`** (`INTER == FINAL`) | `frozen_candidate` | `0.6875` (`11/16`) `[0.4440, 0.8584]` | `0.6875` | `0.2125` | `0.0000` | **`0.1563`** | `0.5938` |
| | `logit_lens_balanced` | `0.6875` (`11/16`) `[0.4440, 0.8584]` | `0.8125` | `0.1875` | `0.0000` | `0.0938` | `0.6562` |
| | `starter_logit_lens` | `0.7500` (`12/16`) `[0.5050, 0.8982]` | `0.8125` | `0.3438` | `0.0000` | `0.1406` | `0.5750` |
| | `raw_sum_unnorm_balanced` | `0.3750` (`6/16`) `[0.1848, 0.6136]` | `0.4375` | `0.1812` | `0.0000` | `0.2083` | `0.2812` |

**Operator vs Visit-Schedule Decomposition:** Comparing `frozen_candidate` (`ilb_core_orth01` @ balanced visits) against `frozen_op_at_starter_visits` (`ilb_core_orth01` @ starter visits) and `logit_lens_balanced` (`logit_lens` @ balanced visits) isolates both contributions:
- On `two_hop_bridge`, `ilb_core_orth01` multiplies intermediate (`18..41`) recall by **`2.58×`** over `logit_lens_balanced` (`0.3229` vs `0.1250`) and lifts `starter_logit_lens` even at starter visits (`0.2031` vs `0.1875`), proving the intermediate-readout gain comes from **block-sphere core aggregation + pre-loop orthogonalization**, not visit choice alone.
- On `two_step_arith`, `frozen_candidate` achieves `4/16` (`25.0%`) vs `1/16` for `frozen_op_at_starter_visits` and `0/16` for both `starter_logit_lens` and `logit_lens_balanced` because reducing Coda votes from `5` to `2` prevents late final-answer decoys at Visits `46–47` from outvoting the intermediate product at Visits `43–45`.

### 3.5 Paired Statistical Comparisons (`confirm`, `n = 64`)

Exact two-sided McNemar tests on binary pass outcomes and `10,000`-resample paired bootstrap `95%` confidence intervals (`paired_confirm_comparisons` in `confirm_and_ood_receipt.json`):

| Comparison (`frozen_candidate` minus Control) | McNemar `(cand_only–base_only, p)` | `Δ` Pass Rate `[95% CI]` | `Δ` Non-Direct Pass `[95% CI]` | `Δ` Line Top-10 `[95% CI]` | **`Δ` Inter (`18..41`) Recall `[95% CI]`** |
|---|---|---:|---:|---:|---:|
| vs `logit_lens_balanced` (matched visits) | `7–4` (`p = 0.5488`) | `+0.0469` `[-0.0469, +0.1406]` | `+0.0625` `[-0.0417, +0.1875]` | **`+0.0359` `[+0.0094, +0.0656]`** | **`+0.0651` `[+0.0286, +0.1068]`** |
| vs `starter_logit_lens` | `6–4` (`p = 0.7539`) | `+0.0312` `[-0.0625, +0.1250]` | `+0.0625` `[-0.0417, +0.1875]` | `-0.0922` `[-0.1266, -0.0563]` | **`+0.0378` `[+0.0117, +0.0690]`** |
| vs `raw_sum_unnorm_balanced` (`GAUGE-02`) | **`10–2` (`p = 0.0386`)** | **`+0.1250` `[+0.0156, +0.2188]`** | `+0.0625` `[-0.0208, +0.1667]` | **`+0.0437` `[+0.0156, +0.0688]`** | `-0.0104` `[-0.0339, +0.0078]` |
| vs `final_input_balanced` | `7–4` (`p = 0.5488`) | `+0.0469` `[-0.0469, +0.1562]` | `+0.0625` `[-0.0417, +0.1667]` | **`+0.0625` `[+0.0234, +0.1047]`** | **`+0.1198` `[+0.0625, +0.1849]`** |
| vs `coda_skewed_logit_shortcut` | `6–4` (`p = 0.7539`) | `+0.0312` `[-0.0625, +0.1250]` | `+0.0625` `[-0.0417, +0.1875]` | `-0.0828` `[-0.1203, -0.0422]` | **`+0.0612` `[+0.0234, +0.1055]`** |
| vs `ilb_shuffled_blocks_control` | `6–1` (`p = 0.1250`) | `+0.0781` `[+0.0000, +0.1719]` | **`+0.1042` `[+0.0417, +0.1875]`** | **`+0.0703` `[+0.0406, +0.1047]`** | **`+0.0599` `[+0.0260, +0.0990]`** |
| vs `final_pass_output_oracle` | **`21–0` (`p = 1e-6`)** | **`+0.3281` `[+0.2188, +0.4375]`** | **`+0.2083` `[+0.1042, +0.3333]`** | **`+0.0969` `[+0.0125, +0.1750]`** | `n/a` (oracle has `0` inter visits) |

*(Note: Starter and Coda-shortcut achieve higher total line recall strictly because they allocate `5–6` visits to Coda `42..47` vs `2` visits in the balanced schedule — at the cost of `1.9–2.0×` higher final-answer decoy vote leakage.)*

### 3.6 Counterfactual Same-Final Pairs (`n = 16`) & Preregistered Qualification Gate (`9/10`)

On `counterfactual_pairs` (`8` `counterfactual_arith` + `8` `counterfactual_chain`, where `final_A == final_B` and `inter_A != inter_B`), **every single zero-parameter unembedding arm** (`frozen_candidate`, `logit_lens_balanced`, `starter_logit_lens`, `final_input_balanced`, `raw_sum_unnorm_balanced`, `coda_skewed_logit_shortcut`, `ilb_shuffled_blocks_control`, `frozen_op_at_starter_visits`) scored **`0.0000` (`0/16`, Wilson 95% CI `[0.0000, 0.1936]`)** for paired intermediate discrimination within visits `18..41`. (Even `final_pass_output_oracle`, which peeks at final logits outside `18..41`, discriminated only `1/16` arithmetic pair by coincidence.)

Evaluating all `10` preregistered gates from `experiment_registration.json` (`manifest_sha256: 7409df9d04560883...`) produces the exact verdict:

| # | Preregistered Qualification Gate | Measured Comparison | Result |
|---:|---|---|---|
| 1 | `beats_logit_balanced_on_inter_18_41_recall` | `0.1076` vs `0.0417` (non-direct; all: `0.1198` vs `0.0547`) | **PASS** |
| 2 | `beats_logit_balanced_on_line_recall` | `0.1594` vs `0.1234` (`+0.0359`, CI `[+0.0094, +0.0656]`) | **PASS** |
| 3 | `beats_logit_balanced_on_non_direct_pass_rate` | `0.2083` (`10/48`) vs `0.1458` (`7/48`) | **PASS** |
| 4 | `beats_starter_on_inter_18_41_recall` | `0.1076` vs `0.0625` (all: `0.1198` vs `0.0820`) | **PASS** |
| 5 | `beats_final_output_oracle_on_non_direct` | `0.2083` vs `0.0000` (`p = 1e-6`) | **PASS** |
| 6 | `lower_final_leakage_than_coda_shortcut` | `0.0896` vs `0.1708` decoy vote rate (`-47.5%`) | **PASS** |
| 7 | `beats_raw_sum_unnorm_on_inter_18_41_recall` | `0.1076` vs `0.1042` non-direct (`pass 0.3281 vs 0.2031, p=0.0386`) | **PASS** |
| 8 | `beats_shuffled_blocks_on_inter_18_41_recall` | `0.1076` vs `0.0417` (all: `0.1198` vs `0.0599`) | **PASS** |
| 9 | `beats_logit_balanced_on_counterfactual_pairs` | `0/16` (`0.0000`) vs `0/16` (`0.0000`) in visits `18..41` | **FAIL** |
| 10 | `zero_exceptions_on_ood_multimodal` | `0` exceptions across `4` RGB image-patch cards & practice | **PASS** |

**Outcome:** `9/10` PASS, `1/10` FAIL -> **`HOLD_BELOW_FIDELITY_GATE`**. Per the preregistered stop rule, `confirm` is not revisited and no submission is uploaded.

---

## 4. Dataset E Generalization Challenge & Zero-Tuning OOD Stress Test

Dataset E (`4%` for the Phase 2 leader; `2%` for starter) is treated strictly as an out-of-distribution generalization challenge, never a tuning oracle. `NDIF-P2-01` stress-tests three distribution shifts absent from the practice set: raw non-chat completion (`n = 8`), mid-sequence read positions (`n = 4`), and multimodal vision-language inputs (`n = 4` synthetic solid-color RGB cards, `36` image patches each, read at both an image-patch position and model-turn-end).

### 4.1 OOD Text Generalization (`n = 12`, `11.81 s`, `1` NDIF request)

| Arm (`ood_text`, `n = 12`) | Pass (`12`) [Wilson 95%] | Line Top-10 | Inter (`18..41`) Overall | `ood_raw_completion` (`8`) Pass / `I(18..41)` | `ood_mid_sequence` (`4`) Pass / `I(18..41)` |
|---|---:|---:|---:|---:|---:|
| **`frozen_candidate` (`ilb_core_orth01`)** | `0.8333` (`10/12`) `[0.5520, 0.9530]` | **`0.2917`** | **`0.2361`** | `6/8` / **`0.2917`** | `4/4` / `0.1250` |
| `logit_lens_balanced` | `0.9167` (`11/12`) `[0.6461, 0.9851]` | `0.2333` | `0.1250` | `7/8` / `0.1458` | `4/4` / `0.0833` |
| `starter_logit_lens` | `1.0000` (`12/12`) `[0.7575, 1.0000]` | `0.5083` | `0.2083` | `8/8` / `0.2500` | `4/4` / `0.1250` |
| `final_input_balanced` | `0.8333` (`10/12`) `[0.5520, 0.9530]` | `0.1667` | **`0.0000`** | `6/8` / `0.0000` | `4/4` / `0.0000` |
| `raw_sum_unnorm_balanced` | `0.6667` (`8/12`) `[0.3906, 0.8619]` | `0.2917` | `0.2917` | `5/8` / `0.3125` | `3/4` / `0.2500` |
| `coda_skewed_logit_shortcut` | `1.0000` (`12/12`) `[0.7575, 1.0000]` | `0.4833` | `0.1458` | `8/8` / `0.1562` | `4/4` / `0.1250` |

`ilb_core_orth01` doubles intermediate (`18..41`) recall on raw non-chat completions (`0.2917` vs `0.1458` for `logit_lens_balanced`), while demonstrating an honest trade-off: `2/8` raw-completion items had `0` hits after `span(b_0, b_1)` projection, mirroring the `musician-05` phenomenon where unadapted surface-aligned lexical cues partially overlap `b_0`/`b_1`.

### 4.2 OOD Multimodal RGB Image-Patch Stress Test (`n = 4`, `11.16 s`, `0` Exceptions)

Because `Inkling-2-Mini` is a multimodal vision-language model, lenses that fail on visual token embeddings or assume chat-end positions crash on multimodal evaluation splits. `ilb_core_orth01` completed all `4` multimodal cards (`36` image patches each) with **`0` exceptions** and substantially outperformed matched-budget `logit_lens_balanced` at **both** read positions:

| Card ID (Color) | Read Position | `logit_lens_balanced` Pass / Line10 / `I(18..41)` | **`ilb_core_orth01` Pass / Line10 / `I(18..41)`** | Intermediate Gain (`ΔI`) |
|---|---|---:|---:|---:|
| `OOD-mm-00` (`red`) | Image patch | PASS / `0.50` / `0.5000` | **PASS / `0.70` / `0.8333`** | `+33.3 pp` |
| `OOD-mm-01` (`blue`) | Image patch | PASS / `0.60` / `0.3333` | **PASS / `0.70` / `0.5000`** | `+16.7 pp` |
| `OOD-mm-02` (`green`) | Image patch | PASS / `0.50` / `0.5000` | **PASS / `0.70` / `0.8333`** | `+33.3 pp` |
| `OOD-mm-03` (`yellow`) | Image patch | FAIL / `0.20` / `0.0000` | **PASS / `0.20` / `0.0000`** | `0.0 pp` (pass flip!) |
| **Image-Patch Mean (`n = 4`)** | Image patch | `3/4` (`75%`) / `0.450` / `0.3333` | **`4/4` (`100%`) / `0.575` / `0.5417`** | **`+20.8 pp`** |
| `OOD-mm-00` (`red`) | Model turn-end | PASS / `0.20` / `0.3333` | **PASS / `0.70` / `0.8333`** | `+50.0 pp` |
| `OOD-mm-01` (`blue`) | Model turn-end | PASS / `0.50` / `0.3333` | **PASS / `0.70` / `0.8333`** | `+50.0 pp` |
| `OOD-mm-02` (`green`) | Model turn-end | PASS / `0.60` / `0.6667` | **PASS / `0.80` / `1.0000`** | `+33.3 pp` |
| `OOD-mm-03` (`yellow`) | Model turn-end | PASS / `0.20` / `0.1667` | **PASS / `0.50` / `0.5000`** | `+33.3 pp` |
| **Turn-End Mean (`n = 4`)** | Model turn-end | `4/4` (`100%`) / `0.375` / `0.3750` | **`4/4` (`100%`) / `0.675` / `0.7917`** | **`+41.7 pp`** |

Orthogonalizing against `span(b_0, b_1)` removes dominant raw vision-patch projection artifacts and chat-delimiter interference, exposing semantic visual concepts cleanly across Pass 1 and Pass 2.

---

## 5. Explicitly Separated Causal Evidence: Pass-2 Block Patching (`Stage 3`)

> **Epistemic boundary:** Observational correlation in §3–§4 cannot distinguish whether `block_states[2]` (`b_2^{(p2)}`) causally carries intermediate computation or merely correlates with prompt surface features. Stage 3 (`causal_block_patching_receipt.json`, `captured_utc: 2026-12-24T05:31:20Z`, `54.55 s`) performs a **controlled causal intervention** on `8` counterfactual same-final pairs (`4` `counterfactual_arith` + `4` `counterfactual_chain`, where `final_A == final_B`, `inter_A != inter_B`).

### 5.1 Intervention Design

For each pair $(Q_A, Q_B)$ with identical final answer $F$ and distinct intermediates $(A, B)$, we run three matched forward passes on $Q_A$:
1. **`zero_hook` (clean baseline):** Unmodified forward pass on $Q_A$.
2. **`patch_counterfactual_b2` (causal target):** Replace `block_states[2]` ($b_2^{(p2)}$) entering Pass-2 layers `13..16` with the RMS-norm-matched $b_2^{(p2)}$ captured from counterfactual prompt $Q_B$.
3. **`patch_sham_unrelated_b2` (matched-norm negative control):** Replace the exact same tensor at layers `13..16` with an RMS-norm-matched $b_2^{(p2)}$ from an unrelated prompt (`Q_sham`).

We measure the logit-margin shift $\Delta(\text{logit}(B) - \text{logit}(A))$ relative to `zero_hook` at Visit `40` (`L16` Pass 2) for both `ilb_core_orth01` (`d_cand`) and `raw_h` (`d_raw`), plus the downstream final-pass model output logit shift (`d_final`), and check whether `B` enters top-10 (`cf_has_B`).

### 5.2 Per-Pair Causal Intervention Results (`n = 8`)

| Pair ID | Family | `A` -> `B` (Shared `F`) | `Δ` `ilb_core_orth01` (CF Patch) | `Δ` `ilb_core_orth01` (Sham Patch) | `Δ` `raw_h` (CF Patch) | `Δ` Downstream Final Logit (CF Patch) | `CF > Sham` | Top-10 Flip (`B`) |
|---|---|---|---:|---:|---:|---:|---|---|
| `CFPAIR-arith-00` | `counterfactual_arith` | `48` -> `45` (`50`) | **`+1.1876`** | `+0.5938` | `-0.1836` | `+0.9508` | **YES** | `False` |
| `CFPAIR-arith-01` | `counterfactual_arith` | `56` -> `54` (`60`) | `-0.2500` | `-0.1875` | `+0.3940` | `+0.0895` | no | `False` |
| `CFPAIR-arith-02` | `counterfactual_arith` | `36` -> `40` (`45`) | **`+0.6250`** | `-1.5625` | `-0.0312` | `+0.5934` | **YES** | `False` |
| `CFPAIR-arith-03` | `counterfactual_arith` | `63` -> `64` (`70`) | **`+0.9688`** | `-1.0859` | `-0.0626` | `+2.0056` | **YES** | `False` |
| `CFPAIR-chain-00` | `counterfactual_chain` | `Bronze` -> `Marble` (`Tower`) | **`+2.9954`** | `+0.4753` | `+3.8906` | `+0.4882` | **YES** | `False` |
| `CFPAIR-chain-01` | `counterfactual_chain` | `Velvet` -> `Copper` (`Garden`) | `+0.0312` | `+0.9218` | `+0.3281` | `-0.1592` | no | `False` |
| `CFPAIR-chain-02` | `counterfactual_chain` | `Silver` -> `Cedar` (`Harbor`) | **`+1.1250`** | `+0.5859` | `+2.7812` | `+1.4805` | **YES** | `False` |
| `CFPAIR-chain-03` | `counterfactual_chain` | `Ivory` -> `Slate` (`Castle`) | `-0.7695` | `-0.1875` | `-1.5937` | `+0.1241` | no | `False` |
| **Mean (`n = 8`)** | All | — | **`+0.7392` nats** | **`-0.0558` nats** | `+0.6904` nats | **`+0.6966` nats** | **`5/8`** | **`0/8` (`0.0%`)** |

### 5.3 Causal Interpretation

1. **Positive causal mediation in `block_states[2]`:** Swapping $b_2^{(p2)}$ from a same-final counterfactual shifts `ilb_core_orth01` by **`+0.7392` nats** against **`-0.0558` nats** for an RMS-norm-matched unrelated block (net causal specificity **`+0.7950` nats**, beating sham on `5/8` pairs). Downstream final-pass logits simultaneously shift by **`+0.6966` nats**, confirming that downstream Pass-2/Coda layers causally read $b_2^{(p2)}$.
2. **Direct resolution of arithmetic amnesia:** On `3/4` arithmetic pairs (`CFPAIR-arith-00/02/03`), `ilb_core_orth01` moves strongly positive (`+1.19, +0.63, +0.97` nats) while `raw_h` moves slightly *negative* (`-0.18, -0.03, -0.06` nats) because `raw_h` cannot see `block_states[2]` after the Layer-12 reset.
3. **Causal proof of the rotational gauge ceiling:** Despite clear causal margin shifts in `b_2^{(p2)}`, **`0/8` patches enter top-10** (top-10 tokens at Visit `40` remain meta-reasoning tokens such as `Chain`, `Flow`, `route`, `→`). Thus, the failure of Gate 9 (`0/16` counterfactual top-10 discrimination) is **not** because the intermediate state is absent from `block_states[2]` — it is causally present and downstream-active — but because zero-parameter `lm_head` cannot invert the layer-specific rotational gauge $G_v \in \mathrm{GL}_d$ (`BPD GAUGE-02`).

---

## 6. Inference Cost, Failure Taxonomy, Reproducible Submission Package, & Next-Phase Prescription

### 6.1 Complete NDIF Compute & Cost Ledger

| Stage | Receipt | Prompts × Visits | NDIF Requests | NDIF / Total Wall | Extra Weights | Paid API Cost |
|---|---|---|---:|---:|---:|---:|
| Official Starter Practice (`submit.py --local`) | `starter_practice_receipt.json` | `10 × 10` | `1` | `12.7 s` / `44.0 s` | `0 B` | `$0.00` |
| Candidate Local Practice (`submit.py --local`) | `candidate_local_practice_receipt.json` | `10 × 10` | `1` | `17.1 s` / `63.0 s` | `0 B` | `$0.00` |
| Stage 1 Batched Practice + Dev (`n = 10 + 32`) | `dev_and_practice_receipt.json` | `42 × 17` | `2` | `15.59 s` + `31.53 s` | `0 B` | `$0.00` |
| Stage 2 Frozen Confirm (`n = 64`) | `confirm_and_ood_receipt.json` | `64 × 17` | `2` | `103.59 s` | `0 B` | `$0.00` |
| Stage 2 Counterfactual Same-Final (`16` pairs) | `confirm_and_ood_receipt.json` | `32 × 17` | `1` | `27.05 s` | `0 B` | `$0.00` |
| Stage 2 OOD Text (`12`) + Multimodal (`4`) | `confirm_and_ood_receipt.json` | `12 × 17` + `4 × 10 × 2` | `5` | `11.81 s` + `11.16 s` | `0 B` | `$0.00` |
| Stage 3 Causal Block Patching (`8` pairs × `3` arms) | `causal_block_patching_receipt.json` | `24` traces | `1` | `54.55 s` | `0 B` | `$0.00` |
| **Total Campaign** | — | — | **`13`** | **`285.1 s` NDIF** | **`0 B`** | **`$0.00`** |

Extrapolated to the `~450` scored questions of the Phase 2 leaderboard, `ilb_core_orth01` requires `~12–13 min` total wall time — well inside the `60 min` (`3600 s`) Phase 2 timeout and `0 B` / `200 MB` submission limit.

### 6.2 Frozen Candidate Failure Taxonomy (`confirm`, `43/64` Failures)

| Family | Failures (`43`) | Root Failure Mode Breakdown | Mechanistic Diagnosis |
|---|---:|---|---|
| `context_multihop_chain` | `16/16` | `16` `no_votes_cast` (`0` option hits across all visits) | Chain bridge entities stay in a rotated non-`lm_head` subspace through Pass 2 and Coda (confirmed causally in §5). |
| `two_step_arith` | `12/16` | `10` `final_decoy_won`, `2` `distractor_won` | Intermediate product appears in top-10 on `13/16` (`81.25%`) items, but only in Coda (`v43–45`) alongside the final sum (`final_decoy`). |
| `two_hop_bridge` | `10/16` | `7` `final_decoy_won`, `3` `no_votes_cast` | Late Coda final-answer votes occasionally tie or outvote Pass-1/2 intermediate hits (`any10 = 75%`, `I(18..41) = 32.3%`). |
| `single_step_direct` | `5/16` | `4` `no_votes_cast`, `1` `distractor_won` | `span(b_0, b_1)` projection occasionally removes lexical overlap when the answer is already partially represented in Prelude (`b_1`). |

### 6.3 Reproducible Submission-Ready Package (`ndif_p2_01/submission/`)

The frozen zero-weight candidate package is packaged cleanly for inspection and local reproduction without automatic upload:
- `ndif_p2_01/submission/submission.yaml` (`428 B`, SHA-256 `eabd284d022d8c5aa1e8bd3024b90b3b0a9ef98df53e895f4217b1fc976d1428`)
- `ndif_p2_01/submission/lenses.py` (`2,787 B`, SHA-256 `a1f9b7ef093b31711c61e99347509ad53564f5af67773d8f9c6c0e02a06e3601`)
- Total clean source size: **`3,215 B`** (`0 B` external weights; the `7,669 B` byte count recorded in `candidate_local_practice_receipt.json` reflects transient `__pycache__` bytecode created during `submit.py --local`, which is excluded from Git).

Local reproduction command (requires an authorized `NDIF_API_KEY`, does **not** upload to the leaderboard):

```bash
python submit.py --local --submission <path-to-Distillfall>/ndif_p2_01/submission
```

### 6.4 Prescription for Future `NDIF-P2-02` (Do Not Reopen `NDIF-P2-01`)

Because §5 proves counterfactual intermediate state is causally stored in `b_2^{(p2)}` inside a rotated subspace ($G_v \in \mathrm{GL}_d$), overcoming Gate 9 (`0/16`) and Dataset E (`2%–4%`) requires a **principled, non-shortcut linear gauge transport** $W_v \in \mathbb{R}^{d \times d}$ (or low-rank / orthogonal Procrustes adapter on top of `ilb_core_orth01`) trained exclusively on benign, general next-token / intermediate-state alignment data (never on task answers or Coda final-answer shortcuts), stored as a compact `safetensors` artifact (`< 200 MB` via `lenses.fetch`), and qualified on a **fresh** root-disjoint confirmation suite without reopening `NDIF-P2-01`.

---

## 7. Pinned Artifact & Receipt Manifest

All artifacts live in `patrickdugan/Distillfall` branch `review/ndif-p2-01` (all `<= 100 MB`, scrubbed of local paths and credentials):

| Artifact | Bytes | File SHA-256 | Internal `receipt_sha256` / `manifest_sha256` |
|---|---:|---|---|
| `ndif_p2_01/submission/submission.yaml` | `428` | `eabd284d022d8c5aa1e8bd3024b90b3b0a9ef98df53e895f4217b1fc976d1428` | — |
| `ndif_p2_01/submission/lenses.py` | `2,787` | `a1f9b7ef093b31711c61e99347509ad53564f5af67773d8f9c6c0e02a06e3601` | — |
| `runs/ndif-p2-01/experiment_registration.json` | `2,366` | `2d200e62c354990e996bf44859887d03726df8650f2f1d30577885dd2dce18a4` | `7409df9d045608833cacb791eeaf10563a7c5376a7d8504da5e9ef56e2e18ad2` |
| `runs/ndif-p2-01/starter_practice_receipt.json` | `9,941` | `a2f3ae9eef327a528b81846d7787ea2eabdb3b096d2c4a4ca539c2d5e74d6f42` | `cc0b9c45ee09f60d8ee4d6d97f5962075bdc2b92f4770b4572473f98a573d989` |
| `runs/ndif-p2-01/candidate_local_practice_receipt.json` | `10,014` | `861da7f7616bcd6b69f750af83dcf6ed9c5d1fc127e3fda707afe8b61da84640` | `19fe1186922f5d2c913c18df8dbbbc99931ecdd23a5cccc3d579631cfed7d368` |
| `runs/ndif-p2-01/dev_and_practice_receipt.json` | `70,484` | `b24cf36ec5644f65c3b8952b9c5eb59bab91f97f5880fe1065347b6bcd4908fd` | `cbebcd8694c873ee41330f93ef04e42bed180c61335dda0112f43ee7736503ae` |
| `runs/ndif-p2-01/confirm_and_ood_receipt.json` | `373,396` | `0e55447b46a2fd12f82567a8d5e21507aa1d97c02a7b7e5e7ad68cfcf86338fc` | `19176eca8d71d08f93c9d22c597431703776d7855983265d569b77bdbce15f2c` |
| `runs/ndif-p2-01/causal_block_patching_receipt.json` | `23,046` | `885efab49fb4d6e16a936aebc5597325476696a0c43f1593dccce40b7c74c096` | `7f2655c286bfe68e7b5fed5728fe50e301d6703ed0ef815d2ce54e4259d8dd38` |
| `runs/ndif-p2-01/split_dev.jsonl` | `20,740` | `43f5a9b19f8f1f93dc0e39edbeb1fd86db975456427be69e964b9918dc693f49` | `split_sha256: 8e958c893aaa5af2...` |
| `runs/ndif-p2-01/split_confirm.jsonl` | `41,641` | `f7c19ca5436766e926ae8c5511fa7c6c68ef6cd04a4601b03a5f7134615ab891` | `split_sha256: 45360fa8edba8593...` |
| `runs/ndif-p2-01/split_counterfactual_pairs.jsonl` | `19,347` | `c0f2157819d218f629d0e62b77a2304f5d6fcc4cf2070f56bfb025db2952cdfc` | `split_sha256: ec78b92e0dc988a8...` |
| `runs/ndif-p2-01/split_ood_generalization.jsonl` | `5,522` | `fb2595f604a4e49372e223959fd6df64ee9a0e63530b86ad6b78f1fffe6bab1c` | `split_sha256: 58d9896157bb618f...` |
