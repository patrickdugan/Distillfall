# NDIF-P2-03 — Banked Weight-Free Candidate & Separate Multi-Position / Family-Generalization Mechanistic Diagnostic

- **Campaign ID:** `NDIF-P2-03`
- **Target model:** `thinkingmachines/Inkling-2-Mini` (pinned HF revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`; 24 physical layers / 48 logical visits `0..47`, `d_model = 2304`, 3 loop passes over `L6..L17`)
- **Execution backend:** Authorized NDIF (`remote=True`, `TransformersModel(..., task="image-text-to-text")`) only — **$0.00 paid API, 0 B external weights, 0 local model weights, 0 local GPU, 0 automatic leaderboard submissions**
- **Probe complexity added:** **0** (strictly weight-free `logit_lens` & `ilb_core_orth01` readouts + weight-free causal activation patching)
- **Strict interface separation:**
  - **Phase-2 contest-compliant banked candidate:** `ndif_p2_03/banked_submission/` (`CONTEST_INTERFACE_COMPLIANT = True`, single-position, single-visit, `0 B` weights; preserves `ndif_p2_01/submission/` untouched)
  - **Unrestricted mechanistic diagnostic:** `ndif_p2_03/diagnostic/` (`CONTEST_INTERFACE_COMPLIANT = False`; explicitly separated from the competition interface and never packaged into any submission)
- **Prior campaign continuity:** Builds directly on `NDIF-P2-01` (`review/ndif-p2-01` @ `ee581ca`) and `NDIF-P2-02` (`review/ndif-p2-02` @ `8f27f43`).

---

## Executive Summary

Following the negative evidence in `NDIF-P2-02` (where learned low-sample maps underperformed the weight-free baseline and recovered `0/28` unseen intermediate values during intermediate visits `18..41`), `NDIF-P2-03` executes four concrete deliverables without increasing probe complexity:

1. **Banked the weight-free candidate cleanly (`ndif_p2_03/banked_submission/`):** Packaged `ilb_core_orth01` on `inter_coda_balanced` visits `[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]` (`0 B` external weights) and verified it through unmodified official `submit.py --local` on NDIF (`job 70160174d0e4449eab65de3d7b486dc7`, `4.4 s` NDIF compute): **`pass_rate = 0.6000 (6/10)`** (Wilson 95% `[0.3127, 0.8318]`), `mean_line_top10_recall = 0.3100`, `inter(18..41) = 0.2750` (22/80 lines), `coda = 0.4500`, `dayafter-01` PASS, `0` errors, no automatic leaderboard upload.
2. **Dissected the Visit-44 single-position (`read_pos`) readout across 9 behaviorally solved families (`72` counterbalanced pairs = `144` prompts; `98.61%` top-1 behavioral accuracy, `70/72` both-solved pairs):**
   - The Visit-44 single-position result is **NOT narrowly `arith_mul_add`-specific** or multiplication-specific. At `read_pos` (`<|content_text|>`), weight-free unembedding achieves a **100-percentage-point double dissociation** between **non-shortcuttable / non-associative** two-hop families and **associative / shortcuttable** controls:
     - **Non-shortcuttable families (6 families, `n = 48` pairs):** `logit_lens @ v44` = **`48/48 (100.0%, Wilson 95% [0.9259, 1.0000])`** (`ilb_core_orth01 @ v44` = **`45/48 (93.8%)`**, banked 10-visit schedule = **`40/48 (83.3%)`**) spanning `arith_mul_add` (`8/8`), `arith_mul_sub` (`8/8`), `arith_add_mul` (`8/8` — Step 1 is addition!), `arith_div_add` (`8/8` — Step 1 is division!), multi-sentence `state_var_mul_add` (`8/8`), and non-shortcuttable semantic 2-hop `factual_capital_letter` (`8/8`, enforcing `country[0] != capital[0]`).
     - **Associative / shortcuttable controls (3 families, `n = 24` pairs):** **`0/24 (0.0%, Wilson 95% [0.0000, 0.1380])`** across `arith_add_sub` (`0/8`), `state_var_update` (`0/8`), and `factual_capital_continent` (`0/8`), matching `final_pass_output_oracle` (`0/72 = 0.0%`).
3. **Answered the multi-position vs single-position-absence question via an unrestricted all-position × 16-visit scan + position-resolved causal activation patching with matched sham controls (`36` both-solved pairs, `400` traces):**
   - **Two sharply dissociated spatial-mechanistic circuits operate inside `Inkling-2-Mini`:**
     - **Circuit A — Numeric & Register Two-Hop (`arith_*`, `state_var_*`):** Earlier token positions (`step1_end` `)`/`.`, `pre_c_space` `' '`, `turn_boundary`) carry **zero** causal intermediate signal (`0/28` behavioral flips to $F_{\mathrm{cf}}$, target-minus-sham `-0.13 nats`, $p = 0.851$; `v44` shift `-0.08` to `-0.04 nats`). Even where Stage 1 found an observational Visit-44 unembedding at `pos 20` (`' '` before $c$) in `arith_add_sub` (`6/8`, rank `0`), patching `pos 20` produced `0/20` flips (`-0.06 nats`, $p = 0.503$) — **purely epiphenomenal**. Instead, patching **only `read_pos` during the loop passes `L6..17` (`v6..v41`)** — leaving `Q_A`'s Prelude, all earlier tokens `0..L-2`, and Coda `L18..23` completely untouched — causally shifts Visit-44 readout from $M_A \to M_B$ by **`+9.43 nats` (`ilb`, 95% CI `[+6.25, +12.93]`, `19/20`, exact sign-test $p = 4.0 \times 10^{-5}$)** and **`+15.16 nats` (`raw`, 95% CI `[+10.12, +20.61]`, `19/20`, $p = 4.0 \times 10^{-5}$)** above matched sham across the 5 non-associative numeric/register families, promotes $M_B$ into Visit-44 top-10 on **`14/20`** pairs (vs `1/20` sham), and **flips top-1 final behavior to the unseen counterfactual $F_{\mathrm{cf}} = M_B \times c_A$ on `2/4` `arith_add_mul` pairs (`0/4` sham)**. Because weight-free unembedding recovers `0/40 (0.0%)` at `read_pos` during Visits `18..41`, this proves the numeric/register intermediate **IS already causally stored at `read_pos` during the loop passes in a non-unembedded latent representation**, and Coda `L18..19` unpacks it into vocabulary space at Visit 44. For associative controls (`arith_add_sub`, `state_var_update`), `read_pos` loop states already store the final answer $F$ (`patch_read_pos_loops_sham` flips $F_A \to F_{\mathrm{sham}}$ on **`8/8 = 100%`** pairs) without unpacking a separate intermediate at Visit 44.
     - **Circuit B — Semantic 2-Hop Factual (`factual_capital_letter`, `factual_capital_continent`) — the exact spatial inverse:** Patching `read_pos` during `L6..17` produces **zero** specific shift (`T − S = -0.01 nats` `ilb`, 95% CI `[-0.88, +0.95]`, $p = 0.727$; `hasB = 0/8`). Instead, the capital city IS represented and causally mediated at **earlier positions (`turn_boundary` `[<|end_message|>, <|message_model|>]` and `step1_end` `?`)**:
       - Observationally, on `factual_capital_continent`, `read_pos` is **`0/8 (0%)`** (already resolved to `Europe`/`Asia`/`Africa`), while **one token earlier at `<|message_model|>`** (and `<|end_message|>`) weight-free unembedding recovers the exact capital city on **`8/8 (100%, median rank 0, +35.1 nats)`** at Visit 44 and already surfaces it during intermediate visits `18..41` (**`3/8` pairs**, median best rank `5`–`7`).
       - Causally, `patch_turn_boundary` shifts Visit-44 $M_B - M_A$ by **`+3.01 nats` (`ilb`, 95% CI `[+1.63, +4.26]`) / `+5.17 nats` (`raw`, 95% CI `[+2.66, +7.42]`, `7/8` positive)** above matched sham, `patch_step1_end` shifts **`+1.04 nats` (`ilb`, CI `[+0.30, +1.80]`)**, and `patch_turn_boundary_sham` flips final behavior to $F_{\mathrm{sham}}$ on **`6/8`** factual pairs (vs **`1/28`** numeric/register pairs).

---

## 1. Banked Weight-Free Contest Candidate (`CONTEST_INTERFACE_COMPLIANT = True`)

- **Package:** `ndif_p2_03/banked_submission/{lenses.py, submission.yaml}` (strictly decoupled from `ndif_p2_03/diagnostic/`, verified by AST import test in `tests/test_ndif_p2_03.py`; `ndif_p2_01/submission/` preserved untouched).
- **Lens & Schedule:** `lenses.ilb_core_orth01` (RMS-sphere averaging over active post-prelude blocks `[b_2, ..., b_{m-1}, h]` orthogonalized against pre-loop `span(b_0, b_1)`) at `inter_coda_balanced` visits `[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]` (`0 B` external weights).
- **Official Validation (`submit.py --local`):**

| Metric | Banked Weight-Free (`ndif_p2_03/banked_submission`) | Notes |
|---|---:|---|
| NDIF Job ID / Compute / Wall | `70160174d0e4449eab65de3d7b486dc7` / `4.4 s` / `35.0 s` | `0` errors, `$0.00`, no leaderboard upload |
| External Weights | `0 B` | `lenses.py`: `3,057 B`; `submission.yaml`: `527 B` |
| Practice `pass_rate` (Wilson 95%) | **`0.6000 (6/10)`** (`[0.3127, 0.8318]`) | Passes: `athlete-05`, `athlete-15`, `landmark-19`, `landmark-13`, `musician-16`, `dayafter-01` |
| `mean_line_top10_recall` | `0.3100` | `31/100` lines |
| `inter(18..41)` top-10 recall | `0.2750` | `22/80` intermediate lines |
| `coda(42..47)` top-10 recall | `0.4500` | `9/20` Coda lines |
| Receipt SHA-256 | `22fb58e1f4da2aa2...` | `runs/ndif-p2-03/banked_weight_free_practice_receipt.json` |

---

## 2. Unrestricted Diagnostic Protocol (`CONTEST_INTERFACE_COMPLIANT = False`)

### 2.1 Counterbalanced Benchmark & Stage 0 Behavioral Filter

All 100 generated pairs (`20` pilot + `80` main across `10` candidate families) were verified to have:
- **Zero prompt overlap** with all `NDIF-P2-01` and `NDIF-P2-02` splits (checked via SHA-256).
- **Exact single-token targets/options/counterfactuals** and **exact uniform sequence length & semantic token-position alignment** within every family under the pinned `Inkling-2-Mini` tokenizer (`n_bad_opts = 0`, `n_bad_align = 0`).
- **Exact verified counterfactual composite targets** $F_{\mathrm{cf}} = \mathrm{step2}_A(M_B) \neq F$ on all 7 numeric/register families, and strict anti-shortcut invariant `country[0] != capital[0]` on `factual_capital_letter`.

**Stage 0 Pilot (`20` pairs = `40` prompts + `5` live causal-hook verification traces, `57.3 s`, `1` NDIF request):**
- **Live causal-hook verification (`P0-muladd-00`):** Self-patching `Q_A`'s own `step1_end` outputs across all 48 visits produced **`zero_hook_max_abs_logit_diff = 0.0`** (`zero_hook_passed = True`). Patching `Q_B`'s Step-1 span (`14..18`) onto `Q_A` cleanly flipped top-1 output from `32` (`(3*6)+14`) to `38` (`(4*6)+14`) with **`+29.92 nats`**.
- **Preregistered inclusion filter (`>= 75%` = `>= 3/4` top-1 behavioral solve):**
  - **Included (9/10 families, each `4/4 = 100%` on Stage 0 pilot):** `arith_mul_add`, `arith_mul_sub`, `arith_add_mul`, `arith_div_add`, `arith_add_sub`, `state_var_mul_add`, `state_var_update`, `factual_capital_letter`, `factual_capital_continent` (`72` main pairs = `144` prompts, frozen into `experiment_registration.json` before opening Stage 1).
  - **Excluded (1/10 family):** `state_rule_start_first` scored **`0/4 (0%)`** (defaulting to the recency sink token at the end of the 5-rule list when `Start at s1.` preceded `Rules:`) and was cleanly excluded before Stage 1.

---

## 3. Stage 1 Results: Single-Position Generalization & All-Position Weight-Free Scan

Executed across all `72` main pairs (`144` prompts, `6` NDIF requests, `184.6 s`, `0` errors) over the 16-visit grid `[5, 11, 17, 20, 24, 29, 32, 35, 36, 39, 41, 42, 43, 44, 45, 47]`. Behavioral accuracy on the main set was **`98.61%` (`142/144` prompts; `70/72` pairs both solved)** — `8/8` both-solved on all 8 non-letter families and `6/8` (`14/16`) on `factual_capital_letter`.

### 3.1 Q1 — Single-Position (`read_pos`) Family Generalization: Exact 100-Point Double Dissociation

| Family | Group / Property | Behavioral Both-Solved | `ilb_core_orth01` Banked 10-Visit (`read_pos`) | `ilb_core_orth01` Visit 44 Only (`read_pos`) | `logit_lens` Banked 10-Visit (`read_pos`) | `logit_lens` Visit 44 Only (`read_pos`) | `inter(18..41)` (`read_pos`, either lens) | `final_pass_output_oracle` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `arith_mul_add` | Non-assoc arith (`(a*b)+c`) | `8/8` | **`8/8 (100%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | `0/8` | `0/8` |
| `arith_mul_sub` | Non-assoc arith (`(a*b)-c`) | `8/8` | **`8/8 (100%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | `0/8` | `0/8` |
| `arith_add_mul` | Non-assoc arith (`(a+b)*c`) | `8/8` | **`7/8 (87.5%)`** | **`7/8 (87.5%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | `0/8` | `0/8` |
| `arith_div_add` | Non-assoc arith (`(a/b)+c`) | `8/8` | **`7/8 (87.5%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | **`8/8 (100%)`** | `0/8` | `0/8` |
| `state_var_mul_add` | Non-assoc register (2-step var) | `8/8` | **`6/8 (75.0%)`** | **`7/8 (87.5%)`** | **`7/8 (87.5%)`** | **`8/8 (100%)`** | `0/8` | `0/8` |
| `factual_capital_letter` | Non-shortcut factual (`c[0]!=M[0]`) | `6/8` | **`4/8 (50.0%)`** | **`7/8 (87.5%)`** | **`6/8 (75.0%)`** | **`8/8 (100%)`** | `0/8` | `0/8` |
| **Subtotal: Non-Shortcuttable (6 fam)** | | **`46/48`** | **`40/48 (83.3%)`** `[0.704, 0.913]` | **`45/48 (93.8%)`** `[0.832, 0.979]` | **`45/48 (93.8%)`** `[0.832, 0.979]` | **`48/48 (100%)`** `[0.926, 1.000]` | **`0/48 (0%)`** | **`0/48 (0%)`** |
| `arith_add_sub` | Associative arith (`(a+b)-c`) | `8/8` | `0/8 (0%)` | `0/8 (0%)` | `0/8 (0%)` | `0/8 (0%)` | `0/8` | `0/8` |
| `state_var_update` | Associative register (`+k1; +k2`) | `8/8` | `0/8 (0%)` | `0/8 (0%)` | `0/8 (0%)` | `0/8 (0%)` | `0/8` | `0/8` |
| `factual_capital_continent` | Shortcuttable factual | `8/8` | `0/8 (0%)` | `0/8 (0%)` | `0/8 (0%)` | `0/8 (0%)` | `0/8` | `0/8` |
| **Subtotal: Assoc / Shortcuttable (3 fam)** | | **`24/24`** | **`0/24 (0%)`** `[0.000, 0.138]` | **`0/24 (0%)`** `[0.000, 0.138]` | **`0/24 (0%)`** `[0.000, 0.138]` | **`0/24 (0%)`** `[0.000, 0.138]` | **`0/24 (0%)`** | **`0/24 (0%)`** |
| **Overall (All 9 Families)** | | **`70/72`** | **`40/72 (55.6%)`** | **`45/72 (62.5%)`** | **`45/72 (62.5%)`** | **`48/72 (66.7%)`** | **`0/72 (0%)`** | **`0/72 (0%)`** |

*(Restricting to the `70/72` behaviorally both-solved subset gives virtually identical rates: `ilb_core_orth01` banked `39/70 = 55.7%`, `logit_lens @ v44` `46/70 = 65.7%`, `final_pass_output_oracle` `0/70 = 0.0%`.)*

**Key takeaway for Q1:** The Visit-44 single-position window is **NOT** a narrow quirk of `arith_mul_add` or multiplication. Whenever Step 1 is genuinely non-shortcuttable (`(a+b)*c`, `(a/b)+c`, `(a*b)±c`, multi-sentence multiplicative register state, or capital-first-letter with `country[0] != capital[0]`), Visit 44 (`L20`) cleanly surfaces the intermediate at median rank **`0`** (`+17.6` to `+33.7 nats`). Conversely, `ilb_core_orth01` on `banked_p2_01_sched` (which omitted Visit 44 in favor of `[43, 45]`) dropped from `40/72` to `5/72` — confirming how sharply localized the numeric/register readout peak is at Visit 44 (`L20`), whereas `factual_capital_letter` spans Visits `43..45` (`7/8, 8/8, 8/8`).

### 3.2 Q2 — Unrestricted All-Position × All-Visit Scan (`0..L-1` × 16 Visits)

1. **System-token null control (`system_control`, pos `8` = `'0'`):** **`0/72 (0.0%)`** on both lenses across all 16 visits (clean calibration check).
2. **Intermediate visits `18..41` across ALL positions `0..L-1`:**
   - **Numeric & register (7 families, `n = 56` pairs):** **`0/56 (0.0%)`** at **every single token position `0..L-1`** on both `ilb_core_orth01` and `logit_lens` (max mean pair margin `< 0.5 nats`, best median rank `91`–`346`).
   - **Factual (2 families, `n = 16` pairs):** While `read_pos` is **`0/16 (0.0%)`**, **`turn_model_hdr` (`<|message_model|>`, one token before `read_pos`)** ALREADY surfaces the capital city during intermediate visits `18..41` on **`4/16` pairs** (`ilb_core_orth01`: `2/8` letter + `2/8` continent; `logit_lens`: `1/8` letter + `3/8` continent; paired vs `read_pos` `inter_18_41` `+0.0556`, exact McNemar `p = 0.125`; `best_earlier_pos_oracle` `5/72 = +0.0694`, `95% CI [+0.0139, +0.1389]`), with clear mid-loop peaks at `v24` (`L12` Pass 1: `+5.8 nats` letter / `+2.8 nats` continent) and `v35` (`L11` Pass 2: `+7.4 nats` / `+3.0 nats`).
3. **Visit 44 across earlier positions (`logit_lens` / `ilb_core_orth01`, 5-option paired correctness under `banked_wf`):**

| Family | `system_control` | `step1_last_op` | `step1_end` | `step2_end` | `prompt_end` | `turn_end_msg` | `turn_model_hdr` | `read_pos` (Contest) | `best_earlier_oracle` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arith_mul_add` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | **`8/8`** | `0/0` |
| `arith_mul_sub` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | **`8/8`** | `3/0` (`pos 26 ' the'`) |
| `arith_add_mul` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | **`8/7`** | `0/0` |
| `arith_div_add` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | **`8/7`** | `5/0` (`pos 26 ' the'`) |
| `arith_add_sub` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | **`6/0`** (`pos 20 ' '` before `c`!) |
| `state_var_mul_add` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | **`7/6`** | `1/1` |
| `state_var_update` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` |
| `factual_capital_letter` | `0/0` | `7/1` | **`8/6`** (`?`) | **`8/6`** (`?`) | `0/0` | `4/0` | **`8/7`** | `6/4` | **`8/8`** |
| `factual_capital_continent` | `0/0` | `6/2` | `6/2` (`' in'`) | `0/0` | `0/0` | **`8/8`** | **`7/7`** (`8/8 @ v44`) | **`0/0`** | **`7/7`** |

*(Cells show `logit_lens / ilb_core_orth01` counts out of 8 pairs on `banked_wf` visits `[20,24,29,32,35,36,39,41,43,44]`.)*

Two striking earlier-position findings emerged directly from the full `0..L-1` scan:
- **`factual_capital_continent` is NOT missing its intermediate — it lives one token before `read_pos`:** While `read_pos` (`<|content_text|>`) is **`0/8`**, both `<|end_message|>` and `<|message_model|>` hit **`8/8 (100%, median rank 0, +34.0 to +35.1 nats)`** across Visits `43..45` (literally ranking `Rome`, `Madrid`, `Oslo`, `Stockholm`, ... at top-1!).
- **`arith_add_sub` unembeds `a + b` at `pos 20` (`' '` right after `(a + b) -`, before `c`):** `6/8 (75%, median rank 0, +9.11 nats @ v44, +13.40 nats @ v47)` under `logit_lens`, while `read_pos` is `0/8` — motivating our exploratory causal check `patch_pre_c_space` in Stage 2.

---

## 4. Stage 2 Results: Position-Resolved Causal Activation Patching (Matched Sham Controls)

Executed on `36` behaviorally both-solved pairs (`4` per family across all `9` families, `9` NDIF requests, `400` traces, `401.5 s`, `0` errors). Donor `Q_B` (same final $F$, different intermediate $M_B \neq M_A$, unseen counterfactual $F_{\mathrm{cf}} = \mathrm{step2}_A(M_B)$ on all 7 numeric/register families) is patched into `Q_A` and compared pair-by-pair against a matched-family unrelated sham donor `Q_sham` (`F_sham != F`).

### 4.1 Double Dissociation Across Task Circuits (`Target − Sham` Paired Specificity)

| Causal Arm Patched (`Q_B -> Q_A` vs `Q_sham -> Q_A`) | **Non-Assoc Numeric/Register** (`5` fam, `n=20`) | **Assoc Numeric/Register** (`2` fam, `n=8`) | **Factual 2-Hop** (`2` fam, `n=8`) |
|---|---|---|---|
| **`patch_step1_operands`** *(Causal Ceiling: full Step-1 span)* | Beh flip: **`20/20 (100%)`** (`+33.3 nats`, CRF `1.00`); `v44 hasB = 20/20` | Beh flip: **`8/8 (100%)`** (`+31.9 nats`, CRF `1.00`); `v44 hasB = 0/8` | `dV44_ilb = +27.4` / `raw = +47.7 nats`; `hasB = 4/4` (`letter`), `0/4` (`cont`) |
| **`patch_step1_end`** *(Isolated delimiter `)`/`.`/`?`/`' in'`)* | Beh CF `0/20`, `T−S = -0.07` (`p=0.82`); `v44 ilb T−S = -0.08` (`p=0.36`) | Beh CF `0/8`, `T−S = -0.27` (`p=1.00`); `v44 ilb T−S = -0.11` (`p=0.73`) | **`v44 ilb T−S = +1.04`** (`[+0.30, +1.80]`, `7/8`), `raw +1.51` (`[+0.02, +3.14]`) |
| **`patch_pre_c_space`** *(Arith pos `20` `' '` before `c`, `n=20`)* | Beh CF `0/16` (`-0.06` nats overall `n=20`, `p=0.503`) | Beh CF `0/4` (`-0.004` vs `+0.345` sham) — **epiphenomenal!** | *N/A* |
| **`patch_turn_boundary`** *(`[end_message, message_model]`)* | **`v44 ilb T−S = -0.04`** (`[-0.17, +0.08]`, `p=0.65`); sham flip `1/20` | **`v44 ilb T−S = +0.03`** (`[-0.12, +0.18]`, `p=1.00`); sham flip `0/8` | **`v44 ilb T−S = +3.01`** (`[+1.63, +4.26]`, `7/8`), **`raw +5.17`** (`[+2.66, +7.42]`); **sham flip `6/8`** |
| **`patch_read_pos_loops`** *(`L6..17` runs `0..2` at `read_pos` ONLY!)* | **`v44 ilb T−S = +9.43`** (`[+6.25, +12.93]`, **`19/20`, $p = 4.0 \times 10^{-5}$**); **`raw +15.16`** (`[+10.12, +20.61]`, **`19/20`, $p = 4.0 \times 10^{-5}$**); **`hasB = 14/20` vs `1/20` sham**; `2/4` `arith_add_mul` beh flip to $F_{\mathrm{cf}}$! | `v44 ilb T−S = +1.45` (`[-0.52, +3.32]`, `p=0.29`), `hasB = 0/8`; **sham flips $F_A \to F_{\mathrm{sham}}$ on `8/8 (100%)`!** | **`v44 ilb T−S = -0.01`** (`[-0.88, +0.95]`, `p=0.73`), **`raw -0.75`** (`[-2.02, +0.24]`); **`hasB = 0/8` vs `0/8` sham** |

### 4.2 Per-Family Breakdown (`Stage 2`, `n = 4` Both-Solved Pairs per Family)

| Family | `step1_span` Flip (`dCF`) | `step1_end` `T−S` (`beh / v44_ilb`) | `turn_boundary` `T−S` (`v44_ilb / raw`) | `read_pos_loops` `T−S` (`v44_ilb / raw`) | `read_pos_loops` `hasB` (vs sham) | `rp_loops_sham` Flip to $F_{\mathrm{sham}}$ | `tb_sham` Flip to $F_{\mathrm{sham}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arith_mul_add` | `4/4` (`+33.1`) | `+0.11 / -0.09` | `+0.03 / -0.03` | **`+7.84 / +14.09`** | **`4/4`** (`1/4`) | `1/4` | `0/4` |
| `arith_mul_sub` | `4/4` (`+34.4`) | `-0.07 / +0.08` | `-0.26 / -0.31` | **`+15.07 / +24.25`** | **`3/4`** (`0/4`) | `2/4` | `0/4` |
| `arith_add_mul` | `4/4` (`+37.4`) | `-0.09 / -0.09` | `+0.05 / +0.09` | **`+12.84 / +22.04`** (`2/4` $F_{\mathrm{cf}}$!) | **`4/4`** (`0/4`) | `4/4` | `1/4` |
| `arith_div_add` | `4/4` (`+38.7`) | `-0.03 / -0.16` | `+0.05 / +0.02` | **`+5.87 / +8.58`** | `0/4` (`0/4`) | `0/4` | `0/4` |
| `state_var_mul_add` | `4/4` (`+23.1`) | `-0.30 / -0.13` | `-0.07 / +0.00` | **`+5.53 / +6.86`** | **`3/4`** (`0/4`) | `1/4` | `0/4` |
| `arith_add_sub` | `4/4` (`+33.2`) | `-0.55 / -0.24` | `+0.01 / +0.03` | `+1.74 / +2.60` | `0/4` (`0/4`) | **`4/4`** | `0/4` |
| `state_var_update` | `4/4` (`+30.5`) | `+0.01 / +0.02` | `+0.05 / -0.08` | `+1.17 / +3.20` | `0/4` (`0/4`) | **`4/4`** | `0/4` |
| `factual_capital_letter` | `N/A` (`+35.4 v44`) | `N/A / +1.75` | **`+3.67 / +6.15`** | `+0.07 / -1.34` | `0/4` (`0/4`) | `0/4` | `2/4` |
| `factual_capital_continent` | `N/A` (`+19.4 v44`) | `N/A / +0.32` | **`+2.34 / +4.20`** | `-0.08 / -0.16` | `0/4` (`0/4`) | `4/4` | **`4/4`** |

### 4.3 Concrete Qualitative Walkthroughs (Unconfounded Counterfactual Transfer)

- **`M1-addmul-00` (`(14 + 16) * 2 = 60` [$M_A = 30$] ← donor `(12 + 8) * 3 = 60` [$M_B = 20$], $F_{\mathrm{cf}} = 40$):**
  - `clean`: `final = ['60', ...]`, `v44_ilb = ['30', '32', '28', ' otuz', ' trente']`.
  - **`patch_read_pos_loops` (`L6..17` at `read_pos` ONLY; `Q_A`'s prompt `(14+16)*2` & Coda `L18..23` untouched):** `v44_ilb` flips cleanly to **`['20', ' twenty', '이십', ' yirmi', '22']`** (`+20.31 nats` ilb, `+36.94 nats` raw) AND final output flips from `60` to **`40`** ($= 20 \times 2$, a number that appears in **neither** `Q_A` nor `Q_B`'s clean answer)! Under `patch_read_pos_loops_sham`, final stays `60` and `20` never appears.
- **`M1-varmul-00` (`x starts at 9. multiply by 4. add 14` [$M_A = 36, F = 50$] ← donor `M_B = 40, F = 50`):**
  - `patch_read_pos_loops` flips `v44_ilb` from `['36', '32', '35', ...]` to `['32', '40', ' forty', ',', ' kırk']` (`+18.75 nats` ilb vs `+6.06` sham), while `patch_step1_end` and `patch_turn_boundary` are `0.0 ± 0.12 nats`.
- **`M1-caplet-02` (`Japan -> Tokyo -> T` ← donor `Iran -> Tehran -> T`):**
  - `patch_turn_boundary` shifts `v44_ilb` by **`+10.28 nats`** (vs `+4.86` sham), whereas `patch_read_pos_loops` is indistinguishable from sham (`+4.12` vs `+1.55`, `0/4` `hasB` across all 4 `factual_capital_letter` pairs).

---

## 5. Mechanistic Synthesis & Reconciling `NDIF-P2-01` / `NDIF-P2-02` / `NDIF-P2-03`

1. **Why `NDIF-P2-02`'s learned low-sample maps recovered `0/28` unseen values at `18..41` — without refuting the latent-representation hypothesis:**
   - For **numeric/register two-hop tasks**, Stage 2 proves the intermediate **IS genuinely present at `read_pos` during the loop passes `L6..17` (`v6..v41`)** (`p = 4.0 \times 10^{-5}` vs sham), even though weight-free unembedding sees `0/40 (0.0%)`. Thus the representation during the loop passes is **non-unembedded** (not aligned with `W_U` until Coda `L18..19`), and `NDIF-P2-02`'s `n = 64` sample linear/orthogonal/RBF maps simply lacked sample power to learn a generalizable map from `d = 2304` into `W_U` space.
2. **Why single-position `read_pos` missed `factual_capital_continent` (`0/8`):**
   - Here the intermediate is **genuinely represented at earlier token positions (`<|end_message|>`, `<|message_model|>`)** — `8/8 (100%, rank 0, +35.1 nats)` at Visit 44 and already `3/8` during intermediate visits `18..41`, with causal mediation at `turn_boundary` (`+3.01` / `+5.17 nats` over sham) and zero causal mediation in `read_pos` loops (`-0.01 nats`). Because the contest interface restricts lenses strictly to `read_pos` (`<|content_text|>`), any factual task whose second hop completes before `<|content_text|>` is structurally invisible to single-position readouts.
3. **Why `arith_add_sub` and `state_var_update` show `0/16` at `read_pos`:**
   - Not because $a + b$ was hidden at another causal site (patching `step1_end` and `pos 20` gave `0/12` flips), but because the model uses associative collapse inside `read_pos` loop states to compute $F$ directly (`patch_read_pos_loops_sham` flips $F_A \to F_{\mathrm{sham}}$ on `8/8 = 100%` pairs).

---

## 6. Compute, Cost & Artifact Provenance Ledger

| Stage / Artifact | NDIF Reqs | Traces | Wall (s) | Paid USD | External Weights | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| Banked `submit.py --local` (`runs/ndif-p2-03/banked_weight_free_practice_receipt.json`) | `1` | `10` | `35.0` (`4.4` NDIF) | `$0.00` | `0 B` | `22fb58e1f4da2aa2...` |
| Registration (`runs/ndif-p2-03/experiment_registration.json`) | `0` | `0` | `—` | `$0.00` | `0 B` | `95968fed39414a4e...` |
| Stage 0 Pilot (`runs/ndif-p2-03/stage0_pilot_receipt.json`) | `1` | `45` | `57.3` | `$0.00` | `0 B` | `d6caf48cb90e5e42...` |
| Stage 1 All-Pos Scan (`runs/ndif-p2-03/stage1_allpos_scan_receipt.json`) | `6` | `144` | `184.6` | `$0.00` | `0 B` | `cb47a1a38d573d60...` |
| Stage 2 Causal Patch (`runs/ndif-p2-03/stage2_causal_patch_receipt.json`) | `9` | `400` | `401.5` | `$0.00` | `0 B` | `3599046f2ee82348...` |
| **Total Campaign (`NDIF-P2-03`)** | **`17`** | **`599`** | **`678.4 s`** | **`$0.00`** | **`0 B`** | — |

---

## 7. Honest Limitations

1. **Sample size per family in Stage 2 (`n = 4` pairs/family, `36` total):** Family-level sign tests have limited power (`n = 4` cannot reach `p < 0.05` alone), so primary causal inference is pooled across pre-specified structural groups (`NON_ASSOC_NUM n = 20`: `p = 4.0 × 10^-5`; `ALL_NUM n = 28`: `p = 2.7 × 10^-5`; `FACTUAL n = 8`: bootstrap 95% CIs strictly positive for `turn_boundary` and `step1_end` and straddling zero for `read_pos_loops`).
2. **Factual counterfactual behavior (`cf_final = None`):** Because `factual_capital_letter` and `factual_capital_continent` pairs share the same final answer $F$ (`B`, `Europe`, etc.), `Q_B -> Q_A` patching is measured via Visit-44 intermediate readout shifts (`M_B - M_A`) and sham final-answer flips (`F_A -> F_sham`), rather than counterfactual composite flips $F \to F_{\mathrm{cf}}$.
3. **Excluded symbolic family (`state_rule_start_first`):** Putting `Start at s1.` before `Rules:` collapsed 0-thinking behavioral solve to `0/4` (recency-sink failure), so symbolic multi-hop lookup remains unlocalized in `NDIF-P2-03` (deferred unless tested with a solved variant).
4. **Loop-pass granularity:** `patch_read_pos_loops` patched all 3 loop passes (`L6..17`, runs `0, 1, 2`) jointly at `read_pos`; isolating *which specific loop pass* (`Pass 0` vs `Pass 1` vs `Pass 2`) first writes the latent numeric intermediate at `read_pos` is a clean, low-cost follow-up.
5. **No hidden-leaderboard claim:** Official local validation covers the 10-item public practice set only (`6/10`); no automated submission was made to the hidden test leaderboard.
