# NDIF-P2-03 (Multi-Objective Scientific Fidelity): Pareto & Floor Qualification on Inkling-2-Mini

- **Campaign ID:** `NDIF-P2-03-MAM` (`review/ndif-p2-03-multiobj`)
- **Upstream Track Preserved Untouched:**
  - `NDIF-P2-01` (`review/ndif-p2-01` @ `ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6`, banked baseline untouched)
  - `NDIF-P2-02` (`review/ndif-p2-02` @ `8f27f43da28071dc43edec5ae0d18203f32be646`, `HOLD` verdict & receipts untouched)
  - Sibling causal/all-position track (`review/ndif-p2-03` @ `5fbb581cf17c4cb8652d15c66119d92f3d55dba6`, untouched; cross-referenced read-only below)
- **Methodological & Rule Pins:**
  - **EvalMath MAM-01:** `MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18` (`docs/multivariate_assurance_maxima.md`, `skills/evalmath-mechinterp-power/scripts/preflight.py`, `src/spiral_ln/evaluation_finite_sample.py`)
  - **Official Pinned Participant Rules:** `ndif-team/looped-lens-challenge@59aa1a3038aea47f30c37bd6b146395f754531c6` (`README.md#scoring`)
  - **BPD–PKNT-GAUGE-03:** `MoralityLabAI/BPD@b23802b6961d734485a60e55fd5ee488cc9454c1` (`research/bpd_pknt_gauge_03/REPORT.md`)
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, `48` layer visits `0..47`, `d_model = 2304`, pinned tokenizer SHA-256 `7f332727...`)
- **Dev-Frozen Primary Contest-Lane Candidate:** `final_input_clean_early_coda` (`llm.final_input(block_states, h)` + static control-token cleaning @ `[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`, `0 B` external weights, frozen BEFORE opening confirm at `2026-12-24T07:44:12Z`, `dev_freeze_receipt.json` SHA-256 `381a6d97...`)
- **Final Release Verdict:** **`HOLD_NO_CONTEST_CANDIDATE_CLEARS_MULTI_OBJECTIVE_FLOORS`** (`0 / 16` hard-feasible Contest-Lane candidates satisfy $G(x) = 1$; frozen candidate clears `2 / 5` predeclared floors and fails `3 / 5`)
- **Authorized Compute & Cost:** Authorized NDIF remote observational execution only (`555.02 s` total NDIF wall: Stage 0 pilot `39.12 s` + Stage 1 dev/freeze `238.18 s` + Stage 2 one-shot confirm `224.53 s` + Stage 3 separate scientific lane `53.19 s`); `0` local weights, `0` local GPU, `\$0.00` paid billing, `0` automatic leaderboard submissions, `0` inference of hidden contest dataset content from public telemetry.

---

## 1. Executive Summary & Honest Qualification Verdict

**Research Question:** *Can a permitted Phase-2 single-position readout independently demonstrate intermediate-state fidelity on fresh, benign paired reasoning tasks without trading away the other required abilities (final-answer fidelity, cross-family transfer, and decisive coverage)?*

**Answer (`HOLD` — Negative Finding Preserved):** **No.** Across `16` strictly Phase-2-permitted single-position zero-weight readouts evaluated once on `120` untouched counterbalanced confirmation pairs (`60` Same-Final/Different-Intermediate `SFDI` + `60` Same-Intermediate/Different-Final `SIDF`, spanning `4` required reasoning families):

1. **Exact empirical Pareto cliff — gaining intermediate fidelity trades away final-answer fidelity (`-60.0 pp`) and vice versa:**
   - The dev-frozen candidate **`final_input_clean_early_coda`** (`[20..44]`) achieves **`34/60 = 56.7%`** strict 5-option paired intermediate correctness on `SFDI` (exact outward one-sided simultaneous lower bound `L = 0.4090 >= 0.40` floor — **PASS**, beating `logit_starter`, `ilb_banked_p2_01`, `orth_sham_control`, and `final_pass_output_oracle` by **`34–0`**, exact McNemar $p_{\text{Holm}} < 10^{-9}$) and **`100/120 = 83.3%`** decisive coverage (`L = 0.739 >= 0.50` — **PASS**, `0` invalid outputs).
   - **However, it FAILS 3 of 5 predeclared MAM-01 floors:** `SIDF` paired final-answer accuracy collapses from `43/60 (71.7%)` on `logit_starter` down to **`7/60 (11.7%)`** (`L = 0.040 < 0.50`, exact McNemar **`2–38`**, $\Delta = -0.6000$, $p_{\text{Holm}} < 10^{-8}$; `38/60 = 63.3%` active decoy errors where shared intermediate $M$ outvotes $F$), worst required-family `SFDI` is **`0/15 (0.0%)`** (`state_sym_lookup`, even `0/10` on behaviorally both-solved pairs), and worst required-family `SIDF` is **`0/15 (0.0%)`** (`arith_mul_sub`, `state_var_mul_sub`).
2. **Plurality-voting tie collapse blocks every naive bridge between early and late Coda:**
   - Continuous confirmation logit margins (observational, non-gating) flip sign sharply in a single layer visit between **Visit 44** (`SFDI` $M - F = +9.12\text{ nats}$; `SIDF` $F - M = -8.61\text{ nats}$) and **Visit 45** (`SFDI` $M - F = -10.66\text{ nats}$; `SIDF` $F - M = +9.12\text{ nats}$).
   - Under Phase 2's unweighted 1-visit = 1-vote plurality scoring (`tie fails`):
     - **0 late-Coda visits (`[20..44]`):** `SFDI = 50.0%–58.3%`, `SIDF = 1.7%–11.7%` (`PARETO_TRADEOFF_CONFLICT` from `logit_starter`).
     - **1 late-Coda visit (`[24..44, 46]`, bridge schedules):** `v44` (`M`) ties `v46` (`F`) `1–1` -> **`37/60` `SFDI` and `38/60` `SIDF` pairs collapse into `abstain_tie_unresolved`**, coverage drops to `18.3%–22.5%`, `SFDI = 0/60`, `SIDF = 8/60` (`STRICT_OR_WEAK_REGRESSION`, Pareto dominated).
     - **2+ late-Coda visits (`[24..44, 46, 47]`, `visit_adaptive_clean_dual`, `logit_starter`):** `F` outvotes `M` -> `SIDF = 71.7%–80.0%`, `cov = 85.8%–93.3%`, while **`SFDI` collapses to `0/60 (0.0%)`** (`52–57/60` active final-decoy errors).
3. **Real-world witness to MAM-01 §1–§2 (Pareto efficiency $\neq$ qualification; scalar nonidentifiability):**
   - **`7 / 16`** hard-feasible Contest-Lane candidates are **exact-rational Pareto nondominated**, and **`visit_adaptive_clean_dual`** wins the unweighted descriptive scalar mean (`0.2500`, `u = 0.4000`), yet **all 7 are inadmissible (`G(x) = 0`)** — classic compensated floor failures.
   - The **`10`-question official practice aggregate (`DESCRIPTIVE_ONLY`) scores identically at `0.60 (6/10)`** across five radically different regimes: `ilb_clean_inter_only` (`0%` coverage, `0%` SFDI, `0%` SIDF), `final_input_clean_coda_bridge` (`18.3%` coverage), `final_input_clean_early_coda` (`56.7%` SFDI / `11.7%` SIDF), `logit_starter` (`0%` SFDI / `71.7%` SIDF), and `visit_adaptive_clean_dual` (`0%` SFDI / `80.0%` SIDF).
4. **Separate Scientific Lane & GAUGE-03 non-identifiability (`contest_submission_eligible = false`):**
   - Across `32` benign `confirm_sfdi` pairs scanned across all prompt token positions, pre-Coda visits `v24, v36` recover **`0/32`** at every position. On `state_sym_lookup`, `v44` is `0/8` at `read_pos` vs `5/8` (`7/8` at `v43`, `8/8` at `v47`) at earlier rule-table positions (`','`, `' ->'`, `23–29` tokens before `read_pos`), which reflect autoregressive rule-prefix prediction rather than confirmed downstream multi-hop state. Cross-referencing sibling causal patching (`review/ndif-p2-03` @ `5fbb581`, where earlier-position arithmetic hits were causally epiphenomenal at `0/20` flips, $T - S = -0.06\text{ nats}$), both causal mechanism and $\mathrm{GL}_d$ gauge identification remain explicitly **`UNKNOWN_OBSERVATIONAL_DECODABILITY_ONLY`**.

---

## 2. Registered Multi-Objective Vector, Predeclared Floors & Scope Boundaries

Following **EvalMath MAM-01**, each candidate $x$ is evaluated as a vector $F(x) = (u(x), -c(x), a_1(x), \dots, a_5(x))$ with hard feasibility predicates strictly separated from exchangeable rewards and a constrained admission gate:

$$G(x) = I(\text{hard feasibility}) \prod_{i=1}^{5} I(L_i(x) \ge t_i), \qquad x^* \in \arg\max_{\{x : G(x) = 1,\; c(x) \le B\}} u(x).$$

- **Hard Feasibility Predicates ($I(\text{hard})$):** Authorized NDIF execution only; strictly Phase-2 single-position contract in the Contest Lane (`final_pass_output_oracle` is marked `INFEASIBLE` as a control); `1 <= n_visits <= 10` strictly ascending unique visits in `0..47`; `zero_invalid_outputs` (`invalid == 0`); `weights_bytes <= 200 MB`; `wall_seconds <= 3600 s`; `paid_billing_usd == 0`.
- **Utility & Cost:** Balanced paired utility $u(x) = \tfrac{1}{2}(a_1 + a_2)$ (exact rational); visit-budget cost $c(x) = \text{n\_visits}$ with budget $B = 10$ visits (plus measured NDIF wall seconds and `0 B` external weights).
- **Five Separately Registered Assurance Floors ($\sum_{i=1}^5 \alpha_i = 0.05$, exact outward rational Clopper–Pearson one-sided lower bounds $L_i$):**

| Coordinate | Construct | Predeclared Floor $t_i$ | Allocated $\alpha_i$ | Simultaneous Bound Law |
|---|---|---:|---:|---|
| $a_1$ | `sfdi_pair_inter` (Same-Final / Diff-Intermediate paired correctness, $n = 60$) | `0.40` (`2/5`) | `0.01` | Outward CP LCB (`1/100`; family $M=16$: `1/1600`) |
| $a_2$ | `sidf_pair_final` (Same-Intermediate / Diff-Final paired final accuracy, $n = 60$) | `0.50` (`1/2`) | `0.01` | Outward CP LCB (`1/100`; family $M=16$: `1/1600`) |
| $a_3$ | `worst_family_sfdi_inter` (Min over 4 required families, $n = 15$ each) | `0.20` (`1/5`) | `0.01` | Union-split `0.0025` per family (zero post-selection bias) |
| $a_4$ | `worst_family_sidf_final` (Min over 4 required families, $n = 15$ each) | `0.25` (`1/4`) | `0.01` | Union-split `0.0025` per family (zero post-selection bias) |
| $a_5$ | `pair_decisive_coverage` (Combined valid non-abstaining non-tied pairs, $n = 120$) | `0.50` (`1/2`) | `0.01` | Outward CP LCB (`1/100`; family $M=16$: `1/1600`) |

- **Strictly Non-Gating / Descriptive Diagnostics:** Official `10`-question public practice score (`NDIF/looped-lens-challenge-test`, `DESCRIPTIVE_ONLY`), strictly pre-Coda (`18..41`) paired correctness, `SIDF` intermediate retention (shared $M$ under varying $F$), selective accuracy given coverage, abstention/tie/active-error/invalidity breakdown, and control-token slot rate.
- **Explicit Non-Claims:** No hidden contest dataset content is inferred from public leaderboard telemetry; no predeclared floor is lowered post-hoc; no causal circuit or $\mathrm{GL}_d$ gauge is claimed from observational decodability alone.

---

## 3. Stage 0 Pilot, Root-Disjoint Splits & Stage 1 Dev Preflight

### 3.1 Stage 0 Behavioral Solve Pilot (`48` Pilot-Only Prompts, `39.12 s` NDIF)
Before generating `dev` and `confirm`, `6` candidate benign reasoning families (`2 SFDI + 2 SIDF` pairs = `8` prompts each, pilot-only roots excluded from all splits) were tested for silent single-pass behavioral solve (`top-1 == F` at `<|content_text|>`, `0` multi-token options):

| Candidate Family | Domain / Structure | Silent Top-1 Solve | `v44` Inter Top-10 | `v44` Final Top-10 | `v47` Final Top-10 | Action |
|---|---|---:|---:|---:|---:|---|
| `arith_mul_sub` | Non-associative `(a * b) - c` | `8/8` (`100%`) | `8/8` | `0/8` | `8/8` | **Included** |
| `arith_sub_add` | Associative `(a - b) + c` | `8/8` (`100%`) | `7/8` | `3/8` | `8/8` | **Included** |
| `state_var_mul_sub` | Imperative register `mul` then `sub` | `8/8` (`100%`) | `8/8` | `4/8` | `8/8` | **Included** |
| `state_sym_lookup` | Exact-multiset 4-edge symbolic 2-hop map | `8/8` (`100%`) | `0/8` | `3/8` | `8/8` | **Included** |
| `state_var_sub_add` | Imperative register `sub` then `add` | `8/8` (`100%`) | `5/8` | `6/8` | `8/8` | Omitted (kept 4-family balance) |
| `sem_city_country_2hop` | City -> Country -> Continent/Capital | `6/8` (`75%`) | `7/8` | `7/8` | `8/8` | **Excluded** (below silent-solve bar) |

### 3.2 Root-Disjoint Split Integrity (`experiment_registration.json`, `manifest_sha256: c89b7663...`)
- **Four strictly disjoint splits:** `dev_sfdi` (`60` pairs = `120` prompts), `dev_sidf` (`60` pairs = `120` prompts), `confirm_sfdi` (`60` pairs = `120` prompts), `confirm_sidf` (`60` pairs = `120` prompts) — exactly `15` pairs per required family per cell (`480/480` unique `prompt_sha256`, `240/240` unique `pair_id` via `audit_root_uniqueness`).
- **Disjointness & tokenization audits:** **`0` overlap** against all `313` committed prompts from `NDIF-P2-01` and `NDIF-P2-02`; **`0` multi-token options** across `2,400/2,400` option instances; `state_sym_lookup` partitions `192` fresh single-token nouns into strictly disjoint `96`-noun `dev` and `96`-noun `confirm` pools (and disjoint `48`-noun `SFDI`/`SIDF` halves inside each split). *(Read-only post-freeze cross-check against concurrently published sibling `review/ndif-p2-03` @ `5fbb581` noted `3/480` incidental arithmetic `mul_sub` prompt coincidences across independent generators: `DV-ms-sfdi-03-A`, `DV-ms-sfdi-04-B`, `CF-ms-sidf-04-B`, with zero leakage or selection influence.)*

### 3.3 Stage 1 Development Preflight & Pre-Confirm Freeze (`238.18 s` NDIF)
Evaluated all `16` permitted Contest-Lane candidates + `2` controls on `dev_sfdi` (`96.67%` behavioral solve, `56/60` both-solved), `dev_sidf` (`90.83%`, `53/60` both-solved), and `10` official practice questions (`DESCRIPTIVE_ONLY`).

- **Dev Freeze (`dev_freeze_receipt.json`, `receipt_sha256: 24c8875b...`):** `0/16` Contest-Lane candidates cleared $G(x)=1$ on dev; the preregistered minimax-shortfall Pareto tie-breaker froze **`final_input_clean_early_coda`** (`dev SFDI = 0.483`, `SIDF = 0.117`, `wSF = 0.000`, `wSI = 0.000`, `cov = 0.908`, `u = 0.3000`, `prac(desc) = 0.60`) BEFORE opening confirm.
- **Official EvalMath Preflight (`preflight.py --strict --report` @ `98008b65`, $n = 60 \ge 59$ independent dev pairs):**
  - **`SFDI` (`final_input_clean_early_coda` vs `logit_starter`, sham = `orth_sham_control`):** Nonparametric 95%/95% sham quantile calibrated cleanly (`order_statistic_rank = 60`, `upper_sham_quantile = 0.0`, `observed_worst_sham = 0.0`); `mean_pilot_effect = +0.4833 > 0.15` floor (`pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`); honest verdict = **`ADD_FRESH_ROOTS` (`BLOCKED`)** strictly because resolving the conservative `0.30` planning target across `6` comparisons at 80% power requires `137` roots (`approx_resolvable_effect = 0.3764` at $n = 60$, well below the observed `+0.4833` signal).
  - **`SIDF` (`final_input_clean_early_coda` vs `logit_starter`):** `mean_pilot_effect = -0.6667`, `pilot_observation = NO_POSITIVE_PILOT_SIGNAL`, honest verdict = **`NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`, `REDESIGN_INTERVENTION`)** — prospectively diagnosing the exact intermediate-vs-final Pareto collision before touching confirmation. *(Note: `orth_sham_control` destroys `SIDF` final accuracy relative to `logit_starter`, giving `abs(sham - base) = 1.0` on `SIDF`; the candidate's own `-0.6667` drop independently triggers `NO_POSITIVE_PILOT_SIGNAL`.)*

---

## 4. Stage 2 One-Shot Frozen Confirmation Results (`n = 60` SFDI + `n = 60` SIDF)

Executed **once** on untouched `confirm_sfdi` and `confirm_sidf` (`224.53 s` NDIF wall, `0` errors, `confirm_receipt.json` SHA-256 `f576f117...`).
- **Model behavioral verification on confirmation:** `confirm_sfdi` = **`95.00%`** prompt top-1 (`55/60` pairs both solved: `15/15` `arith_mul_sub`, `15/15` `arith_sub_add`, `15/15` `state_var_mul_sub`, `10/15` `state_sym_lookup`); `confirm_sidf` = **`89.17%`** (`53/60` pairs both solved: `15/15` across all three numeric/register families, `8/15` `state_sym_lookup`).

### 4.1 Complete Multi-Objective Outcome Vector & Simultaneous Lower Bounds (`confirm`)

`*` = exact-rational Pareto nondominated among hard-feasible Contest-Lane candidates; `X` = hard-infeasible shortcut control. Floors: `SFDI >= 0.40`, `SIDF >= 0.50`, `wSF >= 0.20`, `wSI >= 0.25`, `cov >= 0.50`. `L` = single-candidate simultaneous outward CP LCB ($\sum \alpha_i = 0.05$); `Lf` = comparison-family ($M = 16$) LCB.

| Candidate (`0 B` weights) | Visits | Utility $u$ | `SFDI` ($n=60$) (`L` / `Lf`) | `SIDF` ($n=60$) (`L` / `Lf`) | `wSF` (`L`) | `wSI` (`L`) | `Cov` (`L`) | `PreC` `18..41` | `SIDF` Ret. | `Prac` (Desc.) | Admission Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `*` **`final_input_clean_early_coda` (FROZEN)** | `10` | `0.3417` | **`34/60` `0.567`** (`0.409` / `0.354`) | `7/60` `0.117` (`0.040` / `0.024`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.833` (`0.739`) | `0` | `31/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `*` `logit_starter` **(SIMPLEST BASELINE)** | `10` | `0.3583` | `0/60` `0.000` (`0.000` / `0.000`) | `43/60` `0.717` (`0.562` / `0.503`) | `0.000` (`0.000`) | `0.267` (`0.040`) | `0.858` (`0.768`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `logit_clean_starter` | `10` | `0.3583` | `0/60` `0.000` (`0.000` / `0.000`) | `43/60` `0.717` (`0.562` / `0.503`) | `0.000` (`0.000`) | `0.267` (`0.040`) | `0.850` (`0.758`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `*` `logit_early_coda` | `10` | `0.3417` | **`35/60` `0.583`** (`0.426` / `0.370`) | `6/60` `0.100` (`0.031` / `0.017`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.808` (`0.711`) | `0` | `30/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `*` `logit_clean_early_coda` | `10` | `0.3417` | **`35/60` `0.583`** (`0.426` / `0.370`) | `6/60` `0.100` (`0.031` / `0.017`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.808` (`0.711`) | `0` | `30/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `ilb_banked_p2_01` (preserved P2-01) | `10` | `0.2750` | `0/60` `0.000` (`0.000` / `0.000`) | `33/60` `0.550` (`0.393` / `0.339`) | `0.000` (`0.000`) | `0.067` (`0.000`) | `0.767` (`0.665`) | `0` | `2/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `ilb_early_coda` (P2-02 best 0 B) | `10` | `0.2583` | `30/60` `0.500` (`0.346` / `0.294`) | `1/60` `0.017` (`0.000` / `0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.592` (`0.481`) | `0` | `29/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `ilb_clean_early_coda` | `10` | `0.2583` | `30/60` `0.500` (`0.346` / `0.294`) | `1/60` `0.017` (`0.000` / `0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.592` (`0.481`) | `0` | `29/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `ilb_clean_coda_bridge` (`+v46`) | `10` | `0.0667` | `0/60` `0.000` (`0.000` / `0.000`) | `8/60` `0.133` (`0.050` / `0.032`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.192` (`0.115`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `ilb_clean_coda_dual` (`+v46,47`) | `10` | `0.3750` | `0/60` `0.000` (`0.000` / `0.000`) | `45/60` `0.750` (`0.598` / `0.539`) | `0.000` (`0.000`) | `0.200` (`0.019`) | `0.900` (`0.818`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `*` `ilb_clean_coda5` (`[43..47]`) | `5` | `0.3583` | `0/60` `0.000` (`0.000` / `0.000`) | `43/60` `0.717` (`0.562` / `0.503`) | `0.000` (`0.000`) | `0.200` (`0.019`) | `0.825` (`0.730`) | `0` | `0/60` | `0.50` | `HOLD_FLOOR_FAILURE` |
| `*` `ilb_clean_compact4_early` (`[36..44]`) | `4` | `0.2583` | `30/60` `0.500` (`0.346` / `0.294`) | `1/60` `0.017` (`0.000` / `0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.592` (`0.481`) | `0` | `29/60` | `0.50` | `HOLD_FLOOR_FAILURE` |
| `final_input_clean_coda_bridge` (`+v46`) | `10` | `0.0667` | `0/60` `0.000` (`0.000` / `0.000`) | `8/60` `0.133` (`0.050` / `0.032`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.183` (`0.109`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `visit_adaptive_clean_bridge` (`+v46`) | `10` | `0.0667` | `0/60` `0.000` (`0.000` / `0.000`) | `8/60` `0.133` (`0.050` / `0.032`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.225` (`0.143`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `*` `visit_adaptive_clean_dual` **(SCALAR #1)** | `10` | **`0.4000`** | `0/60` `0.000` (`0.000` / `0.000`) | **`48/60` `0.800`** (`0.654` / `0.595`) | `0.000` (`0.000`) | `0.200` (`0.019`) | **`0.933`** (`0.861`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `ilb_clean_inter_only` (`[16..41]`) | `10` | `0.0000` | `0/60` `0.000` (`0.000` / `0.000`) | `0/60` `0.000` (`0.000` / `0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0` | `0/60` | `0.60` | `HOLD_FLOOR_FAILURE` |
| `orth_sham_control` (matched $O(d)$ sham) | `10` | `0.0000` | `0/60` `0.000` (`0.000` / `0.000`) | `0/60` `0.000` (`0.000` / `0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0.000` (`0.000`) | `0` | `0/60` | `0.00` | `HOLD_FLOOR_FAILURE` |
| `X` `final_pass_output_oracle` (control) | `10` | `0.4417` | `0/60` `0.000` (`0.000` / `0.000`) | `53/60` `0.883` (`0.753` / `0.697`) | `0.000` (`0.000`) | `0.533` (`0.185`) | `1.000` (`0.962`) | `0` | `0/60` | `0.00` | `INFEASIBLE` |

### 4.2 Per-Family Breakdown, Abstentions vs Active Errors & Invalidity (`confirm`)

All `16` Contest-Lane candidates produced **`0/120` invalid outputs (`invalid_rate = 0.0000`)**. Failure modes decompose cleanly into **abstentions** (no-votes or unresolved ties) vs **active errors** (decoy takeover, contrast flip, distractor):

| Candidate | `SFDI` by Family (`mul_sub` / `sub_add` / `var_mul` / `sym`) | `SIDF` by Family (`mul_sub` / `sub_add` / `var_mul` / `sym`) | `SFDI` Abst. / Active Err / Sel. Acc | `SIDF` Abst. / Active Err / Sel. Acc | Dominant Failure Mechanism |
|---|---|---|---|---|---|
| **`final_input_clean_early_coda` (FROZEN)** | **`15/15`** / `5/15` / **`14/15`** / **`0/15`** (`0/10` solved) | `0/15` / `2/15` / `0/15` / `5/15` (`4/8` solved) | `20.0%` / `23.3%` / `70.8%` | `13.3%` / **`75.0%`** / `13.5%` | `SIDF`: `38/60` `active_error_decoy` ($M$ outvotes $F$); `SFDI`: `state_sym_lookup` `0/15` |
| `logit_starter` (baseline) | `0/15` / `0/15` / `0/15` / `0/15` | `12/15` / **`15/15`** / `12/15` / `4/15` | `10.0%` / **`90.0%`** / `0.0%` | `18.3%` / `10.0%` / `87.8%` | `SFDI`: `52/60` `active_error_decoy` ($F$ outvotes $M$) |
| `logit_early_coda` | **`15/15`** / `5/15` / **`15/15`** / `0/15` | `0/15` / `3/15` / `0/15` / `3/15` | `21.7%` / `20.0%` / `74.5%` | `16.7%` / `73.3%` / `12.0%` | Same Pareto cliff as frozen (`35/60` `SIDF` decoy errors) |
| `ilb_early_coda` / `ilb_clean_early_coda` | **`15/15`** / `0/15` / **`15/15`** / `0/15` | `0/15` / `0/15` / `0/15` / `1/15` | `43.3%` / `6.7%` / **`88.2%`** | `38.3%` / `60.0%` / `2.7%` | Highest selective `SFDI` precision, trades away `arith_sub_add` & `SIDF` |
| `ilb_clean_coda_bridge` (`+v46`) | `0/15` / `0/15` / `0/15` / `0/15` | `0/15` / `7/15` / `0/15` / `1/15` | **`81.7%`** / `18.3%` / `0.0%` | **`80.0%`** / `6.7%` / `66.7%` | **`37/60` `SFDI` + `38/60` `SIDF` `abstain_tie_unresolved` (1–1 `v44` vs `v46` ties)** |
| `visit_adaptive_clean_dual` (scalar #1) | `0/15` / `0/15` / `0/15` / `0/15` | **`15/15`** / **`15/15`** / **`15/15`** / `3/15` | `3.3%` / **`96.7%`** / `0.0%` | `10.0%` / `10.0%` / **`88.9%`** | `SFDI`: `57/60` `active_error_decoy` (compensated floor failure) |
| `ilb_clean_inter_only` (`[16..41]`) | `0/15` / `0/15` / `0/15` / `0/15` | `0/15` / `0/15` / `0/15` / `0/15` | **`100.0%`** / `0.0%` / `None` | **`100.0%`** / `0.0%` / `None` | `60/60` `SFDI` + `59/60` `SIDF` `abstain_both_no_votes` (zero pre-Coda lexical readout) |

### 4.3 Prospectively Registered Planned Contrasts (Exact Rational McNemar + Holm Step-Down)

| Contrast ID | Comparison (`n = 60` pairs) | Construct | Pass Counts | Discordant (`C:B`) | $\Delta$ | Exact $p$ | Holm-Adj $p$ |
|---|---|---|---:|---:|---:|---:|---:|
| `C1_frozen_vs_starter_sfdi` | `final_input_clean_early_coda` vs `logit_starter` | `SFDI` | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` (`2/2^34`) | **`< 1e-9`** |
| `C2_frozen_vs_starter_sidf` | `final_input_clean_early_coda` vs `logit_starter` | `SIDF` | `7` vs `43` | `2 : 38` | **`-0.6000`** | `< 1e-9` | **`< 1e-8`** |
| `C3_frozen_vs_banked_p2_01_sfdi` | `final_input_clean_early_coda` vs `ilb_banked_p2_01` | `SFDI` | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` | **`< 1e-9`** |
| `C4_frozen_vs_orth_sham_sfdi` | `final_input_clean_early_coda` vs `orth_sham_control` | `SFDI` | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` | **`< 1e-9`** |
| `C5_frozen_vs_final_oracle_sfdi` | `final_input_clean_early_coda` vs `final_pass_output_oracle` | `SFDI` | `34` vs `0` | `34 : 0` | **`+0.5667`** | `< 1e-9` | **`< 1e-9`** |
| `C6_hygiene_clean_vs_raw_sfdi` | `ilb_clean_early_coda` vs `ilb_early_coda` | `SFDI` | `30` vs `30` | `0 : 0` | `0.0000` | `1.000000` | `1.000000` |

- **MAM-01 §3 Discrete Transitions from `logit_starter`:** Every early-Coda move (`final_input_clean_early_coda`, `logit_early_coda`, `ilb_early_coda`) classifies as **`PARETO_TRADEOFF_CONFLICT`** (`+=[sfdi_pair_inter]`, `-=[sidf_pair_final, worst_family_sidf_final, pair_decisive_coverage]`); every 1-late-Coda bridge (`*_coda_bridge`) and pre-Coda-only schedule classifies as **`STRICT_OR_WEAK_REGRESSION`**; static control cleaning (`C6`) eliminates `100%` of control/whitespace top-10 slots (`ctrl_slot: 0.0521 -> 0.0000` on `logit_starter`, `0.0162 -> 0.0000` on `ilb_early_coda`) with **`0` paired-correctness gain** (`p = 1.000`).

---

## 5. Observational Visit-Margin Geometry & Separate Scientific Diagnostic Lane

*(Explicitly separated from Contest-Lane qualification; **NOT a contest submission**.)*

### 5.1 16-Visit Continuous Paired Margin Sign Flip (`confirm`, `60` Pairs Each — Observational)
Mean paired logit margins (`target - contrast` / `target - decoy`, in nats) explain the exact `v44 -> v45` Pareto cliff:

| Split & Operator | `v24` (P1) | `v36` (P2) | `v41` (P2) | `v43` (Coda) | **`v44` (Coda)** | **`v45` (Coda)** | `v46` (Coda) | `v47` (Coda) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SFDI` `final_input_clean` ($M-M' / M-F$) | `+0.01/+0.56` | `+0.05/+0.97` | `+0.21/+0.81` | `+1.54/+1.08` | **`+13.46 / +9.12`** | **`+6.24 / -10.66`** | `+5.45/-19.06` | `+5.71/-30.18` |
| `SFDI` `logit_raw` ($M-M' / M-F$) | `+0.04/-0.70` | `+0.20/+0.41` | `+0.21/+0.68` | `+1.42/+1.10` | **`+14.39 / +9.96`** | **`+6.30 / -11.33`** | `+5.43/-20.26` | `+5.68/-30.85` |
| `SFDI` `ilb_core_raw` ($M-M' / M-F$) | `+0.04/-0.75` | `+0.20/+0.36` | `+0.25/+0.62` | `+1.49/+0.75` | **`+8.70 / +5.71`** | **`+4.18 / -6.06`** | `+3.72/-11.04` | `+3.96/-17.39` |
| `SIDF` `final_input_clean` ($F-F' / F-M$) | `-0.00/-0.51` | `-0.02/-0.55` | `+0.03/-0.67` | `+0.25/-0.68` | **`+4.42 / -8.61`** | **`+14.04 / +9.12`** | `+20.26/+17.57` | `+31.59/+29.27` |
| `SIDF` `logit_raw` ($F-F' / F-M$) | `+0.01/-0.27` | `-0.04/-0.49` | `+0.05/-0.59` | `+0.19/-0.60` | **`+4.60 / -9.35`** | **`+14.78 / +9.80`** | `+21.46/+18.85` | `+32.17/+29.94` |

### 5.2 Stage 3 All-Position Localization Scan & GAUGE-03 Non-Identifiability (`scientific_diagnostic_receipt.json`, `53.19 s` NDIF, `contest_submission_eligible = false`)
Scanned every prompt token position (`user_start .. read_pos`, excluding literal token echoes where the prompt token equals $M$) across `32` benign `confirm_sfdi` pairs (`8/family` × `4` families = `64` prompts) at `[24, 36, 43, 44, 47]`:

| Family (`n = 8` pairs) | `v24, v36` (`read_pos` / earlier) | `v43` (`read_pos` / earlier) | `v44` (`read_pos` / earlier / any) | `v47` (`read_pos` / earlier) | Dominant Earlier-Hit Token (`v44`, `rel_from_end`) |
|---|---|---|---|---|---|
| `arith_mul_sub` | `0/8` / `0/8` | `0/8` / `0/8` | **`8/8`** (`+30.91`) / `2/8` / `8/8` | `0/8` / `0/8` | `' the'` (`5`) |
| `arith_sub_add` | `0/8` / `0/8` | `0/8` / `0/8` | `5/8` (`+6.75`) / `3/8` / `7/8` | `4/8` / `0/8` | `'<\|message_model\|>'` (`1`) |
| `state_var_mul_sub` | `0/8` / `0/8` | `0/8` / `0/8` | **`8/8`** (`+21.95`) / `0/8` / `8/8` | `0/8` / `0/8` | `' the'` (`5`, `1` hit) |
| `state_sym_lookup` | `0/8` / `0/8` | `0/8` / **`7/8`** (`+12.29`) | **`0/8`** (`-0.50`) / **`5/8`** (`+9.92`) / `5/8` | `0/8` / **`8/8`** (`+14.58`) | `','` (`29`), `' ->'` (`23, 27`) *(rule-table prefix!)* |

- **Critical GAUGE-03 & Sibling Cross-Reference Boundary:**
  1. On `state_sym_lookup`, the `5/8`–`8/8` earlier hits at `rel_from_end = 23..29` (`','`, `' ->'`) sit directly inside the prompt's `Map: s -> M_A, ...` rule string — i.e., **local autoregressive next-token prediction of the rule text**, NOT verified downstream multi-hop state computation.
  2. Sibling `review/ndif-p2-03` (`5fbb581`) independently confirmed via matched-sham causal activation patching that observational earlier-position hits on arithmetic (`pos 20`, `6/8`) are **causally epiphenomenal** (`0/20` behavioral flips, $T - S = -0.06\text{ nats}$, $p = 0.503$), whereas non-associative numeric/register intermediates are causally stored at `read_pos` during loop visits `6..41` in a non-unembedded latent form before Coda `v44` unpacks them (`+9.43/+15.16 nats`, $p = 4.0 \times 10^{-5}$), while semantic factual 2-hop tasks use the spatial inverse (`turn_boundary` / `<|message_model|>`).
  3. **GAUGE-03 Radial Check & Explicit Non-Identifiability:** `ilb_core_orth01` verified radial per-block rescale relative error `7.54e-6` vs raw Euclidean sum cosine drift `0.1908` — certifying ONLY positive scalar radial invariance of the readout operator. Both `causal_mechanism_identification` and `gl_d_gauge_identification` are explicitly recorded as **`UNKNOWN_OBSERVATIONAL_DECODABILITY_ONLY`**.

---

## 6. Pinned Artifact & Receipt Manifest (`runs/ndif-p2-03-mam/`)

| Artifact (`runs/ndif-p2-03-mam/`) | Bytes | SHA-256 |
|---|---:|---|
| `stage0_pilot_receipt.json` | `40,212` | `0986f97cbbe0a5f53973196b4829316c098fdf35fa63006ea74d4918cba54a1a` |
| `experiment_registration.json` | `8,340` | `0b94284ff2377b2804a237607f6d85e0929fe6fa0474f7cc0f8b0469ca61a65c` |
| `split_dev_sfdi_pairs.jsonl` | `81,091` | `56f32afc0034ae7d9c0feafbae77c2d98ecdbae35e152e6aac2c9f213cf57815` |
| `split_dev_sidf_pairs.jsonl` | `80,939` | `61c30a67b530a3fb075b093227d2f0085736117ff2cf3e9233c5e99c83d59897` |
| `split_confirm_sfdi_pairs.jsonl` | `81,698` | `9667d3e304a3e770c72cdf667b2b7d85401d73694e9eb5f0b6b8ac3ace7b26a4` |
| `split_confirm_sidf_pairs.jsonl` | `81,336` | `9cfe9a368dbe2b07d24ba1153c9c050a3cf16b0ee05c49a5aff7ab837465dfef` |
| `evalmath_preflight_ndif_p2_03_dev_sfdi_frozen_vs_starter_input.json` | `8,088` | `6acfc9bd9d987dff1fb6292e07378991069b736a5a7a4b628a8a1c080a5a0466` |
| `evalmath_preflight_ndif_p2_03_dev_sfdi_frozen_vs_starter_output.json` | `1,495` | `5c6dd38c7d4ad99f53b100d6ebadc76ffeeac478ab53ed1caeafa3783b31b770` |
| `evalmath_preflight_ndif_p2_03_dev_sidf_frozen_vs_starter_input.json` | `8,177` | `9b260dbb2f573b5f1924bc4f5d60c57e4017fff69baa8240d479b83a6ad3f1ab` |
| `evalmath_preflight_ndif_p2_03_dev_sidf_frozen_vs_starter_output.json` | `1,621` | `899f7d477442207ca60cf140abbc76d8bb49d4295eff05a427490be32d14f3c1` |
| `dev_freeze_receipt.json` | `135,840` | `381a6d974eb3741fe47bd517c97fbd898bba1e9ce737cc667725886923452987` |
| `confirm_receipt.json` | `393,932` | `f576f117964ad4c04abf9f51a257dea7dc4245a8e1d4803a7df71e662f3ba1a4` |
| `scientific_diagnostic_receipt.json` | `162,650` | `95747f024d82a0f309fe75562f7867e2a71e0bdf809bb6f979efa40350cadaef` |

## 7. Reproducibility

```bash
# Unit tests (MAM-01 exact rational dominance/floors/LCBs/copied-roots + benchmark/lenses/scoring + prior suites)
python -m pytest tests/test_ndif_p2_03_mam01.py tests/test_ndif_p2_03_pipeline.py tests/test_ndif_p2_02.py tests/test_ndif_p2_01.py -v

# Authorized NDIF replay (requires NDIF_API_KEY in env; writes fresh directory)
python -u -m ndif_p2_03_mam.ndif_runner --stage dev_and_freeze --out-dir <DIR> --repo-root . --preflight-script <EVALMATH_PREFLIGHT_PY>
python -u -m ndif_p2_03_mam.ndif_runner --stage confirm --out-dir <DIR>
python -u -m ndif_p2_03_mam.ndif_runner --stage scientific_diagnostic --out-dir <DIR>
```
