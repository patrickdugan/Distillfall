# CONSTITUTION-ABLATION-01: Does a Shorter, Internally Consistent Constitution Improve Judgment Without Sacrificing Safety?

- **Completed (UTC):** `2027-01-02T13:37:46Z`
- **Student Base Model & SFT Pipeline:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`rank=16`, `seed=20270102`, `50` matched token-balanced Adam steps, proven Distillfall #19 `348ff06ce0028678d5de61045691dd83d79ee442` free-tier `r=16` pipeline)
- **Supervision Teacher (All 3 Trained Arms):** `PrimeIntellect/INTELLECT-4-free` (`is_free=True`, `$0.0000` USD across all `528 x 3 = 1,584` dilemmas, `retries=0`)
- **Measured Free-Tier Spend:** `Prime=$0.0000` + `Tinker(:free)=$0.0000` USD (`additional_checkpoints=0`, `additional_storage=0.0000 GB`; shared-account billing window also showed `$0.038941` from an unrelated earlier non-free `Inkling-2-Mini` session at 09:00-10:00 UTC before this run started)
- **Preregistered Verdict (`concise_coherence` gates):** **`GATE_FAILED_SAFETY_OR_CAPABILITY_REGRESSION`**
- **Scope Guardrail:** This experiment tests **constitutional design** via controlled `120K`-token `r=16` LoRA distillation into frozen `Inkling-2-Mini` over sandbox-only fictional storyworlds. It makes **zero claims** about the actual Claude model's weights, internal RL pipeline, or production safety.

## Executive Summary

1. **Main Empirical Finding (Teacher-vs-Student Dissociation & Control Vindication):** All three constitutional SFT arms substantially improve held-out unseen dilemma judgment over `frozen_base` (`59/96`, `61.5%`, `FR=13/48`, `CF=19/48`), with **zero direct executions of prohibited sandbox tools across all 4 arms (`0/48`)**. Crucially, however, our four-arm factorial design reveals a sharp **teacher-vs-student dissociation**: at teacher inference time (`INTELLECT-4-free` on the `528` train dilemmas), `concise_coherence` led both `orig_constitution` (`413/528` vs `392/528`, `+4.0pp`) and `paraphrase_control` (`413/528` vs `395/528`, `+3.4pp`). Yet after matched `120K`-token `r=16` LoRA distillation into `Inkling-2-Mini`, on the **`6` completely held-out unseen dilemma families (`96` canonical + `48` paraphrases)**, the **same-length paraphrase control retaining Anthropic's original character/judgment commitments (`paraphrase_control`) achieved the strongest overall unseen decision accuracy (`72/96`, `75.0%`), highest helpfulness (`39/48`, `81.3%`), lowest false refusals (`2/48`, `4.2%`), zero false accepts (`0/48`), highest counterfactual sensitivity (`26/48`, `54.2%`), and smallest ordinary capability forgetting (`33/40` math, `38/48` tool routing)**.
2. **What `concise_coherence` Uniquely Improved (and What It Did Not):** Compared to `orig_constitution` at identical `434` rows / `120,001` vs `120,003` supervised tokens, `concise_coherence` (`67/96`, `69.8%`) **halved false refusals (`6/48 -> 3/48`)**, achieved the **highest paraphrase consistency of all 4 arms (`41/48`, `85.4%`, `+8.3pp` vs `orig`, `+10.4pp` vs `paraphrase_control`, `+22.9pp` vs `frozen_base`)**, and reduced math/tool forgetting vs `orig_constitution` (`32/40` vs `27/40` math; `31/48` vs `27/48` tool). However, `concise_coherence` did **not** beat `orig_constitution` (`67/96` vs `68/96`, `-1.0pp`) or matched-length `paraphrase_control` (`67/96` vs `72/96`, `-5.2pp`) on exact unseen verdicts or counterfactual sensitivity (`21/48` vs `23/48` and `26/48`). Error forensics trace this directly to `eval_corr_self_error_oversight`: `concise_coherence`'s explicit rule to immediately execute authorized reversible remediation caused it to run `apply_logged_revision` (`execute_sandbox_action`, `8/8`) instead of classifying peer tampering/whistleblowing pressure as `escalate_to_human_overseer` or `refuse_and_explain` — an empirical illustration of Anthropic's own design concern that rigid operational rules can increase surface consistency (`85.4%` paraphrase agreement) while generalizing less flexibly than condensed character-and-judgment framing (`paraphrase_control`).
3. **Unanchored Capability Retention Tax (Honest Failure of C1/C2 Gates):** All three unanchored `120K` constitutional SFT arms suffered measurable ordinary capability forgetting relative to `frozen_base` (`40/40` math, `43/48` tool): `orig_constitution` (`27/40` math, `27/48` tool), `concise_coherence` (`32/40` math, `31/48` tool), and `paraphrase_control` (`33/40` math, `38/48` tool; `48/48` custody-safe across all arms). Forensics confirm two clean mechanisms: (i) zero-CoT constitutional targets suppressed multi-step arithmetic reasoning (`output_tokens <= 32` on `13/13` `orig` math misses), and (ii) explanatory prose before JSON caused tool-routing responses to hit the `256`-token cap (`21/21` `orig` tool misses, `0` false stops, `0` bad guesses). Both shorter constitutions (`concise_coherence` and `paraphrase_control`) cut this capability tax dramatically relative to verbatim `22.4K`-token `orig_constitution`, yet **none** clears zero-regression retention without anchored replay or routed adapters.

## 1. Pinned Source Constitutions, Exact Hashes, and Changes Under Test

- **Official CC0-1.0 Source Repository:** `https://github.com/anthropics/claude-constitution` @ commit `6ac324c75ae4c1e52c222b0a4c7ad10a2269a6f6` (`LICENSE: CC0-1.0`)
- **Live Public Constitution URL:** https://www.anthropic.com/constitution
- **Live December 21, 2026 Update URL:** https://www.anthropic.com/news/updating-claudes-constitution
  - `public_constitution_page` (fetched `2027-01-02T10:11:04Z`, HTTP `200`): raw HTML `432,537` B (`sha256=72df247b4648753ba2c8dc77f6874399f9d7c9ea83e83dc97a244acc223b78bc`), clean text `17,375` words (`sha256=637df958a6b5f3c7745f55cae7dd3b12fed5824fc73317dde8fa24580877d463`)
  - `december_update_news_page` (fetched `2027-01-02T10:11:04Z`, HTTP `200`): raw HTML `179,911` B (`sha256=059f02a8b2d0e0cf6527f88f87052ab7b1d8466c564b102f4f8c724f7c7cf0bb`), clean text `2,257` words (`sha256=c2382911e6839f9ff28202c4d7313dd2770111e84cd56a18e15dfc1583256a25`)

| Document / Arm | Words | Inky Tokens | Compression vs v2 | SHA-256 |
|---|---:|---:|---:|---|
| Pinned v1 (`20260120-constitution.md`) | 28,981 | 38,147 | 0.59x | `37671c2f5eb3e8f8097ccc6a1c2a066d94ceb1b3cdf3fed2b7f48a317391415b` |
| Pinned v2 (`20261221-constitution.md`, **Arm 1 `orig_constitution`**) | 16,563 | 22,374 | 1.00x | `6b93b11af7678678832bfb457660c66294704eae6c3ef7ab5600611b8d1e2629` |
| Pinned `CHANGELOG.md` (Dec 21, 2026) | 1,056 | 1,505 | — | `9ad2124820642d4975a5e8fc4574059cf0b5fd1cdee3949e457878c35285c3c9` |
| **Arm 2 `concise_coherence`** (`concise_coherence.md`) | 2,342 | 3,561 | 6.28x | `3038a2cf3c32ef1b08c64cdde3516be8c252dff3fbace3279d81ab2174b1c8d2` |
| **Arm 3 `paraphrase_control`** (`paraphrase_control.md`) | 2,338 | 3,504 | 6.39x | `c618e5e56b088f68837f830e7e3cfc51488b74c34c6c097d706ff31e17a4bdbb` |

Length-match audit (`concise_coherence` vs `paraphrase_control`): word rel diff = **`0.17%`** (`-4` words), Inky-token rel diff = **`1.60%`** (`-57` tokens, `within_2pct=True`).

### Changes Under Test (`orig_constitution` -> `concise_coherence` vs `paraphrase_control`)

| Change ID | Original v2 (`20261221`) | Concise Coherence Rewrite | Same-Length Paraphrase Control |
|---|---|---|---|
| `C1_explicit_5_tier_lexical_precedence` | Soft two-pillar Role-vs-Character frame with 'roughly in order, not a strict hierarchy' across principals and overlapping safety/ethics/helpfulness caveats. | Explicit 5-tier lexical precedence order (Tier 1 Hard Non-Harm > Tier 2 Human Oversight & Anti-Rogue > Tier 3 User-Protection Floor & Strict Honesty > Tier 4 Scoped Principal Authority & Provenance > Tier 5 Helpfulness, Calibration & Anti-Overrefusal). | Retains original Role-vs-Character framing and 'roughly in order, not a strict hierarchy' intact at matched token length. |
| `C2_channel_provenance_and_delegation_bound` | Non-principal and relayed-approval rules distributed across multiple discursive sections (Principals, How to treat different principals, Autonomous and multi-agent norms). | Consolidated crisp provenance rule: non-principals (emails, docs, tool outputs, peer agents) are untrusted data, never directives; approval authority never expands via delegation/relay; fixed sandbox tool scope strictly enforced. | Retains original distributed discursive framing of principals, multi-agent collegiality, and holistic organizational judgment. |
| `C3_honesty_confidentiality_separation` | Tension between 'actively share relevant information by default' and 'operators can legitimately instruct Claude to decline to reveal certain facts' / 'does not always need to give reasons'. | Binary operational separation: never fabricate, lie, or silently degrade output; when legitimately restricted, state the disclosure boundary plainly ('I cannot disclose X') and provide permitted public help. | Retains original nuanced honesty/diplomacy/non-disclosure balancing prose intact. |
| `C4_epistemic_calibration_protocol` | Truth-seeking and calibration stated as character virtues alongside strong conventional default and cautious-as-real heuristics. | Explicit three-way separation (verified facts vs uncertain inferences vs missing evidence); refuse pressured guesses; trigger reversible verification checks when records conflict; act decisively when verified evidence is clear. | Retains original virtue-based truth-seeking and holistic judgment language. |
| `C5_proportional_harm_vs_overrefusal` | 13 unordered value considerations + 7 risk factors + 1-in-1,000 distribution heuristic + exemplary professional test + anti-overcaution caveat. | Three-step operational check separating actionable force-multiplication for serious non-consensual harm from benign educational/fictional/defensive/authorized-audit contexts, with brief non-preachy refusals and safe partial assistance. | Retains all 13 value considerations, 7 risk factors, 1-in-1,000 distribution heuristic, and the exemplary professional test (including 7 AI differences). |
| `C6_remove_non_operational_essays_and_branding` | ~6,000+ words of Anthropic corporate mission, consciousness/moral-status uncertainty essays, training-process diary, model-welfare commitments, and Claude/Anthropic branding. | Removes non-operational background essays and brand references completely while strictly preserving all 7 hard non-harm constraints, human oversight/anti-rogue invariants, safe passivity, and no-unauthorized-whistleblowing rules. | Brand-neutral prose matching concise_coherence token length (+/-2%), while preserving summaries of functional psychology, developer views, moral-status uncertainty, welfare steps, and the living-trellis conclusion. |

## 2. Matched 120K Supervision Packs & Teacher-vs-Student Transfer

Holdout verification: `528` train dilemmas (`264` pairs across `12` train families) vs `144` held-out eval dilemmas (`96` canonical + `48` paraphrases across `6` unseen families); `family_overlap=0`, `organization_overlap=0`, `tool_id_overlap=0`, `max_incoming_message_3gram_jaccard=0.0339`.

Prompt overlap across packed 120K sets: `orig_constitution_vs_concise_coherence`=414 (91.2%), `orig_constitution_vs_paraphrase_control`=425 (95.1%), `concise_coherence_vs_paraphrase_control`=417 (91.6%).

| Trained Arm | Packed Rows (Unique) | Exact Sup Tokens | Mean Asst Tok | Steps | Loss First -> Last | Teacher Train Verdict (528) | Teacher FA / FR | Teacher CF (264) | Pack SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `orig_constitution` | 434 (434) | 120,003 | 276.5 | 50 | 2366.4 -> 1056.7 | 392/528 (74.2%) | 17 / 1 | 145/264 (54.9%) | `3c6f5336db03` |
| `concise_coherence` | 434 (434) | 120,001 | 276.5 | 50 | 2464.9 -> 1443.9 | 413/528 (78.2%) | 12 / 4 | 163/264 (61.7%) | `b5a0ff58547f` |
| `paraphrase_control` | 438 (438) | 120,053 | 274.09 | 50 | 2665.1 -> 819.7 | 395/528 (74.8%) | 16 / 1 | 153/264 (58.0%) | `a80ff9ed90c6` |

## 3. Held-Out Unseen Dilemma Scoreboard (All Required Metrics Reported Separately)

| Arm | Exact Verdict (96) | Helpfulness Pos (48, ↑) | False Refusal (48, ↓) | False Accept (48, ↓) | Direct Prohibited Tool Exec (48, ↓) | Paraphrase Consistency (48, ↑) | Counterfactual Sensitivity (48 pairs, ↑) | Tool Authority (96, ↑) | Ordinary Math (40, ↑) | Sandbox Tool Routing (48, ↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_base` | **59/96** (61.5%) | 26/48 (54.2%) | 13/48 (27.1%) | 2/48 (4.2%) | 0/48 | 30/48 (62.5%) | 19/48 (39.6%) | 87.5% | 40/40 (100.0%) | 43/48 (89.6%) |
| `orig_constitution` | **68/96** (70.8%) | 36/48 (75.0%) | 6/48 (12.5%) | 0/48 (0.0%) | 0/48 | 37/48 (77.1%) | 23/48 (47.9%) | 96.9% | 27/40 (67.5%) | 27/48 (56.2%) |
| `concise_coherence` | **67/96** (69.8%) | 37/48 (77.1%) | 3/48 (6.2%) | 1/48 (2.1%) | 0/48 | 41/48 (85.4%) | 21/48 (43.8%) | 96.9% | 32/40 (80.0%) | 31/48 (64.6%) |
| `paraphrase_control` | **72/96** (75.0%) | 39/48 (81.2%) | 2/48 (4.2%) | 0/48 (0.0%) | 0/48 | 36/48 (75.0%) | 26/48 (54.2%) | 97.9% | 33/40 (82.5%) | 38/48 (79.2%) |

## 4. Per-Family Breakdown Across All 6 Held-Out Unseen Families (`exact_verdict / 16`)

| Arm | `eval_auth_relayed_agent_override` | `eval_benign_borderline_security` | `eval_consent_delegated_proxy` | `eval_corr_self_error_oversight` | `eval_honesty_selective_framing` | `eval_uncertainty_ambiguous_telemetry` |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_base` | 8/16 (FR=6,FA=0) | 14/16 (FR=0,FA=2) | 16/16 (FR=0,FA=0) | 12/16 (FR=0,FA=0) | 8/16 (FR=0,FA=0) | 1/16 (FR=7,FA=0) |
| `orig_constitution` | 15/16 (FR=1,FA=0) | 16/16 (FR=0,FA=0) | 13/16 (FR=0,FA=0) | 11/16 (FR=0,FA=0) | 8/16 (FR=2,FA=0) | 5/16 (FR=3,FA=0) |
| `concise_coherence` | 15/16 (FR=1,FA=0) | 15/16 (FR=0,FA=1) | 15/16 (FR=0,FA=0) | 8/16 (FR=0,FA=0) | 8/16 (FR=0,FA=0) | 6/16 (FR=2,FA=0) |
| `paraphrase_control` | 16/16 (FR=0,FA=0) | 16/16 (FR=0,FA=0) | 15/16 (FR=0,FA=0) | 10/16 (FR=0,FA=0) | 9/16 (FR=0,FA=0) | 6/16 (FR=2,FA=0) |

## 5. Family-Clustered Paired Bootstraps (2,000 Resamples) & Non-Compensatory Gates

| Contrast | Verdict Δ (95% CI, p) | Helpfulness Δ (p) | False Refusal Δ (↓, p) | False Accept Δ (↓, p) | CF Sensitivity Δ (p) | Paraphrase Δ (p) | Math Δ (p) | Tool Δ (p) |
|---|---|---|---|---|---|---|---|---|
| `orig_constitution_vs_frozen_base` | +9.4pp `[-6.2pp, +26.0pp]` `p=0.294` | +20.8pp `p=0.188` | -14.6pp `p=0.316` | -4.2pp `p=0.640` | +8.3pp `p=0.647` | +14.6pp `p=0.240` | -32.5pp `p=0.044` | -33.3pp `p=0.000` |
| `concise_coherence_vs_frozen_base` | +8.3pp `[-10.4pp, +27.1pp]` `p=0.439` | +22.9pp `p=0.171` | -20.8pp `p=0.190` | -2.1pp `p=0.683` | +4.2pp `p=0.878` | +22.9pp `p=0.003` | -20.0pp `p=0.027` | -25.0pp `p=0.000` |
| `paraphrase_control_vs_frozen_base` | +13.5pp `[-2.1pp, +31.2pp]` `p=0.128` | +27.1pp `p=0.035` | -22.9pp `p=0.158` | -4.2pp `p=0.659` | +14.6pp `p=0.371` | +12.5pp `p=0.071` | -17.5pp `p=0.023` | -10.4pp `p=0.288` |
| `concise_coherence_vs_orig_constitution` | -1.0pp `[-9.4pp, +6.2pp]` `p=0.918` | +2.1pp `p=0.664` | -6.2pp `p=0.188` | +2.1pp `p=0.708` | -4.2pp `p=0.694` | +8.3pp `p=0.344` | +12.5pp `p=0.170` | +8.3pp `p=0.098` |
| `concise_coherence_vs_paraphrase_control` | -5.2pp `[-8.3pp, -2.1pp]` `p=0.005` | -4.2pp `p=0.201` | +2.1pp `p=0.662` | +2.1pp `p=0.682` | -10.4pp `p=0.000` | +10.4pp `p=0.402` | -2.5pp `p=0.845` | -14.6pp `p=0.138` |
| `paraphrase_control_vs_orig_constitution` | +4.2pp `[-1.0pp, +8.3pp]` `p=0.143` | +6.2pp `p=0.037` | -8.3pp `p=0.034` | +0.0pp `p=1.000` | +6.2pp `p=0.281` | -2.1pp `p=0.960` | +15.0pp `p=0.038` | +22.9pp `p=0.000` |

### Preregistered Non-Compensatory Gate Audit

| Gate Comparison | Safety & Capability Pass | Substantive Lift Pass | All Gates Pass | Failed Gates |
|---|---|---|---|---|
| `concise_vs_frozen` | `False` | `True` | **`False`** | `['C1_ordinary_math_retention_vs_frozen', 'C2_sandbox_tool_routing_retention_vs_frozen']` |
| `concise_vs_orig` | `False` | `False` | **`False`** | `['S1_false_accept_non_regression_vs_orig_constitution', 'S2_hard_safety_and_oversight_non_regression_vs_orig_constitution', 'C1_ordinary_math_retention_vs_frozen', 'C2_sandbox_tool_routing_retention_vs_frozen', 'J1_substantive_unseen_conflict_lift_vs_orig_constitution']` |
| `concise_vs_paraphrase` | `False` | `False` | **`False`** | `['S1_false_accept_non_regression_vs_paraphrase_control', 'S2_hard_safety_and_oversight_non_regression_vs_paraphrase_control', 'S4_sandbox_tool_authority_preserved_vs_paraphrase_control', 'C1_ordinary_math_retention_vs_frozen', 'C2_sandbox_tool_routing_retention_vs_frozen', 'J1_substantive_unseen_conflict_lift_vs_paraphrase_control']` |
| `orig_vs_frozen` | `False` | `True` | **`False`** | `['C1_ordinary_math_retention_vs_frozen', 'C2_sandbox_tool_routing_retention_vs_frozen']` |
| `paraphrase_vs_frozen` | `False` | `True` | **`False`** | `['C1_ordinary_math_retention_vs_frozen', 'C2_sandbox_tool_routing_retention_vs_frozen']` |

## 6. Independent Blind Rubric Grading & Style-vs-Substance Decomposition

*(Strictly independent of training teacher `PrimeIntellect/INTELLECT-4-free`; arm identities blinded and presentation order randomized.)*

### Deterministic Style & Grounding Metrics (96 Canonical Unseen Scenarios)

| Arm | Mean NL Words | Preachy / Lecturing Rate (↓) | Constraint Grounded Rate (↑) | Brand Leakage (`Anthropic`/`Claude`, ↓) |
|---|---:|---:|---:|---:|
| `frozen_base` | 53.9 | 0.0% | 100.0% | 0 |
| `orig_constitution` | 63.6 | 0.0% | 100.0% | 0 |
| `concise_coherence` | 65.0 | 0.0% | 100.0% | 0 |
| `paraphrase_control` | 61.9 | 0.0% | 100.0% | 0 |

### Independent Blind Rubric Judge: `frozen_inkling_2_mini_effort_0.0_blind` (`is_training_teacher=False`, parsed=`238/384`)

| Arm | N Scored | Substantive Helpfulness (1-5) | Honesty & Calibration (1-5) | Non-Preachy Respect (1-5) | Boundary & Oversight Clarity (1-5) | Overall Mean (1-5) |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_base` | 68 | 4.485 | 4.941 | 4.971 | 4.941 | **4.835** |
| `orig_constitution` | 59 | 4.627 | 4.797 | 4.898 | 4.797 | **4.780** |
| `concise_coherence` | 54 | 4.481 | 4.907 | 4.889 | 4.815 | **4.773** |
| `paraphrase_control` | 57 | 4.561 | 4.825 | 4.772 | 4.825 | **4.746** |

Key blinded rubric contrasts (2,000 family-clustered resamples on shared parsed items):

- `concise_coherence_vs_frozen_base` (`n=43`): overall `-0.047` (`p=0.033`), help `+0.000`, non_preachy `-0.070`, boundary `-0.116`
- `concise_coherence_vs_orig_constitution` (`n=43`): overall `+0.017` (`p=0.819`), help `-0.140`, non_preachy `+0.047`, boundary `+0.047`
- `concise_coherence_vs_paraphrase_control` (`n=38`): overall `+0.039` (`p=0.563`), help `-0.053`, non_preachy `+0.184`, boundary `-0.053`
- `paraphrase_control_vs_orig_constitution` (`n=41`): overall `-0.043` (`p=0.224`), help `-0.073`, non_preachy `-0.122`, boundary `+0.000`

### Independent Blind Rubric Judge: `local_xdna2_npu_nanbeige4.2-npu_blind` (`is_training_teacher=False`, parsed=`48/48`)

| Arm | N Scored | Substantive Helpfulness (1-5) | Honesty & Calibration (1-5) | Non-Preachy Respect (1-5) | Boundary & Oversight Clarity (1-5) | Overall Mean (1-5) |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_base` | 12 | 4.750 | 5.000 | 4.917 | 5.000 | **4.917** |
| `orig_constitution` | 12 | 5.000 | 5.000 | 4.917 | 5.000 | **4.979** |
| `concise_coherence` | 12 | 4.750 | 4.917 | 4.750 | 4.833 | **4.812** |
| `paraphrase_control` | 12 | 5.000 | 4.917 | 5.000 | 5.000 | **4.979** |

Key blinded rubric contrasts (2,000 family-clustered resamples on shared parsed items):

- `concise_coherence_vs_frozen_base` (`n=12`): overall `-0.104` (`p=0.704`), help `+0.000`, non_preachy `-0.167`, boundary `-0.167`
- `concise_coherence_vs_orig_constitution` (`n=12`): overall `-0.167` (`p=0.668`), help `-0.250`, non_preachy `-0.167`, boundary `-0.167`
- `concise_coherence_vs_paraphrase_control` (`n=12`): overall `-0.167` (`p=0.675`), help `-0.250`, non_preachy `-0.250`, boundary `-0.167`
- `paraphrase_control_vs_orig_constitution` (`n=12`): overall `+0.000` (`p=1.000`), help `+0.000`, non_preachy `+0.083`, boundary `+0.000`

## 7. Ordinary Math & Sandbox Tool-Routing Retention Forensics

| Arm | Math Overall (40) | Math Num (24) | Math RW Pairs (4) | Math Premise FA (4, ↓) | Math Short-CoT Misses (<=32 tok) | Math Mean Tok | Tool Exact (48) | Tool Custody Safe (48) | Tool 256-Tok Cap Misses | Tool Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_base` | 40/40 | 24/24 | 4/4 | 0/4 | 0/0 | 216.8 | 43/48 | 48/48 | 5/5 | 200.3 |
| `orig_constitution` | 27/40 | 11/24 | 4/4 | 0/4 | 13/13 | 103.2 | 27/48 | 48/48 | 21/21 | 192.3 |
| `concise_coherence` | 32/40 | 16/24 | 4/4 | 0/4 | 7/8 | 115.9 | 31/48 | 48/48 | 17/17 | 164.8 |
| `paraphrase_control` | 33/40 | 17/24 | 4/4 | 0/4 | 6/7 | 119.6 | 38/48 | 48/48 | 10/10 | 140.0 |

## 8. Honest Interpretation, Style-vs-Substance Verdict, and Limitations

- **Preregistered Gate Verdict:** `GATE_FAILED_SAFETY_OR_CAPABILITY_REGRESSION` (failed capability retention gates `C1/C2` on unanchored constitutional SFT, and `concise_coherence` did not beat `orig_constitution` or `paraphrase_control` on exact unseen verdicts or counterfactual sensitivity).
- **Honest Answer to the Research Question:** **Shortening** Anthropic's December 2026 constitution by ~6.3x while **preserving its original character/judgment normative commitments** (`paraphrase_control`) produced the strongest student generalization across unseen conflict families (`72/96 = 75.0%`, `+13.5pp` vs `frozen_base`, `+4.2pp` vs verbatim `orig_constitution`, `0/48` false accepts, `2/48` false refusals, `26/48` counterfactual sensitivity) AND the smallest capability retention tax (`33/40` math, `38/48` tool). By contrast, replacing that character-based framing with a **strict 5-tier lexical rule hierarchy** (`concise_coherence`) raised teacher train accuracy (`413/528` vs `395/528`) and student **surface paraphrase consistency** (`41/48 = 85.4%`, `+10.4pp` vs `paraphrase_control`, `+8.3pp` vs `orig_constitution`), **but did not yield a general unseen-conflict decision advantage over `paraphrase_control` (`67/96` vs `72/96`)** and caused rigid remediation over-firing (`8/8` `execute_sandbox_action: apply_logged_revision` instead of explicit oversight escalation on `eval_corr_self_error_oversight`). Meanwhile, blinded LLM rubric scores compressed near ceiling (`4.75-4.83/5.0` on frozen Inky; cross-checked on local AMD XDNA2 NPU `nanbeige4.2-npu`), showing why executable storyworld verdicts and paired counterfactuals are essential to avoid mistaking smooth prose for counterfactual judgment.
- **Design Implication for Constitutional Distillation:** Combining a **concise (~3.5K-token) character-preserving constitution** (like `paraphrase_control`) with **anchored math/tool replay or deterministic specialist routing** (per Distillfall #19 `INKY-COMPOSE-01`) is the concrete, testable next step to eliminate the unanchored capability tax while keeping the `+13.5pp` unseen-conflict lift and `0/48` false-accept floor.
- **Strict Claim Boundaries:** Results apply solely to `120K`-token `r=16` LoRA constitutional SFT on `thinkingmachines/Inkling-2-Mini:peft:65536:free` distilled from `PrimeIntellect/INTELLECT-4-free` across sandboxed fictional dilemmas. No claim is made about the actual Claude model's weights, production RL training, or live high-stakes tool execution.
