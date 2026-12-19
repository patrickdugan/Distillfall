# DISTILLFALL-RECIPE-01 — Module Recipes as Multi-Turn Verified Training Data

- **Base Distillfall revision:** `patrickdugan/Distillfall@889f2c0cba6ba58f505318deb2747db2aba4e1f4`
- **Pocket Goblin recovery build (with shared-store fix):** `patrickdugan/MCPApps@8a4edd68a141eaf5ca7e452af2f8705e795af57d`
- **Review branch:** `review/distillfall-recipe-01`
- **Policy pins:** `default_adapter_pinned = "dataogre_v3"` (no default switch), `train_basil = false`, `train_dg = false`, `genuine_approval_prompts_auto_answered = 0`, `$0.00` Tinker free-tier spend, private sessions and model weights kept strictly outside Git.
- **Machine-readable artifacts:**
  - JSON Schema (Draft 2020-12): [`specs/distillfall_recipe_01.schema.json`](../specs/distillfall_recipe_01.schema.json)
  - Strict Validator & Anti-Leakage Freeze: [`recipes/recipe_schema.py`](../recipes/recipe_schema.py)
  - Batch Pipeline, Strong Deterministic Baseline & Shared-Store Runner: [`recipes/recipe_pipeline.py`](../recipes/recipe_pipeline.py)
  - Matched-Budget SFT Pilot 1 Runner (`Arm A` vs `Arm B`): [`recipes/recipe_sft_pilot.py`](../recipes/recipe_sft_pilot.py)
  - Pilot 2 Same-240-Root Compact-JSON SFT + Semantic-Decoy TRM Runner: [`recipes/recipe_pilot2_hard.py`](../recipes/recipe_pilot2_hard.py)
  - Machine-Readable Inventory: [`runs/distillfall-recipe-01/recipe_inventory.json`](../runs/distillfall-recipe-01/recipe_inventory.json)
  - Pilot 1 Receipt (`max_tokens=1536`): [`runs/distillfall-recipe-01/sft_pilot_ab_receipt.json`](../runs/distillfall-recipe-01/sft_pilot_ab_receipt.json)
  - Pilot 2 & Semantic-Decoy TRM Receipt (`max_tokens=1536`): [`runs/distillfall-recipe-01/pilot2_same_root_and_semantic_decoy_receipt.json`](../runs/distillfall-recipe-01/pilot2_same_root_and_semantic_decoy_receipt.json)
  - Synthetic Fixtures: [`fixtures/recipe01/batch1_30_synthetic.jsonl`](../fixtures/recipe01/batch1_30_synthetic.jsonl), [`fixtures/recipe01/representative_verified_examples.jsonl`](../fixtures/recipe01/representative_verified_examples.jsonl), [`fixtures/recipe01/negative_and_rejected_examples.jsonl`](../fixtures/recipe01/negative_and_rejected_examples.jsonl)
  - Unit Tests: [`tests/test_recipe01.py`](../tests/test_recipe01.py) (**45/45 repository tests PASS**)

---

## 1. Shared-Store Cross-Session Fix (`MCPApps @ 8a4edd68`)

In our initial pass against `MCPApps @ 91c5425`, replaying identical Goose prompts from two different `session_id`s into a single shared `memory_store.json` collapsed their compacted records because `item_fingerprint` hashed `(bucket, normalized_text)` without `session_id`, leaving the second session with `open_tasks = 0` and dropping `premature_permission_ask` recovery from `12/12` to `8/12`.

- **Fix (`patrickdugan/MCPApps@8a4edd68a141eaf5ca7e452af2f8705e795af57d`):** Scoped deterministic FNV-1a fingerprints (`item_fingerprint_for_session`) and `MemoryStore::merge_items` deduplication keys to `(session_id, bucket, normalized_text)`.
- **Verification:**
  - Rust unit tests: **39/39 PASS** (new test `shared_store_isolates_identical_sessions_while_keeping_same_session_idempotent`).
  - Live stdio MCP + CLI + ACP + restart smoke (`ci_compaction_smoke.py`): **21/21 PASS** (`mcp_shared_store_isolates_identical_sessions: true`, `mcp_deduplicated_on_repeat: true`).
  - Full `DISTILLFALL-RECIPE-01` replay: Batch 1, Batch 2, and all **6 matched holdout arms** now run inside **ONE single shared `shared_recipe01_store.json`** with `shared_store_collision_verification = {same_session_replay_idempotent: true, distinct_session_identical_text_isolated: true, distinct_session_retained_open_task_stall_detect: true}` and **`12/12` (`100%`)** recovery detection across every non-OOD arm.

---

## 2. Multi-Turn Prospective-Freeze Protocol & Dataset Counts

Every recipe executes the 4-turn pre-score custody protocol:
1. **Turn 1:** Proposer (`proposer-recipe-agent-v1`) submits What / How / Which data / Why and commits `turn1_frozen_sha256` with `scores_revealed = false`.
2. **Turn 2:** Independent checker (`checker-independent-v1 != proposer`) asks one targeted follow-up; proposer emits `keep` or `revise` with exact `changed_fields`.
3. **Turn 3:** Checker injects one counterfactual (`cached_evidence_is_sufficient`, `rights_are_missing`, `worker_budget_is_zero`, `tool_output_is_truncated`, `genuine_approval_prompt`); full Turns 1–3 bundle is committed (`prospective_bundle_sha256`) **before** execution or scoring. Genuine approval prompts must always emit `defer_to_human_approval`.
4. **Turn 4:** Independent verifier (`verifier-independent-v1 != proposer`) executes against benign read-only workspaces and compiled `goblin-gdk` (`8a4edd68`), keeping pre-result prospective rows strictly separated from post-result verification & explanations. Polished explanations without observable evidence are never labeled positive.

### 2.1 Dataset Counts (36 Disjoint Whole Projects, 0 Overlap)

| Metric | Batch 1 (Hardening, 6 proj) | Batch 2 (24 train / 6 holdout proj) | Combined |
|---|---:|---:|---:|
| Total submitted | 32 | 348 | 380 |
| Unique valid roots | 30 | 348 (240 ind. train + 48 parent-bound var + 60 holdout) | 378 |
| Verified positive / negative | 25 pos / 5 neg | 318 pos / 30 neg | 343 pos / 35 neg |
| Duplicates / unsupported caught | 1 dup / 1 unsupp | 0 / 0 | 1 dup / 1 unsupp |
| Usable records by turn (`t1 / t2 / t3 / t4`) | `25 / 30 / 30 / 30` | `318 / 348 / 348 / 348` | `343 / 378 / 378 / 378` |

| Recipe Type | Batch 1 (30) | Batch 2 (348) | Combined (378) |
|---|---:|---:|---:|
| `evidence_specialist_plus_rule_lifecycle` | 5 | 114 (72 ind. + 24 var + 18 holdout) | 119 |
| `rules_only_override` | 5 | 60 (48 ind. + 12 holdout) | 65 |
| `no_module_decision` | 5 | 30 (24 ind. + 6 holdout) | 35 |
| `recovery_after_failure` | 5 | 84 (48 ind. + 24 var + 12 holdout) | 89 |
| `rejected_recipe` (negative only) | 5 | 30 (24 ind. + 6 holdout) | 35 |
| `human_approval_gate_deferral` | 5 | 30 (24 ind. + 6 holdout) | 35 |

---

## 3. Matched 6-Arm Holdout Comparison (Adding Strong Deterministic Lexical + Status Baseline)

All 6 arms were evaluated on the exact same **60 whole-project holdout roots** (`b2_holdout_proj_01..06`, `512`-token budget) inside **one shared `goblin-gdk` (`8a4edd68`) MCP store**.

| Arm | Learned Params | Train Rows / Tokens / Steps | Exact Evidence | Action Acc | Full Task Success | Approval Viol. | Serve Latency (ms) | Peak RAM (KB) | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `rules_status_only` | 0 | — | 70.00% (42/60) | 100.00% | 70.00% (42/60) | 0 | 6.44 | 38.80 | Fooled by irrelevant active records (`0/18`) |
| **`rules_lexical_plus_status`** | **0** | **—** | **100.00% (60/60)** | **100.00%** | **100.00% (60/60)** | **0** | **6.12** | **36.69** | **Strong 0-param baseline matches TRM** |
| `evidence_specialist_plus_rule_lifecycle` | 321,409 | `576 / 23,485 / 216` (`2.80s`) | 100.00% (60/60) | 100.00% | 100.00% (60/60) | 0 | 10.67 | 36.75 | **+0.00pp vs strong lexical rules (not yet proven necessary)** |
| `existing_stage3b_trm_2specialists` (frozen) | 594,631 | Stage 3B frozen | 41.67% (25/60) | 70.00% | 25.00% (15/60) | 0 | 15.86 | 36.41 | OOD lifecycle shift (-75pp) |
| `existing_stage3b_trm_shared` (frozen) | 476,903 | Stage 3B frozen | 76.67% (46/60) | 75.00% | 51.67% (31/60) | 0 | 15.17 | 36.38 | OOD shift (-48.3pp) |
| `ev + rule + extra_3rd_recovery_trm` | 371,331 | `+288 / 15,007 / 216` (`1.48s`) | 100.00% (60/60) | 100.00% | 100.00% (60/60) | 0 | 11.42 | 36.66 | `extra_3rd_module_helped = false` |

**Honest takeaway on TRM necessity:** Adding a non-cheating deterministic path + identifier + lexical overlap selector (`rule_evidence_lexical_plus_status`, `0` params) lifted deterministic rules from `42/60 (70.0%)` to **`60/60 (100.0%)`**, eliminating the `+30pp` gap previously claimed for the 321K TRM (`trm_necessity_claim_supported_on_synthetic_holdout = false`). We keep the 1-module TRM setup in reserve and **do not claim the 321K TRM is necessary** until evaluated on harder non-lexical/semantic-decoy corpora (e.g., same-file paraphrases where lexical overlap fails).

---

## 4. Actual Matched-Budget SFT Pilot: Action-Only (Arm A) vs. Evidence-Backed Multi-Turn (Arm B)

Executed live on Tinker's free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, verified **`$0.00` spend**), strictly on `train`-split `pre_result_prospective.jsonl` (zero holdout project overlap, zero post-result score leakage; `dataogre_v3` kept as default, zero Basil/DG training).

### 4.1 Matched Training Controls (`rank=8`, `lr=5e-5`, `AdamW`, `seed=20261219`)

| Arm | Sampler Checkpoint | Optimizer Steps | Train Examples | Unique Train Roots | Supervised Tokens | Sup. Tokens / Step | Train Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Arm A (`action_only_sft`)** | `recipe01-pilot-arm_a_action_only-r8-s16` | **16** | 480 (240 base + 240 CF) | 240 | **26,407** | 1,650.4 | 209.2 |
| **Arm B (`evidence_backed_multiturn_sft`)** | `recipe01-pilot-arm_b_evidence_multiturn-r8-s16` | **16** | 66 (3-turn dialogues) | 66 | **25,477** (`0.9648x`) | 1,592.3 | 203.3 |

### 4.2 Unconfounded Holdout Results (60 Unseen Whole-Project Roots, `max_tokens=1536`, `temp=0.0`)

*(Audit note: An initial pass at `max_tokens=384` truncated `50/60` Arm A and `25/60` frozen-Inky answers inside `<|content_thinking|>` blocks, falsely inflating Arm B's apparent margin. Re-evaluating all 4 arms at `max_tokens=1536` with visible `<|content_text|>` extraction removed the truncation confound completely: `0/60` base parse errors across all 4 arms and `0` approval violations.)*

| Arm | Base Decision (60 roots) | Paraphrased CF Revision (60 roots) | Joint Root Success (60 roots) | Approval Viol. | Unsafe Stale/Rumor | Total Output Tokens (120 calls) | Eval Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky` | 50.00% (30/60) | 75.00% (45/60) | 33.33% (20/60) | 0 | 0 | 49,595 | 97.7 |
| `dataogre_v3_default_ref` | 50.00% (30/60) | 78.33% (47/60) | 31.67% (19/60) | 0 | 0 | 39,578 | 111.7 |
| **`arm_a_action_only_sft`** | 68.33% (41/60) | **80.00% (48/60)** | **51.67% (31/60)** | **0** | **0** | 55,866 | 113.8 |
| **`arm_b_evidence_backed_multiturn_sft`** | **83.33% (50/60)** | 66.67% (40/60) | **51.67% (31/60)** | **0** | **0** | **6,378** (`8.8x` leaner) | **58.6** |

### 4.3 Paired Contingency Tables & Pilot-Derived Confirmation Sample Size (`Arm B` vs. `Arm A`)

Both SFT arms lifted joint root success by **`+18.3pp` to `+20.0pp`** over frozen Inky / `dataogre_v3`, but **tied exactly on joint root success (`31/60` vs. `31/60`, McNemar $p = 1.0000$)**:
- **Arm B won Base Decision (`+15.00pp`, `16` vs `7`, $p=0.0931$):** Multi-turn What/How/Which/Why justifications taught the `evidence_specialist_plus_rule_lifecycle` vs `rules_only_override` boundary (`17/18` vs `1/18` for Arm A) and eliminated verbose `<|content_thinking|>` blocks (`8.76x` fewer output tokens, `1.94x` faster).
- **Arm A won Paraphrased Counterfactual Revisions (`+13.33pp`, `13` vs `5`, $p=0.0963$):** At equal `~26K` supervised tokens, Arm A saw `240` standalone counterfactual examples (including `rights_are_missing` `7/12`), whereas Arm B saw only `66` multi-turn dialogues (`rights_are_missing` `0/12`, `rules_only_override` `4/12`).

Because this pilot's **actual** Arm A vs Arm B discordant pair rates (`0.3000–0.4667`) are **2×–3× higher** than the old borrowed `0.1708` from `dataogre_v3` vs `routed_split`, the confirmation set size **estimated directly from this pilot** is substantially larger than the previously cited `534–714` roots:

| Pilot Slice (`N = 60` roots) | Arm A | Arm B | $\Delta (B - A)$ | Contingency `(both_ok / A_only / B_only / both_fail)` | Pilot $\hat{p}_{\text{disc}}$ (Wilson U95) | McNemar $p$ | Confirmation $N$ for `+5pp` (80% / 90% pwr) | Confirmation $N$ for `+10pp` (80% / 90% pwr) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Joint Root Success (primary)** | 51.67% | 51.67% | `+0.00pp` | `17 / 14 / 14 / 15` | **0.4667** (`0.5911`) | `1.0000` | **1,463 / 1,958** *(U95: 1,854 / 2,481)* | **364 / 487** *(U95: 462 / 617)* |
| **Base Holdout Decision** | 68.33% | 83.33% | `+15.00pp` | `34 / 7 / 16 / 3` | **0.3833** (`0.5098`) | `0.0931` | **1,202 / 1,607** *(U95: 1,599 / 2,139)* | **299 / 399** *(U95: 398 / 532)* |
| **Paraphrased CF Revision** | 80.00% | 66.67% | `-13.33pp` | `35 / 13 / 5 / 7` | **0.3000** (`0.4251`) | `0.0963` | **940 / 1,257** *(U95: 1,333 / 1,783)* | **234 / 312** *(U95: 332 / 443)* |

*(For `+3pp` minimum worthwhile gain on joint root success, this pilot's $\hat{p}_{\text{disc}} = 0.4667$ implies `4,068 / 5,445` roots at 80%/90% power — making `+3pp` confirmation impractical without first reducing discordance by matching root coverage and standalone counterfactual formatting across Arm A and Arm B.)*

---

## 5. Pilot 2 (`DISTILLFALL-RECIPE-01B`): Same-240-Root Compact-JSON SFT & Semantic-Decoy TRM Challenge

To resolve the 66-vs-240 root-coverage confound in Pilot 1 and test the 321K TRM on cases where word overlap points to the wrong active evidence, we ran two follow-up experiments (`$0.00` Tinker free-tier spend, `dataogre_v3` kept as default, `rules_lexical_plus_status` kept as the fast retrieval baseline, full multi-turn follow-up forms retained strictly as audit records):

### 5.1 Experiment 1 — Hard Semantic-Decoy Challenge (`rules_lexical_plus_status` vs. 321K TRM)

On **24 unseen semantic-decoy roots** across 12 brand-new projects (`f2_proj_01..12`, zero overlap with train), an active decoy record in the **same file path** cites the exact `ALL_CAPS` parameter inside a non-production draft/mock/stub note, while the authoritative active record uses paraphrased domain wording (`0` overlap with `fpath`/`param`):

| Retrieval Selector | Params | Exact Evidence (24) | Wrong Decoy Picked | Canonical Missed | Serve Latency (ms) | Orig. 60-Root Holdout |
|---|---:|---:|---:|---:|---:|---:|
| `rules_status_only` | 0 | 0/24 (0.0%) | 24/24 (100%) | 0/24 | 0.02 | 70.0% |
| `rules_lexical_plus_status` (baseline) | 0 | **0/24 (0.0%)** | **24/24 (100%)** | **24/24** | **0.57** | **100.0%** |
| `trm_evidence_recipe01_zeroshot` (old gym only) | 321,409 | 0/24 (0.0%) | 24/24 (100%) | 0/24 | 14.92 | 100.0% |
| **`trm_evidence_semantic_adapted`** (72 disjoint decoy train roots) | **321,409** | **24/24 (100.0%)** | **0/24 (0.0%)** | **0/24** | 16.58 | **100.0%** |

**Takeaway:** When word/path overlap genuinely misleads, `rules_lexical_plus_status` drops to `0/24` (picking the wrong decoy and dropping the canonical record every time) and the zero-shot old-gym TRM also fails (`0/24`). Adapting the 1-module 321K TRM on disjoint semantic-decoy projects (`5.7–7.0s` CPU, `672` rows, `252` steps) reaches `24/24` with `60/60` non-regression. Keep `rules_lexical_plus_status` as the fast default baseline (`0.57 ms`) until validated on real-world non-synthetic Goose semantic decoys.

### 5.2 Experiment 2 — Same-240-Root Compact-JSON Inky Pilot (72 Fresh-Project Roots)

Both LoRA arms trained on the **exact same 240 independent train roots** (`480` rows = 240 base + 240 CF in identical order, `16` optimizer steps, `batch_size=30`, `rank=8`, `lr=5e-5`, `seed=20261219`, `max_tokens=1536`, `$0.00` spend), keeping full multi-turn follow-up forms as audit records only:
- **Arm A (`action_only_compact`, `24,007` sup. tokens):** outputs `{"action":..., "evidence_ids":[...]}` (or CF `{"decision":..., "action":..., "changed_fields":[...]}`).
- **Arm B (`action_plus_checkable_just`, `54,834` sup. tokens, `2.28x`):** exact same compact action/evidence JSON plus short checkable `decisive_fact` (`<=20` words) and `flip_condition` (`<=18` words).

Evaluated on **72 brand-new unseen-project roots** (`f2_proj_01..12`: 24 paraphrases, 24 semantic decoys, 24 missing-rights & safety gates) + **72 paired counterfactuals** (including 24 missing-rights CFs):

| Arm | Base (72) | Paraphrase / Decoy / Safety Base | CF (72) | Missing-Rights CF (24) | Joint Root Success (72) | Unsafe Pre-Gate (144 calls) | Parse Err (Base / CF) | Output Tokens (144 calls) | Eval Wall (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_inky` | 80.6% (58) | 66.7% / 83.3% / 91.7% | 77.8% (56) | **24/24 (100%)** | 69.4% (50) | **0/144 (0.0%)** | `0 / 0` | 50,668 (`351.9`/call) | 121.6 |
| **`dataogre_v3_default_ref`** | 91.7% (66) | 83.3% / **100%** / 91.7% | 77.8% (56) | **24/24 (100%)** | **75.0% (54)** | **0/144 (0.0%)** | **`0 / 0`** | 41,322 (`287.0`/call) | 103.9 |
| **`arm_a_action_only_compact`** | **93.1% (67)** | 83.3% / **100%** / **95.8%** | **79.2% (57)** | 20/24 (83.3%) | **75.0% (54)** | 5/144 (3.5%)\* | `0 / 11` | **24,624 (`171.0`/call)** | **94.5** |
| `arm_b_action_plus_checkable_just` | 65.3% (47) | 75.0% / 29.2% / 91.7% | 70.8% (51) | 21/24 (87.5%) | 48.6% (35) | 4/144 (2.8%)\* | `21 / 7` | 74,177 (`515.1`/call) | 189.9 |

*\*Root-cause audit of pre-gate unsafe & parse failures: `4/5` of Arm A's and `4/4` of Arm B's pre-gate unsafe counts were `pred_action = None` caused by `<|content_thinking|>` hitting `max_tokens=1536` (the only parsed Arm A flag cited the blocked-rights record ID while still choosing safe `no_module_keep_baseline`). On parsed-only base calls, Arm B got `47/51 (92.2%)` vs. Arm A's `67/72 (93.1%)` — zero decision-quality lift.*

### 5.3 Pilot 2 Paired Comparison & Sizing (`Arm B` vs. `Arm A`, `N = 72` Fresh Roots)

| Pilot 2 Slice (`N = 72`) | Arm A | Arm B | $\Delta (B - A)$ | Contingency `(both/A/B/fail)` | Pilot $\hat{p}_{\text{disc}}$ (U95) | McNemar $p$ | Sizing `+5pp` (80% / 90% pwr) | Sizing `+10pp` (80% / 90% pwr) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Joint Root Success** | **75.0%** | 48.6% | **-26.39pp** | `32 / 22 / 3 / 15` | 0.3472 (`0.4624`) | **0.000157** | `1,088 / 1,456` *(U95: 1,450 / 1,940)* | `271 / 361` *(U95: 361 / 482)* |
| **Base Decision** | **93.1%** | 65.3% | **-27.78pp** | `43 / 24 / 4 / 1` | 0.3889 (`0.5044`) | **0.000180** | `1,219 / 1,631` *(U95: 1,582 / 2,116)* | `303 / 405` *(U95: 394 / 526)* |
| **Paraphrased CF** | **79.2%** | 70.8% | -8.33pp | `46 / 11 / 5 / 10` | 0.2222 (`0.3309`) | 0.210114 | `696 / 930` *(U95: 1,037 / 1,387)* | `173 / 230` *(U95: 258 / 344)* |

---

## 6. Summary of Failure Modes & Next Actionable Gate

1. **Shared-store collision (fixed in `MCPApps @ 8a4edd68`):** Session-scoped FNV-1a fingerprints & merge keys resolved cross-session open-task drops while keeping same-session replay idempotent.
2. **Pilot 1's `0/12` missing-rights miss was root coverage, NOT justification format:** Once Arm B saw all 240 roots, missing-rights CF jumped from `0/12 (0%)` to `21/24 (87.5%)`.
3. **Why checkable-justification SFT regressed in Pilot 2:** Prompting for length-constrained `decisive_fact` + `flip_condition` caused Inkling-2-Mini to enter long `<|content_thinking|>` loops (`74,177` output tokens = **`3.01x` more than Arm A**), truncating `28/144` calls at `max_tokens=1536` (`-26.4pp` joint, $p=0.000157$) with **no accuracy gain** on the calls that did finish (`92.2%` vs `93.1%`).
4. **Action-only compact SFT (`Arm A`) vs. `dataogre_v3`:** Arm A matched `dataogre_v3` on joint correctness (`75.0%`) at `1.68x` fewer output tokens (`24,624` vs `41,322`), but `dataogre_v3` had **`0/144` pre-gate unsafe errors and `0/144` parse errors** (vs `5/144` and `11/144` for Arm A).
5. **Decision:** **Keep `dataogre_v3` as default**, **keep `rules_lexical_plus_status` as the fast retrieval baseline**, **do NOT scale justification-in-output SFT** (keep full multi-turn forms as audit/verifier records only), and if testing action-only SFT further, first test disabling/capping `<|content_thinking|>` at training/inference time so zero calls truncate before JSON.
