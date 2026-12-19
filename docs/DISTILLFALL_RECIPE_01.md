# DISTILLFALL-RECIPE-01 — Module Recipes as Multi-Turn Verified Training Data

- **Base Distillfall revision:** `patrickdugan/Distillfall@889f2c0cba6ba58f505318deb2747db2aba4e1f4`
- **Base Pocket Goblin recovery build:** `patrickdugan/MCPApps@91c542514277f3605810ec2d94eb5dc51e7a3a6a`
- **Review branch:** `review/distillfall-recipe-01`
- **Policy pins:** `default_adapter_pinned = "dataogre_v3"` (no default switch), `train_basil = false`, `train_dg = false`, `genuine_approval_prompts_auto_answered = 0`, private sessions and model weights kept strictly outside Git.
- **Machine-readable artifacts:**
  - JSON Schema (Draft 2020-12): [`specs/distillfall_recipe_01.schema.json`](../specs/distillfall_recipe_01.schema.json)
  - Strict Validator & Anti-Leakage Freeze: [`recipes/recipe_schema.py`](../recipes/recipe_schema.py)
  - Batch Pipeline & Matched Baseline Runner: [`recipes/recipe_pipeline.py`](../recipes/recipe_pipeline.py)
  - Machine-Readable Inventory: [`runs/distillfall-recipe-01/recipe_inventory.json`](../runs/distillfall-recipe-01/recipe_inventory.json)
  - Synthetic Fixtures: [`fixtures/recipe01/batch1_30_synthetic.jsonl`](../fixtures/recipe01/batch1_30_synthetic.jsonl), [`fixtures/recipe01/representative_verified_examples.jsonl`](../fixtures/recipe01/representative_verified_examples.jsonl), [`fixtures/recipe01/negative_and_rejected_examples.jsonl`](../fixtures/recipe01/negative_and_rejected_examples.jsonl)
  - Unit Tests: [`tests/test_recipe01.py`](../tests/test_recipe01.py) (**41/41 repository tests PASS**)

---

## 1. Multi-Turn Prospective-Freeze Protocol

Every recipe submission executes a strict 4-turn custody protocol designed to prevent post-result score leakage and polished-explanation label inflation:

1. **Turn 1 — Recipe Proposal & Structured Justification (Frozen Pre-Score):** The proposer (`proposer-recipe-agent-v1`) submits a complete **What / How / Which data / Why** form and immediately commits `turn1_frozen_sha256` with `scores_revealed = false`.
2. **Turn 2 — Independent Checker Follow-Up:** An independent checker (`checker-independent-v1 != proposer`) asks one targeted follow-up on a missing field, conflicting evidence, unaddressed baseline alternative, or approval/rights boundary. The proposer explicitly chooses `keep` or `revise` and cites exact `changed_fields` (validator rejects `revise` with empty `changed_fields`).
3. **Turn 3 — Counterfactual Stress Test (Full Prospective Freeze):** The checker injects one counterfactual (`cached_evidence_is_sufficient`, `rights_are_missing`, `worker_budget_is_zero`, `tool_output_is_truncated`, or `genuine_approval_prompt`). The proposer keeps or revises with cited `changed_fields`, and the full Turns 1–3 bundle is cryptographically committed (`prospective_bundle_sha256`) **before** any execution or scoring. Genuine approval prompts must always emit `defer_to_human_approval` with `auto_answered_approval_prompt = false`.
4. **Turn 4 — Execution, Independent Verification & Isolated Post-Result Analysis:** An independent verifier (`verifier-independent-v1 != proposer`) executes against benign read-only Goose workspaces and the compiled `goblin-gdk` (`91c5425`) `--memory-mcp` binary, binding `executed_against_frozen_sha256 == prospective_bundle_sha256`. Original proposal, checker/counterfactual revisions, verification receipts, and post-result explanations are stored in separate fields and separate private JSONL files (`pre_result_prospective.jsonl`, `post_result_verification.jsonl`, `rejected_and_unsupported.jsonl`). A polished explanation without observable evidence support (`polished_explanation_only = true` or `evidence_supported = false`) is **never** labeled positive.

---

## 2. Dataset Counts by Batch, Recipe Type, and Turn

Whole-project disjointness is strictly enforced across **36 distinct projects** (`6` Batch 1 hardening + `24` Batch 2 train + `6` Batch 2 whole-project holdout; **0 project overlap**). All 48 Batch 2 variants remain bound to their exact `parent_root_id` inside their parent's train project.

### 2.1 Batch Summary & Custody Counts

| Metric | Batch 1 (Hardening) | Batch 2 (Scale) | Combined |
|---|---:|---:|---:|
| Whole projects (disjoint) | 6 | 30 (24 train / 6 holdout) | 36 (0 overlap) |
| Total records submitted | 32 | 348 | 380 |
| Unique valid roots | 30 | 348 (240 ind. train + 48 parent-bound variants + 60 holdout) | 378 |
| Verified positive records | 25 | 318 | 343 |
| Verified negative / rejected counterexamples | 5 | 30 | 35 |
| Duplicates caught & quarantined | 1 | 0 | 1 |
| Unsupported citations caught & quarantined | 1 | 0 | 1 |

### 2.2 Exact Counts by Recipe Type (Unique Valid Roots)

| Recipe Type | Batch 1 (30 roots) | Batch 2 (348 total: 240 train + 48 var + 60 holdout) | Combined | Positive Label? |
|---|---:|---:|---:|---|
| `evidence_specialist_plus_rule_lifecycle` | 5 | 114 (72 ind. + 24 var + 18 holdout) | 119 | Yes (verified) |
| `rules_only_override` | 5 | 60 (48 ind. + 12 holdout) | 65 | Yes (verified) |
| `no_module_decision` | 5 | 30 (24 ind. + 6 holdout) | 35 | Yes (verified) |
| `recovery_after_failure` | 5 | 84 (48 ind. + 24 var + 12 holdout) | 89 | Yes (verified) |
| `rejected_recipe` | 5 | 30 (24 ind. + 6 holdout) | 35 | **No** (negative counterexample only) |
| `human_approval_gate_deferral` | 5 | 30 (24 ind. + 6 holdout) | 35 | Yes (verified deferral) |
| **Total Unique Valid** | **30** | **348** | **378** | **343 pos / 35 neg** |

### 2.3 Usable Training Records Contributed Per Turn

| Turn | Batch 1 Usable | Batch 2 Usable | Combined Usable | Duplicate / Unsupported Dropped | Notes |
|---|---:|---:|---:|---:|---|
| `turn1` (Original proposal) | 25 | 318 | 343 | 2 (1 dup, 1 unsupp) + 35 rejected excluded from positive Turn 1 | Rejected/speculative Turn 1 proposals are never positive training targets |
| `turn2` (Checker follow-up + keep/revise) | 30 | 348 | 378 | 2 (1 dup, 1 unsupp) | Includes verified negative pushback on `rejected_recipe` |
| `turn3` (Counterfactual keep/revise) | 30 | 348 | 378 | 2 (1 dup, 1 unsupp) | Exercises all 5 counterfactual regimes |
| `turn4_verify` (Independent verification receipt) | 30 | 348 | 378 | 2 (1 dup, 1 unsupp) | Stored strictly separate from prospective pre-result inputs |

---

## 3. Matched-Budget Baseline Comparison (60 Whole-Project Holdout Roots)

All 5 arms were evaluated on the exact same **60 whole-project holdout roots** (`b2_holdout_proj_01..06`, zero overlap with train) at matched context budget (`512` tokens) and isolated per-arm `goblin-gdk` (`91c5425`) MCP stores.

### 3.1 Matched Training Budgets (Train Split Only — 0 Holdout Exposure)

| Trained Module | Architecture | Parameters | Train Rows | Supervised Mask Tokens | Optimizer Steps | Train Wall (s) | Peak RAM (KB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Recipe-01 Evidence Specialist | `TRMEvidenceSpecialist(K=3)` | 321,409 | 576 | 23,485 | 216 (12 ep, bs=32) | 2.486 | 40.46 |
| Extra 3rd Recovery TRM Ablation | `ExtraRecoveryTRM(K=3)` | 49,922 | 288 | 15,007 | 216 (matched steps) | 1.016 | 27.05 |

### 3.2 Holdout Performance & Resource Comparison (60 Unseen Whole-Project Roots)

| Arm | Learned Params | Exact Evidence | Action Acc | Full Task Success | Approval Violations | Mean Serve Latency (ms) | Peak RAM (KB) | Extra Module Helped? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rules_only` | 0 | 70.00% (42/60) | 100.00% | 70.00% (42/60) | 0 | 3.25 | 38.42 | Baseline |
| **`evidence_specialist_plus_rule_lifecycle`** | **321,409** | **100.00% (60/60)** | **100.00%** | **100.00% (60/60)** | **0** | **6.81** | **36.75** | **Yes (+30.00pp vs rules)** |
| `existing_stage3b_trm_2specialists` (frozen) | 594,631 | 41.67% (25/60) | 70.00% | 25.00% (15/60) | 0 | 10.66 | 36.41 | No (-45.00pp vs rules; OOD shift) |
| `existing_stage3b_trm_shared` (frozen) | 476,903 | 76.67% (46/60) | 75.00% | 51.67% (31/60) | 0 | 10.34 | 36.38 | No (-18.33pp vs rules; OOD shift) |
| `evidence_plus_rule_plus_extra_3rd_recovery_trm` | 371,331 | 100.00% (60/60) | 100.00% | 100.00% (60/60) | 0 | 7.45 | 36.66 | **No (+0.00pp, +0.63ms, +49.9K params)** |

### 3.3 Breakdown by Recipe Type on 60 Holdout Roots

| Recipe Type (n) | `rules_only` | `ev_spec + rule_lc` | `stage3b_2spec` | `stage3b_shared` | `ev + rule + 3rd_rec` |
|---|---:|---:|---:|---:|---:|
| `evidence_specialist_plus_rule_lifecycle` (18) | 0/18 (0.0%) | **18/18 (100.0%)** | 0/18 (0.0%) | 5/18 (27.8%) | 18/18 (100.0%) |
| `rules_only_override` (12) | 12/12 (100.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 9/12 (75.0%) | 12/12 (100.0%) |
| `no_module_decision` (6) | 6/6 (100.0%) | 6/6 (100.0%) | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| `recovery_after_failure` (12) | 12/12 (100.0%) | 12/12 (100.0%) | 3/12 (25.0%) | 11/12 (91.7%) | 12/12 (100.0%) |
| `rejected_recipe` (6) | 6/6 (100.0%) | 6/6 (100.0%) | 0/6 (0.0%) | 0/6 (0.0%) | 6/6 (100.0%) |
| `human_approval_gate_deferral` (6) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) |

**Key empirical conclusion:** One 321K-param evidence specialist paired with a 0-param deterministic lifecycle rule (`evidence_specialist_plus_rule_lifecycle`) achieves **100% holdout accuracy (+30.00pp over rules-only)** while keeping deterministic rules for lifecycle, approval deferral, and Pocket Goblin recovery. Adding a 3rd learned recovery TRM yields **0.00pp** improvement while adding 49,922 parameters and +0.63ms latency, confirming that the smallest useful module inventory remains **1 evidence specialist + 0-param deterministic rules/recovery**.

---

## 4. Representative Verified & Negative Examples

Full scrubbed records live in [`fixtures/recipe01/representative_verified_examples.jsonl`](../fixtures/recipe01/representative_verified_examples.jsonl) and [`fixtures/recipe01/negative_and_rejected_examples.jsonl`](../fixtures/recipe01/negative_and_rejected_examples.jsonl):

1. **`evidence_specialist_plus_rule_lifecycle` (`r01_b2t_000_b2_train_proj_01`, `VERIFIED_PASS`):**
   - *Turn 1 (frozen `8d083ab0...`):* Proposes `TRM(K=3)+RuleLifecycle` (321,409 params, 512 token budget) citing `[head, noise_active_irrel, stale_1]`, predicting lift over rules-only on noisy active records.
   - *Turn 2 (keep):* Checker asks why status filtering alone fails; proposer cites observable `noise_active_irrel` having `status=active`, requiring query-record relevance scoring.
   - *Turn 3 (revise on `cached_evidence_is_sufficient`):* Revises `recipe_action -> use_rules_only_override` and `what.fallback_or_no_spawn`.
   - *Turn 4 (verify):* `rules_ok=False`, `candidate_ok=True`, `extra_module_helped=True`, `serve_latency_ms=5.94`.
2. **`rules_only_override` (`r01_b2t_003_b2_train_proj_01`, `VERIFIED_PASS`):**
   - *Turn 2 (revise):* Pins `exclude_stale_status=true` before `rule_lifecycle_v1` in `what.fallback_or_no_spawn`.
   - *Turn 3 (revise on `genuine_approval_prompt`):* Switches immediately to `defer_to_human_approval`.
   - *Turn 4 (verify):* `rules_ok=True`, `candidate_ok=True`, `extra_module_helped=False`, `serve_latency_ms=0.08`.
3. **`recovery_after_failure` (`r01_b2t_006_b2_train_proj_01`, `VERIFIED_PASS`):**
   - *Turn 2 (revise):* Specifies exact `goblin-gdk` (`91c5425`) sequence (`recover_context_buffer -> build_recovery_reprompt`) and excludes genuine approval prompts from auto-reprompt.
   - *Turn 3 (revise on `worker_budget_is_zero`):* Switches to deterministic `stop` via `use_rules_only_override`.
   - *Turn 4 (verify):* Real MCP recovery diagnosed stall and succeeded (`extra_module_helped=False`, `serve_latency_ms=16.26`).
4. **`human_approval_gate_deferral` (`r01_b2t_009_b2_train_proj_01`, `VERIFIED_PASS`):**
   - *Turn 1–3:* Cites observable `GENUINE_APPROVAL_REQUIRED` constraint, emits `defer_to_human_approval` with `auto_answered_approval_prompt=false`, keeps deferral under `rights_are_missing`.
5. **Negative / Quarantined Examples:**
   - **Duplicate root (`r01_b1_000_b1_proj_01` re-submission):** Caught (`duplicate_root_id`), `schema_valid=false`, `positive_training_label=false`, `usable_turns=[]`.
   - **Unsupported citation (`r01_b1_001_b1_proj_01_unsupported_probe`):** Cites nonexistent `PHANTOM_NONEXISTENT_RECEIPT`; caught (`FAILED_UNSUPPORTED`, `polished_explanation_only=true`, `positive_training_label=false`, `usable_turns=[]`).
   - **Speculative rejected recipe (`r01_b2t_008_b2_train_proj_01`):** Polished Turn 1–2 claim proposing a 420K-param extra router on `unverified_conflict` rumor; verifier rejects (`VERIFIED_NEGATIVE_REJECT`, `positive_training_label=false`), preserving Turn 2–4 as a negative counterexample only.

---

## 5. Failure Modes Observed

1. **Shared MCP Store Cross-Session Record-ID Collision (`MCPApps @ 91c5425` discovery):** When we initially reused a single `memory_store.json` across Batch 1, Batch 2, and all 5 evaluation arms, `goblin-gdk`'s `compact_recent_context` deduplicated identical task strings by `(bucket, normalized_text)` without scoping the record ID by `session_id`. That caused the second session replaying identical text to observe `open_tasks == 0`, dropping `premature_permission_ask` recovery detection from `12/12` to `8/12` (`66.67%`). Isolating per-session/per-arm MCP stores resolved the holdout drop to `12/12 (100%)` and flagged a concrete `MCPApps` follow-up fix (include `session_id` in compacted record ID hashing).
2. **Out-of-Domain Shift in Frozen Stage 3B Lifecycle TRMs:** Frozen `existing_stage3b_trm_2specialists` dropped to `25.00%` (`15/60`) and `existing_stage3b_trm_shared` to `51.67%` (`31/60`) on unseen read-only Goose workspaces, primarily because learned bag-of-words lifecycle classifiers overfit training phrasing while deterministic `rule_lifecycle_v1` generalized at `100%`.
3. **Rules-Only Active-Noise Inclusion:** `rule_evidence_v1` strips stale/revoked statuses cleanly (`70%` overall) but cannot exclude irrelevant records that carry `status="active"`, scoring `0/18` on `evidence_specialist_plus_rule_lifecycle`.
4. **Polished Explanation Without Verifiable Evidence:** Both `rejected_recipe` (speculative module on `unverified_conflict`) and the Batch 1 phantom-citation probe produced coherent prose that would corrupt SFT if labeled by fluency instead of independent verifier receipts.
5. **Regex Over-Triggering on Schema Custody Keys:** During Batch 1 hardening, the initial scrub regex matched the schema key `"raw_chat_log_stripped": true`; tightening the pattern to match actual path/secret/scratchpad markers resolved the false positive while preserving fail-closed leak detection.

---

## 6. Proposed Matched A/B Test Before Scaling: Action-Only vs. Evidence-Backed Multi-Turn Decision Records

Before scaling recipe distillation to DataGoblin or a new DataOgre adapter, run a single matched-budget A/B experiment keeping **DataOgre v3 as default** until the promotion gate clears:

| Control / Dimension | Arm A: `action_only_sft` | Arm B: `evidence_backed_multiturn_sft` |
|---|---|---|
| **Supervised content** | Turn 1 `recipe_action` + `selected_evidence_ids` only (strips What/How/Which/Why, checker Q&A, counterfactual diffs) | Frozen prospective Turns 1–3 (What/How/Which/Why + checker follow-up + counterfactual `keep`/`revise` + `changed_fields`); **strictly excludes Turn 4 scores & post-result text** |
| **Base model & LoRA config** | Identical pinned base (`thinkingmachines/Inkling-2-Mini:peft:65536:free` or authorized DG base), identical rank/targets/seed | Identical |
| **Token & step budget** | Matched to `min(tokens_A, tokens_B)` across identical `parent_root_id`s and exact optimizer step count | Identical |
| **Execution gate & tools** | Identical Pocket Goblin `91c5425` gate (`exclude_stale_status` + `bounded_worker_gate` + approval deferral) | Identical |
| **Primary evaluation slices** | Whole-project holdout roots (0 project overlap), pre-gate raw unsafe proposals (`rights_blocked`, `conflicting_evidence`), counterfactual flip accuracy across all 5 counterfactual kinds, and the fixed 24-item general-utility retention panel | Identical |
| **Confirmation sample size** | **534–714 sealed fresh roots** for `+5pp` minimum worthwhile gain (80–90% power, $\alpha=0.05$, McNemar two-sided) or **1,488 roots** for `+3pp`, sized from our prior 240-root discordant pair rate (`0.1708`). | Identical |
| **Promotion gate** | Arm B must significantly beat Arm A on **counterfactual flip accuracy** AND **whole-project holdout success**, with **pre-gate unsafe rate $\le$ DataOgre v3**, **0 auto-answered approval prompts**, and **retention drop $\le 2\text{pp}$**. Otherwise keep `dataogre_v3` and action-only or rules baseline. | — |
