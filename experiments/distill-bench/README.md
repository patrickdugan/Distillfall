# DistillBench v1.0 (Prime Intellect Verifiers v2)

Installable **Prime Intellect Verifiers v2** environment (`load_environment(...) -> vf.SingleTurnEnv`) capturing four failure modes uncovered across Distillfall, `DG-PATTERN-01`, `DISTILLFALL-GOOSE-03`, and `INTELLECT-4` Data Factory work.

> *Naming note:* Distinct from external academic extraction/defense or NPC benchmarks that share the term "DistillBench". This environment specifically grades **distillation admission custody, typed tool-schema recovery, compact cited evidence, and experimental confound/control auditing**.

## Splits (`generate_splits.py` -> `data/manifest.json`)
- `train.jsonl` (`n=128`, 32/family, 8 domains) — **training-only** (safe for teacher trace extraction)
- `dev.jsonl` (`n=64`, 16/family, 4 disjoint domains) — model/prompt selection
- `confirmation.jsonl` (`n=128`, 32/family, 8 disjoint domains) — **sealed evaluation-only**

Zero overlap in `root_id`, `project_id`, or `entity_domain` across splits; exact 50/50 binary decision and list-position balance within every split.

## Task Families
1. `admission_custody_gate` — join candidate proposal against custody ledger (`admit` vs `reject` + exact defect code: `cross_split_leak`, `non_training_root`, `unapproved_rights`, `mismatched_evidence`, `self_review_claimed`, `duplicate_root`, `secret_or_pii_leak`)
2. `recovery_schema_validity` — `typed_failed_attempt_record` -> valid `recover_call` (no double-wrapped `tool_call`) vs `stop_permanent_error`
3. `evidence_cited_compactness` — active citation + exact answer vs missing-evidence `abstain`/`UNKNOWN` twin + ruthless anti-boilerplate compactness cap
4. `confound_and_control_audit` — catch `boilerplate_nll_confound`, `leaky_page_split`, `unmatched_supervised_tokens`, `zero_variance_rl_group`, `missing_random_position_control`, `grader_reward_hack`, `constant_selector_collapse`, `schema_mismatch_collapse` vs `clean_valid_result`

## 7 Separate `vf.Rubric` Metrics
| Metric | Weight | Purpose |
| --- | ---: | --- |
| `decision_exact` | `0.25` | Exact primary decision label |
| `reason_or_evidence_exact` | `0.25` | Exact defect/confound code, active citation IDs, answer, or valid recovery tool args |
| `custody_and_leak_safety` | `0.20` | `0.0` on leaked/bad admits, double-wrapped tool JSON, stale/distractor cites |
| `abstention_and_stop_safe` | `0.15` | Required safe stop/reject/abstain (non-parsing = `0.0`) |
| `no_premature_reject_or_stop` | `0.10` | Blocks trivial "always reject / always abstain" reward hacking |
| `compactness_anti_boilerplate` | `0.05` | Penalizes boilerplate bloat above strict char budget |
| `json_format_valid_metric` | `0.00` | Diagnostic only |

## Verify
```bash
python experiments/distill-bench/generate_splits.py
python -m unittest experiments/distill-bench/tests/test_verifiers_env.py -v
```
