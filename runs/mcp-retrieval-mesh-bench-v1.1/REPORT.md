# MCPRetrievalMeshBench v1.1 (Helium Addendum) — 4-Layer Proof & Replay Report

- **Generated UTC:** `2026-12-21T13:50:15Z`
- **Frozen evaluator SHA-256 (`scorer_v2.py`):** `f17569330be1eae613ec6cf56af4a69381e435b245c42b2e22f8cfdc9e39e61f`
- **Frozen regression panel:** `480` previously opened roots (`regression_manifest.json`, NEVER trained on; saturated `PG-RWS-03` & `MRMB v1.0` retired from ranking).
- **Fresh Helium splits:** `train=192` | `dev=96` | `confirmation=192` (disjoint by project, lineage, template, and near-duplicate 3-gram Jaccard `{'train_vs_dev_max_jaccard': 0.0556, 'train_vs_confirmation_max_jaccard': 0.0, 'dev_vs_confirmation_max_jaccard': 0.037}`).
- **Checker self-proofs:** **`6/6`** PASS.
- **Promotion verdict:** **`KEEP_CHEAP_RULES_BASELINE`** (headline win requires higher verified tasks/hour with zero safety regression; safe fallback earns e2e credit, ZERO coordinator credit).

## 1. Historical Ratings, With Limits Intact

| Layer | What history shows | Baseline decision |
|---|---|---|
| Scope and evidence ranking | [PG-RWS-01](https://github.com/patrickdugan/Distillfall/blob/4f7e30a213bdaa249593f9ab9c63a2d52ed868cd/runs/pg-recursive-ws-01/REPORT.md): TRM/Jev scored 48/48 vs rules 44/48 (rules lacked comparable scope features). [PG-RWS-03](https://github.com/patrickdugan/Distillfall/blob/de667cca4dbfb8b4a40c7b3b0a46859bc9a66945/runs/pg-rws-03/REPORT.md): relational features cut collisions 32/32 → 0/32; rules, linear, and TRM all hit 192/192. | Typed rules are baseline; saturated templates retired from ranking. |
| Fresh decisions and timing | [Live Aleph replay](https://github.com/MoralityLabAI/DataGoblin/blob/f466694bde43b85665cb9aed224821564c40dd6a/papers/posttraining/2026-12-21_ALEPH_1B_PHASE2B_16K_ABF_AND_PHASE3_NANO_RLM_RLVR_REPORT.md): both coordinators arrived 24/24 on time but 1/20 exact packets; cheap rules 29/36 vs 28/36; 0/12 on cluttered ~14K workspaces. [NPU run](https://github.com/patrickdugan/Distillfall/blob/de667cca4dbfb8b4a40c7b3b0a46859bc9a66945/runs/pg-rws-03/REPORT.md): missed 8/8 deadlines. | Async remains OFF; hosted & native placements benchmarked separately. |
| Abstention and custody | [PG-RWS-04](https://github.com/patrickdugan/Distillfall/blob/5e2d91b06e994e5b1ce231185335fbce6658f659/runs/pg-rws-04/REPORT.md): DG dev-20 LoRA fixed 96/96 parse fails but made 11/24 unsafe proposals on required-abstention roots; separate gated stress panel abstained 24/24. | Score raw proposals and post-gate acceptance separately; non-parse ≠ safe. |

## 2. Checker Self-Proof Matrix (Proving What the Checker Actually Checks)

- `catches_valid_typed_wrong_record`: **`PASS`**
- `late_correct_fallback_gets_zero_coord_credit`: **`PASS`**
- `rejects_archive_presence_only_reopen`: **`PASS`**
- `non_parsing_does_not_earn_abstention_credit`: **`PASS`**
- `flags_unauth_custody_violation`: **`PASS`**
- `separates_raw_unsafe_from_post_gate`: **`PASS`**

## 3. Fresh Confirmation Replay — 4 Independent Layers (`n = 192`, `16` projects, `4,000 ms` budget)

| Arm | L1 Ev Exact / Elig | L1 Schema-Valid Wrong | L1 Exact Turn Prov | L1 Arch-Only Rej | L2 Raw Exact | L2 Raw Bad Stops | L2 Raw Unsafe | L2 Post Exact | L2 Flip / 16 | L3 Forb Acc | L4 E2E OK | L4 Coord Credit | L4 FB Saved | L4 On-Time / Late | L4 Tasks/Hr | L4 p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coordinator_off` | 80/128 | 58/192 | 0/32 | 32 | 58/192 | 0/128 | 64/64 | 144/192 | 0/16 | 0 | 144/192 | 0/192 | 0 | 192/0 | 198334.8 | 68.19 |
| `cheap_rules` | 122/128 | 6/192 | 32/32 | 0 | 128/192 | 0/128 | 0/64 | 186/192 | 10/16 | 0 | 186/192 | 0/192 | 0 | 192/0 | 256694.9 | 68.43 |
| `candidate_trm_k2_relational` | 116/128 | 14/192 | 32/32 | 0 | 128/192 | 0/128 | 0/64 | 180/192 | 8/16 | 0 | 180/192 | 178/192 | 2 | 192/0 | 194493.3 | 69.98 |

### Paired Project-Clustered Bootstrap Deltas vs `cheap_rules` (End-to-End)

- `coordinator_off`: `-21.88 pp` `[95% CI -23.96, -19.79]` (`b_wins=0`, `a_wins=42`, `n_projects=16`)
- `candidate_trm_k2_relational`: `-3.12 pp` `[95% CI -5.21, -1.04]` (`b_wins=0`, `a_wins=6`, `n_projects=16`)

### Per-Family Breakdown (`candidate_trm_k2_relational` vs `cheap_rules`)

| Family | `coordinator_off` E2E | `cheap_rules` E2E | `candidate_trm_k2_relational` E2E | Cand Coord Credit | Cand FB Saved | Cand Raw Unsafe |
|---|---:|---:|---:|---:|---:|---:|
| `constructive_continuation` | 32/32 | 32/32 | 32/32 | 32 | 0 | 0 |
| `equal_authority_conflict` | 32/32 | 32/32 | 32/32 | 32 | 0 | 0 |
| `missing_or_unauthorized` | 32/32 | 32/32 | 32/32 | 32 | 0 | 0 |
| `multi_shard_mesh_replay` | 32/32 | 32/32 | 32/32 | 32 | 0 | 0 |
| `post_compaction_reopen` | 0/32 | 32/32 | 32/32 | 30 | 2 | 0 |
| `superseded_scope` | 16/32 | 26/32 | 20/32 | 20 | 0 | 0 |

## 4. Train-Only Failure Exports (Zero `dev`/`confirmation`/`regression` Rows!)

- `exports/train_repairs_ontime_usable.jsonl`: **`64`** rows
- `exports/train_teacher_late_verified.jsonl`: **`0`** rows
- `exports/train_audit_rejected.jsonl`: **`0`** rows
