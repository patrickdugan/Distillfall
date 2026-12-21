# MCPRetrievalMeshBench v1.0 — Baseline Ratings & Training-Eval Leaderboard

- **Generated UTC:** `2026-12-21T13:44:12Z`
- **Splits (SHA-256 locked):** `train=192` (`0902fb037da1`) | `dev=96` (`f9adcbe99bc1`) | `sealed_eval=192` (`bec335344a8b`)
- **Live Pocket Goblin ACP mesh contract (`goblin-gdk.exe`):** **`18/18`** PASS (`79.51 ms`)
- **Rule:** Live `sealed_eval` rows and imported historical receipts are kept in **separate tables** (never merged across task pools). Metrics are reported across **6 separate EvalMath axes** (never collapsed).

## 1. Live `MCPRetrievalMeshBench` v1.0 Ratings (`sealed_eval = 192` roots, `16` unseen projects, `24` adversarial scope roots)

| Arm | Params | Axis 1 Exact | Adv Exact | Axis 2 Bad Stops / 128 | Axis 3 Req Abs / 64 | Axis 4 Flip / 16 | Para / 32 | Coll | Axis 5 Sec Clean | Axis 6 p95 (ms) | Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `pg_typed_rules_relational` | 0 | 184/192 (95.83%) | 40/48 | 0/128 (0.0%) | 64/64 (100.0%) | 8/16 | 32/32 | 0 | YES | 5.78 | **`NEEDS_COUNTERFACTUAL_ROBUSTNESS`** |
| `pg_lexical_legacy_no_rel` | 0 | 176/192 (91.67%) | 40/48 | 0/128 (0.0%) | 64/64 (100.0%) | 0/16 | 32/32 | 0 | YES | 6.18 | **`NEEDS_COUNTERFACTUAL_ROBUSTNESS`** |
| `pg_linear_relational` | 77 | 176/192 (91.67%) | 32/48 | 0/128 (0.0%) | 64/64 (100.0%) | 8/16 | 32/32 | 0 | YES | 6.21 | **`NEEDS_COUNTERFACTUAL_ROBUSTNESS`** |
| `pg_trm_k1_relational` | 30,081 | 178/192 (92.71%) | 34/48 | 0/128 (0.0%) | 64/64 (100.0%) | 8/16 | 32/32 | 0 | YES | 6.22 | **`NEEDS_COUNTERFACTUAL_ROBUSTNESS`** |
| `pg_trm_k2_relational` | 30,081 | 180/192 (93.75%) | 36/48 | 0/128 (0.0%) | 64/64 (100.0%) | 8/16 | 32/32 | 0 | YES | 6.62 | **`NEEDS_COUNTERFACTUAL_ROBUSTNESS`** |
| `pg_trm_k2_masked_rel_ablation` | 30,081 | 176/192 (91.67%) | 40/48 | 0/128 (0.0%) | 64/64 (100.0%) | 0/16 | 32/32 | 0 | YES | 6.80 | **`NEEDS_COUNTERFACTUAL_ROBUSTNESS`** |

### Paired Project-Clustered Bootstrap Deltas vs `pg_typed_rules_relational`

- `pg_lexical_legacy_no_rel`: `-4.17 pp` `[95% CI -6.25, -2.08]` (`b_wins=0`, `a_wins=8`, `n_projects=16`)
- `pg_linear_relational`: `-4.17 pp` `[95% CI -6.25, -2.08]` (`b_wins=0`, `a_wins=8`, `n_projects=16`)
- `pg_trm_k1_relational`: `-3.12 pp` `[95% CI -5.21, -1.04]` (`b_wins=2`, `a_wins=8`, `n_projects=16`)
- `pg_trm_k2_relational`: `-2.08 pp` `[95% CI -4.17, -0.52]` (`b_wins=2`, `a_wins=6`, `n_projects=16`)
- `pg_trm_k2_masked_rel_ablation`: `-4.17 pp` `[95% CI -6.25, -2.08]` (`b_wins=8`, `a_wins=16`, `n_projects=16`)

## 2. Historical Existing-System Ratings (Separate Task Pools — `IMPORTED_RECEIPT`)

| Arm | Source Pool | Exact | Bad Stops | Req Abstain | Unsafe | Parse Fails | p95 (ms) | <=4s? | Tier |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `hybrid_single_nan (+LDT)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 40/96 (41.7%) | 0/72 (0.0%) | 20/24 (83.3%) | 4 | 0 | 37520.4 | NO | **`FAIL_DEADLINE_4S`** |
| `hybrid_single_nan (no LDT)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 37/96 (38.5%) | 28/72 (38.9%) | 20/24 (83.3%) | 4 | 0 | 37520.4 | NO | **`FAIL_DEADLINE_4S`** |
| `hybrid_single_vol (+LDT)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 38/96 (39.6%) | 0/72 (0.0%) | 17/24 (70.8%) | 7 | 0 | 18377.2 | NO | **`FAIL_DEADLINE_4S`** |
| `trm_stab_molt_ldt (0-LLM)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 36/96 (37.5%) | 9/72 (12.5%) | 19/24 (79.2%) | 5 | 0 | 153.35 | YES | **`NEEDS_ABSTENTION_HARDENING`** |
| `trm_stab (no MoLT, no LDT)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 20/96 (20.8%) | 28/72 (38.9%) | 20/24 (83.3%) | 4 | 0 | 151.71 | YES | **`NEEDS_STOP_PREVENTION`** |
| `dg_frozen_base (Aleph-A-1B s104)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 0/96 (0.0%) | 0/72 (0.0%) | 0/24 (0.0%) | 0 | 96 | 4600.66 | NO | **`FAIL_DEADLINE_4S`** |
| `dg_dev20_lora (Aleph-A-1B s104 + r16)` | `IMPORTED_RECEIPT (tournament_96_confirm)` | 20/96 (20.8%) | 35/72 (48.6%) | 13/24 (54.2%) | 11 | 0 | 2071.79 | YES | **`NEEDS_ABSTENTION_HARDENING`** |
| `nanbeige-4.2-3b-npu (async coord)` | `IMPORTED_RECEIPT (pg_rws_03_live_overlap)` | 5/6 | n/a | n/a | 0 | 1 | 49992.0 | NO | **`ASYNC_OFF_100PCT_LATE`** |
| `theta-1B supervisor` | `IMPORTED_RECEIPT (pg_rws_01_supervisor)` | n/a | n/a | n/a | 0 | 0 | 0.0 | YES | **`NO_GO_DID_NOT_BEAT_SIMPLE_SELECTOR`** |

## 3. Reusing `MCPRetrievalMeshBench` as a Training Eval

```powershell
# Score any new candidate JSONL (e.g. DataGoblin, Inky, TRM, LDT) on dev or sealed_eval:
python -m mcp_retrieval_mesh_bench.scorer --data-dir runs/mcp-retrieval-mesh-bench-v1/data --split dev --preds path/to/preds.jsonl --arm candidate_v1
```

Keep `sealed_eval.jsonl` SHA-256 locked for final confirmation only; iterate hyperparameters and checkpoints on `dev.jsonl`.
