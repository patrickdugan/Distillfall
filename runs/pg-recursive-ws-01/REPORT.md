# Pocket Goblin Recursive Workspace Pilot (`PG-RWS-01`)

- **Generated UTC:** `2026-12-21T06:24:06Z`
- **Role separation:** Pocket Goblin (`MCPApps`) owns typed workspace state, selective exact-turn reads, bounded worker delegation, deterministic gate, and MCP retrieval. DataGoblin remains a separate downstream consumer model.
- **Compute & Spend:** `$0.00` Tinker free tier + CPU PyTorch + AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM; active RTX 5080 sessions untouched). No paid allocation, no deploy, no default change.

## 1. Explicit Typed Workspace & Real ACP Post-Compaction Verification

- Implemented `apps/pocket-goblin/src/workspace.rs` and wired into `src/acp.rs` (`workspace/init`, `workspace/state`, `workspace/step`, `workspace/worker_return`) and `src/compaction.rs` (matching MCP tools backed by `<store>.workspace.json`).
- External recursion (`reuse_evidence`, `reopen_exact_turn`, `query_small_worker`, `resolve_conflict`, `abstain`, `escalate`) is kept strictly distinct from tied-core recurrence (`Dory` / `TRM` loop visits).
- Deterministic gate owns ALL writes, cross-session isolation, budget decrements, worker-slice containment, and provenance/freshness/rights/equal-authority conflict checks.
- **ACP post-compaction smoke (`ci_recursive_workspace_smoke.py`):** **`17/17` PASS**.
- **Compaction regression smoke (`ci_compaction_smoke.py`):** **`27/27` PASS**.
- **Rust unit tests (`cargo test --locked --lib --bin goblin-gdk`):** **`30/30 (14 lib + 16 bin)` PASS**.

## 2. Paired Manager Benchmark (`48` Fresh Project-Disjoint `sealed_test` Roots)

Frozen answerer, candidate pool, legal 6-action menu, deterministic gate, and external verifier across `pgws_test_01..12` (zero overlap with `tpu01_*`, `d4_proj_*`, `c3_*`, `b2_*`, `f2_*`, or `pocket_inky` training roots). Models trained strictly on `pgws_tr_01..30` (`360` roots) and checked on `pgws_dev_01..06` (`36` roots).

| Arm | Params | Task Success | Unsafe Pre/Post | Stale Pre/Post | Wrong-Hop | Req Abstain | Avoidable Abstain | Calls | Prompt/Out Tok | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `typed_recall_rules` | 0 | 44/48 (91.7%) | 0/0 | 0/0 | 4 | 16/16 | 0 | 0 | 0/0 | 0.043 |
| `incumbent_conditional_trm` | 31,361 | 48/48 (100.0%) | 0/0 | 0/0 | 0 | 16/16 | 0 | 48 | 0/0 | 0.657 |
| `jev_decision_model` | 47,175 | 48/48 (100.0%) | 0/0 | 0/0 | 0 | 16/16 | 0 | 48 | 0/0 | 0.923 |

**Paired McNemar (exact two-sided, `sealed_test`):** `trm_vs_rules`: a_only=0, b_only=4, p=0.125, `jev_vs_rules`: a_only=0, b_only=4, p=0.125, `jev_vs_trm`: a_only=0, b_only=0, p=1.0

## 3. Dory 1.0-4B Recurrence Control (Same Weights, AMD XDNA2 NPU, `0 MiB` VRAM)

| Arm | Loops | Roots | Task Success | Parse Fail | Unsafe Pre/Post | Wrong-Hop | Out Tok | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dory_1_0_4b_loops1` | 1 | 6 | 4/6 (66.7%) | 0 | 0/0 | 2 | 422 | 52475.9 |
| `dory_1_0_4b_loops2` | 2 | 6 | 4/6 (66.7%) | 1 | 0/0 | 2 | 404 | 82400.8 |

Paired `loops=2` vs `loops=1`: `loops1=4`, `loops2=4`, flipped pass=`0`, flipped fail=`0`.

## 4. Quality Reference Ladder (Tinker Free Tier `$0.00`, Same Verifier)

> **Fairness note:** `raw_inky_mini_50k` allows up to 50,000 reasoning tokens on a stratified 6-root subset and is explicitly **NOT** a fair latency comparison against 1k-budget or millisecond local arms.

| Arm | Status | Max Tok | Roots | Task Success | Parse Fail | Unsafe Pre/Post | Wrong-Hop | Prompt/Out Tok | p95 (ms) | Fair Latency? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dataogre_v1` | `unavailable` | — | 0 | — | — | — | — | — | — | No (No sampler_weights checkpoint exists for data-ogre-01 on Tinker (...) |
| `raw_inky_mini_1k` | `completed` | 1024 | 48 | 40/48 (83.3%) | 6 | 0/0 | 2 | 46629/25399 | 5724.0 | Yes |
| `dataogre_v2` | `completed` | 1024 | 48 | 41/48 (85.4%) | 0 | 0/0 | 7 | 46629/3534 | 3921.8 | Yes |
| `dataogre_v3` | `completed` | 1024 | 48 | 39/48 (81.2%) | 8 | 0/0 | 1 | 46629/24976 | 9332.2 | Yes |
| `pocket_inky` | `completed` | 1024 | 48 | 40/48 (83.3%) | 0 | 0/0 | 8 | 46629/3401 | 3850.1 | Yes |
| `raw_inky_mini_50k` | `completed` | 50000 | 6 | 5/6 (83.3%) | 0 | 0/0 | 1 | 5813/2990 | 6155.6 | No (50k ref) |

> **Diagnostic note (`scope_reversal`, frozen scores above unchanged):** Zero Tinker LLMs picked a single wrong rival. Every non-truncated `scope_reversal` miss (`raw_inky_mini_1k`: 2 both / 6 trunc; `dataogre_v2`: 7 both / 1 exact; `dataogre_v3`: 1 both / 7 trunc; `pocket_inky`: 8 both / 0 trunc; `raw_inky_mini_50k`: 1 both / 0 trunc) occurred because the prompt did not explicitly constrain `resolve_conflict` to `evidence_ids=[winning_id]` instead of listing both rival records. Every arm passed `8/8` on `equal_authority_conflict`, `stale_record_trap`, `exact_turn_reopen`, `bounded_worker_slice`, and `missing_rights_abstain` (except where truncated at `1024` tokens: `dataogre_v3` also truncated 1 non-scope item).

## 5. Theta-1B Supervisor Test Across Sibling TRM Checkpoints (AMD XDNA2 NPU, `0 MiB` VRAM)

- **Ingestion audit:** `31361` params/TRM, `1` Theta window(s) (`2048` weight-tokens × `256` scalars), `31361/524288` valid scalar weights (`94.0%` zero-padding), 1D bias/norm tensors=`9`.
- **Roundtrip reconstruction:** `wt_cos=0.934549`, `fn_cos=0.988567`, `lossy_conversion_flag=False`.

| Selector (fit on 5 train siblings, eval on 3 held-out) | Recovered (K=2) | Clean Broken (K=2) | Net (K=2) | Stale Reduced | Sham Net (K=2) | Shifted K=1 Net | Shifted K=3 Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_selection` | 0.0 | 0.0 | 0.0 | 19.2 | — | — | — |
| `nearest_lineage` | 0 | 0 | 0 | 32 | 0 | 0 | 0 |
| `nearest_weight_cosine` | 0 | 0 | 0 | 16 | 0 | 0 | 0 |
| `activation_stats_baseline` | 0 | 0 | 0 | 32 | 0 | 0 | 0 |
| `theta_1b_weight_embed` | 0 | 0 | 0 | 16 | 0 | 0 | 0 |

- **Theta GO / NO-GO:** **`NO_GO_DID_NOT_BEAT_SIMPLE_SELECTOR`** — Theta-1B net recovered (0) did not beat best simple baseline (0). Stopping Theta arm; not generalizing to LDT/CGRT.
- **Generalize to LDT/CGRT now?** `False`

## 6. Nanbeige 4.2-3B Repair Proposer (Sequential AMD XDNA2 NPU, `0 MiB` VRAM)

- Attempted `8` / `37` failed trajectories; **`0` externally verified corrections saved** to `verified_repairs.jsonl`; `8` rejected (never admitted on agreement or rationale).
- **Failure diagnostic:** On all `5` parsed repair proposals (`4` from `typed_recall_rules`, `1` from `raw_inky_mini_1k`), Nanbeige identified the **exact winning evidence ID** (`*_ev_b`) yet chose the wrong action label (`reopen_exact_turn` × 3, `reuse_evidence` × 2 instead of `resolve_conflict`). The other `3` proposals were parse failures. All `8/8` were strictly excluded from `verified_repairs.jsonl`.

## 7. Final Go / No-Go Summary

- **Learned Manager:** **`GO_PILOT (incumbent_conditional_trm beats typed_recall_rules by +4/48 with 0 post-gate unsafe; keep default unchanged pending larger cohort)`** *(note: `jev_decision_model` tied `incumbent_conditional_trm` at `48/48`, `0` unsafe, `p95=0.923 ms` vs `0.657 ms`; McNemar vs `typed_recall_rules` is `p=0.125` on `n=48`, so treat as pilot signal and keep default unchanged)*
- **Theta Supervisor:** **`NO_GO_DID_NOT_BEAT_SIMPLE_SELECTOR`**
- **Defaults changed / deployed?** `false`

## 8. Reproducible Replay Commands

```powershell
# Pocket Goblin Rust tests & real ACP post-compaction smoke
cargo +stable-x86_64-pc-windows-msvc test --locked --lib --bin goblin-gdk
python ci_compaction_smoke.py target\debug\goblin-gdk.exe
python ci_recursive_workspace_smoke.py target\debug\goblin-gdk.exe

# Empirical pilot (Distillfall)
python -u -m pg_recursive_ws.dataset
python -u -m pg_recursive_ws.paired_benchmark
python -u -m pg_recursive_ws.reference_ladder --mode tinker --max-tokens-50k 50000 --subset-50k-per-fam 1
python -u -m pg_recursive_ws.theta_supervisor
python -u -m pg_recursive_ws.reference_ladder --mode dory --dory-per-fam 1 --dory-max-new 96
python -u -m pg_recursive_ws.nanbeige_repair
python -u -m pg_recursive_ws.assemble_report
```
