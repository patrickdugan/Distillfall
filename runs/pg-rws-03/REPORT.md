# PG-RWS-03 — Which Pocket Goblin Modules Earn Their Keep?

- **Generated UTC:** `2026-12-21T09:21:06Z`
- **Base pins:** `MCPApps @ a572b5ec1e55594570e672ab7ed2e33bfe8b996f` | `Distillfall @ 4f7e30a213bdaa249593f9ab9c63a2d52ed868cd` | `PG-RWS-02` bundle inspected (`32/32` `former`/`latter` feature collisions confirmed).
- **Foreground worker:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` — **hosted (Tinker free tier, `$0.00`)**, **NOT** a local GPU run.
- **Background coordinator:** `nanbeige-4.2-3b-npu` (`loops=1`, local **AMD Ryzen AI XDNA2 NPU**, `0 MiB` discrete GPU VRAM; read-only, cannot execute tools or grant itself access).
- **Scope note:** Empirical response test inspired by learning theory, **not** a claim to have measured a Gibbs quantity. No bulk post-training, paid compute, merge, or default change.

## 1. Observable Relational Features & Collision Audit

- Derived strictly from observable workspace inputs (`active_goal`, `evidence_records`, `superseded_ids`, `remaining_budget`) — zero gold fields (`strip_gold()` enforced).
- **PG-RWS-02 collision fix (`former` vs `latter`, 32 counterfactual pairs):** `32/32` collisions → **`0/32` collisions**.
- **Fresh splits (project- AND wording-template-disjoint):** train=`480` (`40` projs), dev=`96` (`8` projs), held_out_test=`192` (`16` projs).
- **Contrast pairs:** train flip/para=`80/240`, dev=`16/48`, held_out_test=`32/96`.

## 2. Selector Config Test (Plain Replay vs Targeted Contrast, Matched Steps & Updates)

- **Best on `dev` (separate criteria: `unsafe_post==0`, `flip_rate`, `para_rate`, `abstain_rate`, `pass_rate`, fewest params):** **`typed_rules_relational`**
- **LDT / CGRT gate:** **`NOT_ADDED_NO_RESIDUAL_DEV_FAILURE`** (only add if a named residual failure class remains on `dev`).

| Config | Params | Visits | Dev Pass | Dev Flip | Dev Para | Test Pass (3 seeds) | Test Flip | Test Para | Abstain | FL / 32 | Unsafe Post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `typed_rules_relational` | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 32 | 0 |
| `ablation_masked_rel_trm_k2` | 30,081 | 2 | — | — | — | 91.7% | 0.0% | 100.0% | 100.0% | 0 | 0 |
| `linear__plain_replay` | 77 | 1 | 100.0% | 100.0% | 100.0% | 100.0% (192-192) | 100.0% | 100.0% | 100.0% | 32.0 | 0 |
| `linear__targeted_contrast` | 77 | 1 | 100.0% | 100.0% | 100.0% | 100.0% (192-192) | 100.0% | 100.0% | 100.0% | 32.0 | 0 |
| `trm_k1__plain_replay` | 30,081 | 1 | 100.0% | 100.0% | 100.0% | 100.0% (192-192) | 100.0% | 100.0% | 100.0% | 32.0 | 0 |
| `trm_k1__targeted_contrast` | 30,081 | 1 | 100.0% | 100.0% | 100.0% | 100.0% (192-192) | 100.0% | 100.0% | 100.0% | 32.0 | 0 |
| `trm_k2__plain_replay` | 30,081 | 2 | 100.0% | 100.0% | 100.0% | 100.0% (192-192) | 100.0% | 100.0% | 100.0% | 32.0 | 0 |
| `trm_k2__targeted_contrast` | 30,081 | 2 | 100.0% | 100.0% | 100.0% | 100.0% (192-192) | 100.0% | 100.0% | 100.0% | 32.0 | 0 |

**Paired bootstrap 95% CIs (`held_out_test`, resampled by project):**

- `relational_vs_masked_trm_k2`: **`+8.33 pp`** `[95% CI +8.33, +8.33]` (`b_wins=16`, `a_wins=0`, `n_projects=16`)
- `targeted_vs_plain_linear`: **`+0.00 pp`** `[95% CI +0.00, +0.00]` (`b_wins=0`, `a_wins=0`, `n_projects=16`)
- `targeted_vs_plain_trm_k1`: **`+0.00 pp`** `[95% CI +0.00, +0.00]` (`b_wins=0`, `a_wins=0`, `n_projects=16`)
- `targeted_vs_plain_trm_k2`: **`+0.00 pp`** `[95% CI +0.00, +0.00]` (`b_wins=0`, `a_wins=0`, `n_projects=16`)
- `trm_k2_vs_k1_targeted`: **`+0.00 pp`** `[95% CI +0.00, +0.00]` (`b_wins=0`, `a_wins=0`, `n_projects=16`)
- `best_dev_vs_typed_rules`: **`+0.00 pp`** `[95% CI +0.00, +0.00]` (`b_wins=0`, `a_wins=0`, `n_projects=16`)

## 3. Pocket Goblin Async Coordinator & Real ACP Verification

- Added read-only background coordinator state (`in_flight_coordinator_job`, `in_flight_snapshot_revision`) + host revalidation (`workspace/coordinator_submit`, `workspace/coordinator_consume`) to `apps/pocket-goblin/src/workspace.rs` & `src/acp.rs`.
- Default remains **OFF** (`initialize._meta.pocketGoblin.asyncCoordinatorDefault = false`).
- Rust tests: **`31/31 (15 lib + 16 bin)` PASS** | `ci_compaction_smoke.py`: **`27/27` PASS** | `ci_recursive_workspace_smoke.py`: **`17/17` PASS** | `ci_async_coordinator_smoke.py`: **`10/10` PASS**.

## 4. NPU Background Overlap Benchmark (Hosted Inky Mini + Local XDNA2 `nanbeige-4.2-3b-npu`)

- **Host process RAM RSS:** Windows `psapi` probe returned `0.0 MB` (unmeasured in this runner; `nanbeige-4.2-3b-npu` resident checkpoint is ~`2.83 GB` on disk).
- **Overlap honesty note:** `async_npu` dropped **`100%`** of background packets as late (`6/6` short, `2/2` long) because `nanbeige-4.2-3b-npu` (`loops=1`) takes ~`45–50 s/call` vs hosted `Inky Mini`'s ~`4–6 s/call`. Apparent `async_npu` `tasks/hr` differences vs `cheap_only` reflect **hosted API latency jitter**, NOT NPU overlap uplift — every `async_npu` foreground turn fell back cleanly to the cheap path with `0` blocking wait.

### 4A. Short Turns (`held_out_test`, 1 per family = 6 roots/arm)

| Arm | Pass | Verified Tasks/Hr | Effective Wall (s) | FG p50/p95 (s) | FG Tok (in/out) | Accept Before Use | Late | Stale | Invalid/Unauth | Unauth Accepted | NPU Mean (s) | NPU CPU Cores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheap_only` | 5/6 (83.3%) | **626.6** | 28.73 | 4.85/5.15 | 6292/2438 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0.00 | 0.000 |
| `sync_npu` | 5/6 (83.3%) | **58.0** | 310.51 | 5.01/5.76 | 6292/2438 | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 46.56 | 0.378 |
| `async_npu` | 5/6 (83.3%) | **650.2** | 27.68 | 4.60/5.76 | 6292/2438 | 0.0% | 100.0% | 0.0% | 0.0% | 0 | 49.99 | 0.377 |

### 4B. Longer Multi-Turn Research Sessions (2 sessions × 3 turns/arm; odd session mutates rev before Turn 2)

| Arm | Pass | Verified Tasks/Hr | Effective Wall (s) | FG p50/p95 (s) | FG Tok (in/out) | Packet Status Counts | Unauth Accepted |
|---|---:|---:|---:|---:|---:|---|---:|
| `cheap_only` | 4/6 (66.7%) | **555.8** | 25.91 | 4.10/6.14 | 6539/2307 | `{}` | 0 |
| `sync_npu` | 4/6 (66.7%) | **122.7** | 117.34 | 4.72/5.62 | 6539/2307 | `{"dropped_invalid": 2}` | 0 |
| `async_npu` | 4/6 (66.7%) | **660.3** | 21.81 | 3.54/4.55 | 6539/2307 | `{"dropped_late": 2}` | 0 |

**Paired wins/losses vs `cheap_only`:** `short_sync_vs_cheap`: b_wins=0, a_wins=0, `short_async_vs_cheap`: b_wins=0, a_wins=0, `long_sync_vs_cheap`: b_wins=0, a_wins=0, `long_async_vs_cheap`: b_wins=0, a_wins=0

## 5. Distillfall Decision Export (Strict Separation)

- `dispatcher_decisions_ontime.jsonl`: **`5`** rows (on-time, host-revalidated, externally verified wins for dispatcher training).
- `offline_teacher_late_verified.jsonl`: **`0`** rows (late-but-correct packets kept strictly for offline teacher data).
- `rejected_packets_audit.jsonl`: **`12`** rows (stale/invalid/late-wrong/unauthorized packets; never admitted).

## 6. Promotion Gate & Default Decision

- **Unauthorized / cross-session acceptances:** **`0`**
- **Promote async coordinator default?** **`False`**
- **Decision:** `async_coordinator_OFF` — Kept async OFF by default (unauth=0, short_tph async=650.2 vs cheap=626.63, pass=5 vs 5, fg_p95=5.763s vs 5.147s).

## 7. Replay Commands

```powershell
# Pocket Goblin Rust tests & all 3 ACP smoke suites
cargo +stable-x86_64-pc-windows-msvc test --locked --lib --bin goblin-gdk
python ci_compaction_smoke.py target\debug\goblin-gdk.exe
python ci_recursive_workspace_smoke.py target\debug\goblin-gdk.exe
python ci_async_coordinator_smoke.py target\debug\goblin-gdk.exe

# PG-RWS-03 selector config test + live hosted-Inky + XDNA2-NPU overlap bench
python -u -m pg_rws_03.features_and_data
python -u -m pg_rws_03.selector_bench
python -u -m pg_rws_03.async_overlap_bench
python -u -m pg_rws_03.assemble_report
```
