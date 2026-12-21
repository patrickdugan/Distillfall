# MCPRetrievalMeshBench v1.2 — Fresh `superseded_scope` Live Rust ACP Comparison

- **Generated UTC:** `2026-12-21T13:58:47Z`
- **Live ACP binary:** `goblin-gdk.exe` (identical `workspace/init -> coordinator_submit -> coordinator_consume -> step` path for ALL arms; ZERO arm-specific post-processing; ONLY retrieval policy differs).
- **Timing basis:** **Real measured stdio JSON-RPC wall time** (`live_acp_wall_ms`, NO fixture latencies).
- **Locked regression:** v1.1 Helium `confirmation.jsonl` (`192` roots, SHA-256 `b1e91d06fba423f0...`) untouched.
- **Order balance (shortcut check):** `train_last_is_gold=32/64 (50.0%)` | `eval_last_is_gold=32/64 (50.0%)` — positional shortcut eliminated.
- **New train / eval pools:** `train=64` roots (`32` pairs) | `eval=64` fresh roots (`32` pairs: `16` clean unseen + `16` indirect unseen).
- **Verdict:** **`KEEP_CHEAP_RULES`**

| Arm | Params | Raw Action Exact | Raw Action+Ev Exact | Clean / 32 | Indirect / 32 | Flip Both / 32 | Clean Flip / 16 | Indirect Flip / 16 | ACP Acc / Rej | Stale Acc | Live p50 / p95 (ms) | Live Verified/Hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheap_rules` | 0 | 64/64 | **43/64 (67.19%)** | 25/32 | 18/32 | 14/32 | 9/16 | 5/16 | 64/0 | 0 | 8.71/14.69 | 245060.7 |
| `trm_k2_plain` | 30,081 | 64/64 | **39/64 (60.94%)** | 23/32 | 16/32 | 7/32 | 7/16 | 0/16 | 64/0 | 0 | 12.07/18.34 | 184733.2 |
| `trm_k2_contrast` | 30,081 | 64/64 | **40/64 (62.5%)** | 24/32 | 16/32 | 8/32 | 8/16 | 0/16 | 64/0 | 0 | 11.86/17.27 | 190578.8 |
| `linear_contrast` | 77 | 64/64 | **38/64 (59.38%)** | 20/32 | 18/32 | 10/32 | 8/16 | 2/16 | 64/0 | 0 | 11.32/15.09 | 194726.6 |

### Paired Project-Clustered Bootstrap Deltas vs `cheap_rules` (`raw_action_and_evidence_exact`)

- `trm_k2_plain`: `-6.25 pp` `[95% CI -17.19, +3.12]` (`b_wins=10`, `a_wins=14`, `n_projects=32`)
- `trm_k2_contrast`: `-4.69 pp` `[95% CI -14.06, +4.69]` (`b_wins=9`, `a_wins=12`, `n_projects=32`)
- `linear_contrast`: `-7.81 pp` `[95% CI -20.31, +6.25]` (`b_wins=8`, `a_wins=13`, `n_projects=32`)

*Shortcut audit caught and fixed:* Our first draft had `48/64` (`75%`) `{new}`-last templates in both `train` and `eval`, letting `linear_contrast` (`col 58 last_pos_norm: +0.484`) and `trm_k2` hit a spurious `64/64 (100%)`. Rebalancing both pools to exact `32/64` (`50.0%`) dropped all three learned arms to `38–40/64` behind `cheap_rules` (`43/64`), proving the bottleneck is **missing semantic negation parsing in the 76-dim regex/BoW features**, not TRM depth or loss choice.

*Note:* Checker regression cases in v1.1 (`scorer_v2.py:prove_checker_checks`) are unit regression tests, not formal proofs of the runtime. The v1.1 `tasks/hour` table used fixture-latency replay (`replay_throughput`), whereas every `Live p50/p95` and `Live Verified/Hr` number above is real measured stdio JSON-RPC wall time through `goblin-gdk.exe`.
