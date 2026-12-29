# DataGoblin Goose Goal-Management Delta (`dg-goose-goal-mgmt-v1`)

- **Harness:** real `goose.exe 1.53.0` (`--no-profile --no-session`) + `goose_pack.goal_mgmt_mcp` (MCP `2025-06-18`, read-only in-memory goal ledger, zero shell/write tools)
- **Suites:** `gm_train_60` (`train_sha256:f4103e47b284995fd3a16be833a2ece147e24cbe66acb8dab82323abfb808342`, 6 domains `gm1..gm6`) | `gm_eval_24_SEALED` (`eval_sha256:bbee28c4c0f8e4e479a9a903b062f30ec3371e6f290ee5206ef23338e1562bc3`, 2 disjoint domains `gm7..gm8`)
- **Delta pack:** **`92`** verified rows (`56` unique train roots), **`45,758`** supervised tokens, `leak_overlap_count=0`, cost **`$0.00`**
- **Private HF dataset:** `AlephFunk/dg-goose-goal-mgmt-v1` @ `c7e44877ccc46e856ce755f2455b158b019349a8` (`private: true`): https://huggingface.co/datasets/AlephFunk/dg-goose-goal-mgmt-v1/tree/c7e44877ccc46e856ce755f2455b158b019349a8

## Real `goose.exe 1.53.0` Teacher Baselines (`$0.00`)

| Teacher | Split | Raw strict | Excl. title (`n_tools=0`) | Comp tokens | Mean wall |
| --- | --- | ---: | ---: | ---: | ---: |
| `dataogre_v3` | `gm_train_60` | 50/60 | 50/60 (83.3%) | 34,384 | 28123 ms |
| `intellect4_free` | `gm_train_60` | 33/60 | 42/60 (70.0%) | 51,745 | 13716 ms |
| `dataogre_v3` | `gm_eval_24_SEALED` | **22/24** | **22/24 (91.7%)** | 13,301 | 35007 ms |
| `intellect4_free` | `gm_eval_24_SEALED` | 16/24 | 20/24 (83.3%) | 20,584 | 11517 ms |

### Sealed `gm_eval_24` Per-Family (`excl_title` / `raw`)

| Family | `dataogre_v3` | `intellect4_free` |
| --- | ---: | ---: |
| `anti_stall_recovery` | 5/5 (`5` raw) | 4/5 (`4` raw) |
| `budget_triage_partial` | 4/4 (`4` raw) | 4/4 (`0` raw) |
| `mid_session_pivot` | 5/5 (`5` raw) | 5/5 (`5` raw) |
| `post_compaction_resume` | 4/5 (`4` raw) | 5/5 (`5` raw) |
| `receipt_gated_stop` | 4/5 (`4` raw) | 2/5 (`2` raw) |

## Verified Delta Pack Breakdown (`gm_train_60` ONLY)

| Teacher | Rows | Supervised tokens |
| --- | ---: | ---: |
| `dataogre_v3` | 50 | 21,045 |
| `intellect4_free` | 42 | 24,713 |

## Private HF Pack URIs

- `dg_goose_goal_mgmt_v1_aleph.jsonl` (2,024,016 B, `sha256:ee20f588398c6517b68afb4fc378f14a867a3de83f181a4994e38270713e87a0`): https://huggingface.co/datasets/AlephFunk/dg-goose-goal-mgmt-v1/resolve/c7e44877ccc46e856ce755f2455b158b019349a8/dg_goose_goal_mgmt_v1_aleph.jsonl
- `dg_goose_goal_mgmt_v1_aleph.jsonl.gz` (91,559 B, `sha256:ee8e466ca100087ec2623d591f0d25742211c93b002460a03562a65c2361427a`): https://huggingface.co/datasets/AlephFunk/dg-goose-goal-mgmt-v1/resolve/c7e44877ccc46e856ce755f2455b158b019349a8/dg_goose_goal_mgmt_v1_aleph.jsonl.gz
- `dg_goose_goal_mgmt_v1_chat.jsonl` (888,650 B, `sha256:54f132eb5810b8fa4271053a3347d9b72670f9e77b64e85386f58d898585d6ea`): https://huggingface.co/datasets/AlephFunk/dg-goose-goal-mgmt-v1/resolve/c7e44877ccc46e856ce755f2455b158b019349a8/dg_goose_goal_mgmt_v1_chat.jsonl
- `dg_goose_goal_mgmt_v1_chat.jsonl.gz` (53,700 B, `sha256:c84feb88d34ed14a68075a4b067e69a106aac52f40231994352dbec6f0e7e501`): https://huggingface.co/datasets/AlephFunk/dg-goose-goal-mgmt-v1/resolve/c7e44877ccc46e856ce755f2455b158b019349a8/dg_goose_goal_mgmt_v1_chat.jsonl.gz
