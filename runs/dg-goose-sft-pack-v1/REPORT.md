# DataGoblin Goose + Pocket Goblin + PocketTl0n SFT Pack (`dg-goose-sft-pack-v1`)

- **Tokenizer:** `silico_s1_500m_rem_final_step11344_npu` (`max_task_seq_len=4096`, `max_replay_seq_len=2048`)
- **Total rows:** `5197` (`5011` unique task roots, `1.0x` unique — zero task oversampling)
- **Total tokens / supervised tokens:** `3,846,249` / **`576,142`** (`401,784` task + `174,358` replay = **`30.3%`** replay)
- **Hygiene:** `contains_pku=false`, `contains_hold_rows=false`, `contains_eval_only_rows=false`, `contains_sealed_splits=false`, `leak_overlap_count=0`

## Coverage by App Scope

| App scope | Rows | Supervised tokens | Share |
| --- | ---: | ---: | ---: |
| `goose_core` | 252 | 50,559 | 8.8% |
| `pocket_goblin` | 3,488 | 160,529 | 27.9% |
| `pockettl0n` | 152 | 21,602 | 3.8% |
| `replay_anchor` | 186 | 174,358 | 30.3% |
| `terminal_rlm` | 338 | 145,595 | 25.3% |
| `west_custody` | 781 | 23,499 | 4.1% |

## Coverage by Source

| Source | Rows | Supervised tokens | Share |
| --- | ---: | ---: | ---: |
| `cooldown_s103_general_anchor` | 49 | 39,633 | 6.9% |
| `cooldown_s104_general_anchor` | 53 | 43,021 | 7.5% |
| `cooldown_s104_lean_formal` | 44 | 51,812 | 9.0% |
| `cooldown_s97_general_anchor` | 40 | 39,892 | 6.9% |
| `g05_verified_text_toolshim` | 192 | 38,121 | 6.6% |
| `inky_hard_ood_sft6_v1` | 6 | 3,696 | 0.6% |
| `inky_nano_rlm_sft_v1` | 48 | 38,227 | 6.6% |
| `intellect4_free_practice_v2_verified` | 15 | 8,194 | 1.4% |
| `intellect4_free_practice_v3_verified` | 239 | 84,718 | 14.7% |
| `intellect4_free_practice_verified` | 10 | 3,095 | 0.5% |
| `old_replay_goose_verified` | 60 | 12,438 | 2.2% |
| `pg_rws_01_train` | 360 | 14,282 | 2.5% |
| `pg_rws_02_train` | 1,440 | 59,682 | 10.4% |
| `pg_rws_03_train` | 480 | 19,894 | 3.5% |
| `synthetic_pocket_goblin_contract_v1` | 184 | 35,471 | 6.2% |
| `synthetic_pockettl0n_contract_v1` | 152 | 21,602 | 3.8% |
| `train_concise_nano_rlm_v1` | 20 | 7,665 | 1.3% |
| `unique_v2:mrmb_superseded_scope_unique_v2` | 1,024 | 31,200 | 5.4% |
| `west_train:r5_lmcb_exact_abstain_train_only` | 240 | 4,414 | 0.8% |
| `west_train:r7_db_ev_cited_train_only` | 29 | 1,357 | 0.2% |
| `west_train:west_nl_train_only` | 512 | 17,728 | 3.1% |

## Artifact SHA-256 Digests

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `dg_goose_sft_pack_v1_aleph.jsonl` | 57,842,236 | `0fc2d57960ad484e920465da5bd7cab362df4c6f48a83d064c445c3c29d438f5` |
| `dg_goose_sft_pack_v1_chat.jsonl` | 26,980,948 | `299c0ff67bd1b7dc5fdc1ebe5914362fcff63b65aa2af2082722e9113576935c` |
| `dg_goose_sft_pack_v1_aleph.jsonl.gz` | 4,082,986 | `1a0c9985a7ebef49dfef9ba6ca48624326e3c378d6fe394eeead2be01cc004b3` |
| `dg_goose_sft_pack_v1_chat.jsonl.gz` | 2,766,230 | `6b4db7b4d100ce8cb0f11853eb3c901af629753ad393dc04afecacaa9a6385f7` |

## Replay / Build Command

```bash
CUDA_VISIBLE_DEVICES="" python -m goose_pack.builder \
  --scratch-root <SCRATCH_ROOT> \
  --tokenizer-dir <ALEPH_TOKENIZER_DIR> \
  --out-dir <OUT_DIR> \
  --report-dir runs/dg-goose-sft-pack-v1
```

## Exclusion Audit Summary

- Eval blocklist IDs: `1,562` (`pg-rws` eval roots `948`, projects `66`, `evsuite01` `58`)
- Cooldown disjoint 200 excluded: `200`, `arm_b_replay` excluded: `1,023`
- Rejections: `{"duplicate_content_sha": 364, "duplicate_item_id": 87, "duplicate_root_id": 119, "goose03_summary_only_no_prompts": 42, "len_gt_max": 1, "pku_excluded_hygiene": 5056, "replay_arm_b_blocked": 1023, "replay_cooldown_200_blocked": 2}`

## Private Hugging Face Dataset

- **Repo / Revision:** `AlephFunk/dg-goose-sft-pack-v1` @ `8951a15c57ac666597991baf33523dfe109a0015` (`private: true`)
- **Dataset URL:** https://huggingface.co/datasets/AlephFunk/dg-goose-sft-pack-v1/tree/8951a15c57ac666597991baf33523dfe109a0015

- `dg_goose_sft_pack_v1_aleph.jsonl` (57,842,236 B, `sha256:0fc2d57960ad484e920465da5bd7cab362df4c6f48a83d064c445c3c29d438f5`): https://huggingface.co/datasets/AlephFunk/dg-goose-sft-pack-v1/resolve/8951a15c57ac666597991baf33523dfe109a0015/dg_goose_sft_pack_v1_aleph.jsonl
- `dg_goose_sft_pack_v1_aleph.jsonl.gz` (4,082,986 B, `sha256:1a0c9985a7ebef49dfef9ba6ca48624326e3c378d6fe394eeead2be01cc004b3`): https://huggingface.co/datasets/AlephFunk/dg-goose-sft-pack-v1/resolve/8951a15c57ac666597991baf33523dfe109a0015/dg_goose_sft_pack_v1_aleph.jsonl.gz
- `dg_goose_sft_pack_v1_chat.jsonl` (26,980,948 B, `sha256:299c0ff67bd1b7dc5fdc1ebe5914362fcff63b65aa2af2082722e9113576935c`): https://huggingface.co/datasets/AlephFunk/dg-goose-sft-pack-v1/resolve/8951a15c57ac666597991baf33523dfe109a0015/dg_goose_sft_pack_v1_chat.jsonl
- `dg_goose_sft_pack_v1_chat.jsonl.gz` (2,766,230 B, `sha256:6b4db7b4d100ce8cb0f11853eb3c901af629753ad393dc04afecacaa9a6385f7`): https://huggingface.co/datasets/AlephFunk/dg-goose-sft-pack-v1/resolve/8951a15c57ac666597991baf33523dfe109a0015/dg_goose_sft_pack_v1_chat.jsonl.gz
