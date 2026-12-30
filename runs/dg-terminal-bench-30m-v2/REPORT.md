# DataGoblin Terminal-Bench 30M v2 (`dg-terminal-bench-30m-v2`)

Replaces deprecated **`dg-terminal-bench-30m-v1`** (which mixed `78.55%` raw verbose `terminus-2` JSON with `0%` targeted skill replay and caused GPU BF16 regressions from `aleph_sft_scale_03_muon_final` to `scale_04_final`).

- **Recommended parent checkpoint:** `aleph_sft_scale_03_muon_final.safetensors` (`sha256:55e17d86c94d3a5c883496f75e34719129b2d9a4fa1d0d26a4f48d6c7ca0248e`)
- **Shape / format:** `[17704, 8192]` (`input_ids.npy` `uint16`, `loss_mask.npy` `uint8`, `msk[:,0]=0`, `sup == sup_shifted == 30,000,540`)
- **Total positions / supervised tokens:** `145,031,168` / **`30,000,540`** (`25,360,785` root-unique = `84.53%`, `4,639,755` repeated, `20.686%` sup density, `2.482%` pad, `80.16%` strict no-`<think>`, `175,955` docs)
- **Private HF dataset:** `AlephFunk/dg-terminal-bench-30m-v2` @ `04758c3ee9381d19c7c6fa47c11030e785c178a4` (`private: true`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/tree/04758c3ee9381d19c7c6fa47c11030e785c178a4
- **Hygiene:** `contains_tb2_eval=false`, `contains_tblite_eval=false`, `contains_security_or_exploit=false`, `contains_pku=false`, `contains_sealed_splits=false` (`89` TB2 slugs, `177` TB2 instr prefixes, `100` TBLite slugs, `2,078` internal eval IDs, `615` internal prefixes, `1,023` `arm_b_replay` IDs; `781` PKU rows dropped from `goose_v1_contracts`).

## Preflight Gate Receipt (`preflight_receipt.json` — `ALL_GATES_PASS: true`)

| Check | Result |
| --- | --- |
| Array shapes, dtype, vocab bound | `[17704, 8192]` `uint16` (`min=0, max=49151 < 49152`), `uint8` unique `[0, 1]` |
| Causal shift / boundary mask | `msk[:, 0].sum() == 0`; `sup == sup_shifted == 30,000,540`; `pack_bin_meta` sum exact match |
| Artifact SHA-256 verification | `4/4` pack files matched `manifest.json` byte-for-byte |
| `terminus-2` key leak scan (all `5,254` ext-terminal bins) | **`0`** hits (`"keystrokes":`, `"task_complete":`, `"analysis":`) |
| Decoded `<tool_call>` JSON parse (`800` sampled bins) | **`3,604 / 3,604` valid (`0` invalid)** |
| EOS termination (`<|im_end|>`) on sampled bash / `DONE:` spans | **`3,013 / 3,013` bash**, **`633 / 633` `DONE:`** |
| Bash span token length (`800` sampled bins) | `p50=52.0`, `p95=200.0`, `max=294` (`39 > 240`, `12 > 256` from replayed `term_v4_practice` / `goose_v1_contracts`; all `10` normalized external lanes capped at `MAX_ASST_TURN_TOKENS=240`, max body seen `238`) |
| `hs2_bt_train` A/B order balance | **`991 A / 991 B`** (`50.0% / 50.0%`) |
| Word-boundary leak markers across `175,955` ledger rows | **`0`** hits (`1` benign substring false positive: random Harbor suffix `nem_norm_mixed_dbg:debugging_task_0432__PkUenpg`) |

## Mix & Honest Disclosures

- **External normalized `<tool_call>` terminal:** `2,002,547` sup tok (`6.68%`, `1.0x` unique).
- **All exact-`<tool_call>` terminal (incl. `term_v4_practice`):** `3,502,587` sup tok (`11.68%`).
- **Targeted replay / non-external (`replay_all`):** `27,997,993` sup tok (`93.32%`).
- **Why external terminal is `6.68%` (not `20-30%`):** Strict `MAX_CMDS_PER_BATCH=8`, `MAX_CMD_CHARS=760`, and `MAX_ASST_TURN_TOKENS=240` rejected verbose `Nemotron` heredocs (`nem_norm_data_sci`, `nem_norm_sci_comp`, `nem_norm_mixed_dp` yielded `0` rows). This guarantees compatibility with `max_new=256` evals; raising the external share later requires increasing both train turn cap and eval `max_new` together.
- **Label note:** `manifest.json` keeps legacy label `"<=220 tok/asst turn"` and drop counter key `tok_len_or_asst_gt_220`; the code enforced `MAX_ASST_TURN_TOKENS=240` (including `<|im_end|>\n`; max body seen `238`). Updated in `goose_pack/tb_30m_v2_builder.py` for future rebuilds.
- **`dg_goose_goal_mgmt_v1` count note:** All `92` rows (`45,758` row-level sup tok) are included `4x` (`183,032` sup tok); `manifest.json`'s `unique_sup_tokens=26,690` deduplicates by `root_id` (`56` unique `root_id`s).
- **Repeat factors (`>1x`):** `hs2_bt_train_swapped` `12x`, `mrmb_strict` `10x`, `annot_v4_west_strict` `5x`, `distillbench_v2_strict` `5x`, `term_v4_practice` `4x`, `dg_goose_goal_mgmt_v1` `4x`, `wiki_race_strict`/`goose_v1_contracts`/`skyrl_sql_strict` `3x`, `hotpotqa_strict`/`annotate_select_strict`/`constellation_strict`/`dataprep_strict`/`deshuffle_strict`/`hs2_clean_strict`/`openreasoning_math`/`uncertainty_strict` `2x`, `account_inky_verified` `3x` max cap (`450,207 / 289,525 = 1.56x` avg).

## Lane Breakdown (`30,000,540` Supervised Tokens)

| Lane | Selected Rows | Unique Sup Tok | Total Sup Tok | Share |
| --- | ---: | ---: | ---: | ---: |
| `replay_cooldown_cleared` | 9,142 | 7,500,934 | 7,500,934 | 25.00% |
| `replay_cooldown_topup` | 5,315 | 4,346,736 | 4,346,736 | 14.49% |
| `synthetic2_verified` | 1,973 | 2,000,584 | 2,000,584 | 6.67% |
| `ot_v1_bash_norm` | 4,674 | 1,582,161 | 1,582,161 | 5.27% |
| `openreasoning_code` | 1,408 | 1,500,418 | 1,500,418 | 5.00% |
| `term_v4_practice` | 4,861 | 421,260 | 1,500,040 | 5.00% |
| `toucan_tool_strict` | 4,008 | 1,200,147 | 1,200,147 | 4.00% |
| `goose_v1_contracts` | 11,167 | 378,285 | 1,000,053 | 3.33% |
| `am_if` | 1,062 | 900,065 | 900,065 | 3.00% |
| `am_chat` | 667 | 700,511 | 700,511 | 2.33% |
| `hotpotqa_strict` | 11,041 | 570,968 | 700,040 | 2.33% |
| `openreasoning_tool` | 620 | 600,144 | 600,144 | 2.00% |
| `annot_v4_west_strict` | 15,905 | 100,886 | 504,430 | 1.68% |
| `deshuffle_strict` | 4,994 | 500,052 | 500,052 | 1.67% |
| `uncertainty_strict` | 11,702 | 426,723 | 500,026 | 1.67% |
| `constellation_strict` | 14,178 | 352,208 | 500,019 | 1.67% |
| `hs2_bt_train_swapped` | 23,784 | 39,640 | 475,680 | 1.59% |
| `hs2_clean_strict` | 6,066 | 231,009 | 462,018 | 1.54% |
| `account_inky_verified` | 1,599 | 289,525 | 450,207 | 1.50% |
| `skyrl_sql_strict` | 2,316 | 148,568 | 400,154 | 1.33% |
| `distillbench_v2_strict` | 9,434 | 75,982 | 350,016 | 1.17% |
| `annotate_select_strict` | 4,964 | 324,118 | 350,009 | 1.17% |
| `ultrafeedback_strict` | 6,000 | 322,206 | 322,206 | 1.07% |
| `mrmb_strict` | 8,110 | 31,953 | 319,530 | 1.07% |
| `openreasoning_math` | 154 | 157,725 | 251,430 | 0.84% |
| `wiki_race_strict` | 5,753 | 96,171 | 250,052 | 0.83% |
| `nem_norm_debugging` | 675 | 236,429 | 236,429 | 0.79% |
| `dataprep_strict` | 3,642 | 114,730 | 229,460 | 0.76% |
| `dg_goose_goal_mgmt_v1` | 368 | 26,690 | 183,032 | 0.61% |
| `nem_norm_deps` | 192 | 100,126 | 100,126 | 0.33% |
| `nem_norm_data_query` | 70 | 35,697 | 35,697 | 0.12% |
| `nem_norm_swe` | 78 | 31,155 | 31,155 | 0.10% |
| `nem_norm_mixed_dbg` | 19 | 9,227 | 9,227 | 0.03% |
| `nem_norm_file_ops` | 11 | 6,143 | 6,143 | 0.02% |
| `nem_norm_data_proc` | 3 | 1,609 | 1,609 | 0.01% |
| `nem_norm_data_sci` | 0 | 0 | 0 | 0.00% |
| `nem_norm_mixed_dp` | 0 | 0 | 0 | 0.00% |
| `nem_norm_sci_comp` | 0 | 0 | 0 | 0.00% |

## Source Revisions & Licenses

- `open-thoughts/OpenThoughts-Agent-v1-SFT` (`apache-2.0`) @ `c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6`
- `nvidia/Nemotron-Terminal-Corpus` (`cc-by-4.0`, benign `easy/*` + `mixed/{dp,dbg}`, all `security/*` excluded) @ `67a3e039a1b07079c04dcf9d0d03fc5798e24fd9`
- `AlephFunk/dg-goose-sft-pack-v1` (private) @ `8951a15c57ac666597991baf33523dfe109a0015`
- `AlephFunk/dg-goose-goal-mgmt-v1` (private) @ `c7e44877ccc46e856ce755f2455b158b019349a8`
- `open-thoughts/OpenThoughts-TBLite` (eval blocklist only) @ `7b70111339b4af23cece95d63aeec1c705790868`

## Private HF File URIs

- `consumed_token_ledger.jsonl.gz` (`2,429,866` B, `sha256:269591a11f353b057aa86df901065c4357efbe7eb7e10bcbdabc9d5bcf7af734`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/resolve/04758c3ee9381d19c7c6fa47c11030e785c178a4/consumed_token_ledger.jsonl.gz
- `input_ids.npy` (`290,062,464` B, `sha256:12d58f1675793fb5064c856971b119524ec8244c4785bf848a94ab32e976c664`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/resolve/04758c3ee9381d19c7c6fa47c11030e785c178a4/input_ids.npy
- `loss_mask.npy` (`145,031,296` B, `sha256:dee24c193465b188cbc8d43e93a729cc95823a10f3ca77f7364e24ff44ad2bd1`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/resolve/04758c3ee9381d19c7c6fa47c11030e785c178a4/loss_mask.npy
- `manifest.json` (`15,544` B, `sha256:a1099d871e1978793f654537d28b887e650eb7effead08070a01dcdd361efa0b`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/resolve/04758c3ee9381d19c7c6fa47c11030e785c178a4/manifest.json
- `pack_bin_meta.json` (`3,889,127` B, `sha256:a12351c44159a58eb20f1e83fba42c86fd1db84cfffccbac1ce853ea61ed7612`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/resolve/04758c3ee9381d19c7c6fa47c11030e785c178a4/pack_bin_meta.json
- `preflight_receipt.json` (`2,713` B, `sha256:8c823e904c23bcff8d283c5f357d49dd49fe1701d70d06253472420df054a7ed`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v2/resolve/04758c3ee9381d19c7c6fa47c11030e785c178a4/preflight_receipt.json
