# DataGoblin Terminal-Bench 30M 8K Shard (`dg-terminal-bench-30m-v1`)

- **Shape / format:** `[10441, 8192]` (`input_ids.npy` `uint16`, `loss_mask.npy` `uint8`, `msk[:,0]=0`, `sup==sup_shifted`, drop-in compatible with `silico_train_scale03_h100.py`)
- **Total positions / supervised tokens:** `85,532,672` / **`30,002,550`** (`100.0%` unique — zero repeats, **`35.077%`** sup density, `9.468%` pad)
- **Private HF dataset:** `AlephFunk/dg-terminal-bench-30m-v1` @ `a515c0ed41cbb549270d44acbdf5234fde27a5da` (`private: true`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v1/tree/a515c0ed41cbb549270d44acbdf5234fde27a5da
- **Hygiene:** `contains_tb2_eval=false`, `contains_tblite_eval=false`, `contains_security_or_exploit=false`, `contains_pku=false`, `contains_sealed_splits=false` (`89` TB2 slugs, `177` TB2 instr prefixes, `100` TBLite slugs, `870` internal eval IDs, `615` internal prefixes, `1,023` `arm_b_replay` IDs)

## Lane Breakdown (100% Unique, Crisp No-`<think>`)

| Lane | Rows | Supervised tokens | Share |
| --- | ---: | ---: | ---: |
| `dg_goose_goal_mgmt_v1` | 92 | 45,758 | 0.15% |
| `dg_goose_sft_v1_unique` | 5,011 | 401,784 | 1.34% |
| `nem_easy_data_proc` | 908 | 2,101,011 | 7.00% |
| `nem_easy_data_query` | 857 | 1,900,524 | 6.33% |
| `nem_easy_data_sci` | 674 | 1,701,129 | 5.67% |
| `nem_easy_debugging` | 1,288 | 2,301,268 | 7.67% |
| `nem_easy_deps` | 826 | 1,543,158 | 5.14% |
| `nem_easy_file_ops` | 1,018 | 2,300,170 | 7.67% |
| `nem_easy_sci_comp` | 665 | 1,501,389 | 5.00% |
| `nem_easy_swe` | 922 | 2,101,009 | 7.00% |
| `nem_mixed_dbg` | 123 | 228,850 | 0.76% |
| `nem_mixed_dp` | 98 | 240,129 | 0.80% |
| `ot_v1_terminus_strict` | 4,619 | 7,150,212 | 23.83% |
| `ot_v1_terminus_topup` | 312 | 496,567 | 1.66% |
| `replay_cooldown_cleared` | 6,858 | 5,989,592 | 19.96% |

## Source Revisions & Licenses

- `open-thoughts/OpenThoughts-Agent-v1-SFT` (`apache-2.0`) @ `c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6`
- `nvidia/Nemotron-Terminal-Corpus` (`cc-by-4.0`, benign `easy/*` + `mixed/{dp,dbg}`, all `security/*` excluded) @ `67a3e039a1b07079c04dcf9d0d03fc5798e24fd9`
- `AlephFunk/dg-goose-sft-pack-v1` (private) @ `8951a15c57ac666597991baf33523dfe109a0015`
- `AlephFunk/dg-goose-goal-mgmt-v1` (private) @ `c7e44877ccc46e856ce755f2455b158b019349a8`
- `open-thoughts/OpenThoughts-TBLite` (eval blocklist only) @ `7b70111339b4af23cece95d63aeec1c705790868`

## Private HF File URIs

- `consumed_token_ledger.jsonl.gz` (396,969 B, `sha256:f16ca282849a2740f1c1f9cffef2aab2ce12990f9b71e2ccc3cd967fdc67d4b5`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v1/resolve/a515c0ed41cbb549270d44acbdf5234fde27a5da/consumed_token_ledger.jsonl.gz
- `input_ids.npy` (171,065,472 B, `sha256:4b53e9646870fa20e0489de85be2a3794432ad208a30ee6c54b8222ab0ae7213`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v1/resolve/a515c0ed41cbb549270d44acbdf5234fde27a5da/input_ids.npy
- `loss_mask.npy` (85,532,800 B, `sha256:ed71425ec237247bb948c428eb87e468b5fc456daadb03a0d42aa3d95e528eb3`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v1/resolve/a515c0ed41cbb549270d44acbdf5234fde27a5da/loss_mask.npy
- `pack_bin_meta.json` (766,536 B, `sha256:6d15b2db82004a26253712ab596202ba0891fc10ca4501214131de8786919a27`): https://huggingface.co/datasets/AlephFunk/dg-terminal-bench-30m-v1/resolve/a515c0ed41cbb549270d44acbdf5234fde27a5da/pack_bin_meta.json
