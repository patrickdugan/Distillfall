# DISTILLFALL-DATAOGRE-01: Base Pin, Source Inventory, Private Staging, and Pilot Gate Report

**Status:** `STOPPED_AT_PREFLIGHT_GATE` — Private staging of rights-cleared Pocket Goblin research-decision traces is complete and verified; the local DataOgre LoRA training/eval pilot was **not** launched because two required pilot gates (`local_dataogre_base` and `vramorama_lease`) are blocked. Zero GPU seconds, zero cloud calls, `$0.00` spend, and no unverified or substituted adapter emitted.

## 1. Baseline Verification

- Checked out `22d35a50057aabb23c07be941ef01f687ea2114c` first and ran `python -m unittest discover -s tests -v`: **10/10 PASS** (`0.373s`).
- Branched `research/distillfall-dataogre-01` from PR #1 tip `b02f5b7247f0c19b69d80a1169db7c7e211c71fb` (`research/distillfall-standalone-01`, fast-forward descendant of `22d35a5`): **11/11 PASS** (`0.706s`) before edits.
- Added the hash-pinned staged-manifest lineage join in [`distillfall.py`](../distillfall.py), the Pocket Goblin scrub/collapse/split/staging pipeline in [`prepare_dataogre_batch.py`](../prepare_dataogre_batch.py), and the frozen-vs-LoRA matched-coverage scorer in [`eval_decision.py`](../eval_decision.py).

## 2. Pinned DataOgre Base, Tokenizer/Chat Template, and Existing Adapter Receipts

Full machine-readable pin: [`runs/distillfall-dataogre-01/base_and_adapter_pin.json`](../runs/distillfall-dataogre-01/base_and_adapter_pin.json).

- **Intended Base:** `thinkingmachines/Inkling-2-Mini` (Apache-2.0, `Inkling2LoopForConditionalGeneration`, `model_type: "inkling2_loop"`, 24 layers with middle loop `[6, 18]` × 3 passes, 128 routed MoE experts / 8 active, distributed upstream only in mixed `modelopt` NVFP4 + MXFP8).
  - Local metadata/tokenizer snapshot revision: `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (HF `main` tip checked: `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`).
  - Expected untouched base weights: `model-00001-of-00001.safetensors` (`19,526,019,168` B, SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`).
  - Local tokenizer & chat template verified with `AutoTokenizer.from_pretrained(..., trust_remote_code=False)` (`TokenizersBackend`, `eos_token_id: 200006`, native `return_assistant_tokens_mask=True`):
    - `tokenizer.json` (`26,178,678` B, SHA-256 `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` — exact HF LFS match)
    - `tokenizer_config.json` (`13,235` B, SHA-256 `bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636`)
    - `chat_template.jinja` (`6,868` B, SHA-256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`)
    - `config.json` (`2,722` B, SHA-256 `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`)
    - `mtp.safetensors` (`635,801,416` B, SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` — exact HF LFS match)
- **Existing DataOgre Adapter Receipts (Not Copied Into Git):**
  - `data-ogre-01-answer-c7273262f199` (`r=8, alpha=32`, Tinker cloud; local GGUF `406,170,816` B, SHA-256 `c5462d1f...`).
  - `data-ogre-02-r32-sft-grpo` (`r=32, alpha=32`, Tinker cloud; `AlephFunk/inkling-2-mini-data-ogre-02 @ b12a5a0eba7215dbab1169f3700d7b28ed749ca6`, `1,484,522,693` B, SHA-256 `da40864e...`).
  - `data-ogre-03-budgeted-grpo-r32` (`r=32, alpha=32`, Tinker cloud; `AlephFunk/inkling-2-mini-data-ogre-03 @ 50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f`, `1,484,522,693` B, SHA-256 `4017b44c...`, `434` F32 tensors including `144` 3D MoE tensors, `base_model_name_or_path: null`).
- **Explicitly Excluded Unrelated Adapters (Not Substituted):**
  - `AlephFunk/inkling-2-mini-bdb-lora @ de9f4e3cd72cf4605003cf46ccfbe1b75b519fc9` (BDB adapter)
  - `AlephFunk/inkling-2-mini-storyworld-writer-lora @ 108f03e2a27298032f4fbee41fb038599ea81e60` (Storyworld)
  - `capspike01`, `capspike03-rl`, `capspike05-iter2` specialists
  - `neon-midnight-goblin` (`Qwen3.5-0.8B`) and `neon-midnight-goblin-bonsai2b` (`Bonsai-2-2B`) downstream student adapters

## 3. Source Inventory (Fable Held Out; Cleared Pocket Goblin Staged)

Full inventory: [`runs/distillfall-dataogre-01/source_inventory.json`](../runs/distillfall-dataogre-01/source_inventory.json).

| Source ID | Revision | Collection Route | Upstream Terms & Scrub | Digest | Staging Status |
| --- | --- | --- | --- | --- | --- |
| `fable5-traces-sft` | `1a0b6c7ef24e225cce73496b4e1880a709b87777` | 18 Claude Code sessions + 4,665 CoT records (Claude Fable 5) | Card `agpl-3.0`; Anthropic Terms §D unresolved; no operator scrub | `data/train.jsonl` LFS SHA-256 `b3d2f127...` | **HELD (`pending`)** — not downloaded/staged |
| `fable-5-coding-and-debugging-traces` | `6f1104f1fda44a32ef7d32ac9d5c3ce48ecbb679` | Moonshiner cumulative-prefix traces (2,161 traj / 11,235 rows, `anthropic/claude-fable-5`) | Card `cc-by-4.0`; Anthropic Terms §D unresolved; no operator scrub | `train-00000.parquet` LFS SHA-256 `f7d779e1...`; `traces.jsonl` `b0401a58...` | **HELD (`pending`)** — not downloaded/staged |
| `pcb-fable-runs-local` | `seed_commitment:9502c1a7...` | Local `claude-fable-5-2` API pilot (22 verified ProofCompactBench traces) | Local manifest explicitly `BLOCKED_PENDING_EXPLICIT_ANTHROPIC_WRITTEN_AUTHORIZATION` | `collator_candidates_verified.jsonl` SHA-256 `b6e42517...` | **HELD (`blocked_provider_terms`)** — not staged |
| `pg-bonsai07-evidence-routing-v1` | `49aaf4d06fee5a56248287d2a377bc7897c50789` | First-party MoralityLabAI deterministic Pocket Goblin v2 & PG07 traces (`HybridTRMLDT`) | First-party cleared; 9-pattern privacy/secret scrub (`0` leaks) | 3 raw shards hashed (`2caa9711...`, `a761bb96...`, `781f79bf...`) | **STAGED PRIVATELY via `dataflow.py data`** |

## 4. Private Staging Summary & Accepted Token Counts

Full receipt: [`runs/distillfall-dataogre-01/staging_receipt.json`](../runs/distillfall-dataogre-01/staging_receipt.json). Raw files, operator review ledger, dev held-out set, and random audit set remain strictly outside Git.

- **Prefix Collapse:** `7,714` raw rows (`pg02: 3,977`, `pg06: 1,996`, `pg07: 1,741`) -> **`4,539` unique collapsed episodes** (`3,175` overlapping step-prefix rows collapsed across `548` multi-prefix roots, max `32` prefixes/root) prior to splitting.
- **Privacy Scrub:** `9` path/email/credential patterns scanned; `0` redactions triggered, `0` leaks.
- **Strict Project-Family Splits (`cross_split_family_overlap = 0`, `cross_split_root_overlap = 0`):**
  - `train` (`hard_case`, 5 project domains: `financial_ledger`, `game_state_archive`, `inventory_register`, `sensor_archive`, `simulation_log`): **120 episodes** (`100` `route`, `20` `abstain`).
  - `dev` held-out (`hard_case`, 2 unseen project domains: `experiment_registry`, `proof_benchmark_registry`): **48 episodes** (`40` `route`, `8` `abstain`), kept in `operator_private/dev_heldout_eval.jsonl`.
  - `random_audit` (`split: "test"`, `sample_lane: "random_audit"`, 1 unseen project domain: `lab_notebook`): **24 episodes** (`20` `route`, `4` `abstain`), kept in `operator_private/random_audit.jsonl`, isolated from teacher and trainer.
- **`dataflow.py data` + `distillfall.py` Lineage Join:**
  - `dataflow.py data` staged only `pg_bonsai07_train_approved.jsonl` (`sha256: 2e493430...`) and excluded all 3 pending Fable entries plus `dev` and `random_audit` without opening them.
  - `distillfall.py` verified both the operator review ledger (`sha256: 6a8a7738...`) and the staged manifest (`sha256: eaa0078c...`), admitting **120/120 rows** (`0` rejected, `mixed_split_families: 0`, `training_ready: false`).
- **Exact `thinkingmachines/Inkling-2-Mini` Token Counts (`reasoning_effort=0.0`, `trust_remote_code=False`):**

| Split | Rows | Prompt Tokens | Accepted Assistant Mask Tokens | Assistant Content Tokens | Total Tokens | Max Seq |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` (admitted) | 120 | 79,412 | **7,706** | 7,226 | 87,118 | 1,182 |
| `dev` (operator-private held-out) | 48 | 32,296 | 3,102 | 2,910 | 35,398 | 1,165 |
| `random_audit` (operator-private) | 24 | 15,451 | 1,532 | 1,436 | 16,983 | 1,038 |

## 5. Exact Pilot Blockers

Full gate receipt: [`runs/distillfall-dataogre-01/pilot_gate_receipt.json`](../runs/distillfall-dataogre-01/pilot_gate_receipt.json).

1. **Missing untouched trainable local DataOgre base (`BLOCKED`):**
   - Untouched `thinkingmachines/Inkling-2-Mini` `model-00001-of-00001.safetensors` (`sha256: 65e60f51...`) is absent locally (`/root/models/inkling-2-mini/model-00001-of-00001.safetensors` is a broken symlink). The only local 19.53 GB SafeTensors copies are already-merged Data Ogre v1 (`2b81643c...`) and v3 (`0e83420a...`), and the only untouched base file is inference-only GGUF (`Inkling-2-Mini-UD-IQ4_XS.gguf`, `ea8ac560...`).
   - Upstream `thinkingmachines/Inkling-2-Mini` is released only in mixed `modelopt` NVFP4/MXFP8 (~30B MoE). Local `transformers 5.24.1` recognizes `Inkling2LoopConfig` (`trust_remote_code=False`) but rejects `quant_method: "modelopt"` (`AutoHfQuantizer` raises `ValueError: Unknown quantization type, got modelopt`), and `NVFP4HfQuantizer` rejects pre-quantized NVFP4 and CPU/disk offload.
   - Physically, NVFP4 inference alone consumes `13.75 GiB` weights / `15,590 MiB` peak VRAM on the local `16,003 MiB` RTX 5080 Laptop GPU (`<420 MiB` headroom), leaving no room for PyTorch autograd/LoRA training, and `squid5080` does not support unmerged runtime PEFT attachment.
2. **No already-authorized local VRAMorama lease (`BLOCKED_NO_AUTHORIZED_LEASE`):**
   - `vramorama leases` reports `(no leases)` (`0` active leases on the idle RTX 5080 Laptop GPU), and `docs/TEACHER_CASCADE.md` explicitly authorizes no GPU job or adapter fit. Per goal instructions (*"Use only an already-authorized local VRAMorama lease. If base, rights-cleared data, or lease is missing, stop with the prepared inputs and exact blocker. No cloud, no bulk rollout, no leaderboard sweep."*), no GPU lease or cloud Tinker run was initiated.

## 6. Actual Compute Used

- **GPU compute:** `0.0 s` (`0 MiB` VRAM allocated, `0` VRAMorama leases taken).
- **Cloud compute / API spend:** `0` calls, `$0.00`.
- **Local CPU:** `15.055 s` for private staging (`prepare_dataogre_batch.py` + `dataflow.py data` + `distillfall.py` + `Inkling-2-Mini` tokenization) and `1.033 s` for unit tests.
