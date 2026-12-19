# DataOgre adapter lane

DataOgre is the first smaller teacher in the cascade. Pin its **actual local base repository, immutable revision and tokenizer/template** before choosing modules or comparing adapters. Do not assume the BDB or Storyworld Inkling adapters are DataOgre checkpoints. This repo has not verified an existing DataOgre adapter, a ready Fable shard, or an available GPU allocation.

## Stage sources privately

Fable 5 trace collections exist, for example [Swarm-AI-Research/fable5-traces-sft](https://huggingface.co/datasets/Swarm-AI-Research/fable5-traces-sft) and [siddharth0713/fable-5-coding-and-debugging-traces](https://huggingface.co/datasets/siddharth0713/fable-5-coding-and-debugging-traces). Inventory their cards and revisions only until the operator establishes the upstream collection terms, the intended training and distribution rights, repository licenses, and a privacy scrub. A dataset-card license alone does not settle the collection route. See [Anthropic commercial terms, section D](https://www.anthropic.com/legal/commercial-terms). Hold unknown sources in the inventory instead of copying them. Use approved, independently verified research decisions first if the Fable lane remains pending.

Use Python 3.11+. Keep the operator source lock and raw files outside Git. A source lock uses schema `distillfall.sources.v1`, `entries`, and unique `id` values. Approved entries need `rights: approved`, `split: train`, `file` (a local JSONL/Parquet basename), `sha256`, `source_uri`, `rights_ref`, and `review_ref`. Unknown rights or non-train entries appear in the exclusion receipt without opening their files. Place the output in a private new directory:

```bash
python -m dataflow data --lock /private/source-lock.json --lock-sha256 <approved-sha256> \
  --source-root /private/approved-inputs --out /private/dataogre/staged-v1
```

Stage copies and validates bytes; it does not scrub, grade, split, or certify a provider's license. The operator approves the source lock outside the proposer. Collapse overlapping trajectory prefixes to a common root; split by project/family before sampling and retain representative audit roots only in the reviewer store. Run the independent review gate before producing `training_ready: false` candidates. Use the same starting model and accepted assistant-token budget for base versus adapter and direct versus adapted relay. Evaluate held-out decision nats and right-action rate at matched coverage.

## Stage only small unmerged PEFT adapters

Use a `distillfall.adapter-release.v1` lock with one entry containing `distribution: approved`, `rights_ref`, `training_manifest_ref`, `base_model` (`owner/model`), `base_revision` (full 40-hex pin), and `files` mapping `adapter_config.json` and `adapter_model.safetensors` to SHA-256 hex digests. The CLI rejects full weights, GGUF, pickle files, extra release entries and packages above **50 MiB**. It does not execute adapter code or verify runtime loading. First smoke the exact base + separately attached adapter in the intended runner, without enabling remote code; publish only if that passes and distribution is cleared.

```bash
python -m dataflow adapter --lock /private/release-lock.json --lock-sha256 <approved-sha256> \
  --source-root /private/dataogre/peft --out /private/dataogre/release-v1
```

Only a rights-cleared standalone adapter under the cap may go under `adapters/dataogre/<run-id>/`, with its public-safe model card and hash receipt. Keep merged GGUFs, base weights, raw datasets, secrets and logs out of Git. For a larger adapter, retain only the SHA-256 and an approved immutable artifact URI. No real source or adapter has been copied or published by this change.
