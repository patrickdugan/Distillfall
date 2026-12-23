# UCE-DISTILLFALL-01: Universal Concept Encoders for Distillfall & MyLittlePreTrain

Investigation of [`klpeng/uce-gemma`](https://huggingface.co/klpeng/uce-gemma) (pinned revision `250b1e7efac4fc1ff47532fa998bb753738daa73`, Apache-2.0) as an optional, non-certifying sparse concept annotation backbone for Distillfall curation and the MyLittlePreTrain / DataGoblin shard index.

- **Report:** [`REPORT.md`](REPORT.md)
- **BYOK/BYOC Index Proposal (1,000–2,000 researchers):** [`ARCHITECTURE_BYOK_BYOC.md`](ARCHITECTURE_BYOK_BYOC.md)
- **Schemas:** [`schemas/`](schemas/) (`uce_annotation.v1`, `shard_index_extension.v1`, `byok_export_manifest.v1`)
- **Pinned Manifests:** [`manifests/`](manifests/) (`uce_release_pin.json`, `sample_2000_manifest.json`, `diagnostic_probes.json`, `shard_gain_index_pin.json`)
- **Results & Plots:** [`results/`](results/) and [`plots/`](plots/)
- **Adapter & Tools:** [`src/uce_adapter/`](src/uce_adapter/)

## Non-Certification Policy

No UCE label alone may certify **correctness, rights, safety, or provenance**. Both the JSON schema (`certification_flags` locked to `false`) and runtime validation (`validate_annotation_record`) enforce this invariant.

## Quickstart (Local CPU, Zero Paid Compute)

```powershell
# 1. Offline unit tests (no network, no model weights, no GPU required)
python -m unittest discover -s research/uce-annotation-01/tests -v

# 2. Download & pin klpeng/uce-gemma (~807 MB) to a local directory outside Git
python -c "from huggingface_hub import snapshot_download; snapshot_download('klpeng/uce-gemma', revision='250b1e7efac4fc1ff47532fa998bb753738daa73', local_dir='path/to/uce-gemma')"

# 3. Run full 2,000-record local benchmark (raw texts stay in --local-data-dir outside Git)
python research/uce-annotation-01/scripts/run_benchmark.py `
  --model-dir path/to/uce-gemma `
  --local-data-dir path/to/local_scratch `
  --shard-index path/to/DataGoblin/papers/pretraining/data/shard_gain_index.json `
  --batch-size 16

# 4. Regenerate plots
python research/uce-annotation-01/scripts/generate_plots.py
```

Raw training texts, model weights, and SQLite/NPZ caches are intentionally excluded from Git; only scrubbed manifests, schemas, code, tests, plots, and measured metrics are committed here.
