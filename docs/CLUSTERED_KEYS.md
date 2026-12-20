# Clustered keys • Distillfall handoff

The [runner](../gym/clustered_keys.py) fits small controllers on 24 frozen final students from [study 03](RANDOM_KEYS.md), covering eight seeds for each of the FLAN patch, input edit and final-answer-only RLTs. It checks the original model hashes and the [new inventory](../runs/clustered-key-rlt-04/lock.json), creates fresh BPD families, trains one adaptive and one scalar controller per checkpoint and evaluates ten settings. The archive contains all 48 fitted controllers. No new teacher samples or hidden states are required.

## Decision

For the patch RLT on the primary shifted cluster population, the original scale passed 101/1,024 graph-seed combinations. Global learned temperature passed 1,014, adaptive temperature passed 1,015 and fixed gain 16 passed 1,016. Moving the adaptive gains to other queries gave 1,014 and 1,015. The [paired differences](../runs/clustered-key-rlt-04/effects.json) fall below both prespecified resolution gates. Do not attribute this improvement to using local confidence cues. Keep a global scale and discrete routing as reference controls for exact-address tasks. These findings give no general production temperature for language models.

The frozen readers were previously trained on graph terminal sets and verified BLC-07 anchors. Two warm-ups used all-row teacher labels from [study 02](HIDDEN_PATHS.md). The teacher never solved a clustered graph. The original teacher responses are retained at their respective measurement boundaries. Nothing in this study measures an internal InkyMini circuit.

## Replay

Use Python 3.12, CPU PyTorch 2.10.0 and NumPy 2.5.5. From this checkout set BPD to the absolute companion repository on research/clustered-key-rlt-04. Set MODELS to the study 03 models directory or the current archive's data/base. Without local weights, use [the pinned study 03 command](https://github.com/patrickdugan/Distillfall/blob/9f7a897ea41fff6b90c8587510142776252e8eb1/docs/RANDOM_KEYS.md) to reproduce them. OUT must be a new path. Do not change pins to accept mismatched checkpoints.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/clustered_key_rlt04"
python -m gym.clustered_keys --bpd "$BP" --models "$MODELS" \
  --exam "$BP/../matched_path_rlt01/receipts/exam.json" --out "$OUT" --workers 3 \
  --lock runs/clustered-key-rlt-04/lock.json \
  --sha bc6a618154c07baf65a1c41e2ea7e007ce160f0852710465fec11489d6280b87
cmp "$OUT/results/scores.csv" runs/clustered-key-rlt-04/scores.csv
python "$BP/audit04.py" "$OUT" "$OUT/audit.json"
python -m unittest discover -s tests -v
```

The independent [audit](../runs/clustered-key-rlt-04/audit.json) found two intermediate membership decisions near zero and one near-tied rank differing in the extreme rolled controls. All complete-family and full-trace pass indicators agreed. Store weights, training history and raw forecasts locally. No sealed confirmation, release, merging or model promotion is part of the handoff.
