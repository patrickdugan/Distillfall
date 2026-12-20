# Moving teacher labels to random physical rows

[Study 02](HIDDEN_PATHS.md) could be solved with a fixed mapping between vertex ID and row number. This follow-up uses a new randomly generated vector for each vertex at every layer and a random permutation of row storage. Each query must find its matching key. The model receives query vectors, keyed adjacency rows and a start vertex. The matching permutation is available to the data generator and scorer only.

## Distillation boundary

[The runner](../gym/random_keys.py) verifies a pinned inventory before staging and after scoring. It replays the [existing FLAN-T5-base all-row measurements](../runs/hidden-path-rlt-02/teacher) through the audited 02 join. Only the original 128 training probes supply address supervision. The 64 calibration probes remain separate. This tests the transfer of previously measured address labels into a new student interface. The teacher never operated on random vectors or multi-path graphs.

During training let p[j] denote the logical source stored in physical slot j. A local label distribution y becomes y[p[j]] at slot j. Under this mapping incorrect teacher guesses remain incorrect. A fresh layout is generated on each presentation, including the 48 verified BLC-07 InkyMini anchors used at graph steps. The BPD model uses learned bilinear attention with a trainable positional bias. It does not sort rows, receive a ground-truth key match or use an identity initialization.

## Development results

At the planned update 160, the patch and input treatments both passed 1,024/1,024 six-layer graph-seed combinations. Both shuffles passed zero, and the terminal-only treatment already passed all. The [paired contrasts](../runs/random-key-rlt-03/effects.json) show no measurable advantage for internal activation labels over input edits. On dense cases with similar keys at update 320, the patch RLT passed 44/768 versus 661/768 for terminal-only. The BPD follow-up separates these changes using frozen weights. No inference about sealed data or general language performance follows.

## Replay from this checkout

Set BPD to the absolute companion repository path with the random_key_rlt03 experiment on research/random-key-rlt-03 and DATA to a fresh directory. Use Python 3.12, NumPy 2.5.5 and CPU PyTorch 2.10.0. No teacher weights, API or GPU are needed. The BPD audit independently reconstructs the graphs and evaluates the saved models.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/random_key_rlt03"
mkdir "$DATA"
cp "$BP/../matched_path_rlt01/receipts/exam.json" "$DATA/"
cp "$BP/../blc07/hosted_results/datagoblin-train.zip" "$DATA/blc07.zip"
python "$BP/keys.py" "$DATA/bank"
python -m gym.random_keys --bpd "$BP" --data "$DATA" --workers 3 \
  --lock runs/random-key-rlt-03/lock.json \
  --sha 2f18efe0ba6769e605b9e649ac34139fbc225ff3cad5262c9e9986a7505c793a
python "$BP/audit.py" "$DATA"
python "$BP/diagnose.py" "$DATA" "$DATA/models" "$DATA/diag"
cmp "$DATA/results/scores.csv" runs/random-key-rlt-03/scores.csv
```

Student weights, forecasts and training logs stay outside version control. Tests use `python -m unittest discover -s tests -v`. The real FLAN training-label digest check requires the previous study's frozen measurement files.
