# Distilling an all-row intervention into a recurrent set reader

The earlier [two-row warm-up](MATCHED_PATH_RLT.md) allowed every treatment to infer a source from the support of the target. This follow-up makes all eight table rows eligible. The teacher never sees a paired graph, a counterfactual row pair or a graph's current frontier. Its independent local questions give it a source symbol and an eight-row table. BPD's new gym requires tracking a whole set of reachable vertices through branching and merging.

## Measurement and controls

[all_row_probe.py](../gym/all_row_probe.py) deterministically generates 128 balanced train probes and 64 random development probes. The 192 base permutations are distinct. For each probe it runs the original prompt and eight one-value replacements. A second pass uses nine copies of the original, one unchanged and eight patched with a donor direction after encoder block six. The instrument preserves each receiver's radius and matches absolute displacement across the eight sites within the probe. It checks identity over the full 32,128-token readout. The saved scalar errors, delivered displacements, question digests and eight-digit logits allow offline staging. The full residuals and teacher weights remain local.

[hidden_distill.py](../gym/hidden_distill.py) conditions on the eight digit tokens. For each row it computes the change in the new value's probability minus the change in the old value's probability. The highest score among all eight rows supplies the attention target. Input replacements are scored identically. The join verifies split-specific probe identities, token prompts, source inventories, intervention dose and full-head error. Only the train split emits labels. Each row of train.json contains the source ID, input-edit argmax and activation-patch argmax. The student never receives the label as an inference feature.

[hidden_paths.py](../gym/hidden_paths.py) checks source, training archive, frozen exam and bank hashes, stages the teacher records, trains all 80 BPD students and runs paired scoring. See the [receipts](../runs/hidden-path-rlt-02/) for the locked inputs, controls and development outcomes. Both shuffles preserve the distribution of patch labels. The uniform treatment uses all eight rows, and the exact address treatment supplies the known structural solution. Direct and damped loops share the same graph exposure as the patch-guided RLT.

## Offline training

Use Python 3.12, NumPy 2.5.5 and CPU PyTorch 2.10.0. Run from this repository with BPD set to the absolute companion checkout containing `mechinterp/bpd/experiments/hidden_path_rlt02` on research/hidden-path-rlt-02. Set DATA to a fresh directory outside version control. The lock pins the BPD code independently of the branch name.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/hidden_path_rlt02"
mkdir "$DATA"
cp -R runs/hidden-path-rlt-02/teacher "$DATA/"
cp "$BP/../blc07/hosted_results/datagoblin-train.zip" "$DATA/blc07.zip"
cp "$BP/../matched_path_rlt01/receipts/exam.json" "$DATA/"
python "$BP/branch_gym.py" "$DATA/bank"
python -m gym.hidden_paths --bpd "$BP" --data "$DATA" --out "$DATA/run" --workers 3 \
  --lock runs/hidden-path-rlt-02/lock.json \
  --lock-sha 9700bf5c2ab9eb9b61ebcdd75a100c2b2d8104a56db36ce589e55c93baa284c2
python "$BP/audit.py" "$DATA" "$DATA/run"
python "$BP/explore.py" "$DATA" "$DATA/run" "$DATA/explore.html"
python -m unittest discover -s tests -v
```

A fresh capture is optional. Use the [original instrument's weights, tokenizer and dependencies](MATCHED_PATH_RLT.md#optional-independent-capture) with `python -m gym.all_row_probe --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out "$FRESH/teacher"`. The instrument has no download code. Keep captures with differing bytes separate from the published experiment. New inputs require a new reviewed inventory from `gym.hidden_paths.inventory`. No sealed test or model promotion is involved.

## Development result

The teacher recovered the read address on 96 of 128 train probes from interventions and 92 from input replacements. The two signals differed on 29 probes. Both still gave the correct source the largest vote for each of the eight source identities. On 64 calibration probes, 52 and 49 addresses were right, respectively. The mean queried-minus-other row score of 0.1162 fell below the 0.3244 upper sham bound. No full-head identity check failed.

After 80 local updates the RLT had 61/64 correct first-read addresses under patch labels, 57/64 under input labels, 10/64 and 8/64 under the two shuffles, 9/64 under uniform labels and 64/64 under exact labels. This statistic repeats the same eight source identities across eight fits. At update 320 all ten treatments including terminal-only learning passed 128/128 six-layer graph families in every seed. All passed 96/96 dense cases and 96/96 same-depth cases per seed, including complete traces. The two registered transfer advantages were zero. No unique effect from teacher internals or recurrence schedule was resolved. The adjacency representation, pooling and supervised final sets give the reader a strong structural advantage. This exposed development study supplies no evidence of general language comprehension.
