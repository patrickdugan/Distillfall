# From a teacher intervention to a recurrent read

This standalone Distillfall experiment uses public synthetic BPD BLC-05 paths. It asks whether a small reader can learn **where to read** from a large model's sensitivity to an internal edit. The BPD directory supplies the task generator, students and native evaluator. The existing route-review pipeline and DataOgre adapters are unchanged.

## Results on the BPD development gym

Teacher patching improved the local donor probability by 5.06 points on the 64-graph calibration panel. The 95/95 off-path variation bound was 35.27 points. The signal falls below that bound. All 352 measurements passed the full-head, radius and dose checks. The teacher answered the one-hop query directly on 50/192 train, 14/64 calibration and 25/96 same-depth development cases. The corresponding **read address** was inferred correctly on 168/192 training graphs using patch responses, and 169/192 using input edits. The two targets disagreed on 11 graphs.

A complete case requires correct eight-way outputs for the original graph, its causal edit and an equal-sized nuisance edit. On the 96 longer graphs times eight RLT seeds, matching the patch response vector directly yielded 0/768 complete cases versus 3/768 for input edits. Training on the derived read locations yielded 193/768 for patches versus 282/768 for input edits, 94/768 for uniform candidate support and 3/768 for shuffled responses. Large differences between initialization seeds dominate the averages.

After inspecting these outcomes we trained the address lookup separately for the first 80 of 320 updates, then trained only the terminal task. On **fresh** length-5/6 paths, the patch-localization RLT rose from 191/768 to 768/768. All seven warm-up treatments reached the same ceiling, including both controls. These are structured graph results. They show the training pipeline can use a measured activation response and that local pretraining can teach the lookup. They leave the incremental value of teacher internals unresolved.

The [captured eight-way scores](../runs/matched-path-rlt-01/teacher/) are sufficient for offline distillation. The companion BPD report provides per-seed results, the failed preflights and the corrected two-swap audit. The recorded follow-up used the same eight seeds with a new, exposed panel. We did not use any sealed test, adapt FLAN-T5 or query a hosted model.

## What crosses the boundary

1. Each teacher question contains one permutation layer, presented as an eight-entry table, and the verified source at that depth. Entries are numbered 1–8 for single-token answers. The teacher never receives an answer or the downstream graph. Its access to the verified prefix makes this a local task.
2. The instrument runs the frozen 247,577,856-parameter FLAN-T5-base on the original row, an on-path swap and two off-path swaps. It then runs four copies of the original prompt. One is the identity control. Each other copy gets donor activations at the two edited value tokens after encoder block six. Rotation preserves each receiver's radius and matches the Euclidean displacement across all six token edits within a graph. The full 32,128-token identity readout must match within 0.0001. Radius and relative dose tolerances are 0.00001.
3. The saved measurements contain hashes, eight raw digit logits per condition, full-vocabulary top tokens, dose and delivery errors. No model weights or residual vectors are stored. The restricted probabilities below renormalize over the eight candidate tokens. One comparison uses separate input prompts and one uses internal patches on a common input.
4. Subtract the off-path response from the on-path response to form an eight-way probability difference. For each of the two changed rows, take that difference at its new destination minus the difference at its original destination. Assign the higher scoring row the read target, splitting ties. The student can instead match the probability difference directly. Both targets retain the teacher's errors. The edit locations alone narrow the choice to two, so the uniform two-row and shuffled-response controls are essential.
5. The join verifies checkpoint, tokenizer, capture, case, question, split, family uniqueness, shape, delivery and identity. The BPD fit independently replays localization from the stored probabilities. Only train emits a fit shard. The development reference is used after training for a cosine comparison. Existing InkyMini responses from BLC-07 are checked separately and used as shared anchors.

Every fit uses a tied soft-attention transition with three updates at each graph layer. RLT uses feedback weights 1/3, 1/2, 1. Direct uses 1, 1, 1. Damping uses 5/12, 5/12, 1. The reader learns the addressing rule and final projection. The task supplies the layer sequence, start and table values. No read target is injected at ordinary inference.

## Reproduce from the recorded teacher

The saved [inventory](../runs/matched-path-rlt-01/lock.json) pins all data, the three Distillfall modules and the BPD experiment source. The pilot used Python 3.12.14, NumPy 2.5.5 and CPU PyTorch 2.10.0. Use the companion BPD checkout with the matched-path study and the existing BLC-05 and BLC-07 directories. Run from Distillfall and set BPD to that checkout's absolute path. Use a new output folder. The inventory hash is an identity check, not an attestation of rights or an authorization to run arbitrary code.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BP="$BPD/mechinterp/bpd/experiments/matched_path_rlt01"
DATA="$PWD/local-path-study"
mkdir -p "$DATA"
cp -R runs/matched-path-rlt-01/teacher "$DATA/"
cp "$BP/../blc07/hosted_results/datagoblin-train.zip" "$DATA/blc07.zip"
python "$BP/path_gym.py" "$DATA/bank"
python -m gym.rlts --bpd "$BP" --data "$DATA" \
  --lock runs/matched-path-rlt-01/lock.json \
  --lock-sha 92a5856deea1c8878256d4006bf7f81661be2be1df27968e3e51130676c532cd \
  --out "$DATA/run" --workers 3
python "$BP/audit.py" "$DATA" "$DATA/run/predictions"
python "$BP/warmup.py" --bank "$DATA/bank" --anchors "$DATA/blc07.zip" \
  --stage "$DATA/run/staged/train" \
  --stage-sha 2e635de259a05915ac486e7df65a4f16c74b87491530408d20e0217f28980921 \
  --original "$DATA/run/distill" --out "$DATA/warm"
python -m unittest discover -s tests -v
```

The first pipeline writes all baseline and distilled checkpoints, per-step losses, teacher targets, per-seed decisions and matched effect summaries. The second run is an exploratory curriculum change with its own graph panels. Neither changes the exposure status of the original results. Do not commit the local output folder.

## Optional independent capture

Only explicit recapture requires Transformers 4.52.4, SentencePiece 0.2.1, the official [torchtext FLAN-T5-base generation weights](https://download.pytorch.org/models/text/t5.flan.base.generation.pt) and [tokenizer](https://download.pytorch.org/models/text/t5_tokenizer_base.model). Check the [torchtext release mapping](https://github.com/pytorch/text/blob/v0.18.0/torchtext/models/t5/bundler.py) and [FLAN-T5 model card](https://huggingface.co/google/flan-t5-base). The loader verifies both file hashes before mapping the gated feed-forward, attention and normalization weights strictly into the Hugging Face model. The assets remain local. Use fresh destinations and provide your own reviewed local model paths.

```bash
for role in calibration train same
do
  python -m gym.flan_path --bank "$DATA/bank/$role.json" --weights "$WEIGHTS" \
    --tokenizer "$TOKENIZER" --out "$FRESH/teacher/$role"
done
```

To create a new inventory, place the identical graph bank and BLC-07 archive alongside the new teacher directory and run `python -m gym.rlts --bpd "$BP" --data "$FRESH" --inventory --lock "$FRESH/new-lock.json"`. Inspect all source and input pins independently before passing the new hash to the runner. Treat differing logits as a new capture. This pilot establishes no native InkyMini activation access, internal circuit equivalence, transfer to arbitrary graphs, language understanding or confirmation claim.
