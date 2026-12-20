# Distillfall

Build a two-stage teacher pipeline: a strong teacher supplies verified examples to improve a smaller teacher, and that adapted teacher supplies new, independently verified traces for a tiny student. The first implementation is **offline curation only**. It does not call, train, or deploy any model.

## First runnable stage

Distillfall joins untrusted **route/abstain proposals** to a separately maintained, hash-pinned review and custody ledger. It blocks cross-split families, non-training roots, unapproved rights, mismatched evidence, claimed self-review and duplicated roots. Rejections log reason and row digest, not raw text. The operator must authenticate the reviewer and validate rights outside the proposer; a hash only pins bytes, and matching identities are only a consistency check.

Outputs use the same DataGoblin-compatible JSONL wire format and remain `training_ready: false`. The [DataGoblin integration draft](https://github.com/MoralityLabAI/DataGoblin/pull/375) can consume candidate rows through its existing `curate` recipe. This standalone repo owns the curation design going forward.

```bash
python -m distillfall \
  --review fixtures/review.synthetic.jsonl \
  --review-sha256 d39d6c7d8b1bc6072fbb086e7a25583723499c8b0ebed8cee1e3715529fe9ef1 \
  --candidates fixtures/candidates.synthetic.jsonl \
  --out /tmp/distillfall-demo
python -m unittest discover -s tests -v
```

Use a new output directory. The synthetic smoke should admit two rows (one route, one abstention), reject eight, and emit a manifest that pins inputs and outputs. It is not a claim about real routing or student uplift.

## The teacher cascade

Start with the [DataOgre adapter lane](docs/DATAOGRE_ADAPTER_LANE.md). See [the first controlled pilot](docs/TEACHER_CASCADE.md). Keep the large-teacher arm, adapted relay, and tiny-student test separate. Pocket Goblin can supply approved examples of selecting current evidence, ignoring stale evidence, and abstaining when receipts are missing. It does not become DataGoblin’s inference engine.

## Original project sketch

Incorporate a large teacher model to train adapters for a smaller teacher model to provide cont. post-post-training traces for a tiny model

<img width="551" height="509" alt="image" src="https://github.com/user-attachments/assets/38224aee-ddd2-4aa7-898c-aeb5bc640d8a" />

## Distilling graph interventions into small recurrent readers

The [matched-path pilot](docs/MATCHED_PATH_RLT.md) measures FLAN-T5-base on local BPD permutation lookups. It converts the effect of editing an internal state into a proposed read location for a tiny remaining-time looped Transformer. It compares that target with ordinary input edits, exact labels and shuffled measurements. The CPU pipeline replays from saved measurements without downloading teacher weights. This is a separate development experiment from the routing cascade.
