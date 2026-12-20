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

## Qualify a reader or decision policy

Run the [offline paired qualification utility](docs/QUALIFICATION.md) before
using a new teacher or reader. It freezes source and wording exclusions,
compares behavior and aligned nats, and checks supported answers separately
from justified refusals. Start with `python -m qualification_demo demo`.
The [DG-EVAL-07 replay](docs/qualification/dg07.json) records a real hold
on writer training. No evaluator starts a training job.

## The teacher cascade

Start with the [DataOgre adapter lane](docs/DATAOGRE_ADAPTER_LANE.md). See [the first controlled pilot](docs/TEACHER_CASCADE.md). Keep the large-teacher arm, adapted relay, and tiny-student test separate. Pocket Goblin can supply approved examples of selecting current evidence, ignoring stale evidence, and abstaining when receipts are missing. It does not become DataGoblin’s inference engine.

## Original project sketch

Incorporate a large teacher model to train adapters for a smaller teacher model to provide cont. post-post-training traces for a tiny model

<img width="551" height="509" alt="image" src="https://github.com/user-attachments/assets/38224aee-ddd2-4aa7-898c-aeb5bc640d8a" />
