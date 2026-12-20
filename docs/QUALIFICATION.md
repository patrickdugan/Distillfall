# Offline paired qualification

Use this tool to decide whether a new evidence policy warrants independent
review. It accepts any named retrieval routes and task families with a
shared question and four controls per case. Keep training examples, retired
sources and authoring templates out of confirmation. The tool uses the
existing [Distillfall decision scorer](../eval_decision.py). The general
CLI needs only Python 3.10+ and the standard library.

## Try the synthetic example

In Bash, from the repo root, use a new directory outside the checkout.

```bash
d="$(mktemp -d)/example"
python -m qualification_demo "$d"
inputs=(--plan "$d/plan.json" --excluded "$d/excluded.json" --panel "$d/panel.json")
python -m qualification freeze "${inputs[@]}" --out "$d/lock.json"
digest=$(python -c 'import qualification as q,sys; print(q.pin(q.read(sys.argv[1])))' "$d/lock.json")
args=("${inputs[@]}" --lock "$d/lock.json" --lock-sha256 "$digest" --run "$d/run.json")
python -m qualification score "${args[@]}" --out "$d/report.json"
python -m qualification verify "${args[@]}" --report "$d/report.json"
python -m unittest discover -s tests -p test_qualification.py
```

The [fixture generator](../qualification_demo.py) creates both labels and
predictions for 40 invented dispatch cases. It deliberately lowers aligned
loss from 1.0 to 0.5 nats per scored token while dropping four of 20
supported decisions per route. The result is **HOLD_WRITER**. A successful
command exit means the calculation succeeded. Read the decision in the
report. A bad lock, malformed data or an existing output fails the command.

## Run a real study

1. Develop and calibrate on training-only analogues. Register the
   hypothesis, model and tokenizer digests, grader, support rubric,
   exclusions, call and resource limits, and qualification thresholds.
   Freeze the candidate before reviewing the new sources or writing the
   confirmation templates. Use independent custodians where available.
2. Only a custodian prepares the held-out panel and support labels.
   Review ambiguous aliases and work attribution before inference. Keep
   the exact question and note visible to each system. Keep gold, support,
   condition, source metadata and proposed values away from generation.
   Record the lock digest printed by `freeze` in trusted storage before
   collecting any outputs. For a real run pass that recorded value to
   `score` and `verify`. The example calculates it locally for convenience.
3. Collect all outcomes exactly once under the registered budgets. Join
   them by root. Keep actual answers separate from the verifier experiment
   that proposes the same value on both sides. Record failed terminations.
   Preserve the run and its digest. Do not select cases by model outcomes
   or substitute cases for thin denominators.
4. Inspect all failed checks. Publish reviewed aggregates only. Retire
   sources and wording, including distractor families, before another
   proposal. Keep sealed evaluations outside the tool. A new grader or
   modified plan requires a separate lock and a fresh comparison.

## Private JSON contract

The example emits a full specimen of each file. Duplicate JSON keys,
unexpected fields and missing or extra roots are rejected. All pins are
lowercase SHA-256. `qualification.pin` hashes sorted compact JSON using
Python's default ASCII escaping. The printed lock digest is over the
canonical object. Keep the original digest independently of the run file.

| Input | Required information |
|---|---|
| plan | `systems` maps raw, prior and candidate to configuration digests. Include `protocol_sha256`, a list of `routes`, a `quotas` mapping from task to count, a Boolean `forced` and positive `max_calls`. Route and task labels appear in the report. Use public lowercase identifiers. |
| excluded | Nonempty lists of canonical `families`, normalized body digests in `bodies` and delexicalized `forms` covering training, calibration and past panels. |
| panel | Array of cases with unique `case_id`, canonical `family_id`, `body_sha256`, `task_family`, `position` (first or second in the positive), `question`, `question_form`, `split` equal to confirmation, and `arms`. |
| run | Object containing `lock_sha256`, the same `systems`, and `rows`. Each row has `root_id`, Boolean `stopped` for the shared or jointly terminated input, and a prediction for each system. When enabled, controls also have a `forced` object with prior and candidate predictions. |

The four control arms are `witness` (natural support), `positive`
(correct attribution), `swap` (same words with the wrong assignment)
and `other` (a different invalid role). Add one arm per route. Each
arm has a globally unique `root_id`, exact visible `input`, gold
`action` and `evidence_ids`. Add `form` for controls (null for the
natural witness), or ordered `retrieved` family IDs for routes. Supply
canonical family IDs and normalized body hashes consistently upstream.
Template normalization folds case, punctuation and whitespace, maps @
and ~ to entity and % to value, and preserves word order. Token counts
must agree across the two distinct swap notes. The custodian is responsible
for the semantics, actual source inventory and the accuracy of each form.

A decision is `{"action":"route","evidence_ids":["item"]}` or
`{"action":"abstain","evidence_ids":[]}`. Routing is correct only on
the exact evidence set. For short answers, map normalized answer strings
to opaque IDs. A wrong answer must remain a route. Positive and witness
share one proposal set. Forced outcomes may only preserve or refuse that
set. Empty route inputs have no forward pass, require abstention and
count separately. The optional `filter_only` flag prevents changing
the raw answer in generated predictions.

Supply optional `route_confidence` in [0,1] on both compared systems
for matched coverage. For paired loss provide summed `nll_nats`,
`target_tokens` and exact `target_token_ids` with an optional binary
`target_mask`, or their aligned `target_tokens_sha256` from
`eval_decision.target_alignment_sha256`. Equal supervised counts alone
are insufficient. Alignment must hold on every nonempty root of a route.
The denominator is total supervised tokens. Loss intervals resample
families and recompute the weighted ratio. Missing or inconsistent loss
is ineligible. Set `require_nats` to make alignment mandatory for review.
Loss improvement cannot make up for a missed behavior gate.

## Reading the report

The primary unit passes only if the positive and swap both pass.
Forced decisions are primary when enabled. Otherwise the generated pair
is primary. Each comparison reports transitions from prior to candidate
and, when available, raw to candidate. Positive deltas favor the candidate
on behavior. Lower nats favor the candidate. Policy success includes
refusals on unsupported notes. Task passes count correct evidence alone.
Watch coverage, selective accuracy, visible refusals, empty inputs,
retrieval hits and evidence support together.

Default gates mirror the film study. Pair success must reach 85% with
a gain of at least 10 percentage points and a positive lower paired bound.
Require 75% in each task and position. The natural and two negative
controls together must reach 85%. Forced controls require 90% each
and 95% for the witness. Generated controls require 90% each with an
80% Wilson floor, 95% retention of correct raw witnesses, 80% all four
and 95% full termination. Each route needs 20 supported and 10 unsupported
families, 80% supported accuracy within five points of raw or better
and 85% refusal without regression against raw. Change defaults only
through a preregistered `thresholds` subset of [DEFAULTS](../qualification.py).

The default 10,000 paired bootstrap draws resample whole families and
preserve within-family dependence. Set `draws` from 1,000 to 100,000.
Sensitivity intervals separately cluster questions, matched forms and
transitive retrieval overlaps. Wilson intervals describe marginal rates.
A single cluster gives no paired interval. Review cluster sizes before
interpreting the result. Thresholds are policy choices. A hash cannot
establish chronology, reviewer independence, the absence of semantic
leakage, or actual resource use. The input ceiling counts nonempty grid
cells. The execution system must enforce model-call and compute budgets.

Every outcome leaves `training_ready` false. Even unanimous gate success
can only yield READY_FOR_INDEPENDENT_REVIEW. No model, network service
or training job is launched.

## DataGoblin replay

The optional [DG-EVAL-07 adapter](../qualification_dg07.py) uses the
[pinned DataGoblin release](https://github.com/MoralityLabAI/DataGoblin/tree/97e9eedb2b168abdaee540dd5aefd9a071259049/training/posttraining/gyms/dg_eval07)
and its frozen string grader. It maps private predictions and references to
opaque decisions and compares against the published transition tables.
The [aggregate replay](qualification/dg07.json) matched 29 comparisons,
both route volumes, task and coverage counts and HOLD_WRITER. Matched
success moved from 10/80 to 40/80. This is a retrospective portability
check on the same data. It supplies no additional independent confirmation.
The standard-library sampler uses its own deterministic stream. Its
article interval is +27.50 to +48.75 points. The original registered
analysis remains primary at +27.50 to +47.50.

Custodians with the original files can set PYTHONPATH to the pinned
DataGoblin src directory, install NumPy, and run

```bash
python -m qualification_dg07 --private "$PRIVATE" --prior "$PRIOR" --out "$NEW"
```

The directory contains the frozen panel.json, answers.json, fit3/model.json,
bodies.json mapping target source IDs to normalized article body hashes
and excluded.json with sorted prior families, body digests and blocked
forms from the registered reserve and stimuli checks. The prior is the
DG-EVAL-06 model file. The adapter pins all six inputs and the reference
receipt. Only the aggregate is public.
