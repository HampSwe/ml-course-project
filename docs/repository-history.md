# Repository consolidation · 11 December 2026

`main` combines completed experiment evidence, current execution tooling and the
latest safety-scoring data. `data/safety-scoring` is the neutral branch retained
for ongoing data work. Completed experiments belong under `experiments/`; branch
names are not the experiment record or a reliable description of scheduler state.

## Integrated work

The continuous single-GPU snapshot at `b820129` contains the corrected 0.5B
matched comparison and sampling/exposure checks, coherence diagnostics, completed
three-rate SFT sweep, both 256/600-token evaluation records, model-size proposals,
FSDP support, cancellations and current single-allocation pipelines. Intermediate
branches in that history have no unique commits relative to this snapshot.
The optimization proposal and its complete revert are both retained in history;
its rejected loss option and performance harness are absent from the final tree.

The independent safety-scoring snapshot at `b14ed69` adds Turkish scores and
classifier-selected English/French scores, unsafe IDs and LFS document texts.
Those additions do not replace the frozen corpus, reflection IDs or SFT cache
used by submitted training jobs.

The independent baseline launcher snapshot at `c0f5a3c` is also merged. Its useful
`MIDTRAIN_CHECKPOINT`, `EVAL_CONCURRENCY` and judge-output-budget options are
retained. The evaluator conflict is resolved using the newer retry, labels-only,
coverage and fingerprint checks. Judge thinking remains an explicit option;
the historical standalone evaluator passes the non-thinking flag. The default
judge output budget remains 128, and a changed value is recorded in reports.
Training loss, model precision, tokenization, masks and the frozen data are not
changed by this reconciliation.

## Current and historical execution routes

- **Submitted route:** `scripts/kuma-continuous.sbatch` and
  `scripts/kuma_continuous.py`, documented in the
  [continuous run record](../experiments/2026-12-11-continuous-single-gpu/README.md).
  It keeps one GPU through dependent stages. The `kuma-matched.sh` worker stages
  are still used internally; its separate-allocation `submit` mode is historical.
- **Completed studies:** the matched 0.5B pair, coherence checks, LR sweep and
  600-token reevaluation remain reproducible from their pinned revisions and
  published manifests/metrics. Their results are retained rather than discarded.
- **Superseded proposals:** four-/two-GPU model-size chains, memory gates and
  separately queued single-GPU stages are archived with their cancellation IDs.
  Their launchers are reference/reproduction tools, not the current default.
- **Sharing:** the legacy artifact publisher makes artifacts publicly readable.
  Code/docs and active execution roots remain private. It is not a training stage.

The live cluster checkout stays pinned at
`f7d79e008f0e26832b604f01a96f8186deb9247f`, tagged
`runs/2026-12-11-continuous-single-gpu`. Advancing `main`, renaming branches or
deleting merged branch names does not change that checkout or resubmit jobs.
Use a new output root and a newly pinned manifest for subsequent runs.

## Branch cleanup and archives

Retired branch tips are preserved by lightweight tags under
`archive/2026-12-11/`, using neutral names such as `matched-reflections-seed42`,
`eval-600`, `continuous-single-gpu` and `safety-scoring`. The archive manifest
records their full commit IDs. Historical experiment records
retain their original source names and revisions; shared history is not rewritten.

Only branches whose exact audited tips are integrated and archived are removed.
Verify remote commit IDs before deletion so concurrent work is not discarded.
The scoring branch is renamed to `data/safety-scoring` and advanced to the
consolidated `main` snapshot, keeping its prior work reachable.

## Validation and project test removal

Before removing project tests at the user's request, local validation completed
with **61 checks and two subtests passing**. This included the evaluator conflict
resolution and both default/custom judge budgets. The 12 project test source files
were then removed from the current tree; new test changes were not committed.
Historical revisions still retain the validation used for those experiments.

Current checks use compilation, shell syntax, focused local validation, unchanged
training/input hashes and LFS object/content verification. Commands, outcomes and
the archive mapping are recorded in the
[consolidation manifest](maintenance/2026-12-11-consolidation.json). No GPU training
or evaluation was launched or changed during this repository maintenance.
