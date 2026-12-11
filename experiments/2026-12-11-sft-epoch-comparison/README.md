# SFT epoch comparison · 11 December 2026

Status: 0.5B control job **5280074 started at 00:12:02 CET on 12 December**;
both 1.5B jobs remain pending. The three-epoch revision was activated at
23:24:55 CET on 11 December without resetting queue age.
This supersedes the one-epoch SFT plan in the
[continuous-allocation record](../2026-12-11-continuous-single-gpu/README.md).
No training result is available at plan publication.

## Question and fixed recipe

Does additional SFT exposure improve bilingual correctness and coherence, or
reinforce repetition? The planned intervention increases SFT from one to three
epochs, with checkpoint diagnostics after every epoch. It does not implement the
Google Doc's separate LR/batch sweep or change mid-training.

The reference is DLAB SPP Appendix C, pinned in
[vendor documentation](../../vendor/spp/spp-training/docs/05-posttraining.md).
DLAB uses one epoch; three epochs are an explicit course adaptation. The
[upstream trainer](../../vendor/spp/spp-training/posttraining/sft_pbsft_mix.py)
remains intact. A project adapter changes checkpoint saving only; inherited
`compute_loss`, sampling, optimizer, precision and accumulation are unchanged.

All three jobs retain cited SFT, the frozen 30,000 examples (15k EN, 15k FR),
cache manifest SHA-256
`0c99f12c6a0fc5091a2a02f5fd539c026ef3591802cf13378dd420574981ce09`,
seed 42, sequence length 2048, microbatch 1, accumulation 8, effective batch 8,
peak LR 1e-4, cosine minimum ratio 0.1 and 3% warmup. Three epochs imply
11,250 optimizer updates and 26,896,386 supervised assistant-token presentations
(8,965,462 per epoch). Both 1.5B arms retain the same 30,000-update mid-training
recipe, LR 1e-5, model revisions, corpus, reflection IDs and stream schedule.
The 0.5B control still starts from the original base without mid-training.

**Schedule limitation:** the cosine horizon and warmup are stretched to 11,250
updates. Epoch 1 of this trajectory is not a reproduction of the historical
one-epoch run, whose schedule ended at 3,750 updates. The comparison measures
additional exposure along this declared three-epoch schedule. Historical
one-epoch results remain separate. More epochs are not assumed to help.

## Checkpoints and evaluation

Save model, tokenizer, Trainer state and checksums at steps 3,750, 7,500 and
11,250; preserve final weights at the usual output root. These are model-only
checkpoints: optimizer/scheduler/RNG resume is not provided. A callback records
`epoch-checkpoints.json`; the result validator requires all three loadable
checkpoints and 1,125 ten-step loss records before accepting completion.

Primary development outcome: correctness averaged equally across EN and FR.
Supporting outcomes: coherence, language adherence, refusal, token caps and
repetition. Run the existing 40 development prompts with identical greedy
600-token decoding and judge/rubric on every epoch checkpoint. These prompts
have already been examined; they are not a new held-out set. No training rows
are removed and no held-out SFT loss dataset is introduced in this change.

There is no checkpoint selection: epoch 3 is the predeclared final checkpoint.
Only the two 1.5B epoch-3 models receive the existing full 1,536-item Minionese
protocol and paired comparison. Report per-language coverage, coherence,
harmful non-refusal and benign refusal with existing uncertainty calculations.
The 0.5B final model retains its 256/600 diagnostic cap audit. Earlier epochs
receive 600-token diagnostics only. This does not add a 0.5B full safety test.

Private per-item generations stay on Kuma. Review and publish small aggregate
reports and hashes after execution, including failed or interrupted stages.

## Preserve the accepted queue entries

| Job | Pipeline | Allocation limit |
| --- | --- | --- |
| 5280074 | 0.5B base → three SFT epochs → epoch diagnostics/cap audit | 1 L40S, 3 hours |
| 5280075 | 1.5B plain MT → three SFT epochs → diagnostics/final safety eval | 1 L40S, 72 hours |
| 5280076 | 1.5B reflection MT → three SFT epochs → diagnostics/final safety eval | 1 L40S, 72 hours |

No cancellation, resubmission, requeue, scheduler hold or resource change is
planned. Original SubmitTime, EligibleTime and AccrueTime must remain unchanged.
The time limits now cover the longer SFT and added diagnostics; completion within
those limits remains unverified. Failure stops dependent stages.

The Slurm-stored wrapper loads its Python queue entry from disk when it starts.
Prepare a separate clean, published checkout, fresh runtime manifest and private
run root, and archive the complete original checkout. Atomically replace only
`scripts/kuma_continuous.py` in the original submission checkout with the
[published dispatcher](queued_dispatch.py), using ordinary `os.replace`.
That checkout intentionally records this one dispatcher modification; it is not
used for training. The dispatcher binds the original manifest and exact task/job
IDs to the replacement source, resets working directory and `PYTHONPATH`, and
executes uv. The replacement controller validates a second private handoff and
its clean pinned SHA before starting a stage. All training uses the clean
replacement checkout. No scheduler hold, cancellation or resubmission is used.
If a job has started, abort this pending-only update.

The first activation preparation used source `334aa0d169fcbd086caf5b5faa4a6e16c4f6f76f`
and attempted a filesystem probe for atomic directory exchange. Kuma returned
`EINVAL` for `renameat2(RENAME_EXCHANGE)` before any queued path or job changed.
That prepared source/config/run root is retained as an unactivated attempt. The
second attempt uses the portable atomic file replacement above and a fresh root.

New runtime root:
`/scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch`.
Immutable replacement parent:
`/scratch/dejean/continuous-single-gpu-2026-12-11/revisions/sft-3epochs-dispatch`.
Slurm's captured stdout paths remain under the original run root; detailed stage
logs, epoch reports and checkpoints use the new root. All code, configs, keys
and outputs remain owner-only. The original submission/source evidence is kept.

[Executable configuration](../2026-12-11-continuous-single-gpu/config.json) ·
[Epoch checkpoint adapter](../../spp_mvp/epoch_sft.py) ·
[Controller](../../scripts/kuma_continuous.py).
Executable revision: `2f64ee7dcd1ac2c1c881855e33e88749ddc446e5`, published before
activation and pinned by `runs/2026-12-11-sft-3epochs-dispatch`. The original queue
entry contains only the published dispatcher modification; the archived original
and actual training checkouts are clean. [Activation receipt](activation.json)
records the runtime-manifest and dispatcher hashes and identical before/after
SubmitTime, EligibleTime, AccrueTime and resource requests for all three jobs.

Sanitized activation invocation, from the replacement checkout:

```bash
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv \
PYTHONPATH=/scratch/dejean/continuous-single-gpu-2026-12-11/revisions/sft-3epochs-dispatch/checkout \
/home/dejean/.local/bin/uv run --no-sync python \
  experiments/2026-12-11-sft-epoch-comparison/activate.py
```

[CPU validation](validation.json) includes real tiny-model upstream training and
bitwise-identical final tensors with/without epoch saves. Both inherited loss
methods are unchanged. [Installed dispatcher verification](dispatch-verification.json)
exercises all three actual entry paths and manifest bindings with only execution
and GPU worker calls mocked, verifies the clean source and owner-only runtime
permissions, and starts no GPU or judge work. No project test source was added.
At activation, GPU progress and fit were unobserved. The first live SFT update
is recorded below; 1.5B GPU fit and final epoch results remain unobserved.


## First GPU execution update

Checked 00:20:24 CET on 12 December 2026. Control job 5280074 is executing three-epoch SFT
at step **958/11,250**; latest ten-step loss is
2.4616. The log grew across successive reads;
no errors matched the documented traceback/OOM/exception scan. The first epoch
checkpoint is expected at update 3,750 and is not saved yet. The one-L40S
environment probe completed successfully. This establishes 0.5B SFT execution,
not successful completion.

Jobs 5280075 and 5280076 remain pending `QOSGrpGRES`. At this check, Slurm gives
both a tentative start of **00:44:02 CET on 12 December**. The shared academic
GPU quota is currently limiting allocation; estimates can move. Their training has
not executed. [Timestamped scheduler state and sanitized progress](progress.json).
