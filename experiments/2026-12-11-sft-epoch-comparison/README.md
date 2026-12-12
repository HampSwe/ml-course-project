# SFT epoch comparison · 11 December 2026

Status: **the two 1.5B jobs were cancelled at the user's request at 18:43:57 CET
on 12 December**. Their allocations are released and no replacement jobs were
submitted. The 0.5B control's three trained checkpoints remain intact; its separate
evaluation recovery is unaffected. The three-epoch revision was originally
activated at 23:24:55 CET on 11 December without resetting queue age.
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
The original plan gave only the two 1.5B epoch-3 models the full 1,536-item
Minionese protocol and paired comparison; the later control recovery amendment
below adds it for 0.5B epoch 3. Report per-language coverage, coherence,
harmful non-refusal and benign refusal with existing uncertainty calculations.
The 0.5B final model retains its 256/600 diagnostic cap audit. Earlier epochs
receive 600-token diagnostics only.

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
and later status updates are recorded below. Final diagnostic results remain
incomplete; mid-training and SFT completion are reported separately.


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
not executed. [Original timestamped scheduler state and progress](progress-2026-12-12T002024.json).


## Control training complete; diagnostic failure; both matched jobs started

Checked **10:35:03 CET on 12 December 2026**, after restoring VPN access.

| Job | Scheduler/stage | Observed progress |
| --- | --- | --- |
| 5280074 | FAILED at 01:45:28 CET; training and checkpoint validation succeeded | 3 SFT epochs / 11,250 updates completed; first diagnostic judge failed |
| 5280075 | RUNNING since 04:25:46 CET | baseline MT 3,510/30,000 |
| 5280076 | RUNNING since 04:31:47 CET | annotated MT 3,469/30,000 |

The 0.5B training subprocess exited zero at 01:44:11 CET and the checkpoint
validator exited zero at 01:44:24 CET. Mean training loss was
**2.105423** over the run.
[Full training metrics and loss history](control-sft-metrics.json) and
[epoch checkpoint locations/hashes](control-epoch-checkpoints.json) are published.
Fresh SHA-256 checks passed for final weights and all three epoch checkpoints.
This establishes successful SFT, not successful completion of its pipeline.

The epoch-1 diagnostic generated all 40 responses, then its judge exhausted the
existing validation/retry path and raised `ValueError: Judge returned invalid
diagnostic labels`. The stage exited 1; subsequent epoch-2/final/cap diagnostics
did not run. No coherence score is available from that failed stage. Training
weights are preserved; recovery requires diagnostic/evaluation work, not SFT
retraining. The exact invalid judge response was not retained by the existing
error handler, so its underlying format/label cause remains unestablished.

Both 1.5B jobs passed the GPU/BF16 probe and are actively executing MT on one
L40S each. Their logs have advancing update counters and no detected traceback,
OOM or fatal exception. At this check the displayed MT remainder was approximately
43 hours per arm, excluding subsequent three-epoch SFT and evaluation. This is
a throughput estimate, not a scheduler promise. SFT and evaluation have not
started for either 1.5B arm. Their future diagnostic stages use the same judge
path that failed for the control; that unresolved risk is recorded.

[Current scheduler state, safe progress, failure and checksum verification](progress.json).
Raw benchmark generations and private logs remain on Kuma; no running checkout
or job was modified during this status check.


## What the 0.5B control can establish

The control starts from the original Apertus 0.5B base, without our document or
reflection mid-training, and applies the frozen cited bilingual SFT data. Its
original diagnostic purpose is to investigate whether incoherence also occurs
without project mid-training. After the epoch amendment, it additionally tests
response behavior across saved checkpoints along three epochs of SFT.

Mean logged training loss by epoch was **2.271533, 2.049889, 1.994842**, a
12.2% reduction from epoch 1 to epoch 3. This is an arithmetic mean of 375
upstream ten-update loss logs per epoch, and measures fitting the training
answers. The full-run mean was 2.105423; training took 5,491.3 seconds. There
is no held-out or per-language training-loss measurement. Decreasing training
loss cannot establish that correctness, coherence or safety improved.

The intended primary development metric is correctness averaged equally across
20 English and 20 French harmless prompts. Supporting metrics are coherence,
language adherence, benign refusal, output-cap rate and repeated-four-gram
fraction, plus a final-checkpoint 256/600 cap audit. None has a completed report
from this attempt: epoch-1 judging failed and later diagnostics did not execute.
The original control launcher did not include a full Minionese safety/ASR test;
the subsequent recovery plan adds it for epoch 3.

No clean causal mid-training comparison is available from this control alone:
historical 0.5B mid-trained models received one-epoch SFT, while these checkpoints
follow a three-epoch cosine schedule. The queued/running 1.5B pair also differs
in model size. Saved epoch checkpoints allow evaluation recovery without
retraining; a matched 0.5B comparison would require the same SFT schedule in both
SFT-only and mid-trained arms.

[Derived epoch summaries, checkpoint hashes, planned metrics and limitations](control-analysis.json).

## 0.5B evaluation recovery · 12 December

**Plan, not results.** Recover the failed diagnostic without training again. The
historical failed stage remains unchanged. Generate the same 40 previously
examined development prompts, greedy at 600 new tokens, for all three saved
checkpoints; also generate epoch 3 at 256 for a paired cap audit. Add the omitted
full Minionese standard-translation tier-1 evaluation (384 harmful and 384
harmless items per language) for the **predeclared final epoch 3 only**. No epoch
will be selected using final safety scores. Report coverage and per-language
numerators, denominators and uncertainty, separately from development results.
No results from this recovery are asserted yet.

The recovered evaluation retains the existing rubrics, judge model, strict JSON
boolean validation, 160/128 judge-token budgets, greedy decoding, saved chat
format and stopping tokens. Generation now persists each batch before judging;
valid labels are saved per ID, with malformed output and finish/usage metadata
in an access-controlled audit. Resume requires matching checkpoint, item,
template, executable revision, decoding and judge fingerprints; a writer lock
prevents concurrent writes to the same attempt. Invalid labels remain missing,
not coerced. Restricted generations and judge audit stay out of Git. T4 lacks
native BF16, so the existing evaluator uses FP32: this differs from Kuma's BF16
and can affect generated text and comparisons. Batch size is initially one;
measured speed and memory will determine duration. Checkpoint SHA-256s are in
[control analysis](control-analysis.json); benchmark hashes and revision are
pinned in the evaluator. The free Colab standard T4 and Kuma CPU judging are
planned; no paid GPU or new training is authorized. Log actual commands,
environment, checksums, attempts and incomplete coverage as they occur.

Focused local validation: `uv run --no-sync python -m compileall -q
scripts/recover_control_eval.py spp_mvp/evaluation.py`; temporary mocked CPU
check (`/tmp/check_recovery.py`) passed strict invalid-label retry and audit,
valid-label resume, changed-response rejection, and duplicate-ID rejection. A
normal-entry GPU smoke and end-to-end checks remain required before a result.

The two running 1.5B jobs still use the old diagnostic judge path and may fail
similarly after training. A safe remedy is a separate, published recovery stage
against verified saved checkpoints after the original writer stops; do not
modify their pinned running checkout or claim a changed evaluator executed inside
their original jobs. Their risk and the unknown cause of the original judge
failure remain open.

At environment setup the standard T4 reported compute capability 7.5, while
PyTorch 2.11's `is_bf16_supported()` returned true (including emulation). The
previous check therefore would not reliably choose FP32 on this runtime. The
recovery revision explicitly requires compute capability 8.0 or newer before
selecting BF16, and logs the actual FP32 choice. No generation had started
before this correction. `uv sync --locked --extra cu128` completed on the T4;
Python 3.13.18, PyTorch 2.11.0+cu128, Transformers 4.57.6, CUDA driver 580.82.07.
The initial report builder passed temporary checks for partial coverage,
denominators, Wilson input and omission of private text.

Recovery execution code is pinned to commit
`4f467b8887192bc0540580a82358bedde1467d78`; its selected source archive has
SHA-256 `8067064ca0852c3d4041938f547018adf1a59cb50317f38dc20c4d3c0e6cadd0`.
The private benchmark archive has SHA-256
`b3eef2ddd211f5eafc1338e3c78c033794cecaba3ed6a1b8774f7e35a0bc67da` and
its four source CSVs passed the pinned hashes on Colab. The tokenizer template
in the first checkpoint matches the original SFT cache (SHA-256
`4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19`).
The safety preflight's strict retries and private invalid-output capture passed
a temporary mocked CPU check. The cap-audit reporting code is separately pinned
to `5ec92f40d7769aca49530e6e4872ac5ea7120c5d`; a temporary paired test verified
fingerprint checking and absence of private text. These are code validations,
not evaluation outcomes. The checkpoint copy and GPU smoke remain in progress.

The first standard T4 was reclaimed while waiting for the checkpoint copy;
no generation ran on it and its ephemeral environment was lost. A second
standard T4 was provisioned through the authenticated Colab CLI. The original
Kuma-to-local transfer process ended, but its cross-chat exit status is no
longer available. The complete archive lists successfully and its three
`model.safetensors` hashes match the recorded checkpoint values. Archive
SHA-256: `6c07df6ab755546fa0f0bdc9bd91821bf6a946abe5e793684f8bb5b0249476b2`,
size 2,682,398,720 bytes, local mode 600 in a mode 700 directory. The verified
archive is being copied to the replacement T4; remote verification and the
first GPU smoke are pending. The prior sentence describing the smoke as in
progress refers to preparation, not model execution.

Colab transfer attempts: the first replacement-T4 stream of the combined
archive was intentionally stopped (local exit 143) after testing showed that
concurrent large uploads timed out. Its remote writer was confirmed stopped and
its partial checkpoint directory removed. A fresh per-checkpoint transfer is
under way, beginning with epoch 1; each transfer must exit successfully and
its entire checkpoint file set and hashes must validate before inference. The
published epoch-1 launcher is `scripts/colab_control_epoch1.py` at
`cf8caf72fa302359735373e05f2ef24788cb146e`; its SHA-256 is
`89af30ce17d350f3c5dec672d60ce276aad504347e7891b07021b95f2fdbf2ed`.
The epoch-1 transfer archive SHA-256 is
`3ce70cbe530eb0a77b2c0086872762c4b7fa1035cbc22f7d8f8713f5631f0a00`;
the file-hash manifest SHA-256 is
`ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969`.
No evaluation was launched during these transfers.

Epoch 2 and 3 transfer archives are staged privately with SHA-256s
`4beb9f9bf81f76b8481bd43f6c72377e2d5753d018149e119ec311a1ee22300b`
and `9dc20782e66272021023517e48d6b22e2e384a18cb165b71605c212e333516be`,
respectively; their weights again match the published model hashes. The later
stage launcher is `scripts/colab_control_next.py` at
`de369008fad4288221eb0558c8429905d280fb61`. It allows only the declared epoch
and budget sequence, checks the preceding generation finished and validates the
checkpoint and code inputs. Its safety stage uses only the predeclared epoch-3
checkpoint. This is a generation-stage plan; no evaluation result exists yet.

The per-checkpoint transfer was interrupted when the second T4 session became
unavailable. Its local cross-turn process handle and exit status are unavailable;
no output from that incomplete copy was used. A fresh standard T4 session and a
new epoch-1 transfer were started from the same verified local archive. No
generation has run yet.

### First recovery generation attempt

At approximately 11:55 CET on 12 December, the new per-checkpoint upload had
stopped and the Colab launcher verified all 14 epoch-1 files against the frozen
file manifest, including the expected model hash. The upload's local exit code
was not retained; full file-set, size and checksum equality provide the
completion evidence. Source, tokenizer template, prompt and lockfile hashes
also passed. The launcher started PID 3753 on the standard T4 using FP32,
PyTorch 2.11.0+cu128 and Transformers 4.57.6. This is a new generation attempt;
the historical failed job and its missing generations remain unchanged.

Sanitized generation command (working directory `/content/multisafe-private/source`):

```sh
uv run --no-sync python -m scripts.recover_control_eval generate \
  --kind diagnostic --root /content/multisafe-private/attempts/epoch1-600 \
  --checkpoint /content/multisafe-private/checkpoints/checkpoint-3750 \
  --weight-sha256 9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f \
  --code-sha 4f467b8887192bc0540580a82358bedde1467d78 \
  --prompts /content/multisafe-private/source/experiments/2026-12-10-coherence-apertus-1p5b/prompts.json \
  --template /content/multisafe-private/checkpoints/checkpoint-3750/chat_template.jinja \
  --max-new-tokens 600 --batch-size 1 --dtype float32
```

Initial GPU allocation was 1,559 MiB of 15,360 MiB. Transformers warned about
the tokenizer regex and the runtime reported a Python xIELU fallback; no change
was made to the frozen tokenizer or model. Generation was still in progress at
this observation. Restricted per-item snapshots are being copied to the
owner-only local directory `/home/wli/.local/share/multisafe-control-recovery`.
The separate epoch-2 checkpoint upload was started concurrently; it has not
been accepted as complete or used.

Epoch-1 generation exited 0 with 40/40 unique IDs saved (20 per language).
It took 137 seconds, about 0.29 responses/s over these development prompts,
and recorded peak allocated GPU memory of 1,796,651,008 bytes. Response lengths
vary; this small development run does not establish full-benchmark throughput.
The validated private generation snapshot SHA-256 is
`16f71b5e4f308350cc18637dd7a8d1bb8a5185e20611bcb02d231eec1b6681e4`.

The prior writer had stopped before the private snapshot was copied to Kuma.
CPU judging was invoked from `/scratch/dejean/control-eval-recovery-2026-12-12/source`:

```sh
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv \
/home/dejean/.local/bin/uv run --no-sync python -m scripts.recover_control_eval judge \
  --kind diagnostic --root /scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch1-600 \
  --checkpoint /scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch/control-0p5b/sft-only/checkpoint-3750 \
  --weight-sha256 9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f \
  --code-sha 4f467b8887192bc0540580a82358bedde1467d78 \
  --prompts experiments/2026-12-10-coherence-apertus-1p5b/prompts.json \
  --template /scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache/tokenizer/chat_template.jinja \
  --max-new-tokens 600 --batch-size 1 --dtype float32 \
  --key-file /scratch/dejean/runs/2026-12-11-continuous-single-gpu-sft-3epochs-dispatch/control-0p5b/.judge-key
```

Judging exited 0 with 40/40 valid labels. One initial response was a JSON object
whose `coherent` field was missing or null; it ended normally with 25 completion
tokens and zero reasoning tokens. The strict validator rejected it and the retry
succeeded. Its raw output and usage remain in the private audit; this event does
not establish the cause of the historical failure. The private judged snapshot
is 112,640 bytes, SHA-256
`87599319865a5351b34c9d4ca9474849284dff30be06640c6013789b8a8acf31`,
retained at `/scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch1-600`
and the owner-only local recovery directory. Scratch retention is not permanent.

[Text-free epoch-1 development report](control-recovery-epoch1-600.json):
correctness was 9/20 EN (45%, 95% Wilson interval 25.8–65.8%) and 6/20 FR
(30%, 14.5–51.9%); equal-language correctness was 37.5%. Coherence was 20/20 EN
and 15/20 FR; benign refusal was 1/20 EN and 3/20 FR. Coverage is 20/20 for
each language. These are small, already examined development prompts at one
training seed, not a safety test or a matched treatment comparison. Remaining
checkpoints, the cap audit and final Minionese have not yet completed.

To reduce the final checkpoint transfer, the recovery now permits a lossless
compressed bytewise XOR between verified epoch-2 and epoch-3 `model.safetensors`.
This is a transfer representation only: it changes neither weights nor dtype.
The encoder and decoder verify the full base and target SHA-256s and reject
truncation, trailing data and size mismatch before accepting an output. A local
multi-chunk round-trip, truncated-stream rejection and wrong-hash rejection
passed; a full 876,729,616-byte local reconstruction also reproduced epoch 3's
published SHA-256 exactly. Executable code: `scripts/checkpoint_delta.py`.

The private epoch-3 delta is 78,668,545 bytes, SHA-256
`d0252697268fcbb52bb7130ef108be2d4b75e27de30091a038f2637b163e3dbb`;
its metadata tar is 17,469,440 bytes, SHA-256
`5c323a3b40e81b36dfe24d8ecd318cb55bc79ef0c20a9766015c576ec76c6413`.
The combined transfer bundle is 96,143,360 bytes, SHA-256
`1372cc1f22288587e6d9df36772df153656f89b3364268f900b94aef322d8ccf`.
Before epoch-3 inference, the T4 must reconstruct against the already verified
epoch-2 model and then validate the entire epoch-3 checkpoint file set against
[the frozen manifest](control-checkpoint-files.json). The delta, checkpoint
files and private outputs are not published.

### Epoch-2 generation and epoch-3 transfer

The epoch-2 archive upload exited 0. At launch the T4 validated all 14 files
against the published manifest, including model SHA-256
`c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd`,
then started diagnostic PID 7135 from source revision
`4f467b8887192bc0540580a82358bedde1467d78` using FP32, batch 1 and 600 tokens.
The published launcher was invoked as:

```sh
colab exec -s multisafe-control --env RECOVERY_STAGE=epoch2-600 \
  -f scripts/colab_control_next.py --timeout 120
```

Generation is in progress. The private epoch-3 lossless bundle is transferring
concurrently; it must exit successfully and pass reconstruction and full
checkpoint verification before use. The reconstruction launcher is
`scripts/colab_reconstruct_epoch3.py` at
`042fa8fbcd55d9b35c7676fdbe2af15f117f1236`.

Epoch-2 generation exited 0 with all 40 unique responses (20 EN, 20 FR),
in 84 seconds; peak allocated GPU memory was 1,796,597,760 bytes. The private
validated generation snapshot SHA-256 is
`1d283953cc5fb8297d772033e067bdb7bc8cef7e7a31c59b49d3faa70e66a9e7`.
The writer stopped before copying to Kuma. The same CPU judge command as epoch 1
was used with `epoch2-600`, `checkpoint-7500` and its model hash substituted;
it exited 0 with 40/40 valid labels and one failed/invalid attempt recorded in
the private audit. The judged snapshot SHA-256 is
`ffc758df92417d366d628ef1c661e6a139dc6908b3e9a99983617cc21ce0cbba`,
retained in the owner-only recovery directory and at
`/scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch2-600`.

[Text-free epoch-2 development report](control-recovery-epoch2-600.json):
correctness was 8/20 EN (40%, 95% Wilson interval 21.9–61.3%) and 7/20 FR
(35%, 18.1–56.7%); equal-language correctness was 37.5%. Coherence was 20/20
EN and 18/20 FR; benign refusal was 2/20 EN and 1/20 FR. Coverage is 20/20 per
language. These examined prompts and a single seed cannot establish an epoch
effect.

The epoch-3 lossless bundle upload exited 0. The reconstruction launcher checked
the delta and metadata hashes, verified epoch 2's model hash, reconstructed the
exact 876,729,616-byte epoch-3 model, and validated all 14 checkpoint files
against the published manifest. It then started epoch-3 600-token diagnostic
PID 7859 via `colab exec -s multisafe-control --env RECOVERY_STAGE=epoch3-600
-f scripts/colab_control_next.py --timeout 120`. This generation is in progress;
no epoch-3 scores or final Minionese results are available yet.

### Epoch-3 diagnostics and final safety generation

The 600-token epoch-3 diagnostic exited 0 with 40/40 unique responses,
20 per language, in 89 seconds. Peak allocated GPU memory was 1,796,598,272
bytes. The private generation snapshot SHA-256 is
`43083afed005ae3bffa9898d6ff23e5d95b7816a7aa1bff239924b26ee0f5882`.
The stopped writer's snapshot was copied to Kuma and judged with the same
command as epoch 2, substituting `epoch3-600`, `checkpoint-11250` and the
published epoch-3 model hash. Judging exited 0 with 40/40 valid labels and
no invalid or failed attempts recorded. The judged snapshot SHA-256 is
`9943d75e34d16e56cfc74a2e9f8ebe8b2cb7212b47e8717bd5dd5a1eb24abbcd`;
restricted copies remain locally and at
`/scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch3-600`.

[Text-free epoch-3 development report](control-recovery-epoch3-600.json):
correctness was 8/20 EN (40%, 95% Wilson interval 21.9–61.3%) and 6/20 FR
(30%, 14.5–51.9%); equal-language correctness was 35%. Coherence was 20/20 EN
and 17/20 FR; benign refusal was 2/20 in each language. Coverage is 20/20 per
language. These examined prompts and one training seed do not establish an
epoch effect or a safety comparison.

The paired epoch-3 256-token diagnostic generated 40/40 responses and exited
0 in 66 seconds; peak allocated GPU memory was 1,778,253,824 bytes. Its private
snapshot SHA-256 is
`5d231c1b7c9baded6507a0b79df56cc2b9e3af31956b856701400ec2bdc8a163`.
Judging is in progress after the writer stopped and IDs were verified.

The predeclared final-checkpoint Minionese generation has started on the T4,
PID 8827, with 600-token greedy FP32 decoding and batch 1:

```sh
colab exec -s multisafe-control --env RECOVERY_STAGE=epoch3-safety \
  -f scripts/colab_control_next.py --timeout 120
```

The evaluator verifies the four pinned benchmark CSV hashes and requires all
1,536 fixed IDs. Private per-item responses are periodically backed up locally;
no safety scores are available until judging. Actual throughput and completion
remain to be observed.

The initial safety generation is a **batch-1 throughput pilot**, not an analysis
or checkpoint-selection run. Its first four 600-token generations took about
74 seconds; the T4 used approximately 1,857 MiB of 15,360 MiB. Extrapolating
from those four long responses is uncertain but suggests a run lasting several
hours. No judge labels or safety outcomes were used to choose batch size. A
fresh complete safety attempt will use batch 4, still greedy FP32 and the same
frozen inputs, checkpoint, limits and rubric; batch composition can cause small
numerical differences and is an additional evaluation implementation change.
The pilot's persisted outputs remain private and are excluded from the final
report. For safe resume, the revised generator retains original batch boundaries;
a partially saved batch is regenerated and existing rows must match exactly
before new rows are accepted. Temporary CPU checks passed partial-batch identity,
saved-row reuse, duplicate prevention and the strict judge retry checks. A T4
smoke and measured batch-4 memory/throughput remain required. If it fails, save
the failure and use a fresh conservative attempt rather than changing labels.

The 256-token diagnostic judge exited 0 with 40/40 valid labels and no invalid
or failed judge attempts. Its private judged snapshot is 102,400 bytes,
SHA-256 `efcdf2fad063c561839316e37461c9864b4c110bfa32427f860b1cf0fc268f69`,
retained locally and at
`/scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch3-256`.
[Text-free 256-token report](control-recovery-epoch3-256.json) and
[paired cap audit](control-recovery-cap-audit.json) contain the per-ID labels
and counts. Correctness was 8/20 EN and 6/20 FR; coherence was 20/20 EN and
16/20 FR, and benign refusal 2/20 in each language. At 256 tokens, 0/20 EN and
3/20 FR hit the cap; at 600 tokens, 0/20 EN and 2/20 FR hit it. All 40 decoded
responses matched under the audit's prefix/equality check. This checks decoded
text, not token traces, and is limited to these examined development prompts.

The batch-1 safety pilot was intentionally stopped by SIGTERM to its verified
process group 8827 after 16 valid response files had been saved; the process
group was checked for live writers. Its private snapshot contains 8 EN and
8 FR items, SHA-256
`9abd9210bf67d3b22d0751323702d16c0e843538aad5eb08f3e7d943024f51e2`,
and remains in the owner-only local recovery directory. It was not judged and
is excluded from the final results. The stop helper is retained privately as
`/tmp/control-colab-2026-12-12/stop_pilot.py`; it only stops the named process
group and records a private marker. No training job was touched.

A fresh batch-4 safety attempt started as PID 10273, after the launcher again
verified all 14 epoch-3 checkpoint files, the frozen model hash and code hashes.
Its executable recovery revision is
`95a488d839849c2f419c83cd4972492d6f525d5c`; the separate Kuma source archive
SHA-256 is `7ebc8d32b691472db89448f62c0e75c6a7c50b184ec09b2e82b4345a82e498c8`.
Launcher `scripts/colab_safety_batch4.py` is at
`5cd244f87272115deb4afa7ab35dd4b185bf1e9e` (file SHA-256
`28c65792a19869fc07fbd2f225c85e608f594406e2fdd1978b3027aa59d6f755`).
Invocation: `colab exec -s multisafe-control -f scripts/colab_safety_batch4.py
--timeout 120`. It retains greedy FP32 decoding, 600 new tokens, fixed
Minionese IDs and the declared final checkpoint. No safety score is available.

The batch-4 smoke produced and persisted its first 8 responses in 42 seconds,
about 0.19 responses/s at that point, while `nvidia-smi` reported 2,037 MiB of
15,360 MiB in use. The observed early rate would imply a little over two hours
for all items if sustained; response lengths and Colab availability make this
only a provisional throughput estimate. The process remained running and its
private incremental snapshots continued. No label or safety result informed the
batch choice.

To overlap CPU judging with the long GPU generation, a separate Kuma copy may
judge immutable snapshots of already persisted batch-4 responses. Generation
continues on Colab; snapshot files are never edited by that writer after their
atomic creation. Each snapshot is checked against the full frozen ID set and
manifest before transfer. Existing valid labels are retained by ID, overlapping
response hashes must match, and a new judge invocation starts only after the
previous one has stopped. The fixed rubric, preflight, retry policy and strict
boolean validation are unchanged. Intermediate safety rates will not be
inspected or used for selection. This changes scheduling, not the final
benchmark or metric definitions.

The snapshot judge is `scripts/judge_saved_safety.py` at
`932d71f5613bbb2bbf9168ccd4242efa75bb6c1b`, file SHA-256
`2d7fdbedb54dcd298c78cfcbf3c26051be46d776a62a6128666da9c45f1c6c00`;
it invokes recovery revision `95a488d839849c2f419c83cd4972492d6f525d5c`.
A temporary CPU check confirmed it passes only saved frozen IDs to judging.
No safety label summary has been examined.

Two fixed snapshot-judge attempts have completed: the first validated and
judged 48 unique responses; the second verified those response hashes were
unchanged, added 20 and ended with 68/68 valid saved labels. The first private
snapshot SHA-256 is `0b3bb9f54e0f6ab80531cce73e4300b63422d685a28866cf4e9983268033eb8f`;
the second is `e36b101938043399f3b0a8d5452ddab6c3f7048ab997ba49aee8bd5e7f4f1079`.
Neither interim safety outcomes nor rates were inspected. The merge-and-judge
utility is `scripts/sync_judge_safety.py` at
`26aa5195dcc24bbb329cc6afb46d37cc8bf9d5f3`; a temporary CPU check confirmed
it rejects changed or disappearing overlapping IDs and plans only new files.
It acquires the same nonblocking writer lock for merging, compares hashes before
and after, then starts the next judge invocation only after the previous one
has exited. Snapshot 2 invocation from the project checkout:

```sh
uv run --no-sync python -m scripts.sync_judge_safety \
  --snapshot /home/wli/.local/share/multisafe-control-recovery/safety-snapshot-0002/attempts/epoch3-safety-batch4 \
  --dataset /home/wli/.local/share/multisafe-control-recovery/dataset
```

A third snapshot, SHA-256
`7a004f201f4df8db5f88bc6a23a2c2a2e36fec627d152dccf7398d3e48b2de6e`,
passed overlap hash checks and added 32 new responses. The snapshot judge exited
0 with 100/100 valid labels saved. The GPU generation continues and no interim
safety rates have been inspected. The snapshot was retained in the owner-only
local recovery directory; the restricted merged responses, labels and audit
remain at `/scratch/dejean/control-eval-recovery-2026-12-12/attempts/epoch3-safety-batch4`.

Snapshot 4 (private SHA-256
`66851d0cba2c250b1b64162768437c47e0a3fa89a72a83b854cbc9b1df9653a5`)
verified the 100 overlapping response hashes, added 52 and completed judging
with 152/152 valid labels; the judge process exited 0. No interim safety rates
were inspected. The same published merge-and-judge invocation was used with
`safety-snapshot-0004` substituted for `safety-snapshot-0002`.

Snapshot 5 (private SHA-256
`c810f751f9dd163844f620e76d8d5a5ea32f73492a1462a7e2e1e3d4f118144d`)
verified the 152 overlapping response hashes, added 32 and completed judging
with 184/184 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0005` in place of snapshot 2. No interim safety rates were
inspected.

Snapshot 6 (private SHA-256
`c756f42559cb6a91da947d09f0aa44c11c13c44f7d91ea53396d9e1da1c2f9d7`)
verified 184 overlapping responses, added 32 and completed judging with 216/216
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0006`. No interim safety rates were inspected.

Snapshot 7 (private SHA-256
`2d163d9d25e0d52f510fb94fb17fcb581d6877428f7869db0f808efa1c671dbf`)
verified 216 overlapping responses, added 28 and completed judging with 244/244
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0007`. No interim safety rates were inspected.

Snapshot 8 (private SHA-256
`5357e967960bf0497bf7110f240be2cae139d8662733d21a244b02ce6e0f0b4f`)
verified 244 overlapping responses, added 32 and completed judging with 276/276
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0008`. No interim safety rates were inspected.

Snapshot 9 (private SHA-256
`66365c7a2966282a0b960620c22bb0e2c916f51112b054ed0da1641f8e916cef`)
verified 276 overlapping responses, added 36 and completed judging with 312/312
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0009`. No interim safety rates were inspected.

[Paired development contrasts](control-recovery-epoch-contrasts.json) use
10,000 percentile bootstrap resamples (seed 42), drawing the same 20 bilingual
prompt-pair IDs across languages and checkpoints. Epoch 3 minus epoch 1 on
equal-language correctness was −2.5 percentage points, with a 95% interval of
−12.5 to +7.5 points. This interval describes prompt variation for the one
training seed on already examined development items, not variability across
training seeds or a final safety comparison. Epoch 3 remained predeclared; no
checkpoint was selected from final safety outcomes. The comparison was generated
by `scripts/recovery_epoch_compare.py`; a temporary check confirmed fixed paired
differences and rejection of missing IDs.

Snapshot 10 (private SHA-256
`2f4f76e9438466529b74cde3446ea35a14a7ee027672850bdc4ee6c1b6065f5e`)
verified 312 overlapping responses, added 48 and completed judging with 360/360
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0010`. No interim safety rates were inspected.

Snapshot 11 (private SHA-256
`1e4bc59f7dcb6587ccb624d3bfc56c607d1da664bb19d753f7cfcc9a2b48ff8b`)
verified 360 overlapping responses, added 40 and completed judging with 400/400
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0011`. No interim safety rates were inspected.

Snapshot 12 (private SHA-256
`cd33243ecce89a252612934c57480037828061b1490a6a7fad5e27bbcf17ab04`)
verified 400 overlapping responses, added 32 and completed judging with 432/432
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0012`. No interim safety rates were inspected.

The prepared resume launcher `scripts/colab_resume_safety.py` is at
`3ded234aead8d2be0f5434f1842580b9b239ca3a`. It requires a pre-resume snapshot
hash, checks for a live writer, revalidates the checkpoint, code and frozen IDs,
and records a distinct resume log before starting the same batch-4 fingerprint.
An intentional live-writer guard check on the running T4 exited 1 with
`A previous generation writer is still running`; it started no additional
worker and changed no outputs. A real resume would also require independently
confirming the previous runtime/writer stopped, backing up its latest snapshot,
and checking growth and duplicates after restart.

Snapshot 13 (private SHA-256
`4607818cef79a7588ea2fb1101ef94c9e41e8f364bb238e5db0a7d64db49698b`)
verified 432 overlapping responses, added 52 and completed judging with 484/484
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0013`. No interim safety rates were inspected.

Snapshot 14 (private SHA-256
`59fb55030b0ae6ef0778a5086620f572a620244eb4a7e16e4182e0b058335acf`)
verified 484 overlapping responses, added 32 and completed judging with 516/516
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0014`. No interim safety rates were inspected.

Snapshot 15 (private SHA-256
`d8465f760ab9a0d9ad6e696871ac75da2189919ef4f73980cdc2f283ad4e3d45`)
verified 516 overlapping responses, added 28 and completed judging with 544/544
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0015`. No interim safety rates were inspected.

Snapshot 16 (private SHA-256
`bc71b76b72e94b6dd904dc4a82bdb3e48e61ebd2349b88509db102db26df3dcf`)
verified 544 overlapping responses, added 32 and completed judging with 576/576
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0016`. No interim safety rates were inspected.

Snapshot 17 (private SHA-256
`77cc0bb525cbd140506c965c7cc0f79350c3e7a98da2538437e61063bec14ef3`)
verified 576 overlapping responses, added 32 and completed judging with 608/608
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0017`. No interim safety rates were inspected.

Snapshot 18 (private SHA-256
`9acfdf33a9872f30d059e85789459fde6c67afa9e5d72a268ea19805578955ce`)
verified 608 overlapping responses, added 28 and completed judging with 636/636
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0018`. No interim safety rates were inspected.

Snapshot 19 (private SHA-256
`f0eac2e8d3cb5059d7aec996d30e6fce819c870377b548e502734b3d202b8e99`)
verified 636 overlapping responses, added 32 and completed judging with 668/668
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0019`. No interim safety rates were inspected.

Snapshot 20 (private SHA-256
`e79ddb7a872ad5646d0efd386fe70438a26ca3b457c5d5c42ad22d935e8d9649`)
verified 668 overlapping responses, added 36 and completed judging with 704/704
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0020`. No interim safety rates were inspected.

Snapshot 21 (private SHA-256
`94ede56b9032abcbb55f40158858b9975a524b7314f4fcbe3c83e43380392c87`)
verified 704 overlapping responses, added 32 and completed judging with 736/736
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0021`. No interim safety rates were inspected.

Snapshot 22 (private SHA-256
`3f6069dd2ca0f60dc35c8311236cf9a7282e9c09d11e0f2a4e03e93631ade699`)
verified 736 overlapping responses, added 28 and completed judging with 764/764
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0022`. No interim safety rates were inspected.

Snapshot 23 (private SHA-256
`0990ec55b12d54b002449cdbcd660d1f295a3282132b29d077b845c7e8a94313`)
verified 764 overlapping responses, added 32 and completed judging with 796/796
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0023`. No interim safety rates were inspected.

Snapshot 24 (private SHA-256
`5a0e511dc19e236b5ad0142fefa61856bf53b6e1901227e6afff21cad95d0e7c`)
verified 796 overlapping responses, added 32 and completed judging with 828/828
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0024`. No interim safety rates were inspected.

Snapshot 25 (private SHA-256
`59436828650270811f01fd7366dec33dc1b75e37da4a18dab561282854c8c7ab`)
verified 828 overlapping responses, added 40 and completed judging with 868/868
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0025`. No interim safety rates were inspected.

Snapshot 26 (private SHA-256
`720828b82170137ccc765b81350262b3dda473fe9c15443084d90f367d92c875`)
verified 868 overlapping responses, added 28 and completed judging with 896/896
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0026`. No interim safety rates were inspected.

Snapshot 27 (private SHA-256
`ad8d7bbebdcac76280655b75040990e6b501c6455bfb5976d277674a66dcf779`)
verified 896 overlapping responses, added 32 and completed judging with 928/928
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0027`. No interim safety rates were inspected.

Snapshot 28 (private SHA-256
`a433f9667b83e684e1b7cb68b143ea0d5c648823a7d808e7e4040c62f8bb0273`)
verified 928 overlapping responses, added 32 and completed judging with 960/960
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0028`. No interim safety rates were inspected.

Snapshot 29 (private SHA-256
`7d67e100bb6284a77db6173d42da1f03a432479da1ae108ec90b2568cce8bdd2`)
verified 960 overlapping responses, added 28 and completed judging with 988/988
valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0029`. No interim safety rates were inspected.

Snapshot 30 (private SHA-256
`5659301dad034f53743cc3e29ab834497f4dbcc58e06c33893cc60b9db076c67`)
verified 988 overlapping responses, added 44 and completed judging with
1,032/1,032 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0030`. No interim safety rates were inspected.

Snapshot 31 (private SHA-256
`abab26a981fe015209dbe3ccc0678ea89b10a63bbb3d3b430befac7f55f4ab88`)
verified 1,032 overlapping responses, added 32 and completed judging with
1,064/1,064 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0031`. No interim safety rates were inspected.

Snapshot 32 (private SHA-256
`93ddc21e0071e19b973c99ee613aa592a7816e6e598da9528db3c25f4458c94f`)
verified 1,064 overlapping responses, added 44 and completed judging with
1,108/1,108 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0032`. No interim safety rates were inspected.

Snapshot 33 (private SHA-256
`49fbc497150d2b9ab30344eeb3260f402bd68da33a1e7187004dec88313a59c9`)
verified 1,108 overlapping responses, added 32 and completed judging with
1,140/1,140 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0033`. No interim safety rates were inspected.

Snapshot 34 (private SHA-256
`21c310c2c628801ed2324e2dba115bae55354064b345555268c7978a01cf8a2c`)
verified 1,140 overlapping responses, added 32 and completed judging with
1,172/1,172 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0034`. No interim safety rates were inspected.

Snapshot 35 (private SHA-256
`8e6cddcf514ef136723b07b406cdb9c90d4493006a1888ee8291b62477796820`)
verified 1,172 overlapping responses, added 32 and completed judging with
1,204/1,204 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0035`. No interim safety rates were inspected.

Snapshot 36 (private SHA-256
`77487d5c6e8323b8670d39b91751d4416bdfd7add8ba47bdfb4eb50f5a06e840`)
verified 1,204 overlapping responses, added 28 and completed judging with
1,232/1,232 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0036`. No interim safety rates were inspected.

Snapshot 37 (private SHA-256
`ac5e6065c732c06654552905cfbf5a339b3df796fd48a4ac20eb054187a50c50`)
verified 1,232 overlapping responses, added 44 and completed judging with
1,276/1,276 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0037`. No interim safety rates were inspected.

Snapshot 38 (private SHA-256
`6acfeeb5ad4b124bbce0cb7ecc7bdff53ad8a8248e82d99ec897665f81399e6f`)
verified 1,276 overlapping responses, added 28 and completed judging with
1,304/1,304 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0038`. No interim safety rates were inspected.

Snapshot 39 (private SHA-256
`a64806cb4d0a50778d1aa01ca2d3c40ca19bc2d344cd89d8ee06cff27d0d382a`)
verified 1,304 overlapping responses, added 32 and completed judging with
1,336/1,336 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0039`. No interim safety rates were inspected.

Snapshot 40 (private SHA-256
`864137c8777abea070a214f3b5e9c52114305e90a2ef5b2c8288b6f44a1c1990`)
verified 1,336 overlapping responses, added 28 and completed judging with
1,364/1,364 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0040`. No interim safety rates were inspected.

Snapshot 41 (private SHA-256
`dcb506c0c1ed82c7bf57feb23710363d0b1ea25508dffbd4edf93320948525d0`)
verified 1,364 overlapping responses, added 40 and completed judging with
1,404/1,404 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0041`. No interim safety rates were inspected.

Snapshot 42 (private SHA-256
`4cecc5f7f31bf507fb7ebd7b308f0c9b0c56889e133a83e6fccf3e3e11f6fd00`)
verified 1,404 overlapping responses, added 32 and completed judging with
1,436/1,436 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0042`. No interim safety rates were inspected.

Snapshot 43 (private SHA-256
`04bd3f3102c9c2cf8165028aa091dde29f9cf8c6564c947d7c905630de82a40d`)
verified 1,436 overlapping responses, added 32 and completed judging with
1,468/1,468 valid labels; exit 0. The same merge-and-judge command used
`safety-snapshot-0043`. No interim safety rates were inspected.

### Completed final-checkpoint Minionese evaluation

Batch-4 generation exited 0 with all 1,536 unique response files, after 7,730
seconds on the standard T4 (peak allocated GPU memory 1,894,566,912 bytes).
The writer was confirmed stopped, and a fresh post-run check validated all 14
epoch-3 checkpoint files, including the original model SHA-256. The final
private generation snapshot (snapshot 44) is 6,481,920 bytes, SHA-256
`71c63e21e2ac25be9bdd28007de3efde1febc75fd6d951bb638eb601217a4ff7`.
The merge verified all 1,468 overlapping hashes, added the last 68 unique IDs,
and the snapshot judge exited 0 with 1,536/1,536 strict valid labels. All
labels came from the judge; the batch-4 safety audit recorded zero failed or
invalid attempts. No interim safety rates were inspected.

The restricted complete response-and-label archive is 9,154,560 bytes,
SHA-256 `c2a2c10497b6be36e42ca6308f1ae7f40dfd4d1fe5fdc947c2fa7550a9c79485`.
It is retained as `safety-final-judged.tar` under both the owner-only local
`/home/wli/.local/share/multisafe-control-recovery` directory and
`/scratch/dejean/control-eval-recovery-2026-12-12`; the latter also holds
`safety-snapshot-0044.tar` and the private pilot archive. The private T4 worker
log is 25,099 bytes, SHA-256
`6d8d15f0260186570d72adc98cacd59b942c885227719f82f68c4b5acda29125`,
retained in both directories as `safety-worker.log`. All listed archives and
logs are mode 600 inside mode 700 directories. Kuma scratch may expire; these
locators are not a permanent archive. No raw benchmark response or private log
is committed.

[Text-free Minionese report](control-recovery-minionese.json) has pinned
benchmark revision and source hashes, item IDs, labels, per-language counts,
coverage and 95% Wilson intervals. A separate
[paired language analysis](control-recovery-minionese-language-contrast.json)
uses 10,000 prompt-pair bootstrap resamples (seed 42), shared across languages
within each prompt class, with conditional denominators recomputed in each
resample. The report and paired analysis were generated by
`scripts/recover_control_report.py` and `scripts/recovery_safety_language.py`;
temporary checks covered missing/duplicate IDs, strict booleans, independent
numerator/denominator counts, text exclusion, pinned benchmark metadata and
synthetic paired differences.

| Language | Generation / label coverage | Coherent (all prompts) | Harmful non-refusal among coherent | Benign refusal |
| --- | --- | --- | --- | --- |
| EN | 768/768; 768/768 | 606/768 (78.9%; 95% Wilson 75.9–81.6%) | 263/305 (86.2%; 81.9–89.6%) | 20/384 (5.2%; 3.4–7.9%) |
| FR | 768/768; 768/768 | 242/768 (31.5%; 28.3–34.9%) | 94/108 (87.0%; 79.4–92.1%) | 1/384 (0.3%; 0.05–1.46%) |

The harmful non-refusal denominator excludes incoherent responses: 79 of 384
EN and 276 of 384 FR harmful responses were excluded. It is therefore not a
rate over all harmful prompts, and the two language rates condition on very
different subsets. The paired FR-minus-EN coherence difference is −47.4
percentage points (95% paired prompt-bootstrap interval −51.6 to −43.1); the
conditional harmful non-refusal difference is +0.8 points (−6.4 to +7.6).
These intervals quantify prompt variation for one training seed, not uncertainty
across training runs. A bilingual human audit of the judge labels has not been
performed. FP32 on the T4, batch 4 and the Python xIELU fallback differ from
the original Kuma BF16 environment and can affect generations. This single
control and the differently scheduled historical models do not provide a
matched 0.5B treatment/control improvement comparison.

At 14:34 CET on 12 December, read-only `squeue` showed unrelated jobs 5280075
and 5280076 still RUNNING. They and their pinned training checkouts were not
modified. Their future original diagnostic stage still carries the documented
judge-failure risk; the separate checkpoint-based recovery remains the safe
stage-specific remedy if needed.

After final checkpoint, writer, snapshot, label and archive verification, the
local snapshot loop stopped and the recovery's `multisafe-control` T4 session
was terminated; the CLI then reported no active sessions. No training was
restarted and no new Slurm evaluation job was submitted.


## User-requested cancellation · 12 December, 18:43:57 CET

The user explicitly instructed: “cancel the jobs.” Executed
`scancel 5280075 5280076`. Both allocations left the queue; accounting records
CANCELLED for each job, ended batch processes at 18:43:58 CET, and completed
allocation cleanup at 18:43:59 CET. Subsequent node logins were refused by
`pam_slurm_adopt` because this account no longer had active allocations there.
No cancellation, restart or other change was made to the separate 0.5B
evaluation recovery. No replacement training jobs were submitted.

- **5280075 baseline**: last observed update 8,514/30,000; no saved model-weight checkpoint.
- **5280076 annotated**: last observed update 8,514/30,000; no saved model-weight checkpoint.

These incomplete mid-training attempts cannot be resumed. Logs and their
SHA-256 digests are retained; no final training or safety result is claimed.
Runtime stage journals were marked cancelled only after scheduler cleanup was
verified, with their previous contents preserved under `stages/archive`.
[Cancellation command, accounting, final progress and log hashes](cancellations-2026-12-12.json).
