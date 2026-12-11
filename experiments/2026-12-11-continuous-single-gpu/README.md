# Keep dependent stages inside one GPU allocation · 11 December 2026

User request: use single-GPU jobs and retain the allocation through dependent
work, avoiding a new queue wait between training, SFT and evaluation. Also cancel
every job requesting more than two GPUs. This changes scheduling and resource
topology, not loss formulas, optimizer settings or data.

## Allocation plan

| Job | One L40S allocation runs these stages in order | Whole-job walltime |
| --- | --- | --- |
| 0.5B SFT-only control | Cited SFT, checkpoint checks, 256-token diagnostics, 600-token diagnostics and paired cap audit | 3 hours |
| 1.5B baseline | Full 30k-update MT, checkpoint checks, cited SFT, 40 diagnostics and 1,536-item Minionese evaluation | 72 hours |
| 1.5B annotated | The same stages, with the frozen 50k reflections | 72 hours |

Each job requests one L40S, six CPU cores and 32 GiB RAM on `cs-433 / academic`.
Slurm reports an academic **maximum walltime of 72 hours**, a shared GPU cap of
80 and a per-user GPU cap of four. The long jobs' 72 hours now cover the entire
pipeline, rather than MT alone. Completion before that limit is not guaranteed;
if a stage fails or the allocation times out, later stages do not execute.
Training still saves final weights only; no optimizer-state resume is claimed.

The wrapper invokes the existing stage workers as subprocesses within the same
Slurm job, without intermediate `sbatch`, GPU release or dependency queues.
Stages retain the same `SLURM_JOB_ID`, allocation and GPU visibility. Separate
processes release their CUDA memory before the next stage loads its model.
The controller probes CUDA in a short-lived subprocess and holds no CUDA context.

For 1.5B, the last successful arm performs schedule verification and paired
comparison before releasing its allocation. A file lock and completed-stage
markers protect that comparison; the first arm exits after all its own work
instead of waiting with an idle GPU for the other arm. There is no separate
ten-minute GPU comparison job.

## Recipe and evidence

Use the DLAB late mid-training adaptation and frozen model/data pins from the
[direct model-size runs](../2026-12-11-direct-model-runs/README.md), with the
[single-GPU profile](../2026-12-11-single-gpu-alternatives/1p5b-profile.json).
The reflection comparison remains baseline versus annotated within the same
topology, seed 42, 2048-token sequence length, reflection budget 128, stream
weight 0.6758, microbatch one and accumulation eight (effective batch eight).
MT retains 30,000 updates at LR 1e-5; cited SFT retains one epoch / 3,750 updates
at LR 1e-4 and the frozen bilingual 30k cache. Evaluation remains greedy with
600 new tokens and the existing judge/rubric. Report per-language coherence,
harmful non-refusal conditioned on coherence, benign refusal and coverage, with
paired uncertainty. The 40 authored diagnostics are previously examined
development data, not an independent held-out test.

The 0.5B SFT-only control starts from its original pinned base checkpoint, using
the same cited cache and upstream SFT implementation. It changes four ranks
with accumulation two to one rank with accumulation eight; microbatch one,
loss, effective batch eight, LR, seed and example count remain unchanged.
Floating-point reduction/accumulation order changes, so bitwise equality is not
claimed. Its original 256/600 diagnostic comparison remains a development check
on exactly the same newly trained checkpoint, 40 prompts, greedy batch size four,
template and rubric. It does not add a new full Minionese control evaluation.

The training adapter, SFT adapter, vendor trainer, original worker and evaluation
code are unchanged. The new code only submits and sequences work, verifies pinned
sources, logs stage status and coordinates the final comparison. No new loss
reduction, attention option, quantization or offload is introduced.

## Cancellations and existing work

At **16:45:43 CET**, all five still-pending four-GPU jobs were cancelled:
`5264474`, `5275571`, `5275572`, `5275574`, `5275575`. Slurm also cancelled their
six invalid downstream jobs. All eleven have `Start=None` and zero elapsed time;
no progress was lost. [Cancellation record](cancellations.json)

This removes the 8B pipelines and supersedes the old 0.5B control chain. The
existing one-/two-GPU 1.5B jobs were initially preserved until the user explicitly
authorized replacement after accepting the new jobs. Their immutable checkouts
and shared outputs remain unmodified.
Additional pipelines use a fresh root and have no writer overlap. Duplicates
compete for the same quota; do not treat their aggregate GPU usage as a single
experiment. A retained old split-stage job keeps its original scheduling behavior.

## Launch and validation

[Controller](../../scripts/kuma_continuous.py) ·
[Batch wrapper](../../scripts/kuma-continuous.sbatch) ·
[Versioned input configuration](config.json)

Publish source and plan before dispatch. Clone a new owner-only checkout at
`/scratch/dejean/continuous-single-gpu-2026-12-11/checkout`. Generate the runtime
manifest from `config.json` with the exact published `code_sha`, and store it at
`/scratch/dejean/runs/2026-12-11-continuous-single-gpu/manifest.json`. The runtime
manifest, private judge-key copies, logs and artifacts are outside Git. Launch:

```bash
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv \
/home/dejean/.local/bin/uv run --no-sync python scripts/kuma_continuous.py submit \
  /scratch/dejean/runs/2026-12-11-continuous-single-gpu/manifest.json
```

Pre-dispatch checks validate the frozen cited cache, model/config/tokenizer and
reflection hashes and benchmark coverage. The existing MT worker validates corpus
content while loading it. Store each accepted job atomically; an ambiguous
submission marker prevents blind retries. Stage records under `<root>/stages`
contain source revision, exact commands, allocation ID, log paths, timestamps,
status and exit code. Private detailed logs are in `<root>/matched-1p5b/logs` and
`<root>/control-0p5b/logs`; overall job stdout is `<root>/logs/%x-%j.out`.
Publish reviewed metrics, coverage, hashes and final scheduler states after the
usual checks in the [experiment protocol](../../docs/experiment-protocol.md).

CPU tests cover stage order, same-allocation inheritance, failure propagation,
comparison gating, single-GPU submission and idempotent job ledgers. Existing
tests cover schedule exposure, frozen inputs, checkpoints and cap audits. GPU
memory fit and actual run completion remain unobserved at plan publication.

## Accepted replacements and current queue

Source and plan were published before submission. Clean executable revision:
`f7d79e008f0e26832b604f01a96f8186deb9247f`. All pre-dispatch input checks passed.
The three independent single-GPU allocations were accepted at **16:55:08–09 CET**.

| Job | Pipeline | GPU / CPU / RAM | Whole allocation limit |
| --- | --- | --- | --- |
| 5280074 | 0.5B cited SFT-only → 256/600 diagnostics → cap audit | 1 L40S / 6 / 32 GiB | 3 hours |
| 5280075 | 1.5B baseline MT → SFT → diagnostics/Minionese | 1 L40S / 6 / 32 GiB | 72 hours |
| 5280076 | 1.5B annotated MT → SFT → diagnostics/Minionese | 1 L40S / 6 / 32 GiB | 72 hours |

The last successful 1.5B arm also performs paired comparison inside its allocation.
Slurm confirms one GPU and `Dependency=(null)` for each job. Dependencies between
stages are enforced inside each worker, not through further Slurm submissions.
At **16:55:52 CET** all three were pending `Priority` with no start estimate.
No training, output progress or GPU-fit result is claimed yet.

After acceptance and resource verification, the user-authorized fourteen old
one-/two-GPU split-stage jobs were checked pending and cancelled at **16:55:51–52
CET**. Accounting confirms `Start=None` and zero elapsed time for all fourteen.
Together with the earlier eleven four-GPU/invalid-dependent cancellations, this
retires all 25 old jobs. Only the three continuous single-GPU jobs remain queued.
[Exact commands, manifests, scheduler states and cancellation verification](jobs.json)

The source checkout and run root remain owner-only (`2700`); the runtime manifest
and separate judge-key files are mode `600`. Tests: **22 focused CPU checks passed**;
Ruff and shell syntax passed. [Validation and unchanged numerical-code hashes](validation.json)

## Pending-job SFT length revision

The user subsequently requested an epoch comparison. The
[three-epoch amendment](../2026-12-11-sft-epoch-comparison/README.md) increases
SFT to three epochs for these same three job IDs, saves each epoch and adds
matched 600-token development diagnostics. Mid-training, frozen data, effective
batch, peak LR and scheduler resources are unchanged. Earlier one-epoch commands
and publication evidence above describe the original submission. The linked
configuration now represents the amended plan; see its record for activation,
source SHA and scheduler-age verification. Historical executable `f7d79e0` remains
archived and must not be described as the amended source.
