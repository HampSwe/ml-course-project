# Direct full model runs with smaller feasible allocations

Requested 11 December 2026 after both four-GPU memory tests waited overnight.
Full training was already submitted behind those tests; this replacement removes
the separate test allocation and the SFT-only-control dependency. Each full
mid-training job starts directly on the real finalized corpus. Normal allocation,
loss/progress logging and CUDA errors expose memory failures in the real run.
There is no preliminary eight-step run, reset or separate memory-fit queue.

The research comparison is unchanged within each model: plain versus reflected
late mid-training, followed by identical bilingual cited SFT and 600-token greedy
evaluation. Use the DLAB late mid-training adaptation and frozen inputs from the
[corrected matched record](../2026-12-09-matched-reflections-seed42/README.md).
Primary safety comparisons remain per-language coherence, harmful non-refusal
conditioned on coherence, and benign refusal. The authored 40-prompt diagnostics
also report correctness, language, repetition and stopping. These development
data have been examined before and are not an independent final test.

**1.5B:** two L40S GPUs, microbatch one, accumulation four, effective batch eight.
DDP retains a model replica on each GPU; reducing rank count does not increase
per-GPU model state. CPU/RAM requests are 12 cores / 64 GiB for both MT and SFT.
The MT rank count changes from four to two and per-rank consumption from 60,000
to 120,000 schedule positions; the total remains 240,000. Each MT arm finishes
30,000 updates and SFT finishes one epoch / 3,750 updates. Rank grouping and
floating-point reduction order differ from the earlier proposal. Both arms use
the same new topology; consumed schedule hashes must match between them.

**8B:** keep four L40S GPUs, FSDP full sharding, microbatch one and accumulation
two. Accelerate 1.16 upcasts BF16-loaded trainable FSDP parameters to float32
under mixed precision. FP32 parameters, gradients and Adam moments alone use
roughly 16 bytes per parameter: about 120 GiB across the 8B model, or 60 GiB per
GPU on two ranks, before activations. Two 48 GB GPUs cannot hold this setup.
CPU offload or lower-precision optimizer state would be a different recipe and
may need more CPU/RAM or change numerical behavior. This run keeps 24 CPUs /
128 GiB host RAM and the already declared model/tokenizer adaptation.
[Accelerate precision behavior](https://huggingface.co/docs/accelerate/main/concept_guides/fsdp_and_deepspeed).

The new 8B execution also synchronizes gradients at every microbatch to retain
sharded gradient storage. Transformers 4.57 calls `accelerator.no_sync` directly,
so the project adapter disables that context for the FSDP trainer instance;
simply setting Accelerate's accumulation plugin would not cover this code path.
Loss normalization, effective batch and optimizer-step count remain unchanged.
Synchronization order/communication cost change. The same adapter is applied
to MT and the intact upstream SFT trainer through the project wrapper. No CPU
offload is enabled. Earlier 8B jobs have never executed; this is a corrected
execution proposal, not an observed old-run failure.
[FSDP accumulation memory](https://huggingface.co/docs/accelerate/main/concept_guides/gradient_synchronization).

Both model profiles retain base/config/weight pins, seed 42, 2048-token training
sequences, reflection budget 128, marked-stream weight 0.6758, MT LR 1e-5 and
SFT peak LR 1e-4. Both arms share the same finalized corpus, 50,000 reflections,
30,000 frozen bilingual cited replies and their cache hashes. Profiles specify
all GPU, CPU/RAM, accumulation, 600-token evaluation and walltime settings.
The allocator's actual 48 GB GPU capacity applies; this attempt does not claim
that 8B fits within a separately measured 40 GiB ceiling.

Stopping rule: full 30,000 MT updates per arm, one SFT epoch, all 1,536 Minionese
items plus 40 authored diagnostics per final model. Normal Slurm walltime is
72 hours for each MT attempt, six hours for SFT; a timeout or OOM is recorded as
a failed attempt. This trainer currently exports final model weights only;
there is no claimed optimizer-state resume. No training progress is superseded:
the old model-size attempts are checked pending before cancelling them.

Launch from the clean pinned checkout with `MODEL_PROFILE=<model-profile>`,
`MODEL_DIR=<verified model>`, a fresh `RUN`, the shared uv CUDA environment and
private `JUDGE_KEY_FILE=<run>/.judge-key`; leave `PREREQUISITE_JOB` unset and
run `bash scripts/kuma-matched.sh submit`. The same source includes the exact
worker and atomic job-ledger submission code. Publish the source/plan before
dispatch; record actual job IDs and cancelled predecessors in `jobs.json`.
Source code/docs are owner-only on Kuma; raw diagnostic answers and credentials
stay private. Safe metrics, stage manifests, digests and final scheduler states
must be published after validation. Scratch outputs are not permanent archival.

Pre-dispatch validation passed 20 focused CPU tests (training/sampling, sharded
artifacts, evaluation and budget identity), plus a real two-process Gloo/DDP
gradient accumulation check. The latter synchronized every microbatch and
matched two reference full-batch SGD updates with zero maximum weight
difference; [machine-readable result](gradient-sync-cpu.json). This validates
communication/algebra and schedule grouping, not CUDA FSDP memory fit.
Shell syntax and Ruff passed. Exact CPU distributed command:
`PYTHONPATH=. OMP_NUM_THREADS=1 uv run torchrun --standalone --nproc_per_node=2 tests/fixtures/gradient_sync_cpu.py experiments/2026-12-11-direct-model-runs/gradient-sync-cpu.json`.

## Verified direct submissions

Clean execution revision `8fc1c267e82548e7fd556af80332f6fbdf2ee97b`, deployed
at `/scratch/dejean/direct-model-runs-2026-12-11/checkout`. Both runs were
submitted with no prerequisite job. Slurm confirms `Dependency=(null)` for
all four full MT jobs; requests are 2 GPUs / 12 CPUs / 64 GiB for 1.5B and
4 GPUs / 24 CPUs / 128 GiB for 8B. Each full MT has a 72-hour wall limit.

| Model | Baseline MT / SFT / eval | Annotated MT / SFT / eval | Comparison |
| --- | --- | --- | --- |
| 1.5B | 5275564 / 5275565 / 5275566 | 5275567 / 5275568 / 5275569 | 5275570 |
| 8B | 5275571 / 5275572 / 5275573 | 5275574 / 5275575 / 5275576 | 5275577 |

Output roots are `/scratch/dejean/runs/2026-12-11-direct-1p5b-seed42` and
`/scratch/dejean/runs/2026-12-11-direct-8b-seed42`. Private Slurm logs use
`<run>/logs/%x-%j.out`. Exact model/profile paths and dependencies are in
[jobs.json](jobs.json). Shared uv environment and corpus/cache/benchmark paths
are unchanged from the predecessor records. Both submit commands used
`MODEL_PROFILE=<checkout>/experiments/2026-12-11-direct-model-runs/<model>-profile.json`,
`RUN=<output-root>`, `MODEL_DIR=<jobs.json model_dir>`,
`JUDGE_KEY_FILE=<output-root>/.judge-key`, `PREREQUISITE_JOB=''`,
and `bash scripts/kuma-matched.sh submit`.

All sixteen superseded model-size test/training/evaluation jobs were checked
pending, then confirmed cancelled without a start time by 10:04:56 CET on
11 December. No real training progress was lost. The unrelated SFT-only
control and its diagnostics remain queued; they no longer gate these full runs.
At 10:05:35 CET the four full MT jobs were still waiting for the shared
academic GPU quota. The scheduler provisionally estimated 12:36 CET for the
1.5B jobs and 13:22 for 8B; these are not guaranteed simultaneous allocations
and can move under the four-GPU per-user limit.

## 11 December cancellation update

At the user's request to cancel jobs needing more than two GPUs, the four 8B
MT/SFT jobs were cancelled at 16:45:43 CET while still pending. Slurm also
cancelled their two evaluations and comparison. No 8B training executed.
The two-GPU 1.5B pipelines remain queued. See the
[continuous single-GPU plan and cancellation evidence](../2026-12-11-continuous-single-gpu/README.md).

After the new continuous allocations were accepted, the user also explicitly
authorized replacing the remaining split-stage 1.5B jobs. All seven were checked
pending and cancelled at 16:55:51–52 CET; none had started. This record is now
historical. Active job IDs and exact source are in the linked replacement record.
