# Training efficiency and Modal feasibility · 11 December 2026

Status: CPU validation and benchmark preparation; **no GPU benchmark, paid Modal
execution or measured speedup**. Branch: `codex/training-efficiency`. This is a
systems development experiment, not evidence about safety or model quality.
The queued Kuma pipelines keep their recorded source and settings.

## Question and controlled work

Can we reduce dollars per completed mid-training update without changing the
reflection mask, effective batch eight or example weighting of the current
1.5B/8B microbatch-one recipe? Start from the pinned models and inputs in the
[direct model-size run](../2026-12-11-direct-model-runs/README.md).
The reference remains our course adaptation of DLAB SPP mid-training, rather
than a new DLAB recipe. See [paper mapping](../../docs/papers.md).

Use seed 42, BF16 where supported, 2048 tokens, reflection budget 128, identical
scheduled examples, learning rate 1e-5 and the same checkpointing/sharding mode
within each comparison. Short profiling runs use 40 optimizer updates, with ten
warmup updates excluded from steady throughput. Their 40-step linear LR schedule
is a profiling schedule, not the 30,000-step scientific training schedule.
Do not select configurations by the held-out safety benchmark.

| Candidate | Why test it | Correctness constraint |
| --- | --- | --- |
| SDPA instead of eager attention | Potentially faster attention kernels | Preserve arbitrary 4D reflection mask and restored positions; no assumption that FlashAttention2 supports this mask |
| CPU loss-position indices | Avoid CUDA `nonzero` host synchronization per microbatch | Select exactly the same supervised positions |
| Logging every 20 updates; two loader workers | Reduce synchronization and overlap CPU mask construction | Preserve deterministic data order; measure extra RAM/CPU cost |
| Larger microbatch with fewer accumulation steps | Improve throughput if memory permits | Effective batch stays eight; per-example loss preserves microbatch-one weighting |

The old token-mean loss weights examples differently when a microbatch mixes
short reflection targets with full article targets. `example_mean` first averages
each example's supervised tokens, then averages examples. It matches accumulated
microbatch-one gradients; it does **not** promise to reproduce the historical
0.5B microbatch-two token-mean objective. Defaults remain unchanged. All candidate
flags must be explicit and recorded in any subsequent scientific run.

## Bounded benchmark

[Harness](../../scripts/profile_training.py) ·
[Trainer](../../spp_mvp/training.py) ·
[Timing callback](../../spp_mvp/performance.py) ·
[Correctness checks](../../tests/test_training_efficiency.py)

Prepare the existing harmless bilingual fixture and stage pinned model files
**before allocating a GPU**, using a CPU uv environment:

```bash
uv run python scripts/apertus_memory_smoke.py prepare \
  --root /private/profile-fixture --model /private/pinned-model \
  --revision <full-model-revision>
```

Inside an existing one-GPU allocation, first inspect the plan:

```bash
uv run python scripts/profile_training.py \
  --fixture /private/profile-fixture --model /private/pinned-model \
  --revision <full-model-revision> --output /private/profile-attempt-01 \
  --gpus 1 --hourly-cost 4.924224 --max-seconds 900 \
  --max-estimated-dollars 3 --dry-run
```

Remove `--dry-run` only after the executable source and launch plan are published.
Use `--gpus 2 --fsdp` for a two-GPU FSDP comparison and supply its actual whole
allocation hourly cost. The harness runs serial variants from fresh base weights,
records exact commands, source SHA, failures/OOMs, observed exposure, peak reserved
VRAM, warmup-excluded step/token throughput, end-to-end seconds and estimated
costs. It requires a clean source checkout, never exports trained models, and
terminates the torchrun process group at the overall deadline (up to ten seconds
cleanup grace). A local timeout and assumed rate are **not a billing hard cap**.
This is not a Modal deployment script; the SDK and account login are not set up
in this workspace.

The fixture screens kernels, memory and batching. It is small and repetitive:
do not extrapolate it directly to final-corpus wall time. After selecting a
candidate, repeat on a frozen, representative EN/FR subset with realistic
reflection lengths, plus both baseline and annotated arms. Confirm GPU BF16 loss
and gradient agreement with tolerances, exposure and target counts, memory headroom
and time variability across repeats. Keep the whole training allocation's cost,
including communication and host idle gaps, in the denominator.

For utilization and power, capture assigned-device telemetry or Modal's GPU
metrics alongside the harness outputs. Utilization alone is not acceptance:
compare seconds per update, tokens per dollar and total setup/train/export time.
The callback synchronizes only at warmup/window boundaries, not each step.

## Current audit and remaining work before long paid training

The mid-training trainer used eager attention, constructed dense masks on the CPU,
computed loss indices on the GPU and logged each update. It also rereads and
tokenizes the full corpus in every rank after GPUs are allocated. The new flags
address the first candidates, but **a reusable verified token cache has not been
implemented**. Moving preparation out of the paid GPU lifecycle is required for
the full Modal port. Do not reduce the sequence length, reflection budget or
training updates merely to report better throughput.

The trainer currently saves final weights, without periodic optimizer/scheduler/
RNG resume. Modal GPU Functions can be preempted, and an invocation is limited to
24 hours. Implement and verify complete-state checkpoint/resume on persistent
storage before long paid runs; final weights alone are insufficient. Disable
unbounded retries for the pilot. See [preemption](https://modal.com/docs/guide/preemption),
[timeouts](https://modal.com/docs/guide/timeouts) and the
[long-training example](https://modal.com/docs/examples/long-training).

## What $100 covers

Estimates checked against [Modal pricing](https://modal.com/pricing) on 11 December.
Rates per hour: L40S $1.9908, A100 80GB $2.6892, H100 $4.2912,
physical CPU core $0.04716, RAM GiB $0.007992.

| Assumed allocation | Estimated $/hour | Hours per arm for a two-arm comparison with $100 total |
| --- | ---: | ---: |
| Two L40S + 12 CPU + 64 GiB, mirroring 1.5B request | 5.0590 | 9.88 |
| Four L40S + 24 CPU + 128 GiB, mirroring 8B request | 10.1180 | 4.94 |
| One H100 + 8 CPU + 32 GiB, 1.5B candidate | 4.9242 | 10.15 |
| Two A100 80GB + 12 CPU + 64 GiB, 8B candidate | 6.4558 | 7.74 |

These exclude setup, SFT, evaluation, storage/egress and interruptions; candidate
fit/speed is unverified. CPU/RAM are billed at the higher of requested and actual
use, so these are estimates. A 15-minute one-H100 pilot is about $1.23 at the
listed allocation. Reserve part of the credit for later stages. The credit can
fund profiling and some experimentation; it does not establish that both full
model-size comparisons fit. [Resource billing](https://modal.com/docs/guide/resources)

Modal supports our custom PyTorch code and multiple GPUs per container. Larger
memory GPUs may reduce the required GPU count, but benchmark on the precise
hardware; use a fixed type rather than an automatic upgrade when comparing
timings. [Introduction](https://modal.com/docs/guide/intro) ·
[GPU configuration](https://modal.com/docs/guide/gpu)

Configure the workspace usage budget for the intended gross usage, accounting
for any prior monthly spend. Credit balance alone is not a stopping rule.
Workspace usage caps and post-credit spend limits are distinct. No account
budget or credit eligibility has been inspected or changed.
[Budget controls](https://modal.com/docs/guide/budgets)

## Validation and publication

CPU checks cover exact collator tensors and loss-position selection, eager/SDPA
loss and gradients on a tiny Apertus, article isolation from reflection tokens,
larger-microbatch loss gradients, global optimizer-step schedule coverage and a
two-step training invocation writing timing/exposure without a model export.
The focused suite and dry-run result are recorded in `validation.json` after
execution. CUDA kernel behavior, real GPU speed, Modal deployment, final-corpus
caching and resumable training remain unvalidated/unimplemented as stated above.

For every subsequent pilot publish the sanitized profile, executable SHA,
lockfile/model/tokenizer/input hashes, GPU/driver/framework versions, actual
resource settings, telemetry summary, timing variability and failed attempts.
Keep raw logs private and follow the [experiment protocol](../../docs/experiment-protocol.md).
