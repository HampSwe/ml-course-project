# Additional single-GPU 1.5B pipeline · 11 December 2026

Requested as an additional scheduling option. **Keep every existing queued job**
from the [direct model-size runs](../2026-12-11-direct-model-runs/README.md),
including the two-GPU 1.5B, four-GPU 8B and their downstream stages. No automatic
cancellation or replacement is authorized by this submission.

## Comparison and recipe

Run the same DLAB SPP late mid-training adaptation, baseline versus reflections,
followed by the same frozen bilingual cited SFT and 600-token evaluation. The
scientific question and per-language coherence, harmful non-refusal and benign
refusal endpoints remain those of the linked experiment. Seed remains 42.

| Setting | Existing 1.5B pipeline | Additional pipeline |
| --- | --- | --- |
| Training GPU | Two L40S per job | One L40S per job |
| Microbatch per GPU | One | One |
| Gradient accumulation, MT and SFT | Four | Eight |
| Effective batch | Eight | Eight |
| CPU / host RAM per training job | 12 / 64 GiB | 6 / 32 GiB |
| Mid-training exposure per rank | 120,000 | 240,000 |
| Mid-training updates / total examples | 30,000 / 240,000 | 30,000 / 240,000 |
| SFT | One epoch, 3,750 updates | One epoch, 3,750 updates |

The loss implementation and reduction, optimizer, attention implementation,
precision settings, reflection mask, 2048-token sequence length, 128-token
reflection budget, stream weight 0.6758, MT LR 1e-5 and SFT LR 1e-4 are unchanged.
There is no larger microbatch, SDPA mid-training switch, quantization, offload,
new loss option or optimization benchmark. The trainer, SFT adapter, vendor code
and launcher are byte-identical to execution revision
`8fc1c267e82548e7fd556af80332f6fbdf2ee97b` used by the original queued pipelines.
Only the new model profile changes resource topology and accumulation.
Global schedule positions are grouped into the same eight examples per update;
floating-point accumulation/reduction order differs from the two-rank run, so
bitwise-identical checkpoints are not promised. Compare arms within the same
topology, and report any comparison across topologies separately.

Both arms retain the pinned 1.5B model revision, finalized corpus, 50,000
reflection IDs, 30,000 ordered cited SFT replies and cache hashes from the linked
record. Existing submission checks verify model/config/tokenizer, reflection and
SFT-cache hashes and benchmark coverage. Workers verify corpus content and
record consumed schedule indices. The new single rank must consume all 240,000
positions; both arm hashes must match before a completed comparison is accepted.

## Feasibility and limits

One L40S is expected to fit 1.5B with the existing microbatch-one and gradient
checkpointing settings; no GPU memory result has yet been observed for this
attempt. Launch full training directly, with the existing 72-hour MT and six-hour
SFT limits. Log any OOM, failure or timeout as an unsuccessful attempt. The
trainer still saves final weights only; this is not a resumable-optimizer run.

Do not submit a one-L40S 8B copy with the current recipe: the existing FSDP
BF16-mixed-precision execution upcasts trainable parameters to FP32. Parameters,
gradients and two Adam moments need roughly 120 GiB before activations, exceeding
one 48 GB L40S. Offload or a different parameter/optimizer precision would require
a separately reviewed implementation and experiment. On the inspected Kuma
association `dejean / cs-433`, the permitted/default QoS is `academic`; the full
H100 partition explicitly denies `academic`. No different account or QoS is used.
The original four-GPU 8B jobs remain queued and unchanged.

Additional copies compete for the same per-user/shared GPU quota; a smaller
request can be easier to place but is not a guaranteed earlier start. If several
pipelines eventually start, this request leaves them running. Any later decision
to stop redundant work must be explicit and recorded.

## Execution, validation and publication

Publish this profile and plan before dispatch. Use a new private execution
checkout `/scratch/dejean/single-gpu-alternatives-2026-12-11/checkout` and fresh
output root `/scratch/dejean/runs/2026-12-11-single-gpu-1p5b-seed42`. Keep source,
docs, credentials and raw outputs owner-only. Never reuse another pipeline's
output directory. The shared CUDA uv environment is
`/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv`.

Sanitized submit command (from the pinned clean checkout, with uv on PATH):

```bash
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv \
MODEL_PROFILE="$PWD/experiments/2026-12-11-single-gpu-alternatives/1p5b-profile.json" \
MODEL_DIR=/scratch/dejean/coherence-2026-12-10/models/Apertus-v1.1-1.5B \
RUN=/scratch/dejean/runs/2026-12-11-single-gpu-1p5b-seed42 \
JUDGE_KEY_FILE=/scratch/dejean/runs/2026-12-11-single-gpu-1p5b-seed42/.judge-key \
PREREQUISITE_JOB='' bash scripts/kuma-matched.sh submit
```

The unchanged launcher explicitly exports `SFT_RECIPE=cited`, submits full
baseline/annotated MT directly, and chains each SFT and evaluation using
`afterok`. Evaluation includes all 1,536 Minionese items and 40 authored
development diagnostics. Run loss/progress is logged at the original intervals.
Private logs are `<run>/logs/%x-%j.out`; stage manifests, checkpoint digests,
SFT learning curves and safe evaluation outputs follow the original layout.

Extend the existing schedule test to one rank and run focused CPU checks before
dispatch. Preserve executable source, lockfile/profile hashes, exact submission
and all accepted job IDs in `jobs.json`, then push and verify the remote commit.
Follow the [experiment protocol](../../docs/experiment-protocol.md) through final
artifact checks and publication. No metrics are available at plan publication.

## Accepted jobs and verification

Submitted at **15:33:34 CET on 11 December** from clean executable revision
`d8e932853feba7949b03771cba365142a0c1bb40`, after publishing the plan to GitHub.
All input checks completed successfully before dispatch.

| Arm | Full mid-training | SFT | Evaluation |
| --- | --- | --- | --- |
| Baseline | 5279392 | 5279393 | 5279394 |
| Annotated | 5279395 | 5279396 | 5279397 |

Pair comparison is job **5279398**, after both evaluations. At **15:34:17 CET**,
both full MT jobs were pending for `Priority`, with no prerequisite and no start
estimate. Each requests **one L40S, six CPUs, 32 GiB and 72 hours**. SFT requests
the same single-GPU resources for six hours. No actual GPU memory fit, training
step or model result is claimed yet. [Exact job records](jobs.json)

All **18 pre-existing jobs** (the fourteen larger-model pipeline stages and four
0.5B control stages) were confirmed still pending; none was cancelled or updated.
The original 1.5B/8B execution checkout remains clean at
`8fc1c267e82548e7fd556af80332f6fbdf2ee97b`. The new checkout and run root are
owner-only (`2700`); the separate private judge key is mode `600`.

Validation: **13 focused CPU checks passed**, including one-rank global schedule
coverage and rejection of incomplete 240,000-example exposure. Shell syntax and
Ruff passed. [Validation and executable hashes](validation.json)

## Replaced by continuous allocations

At the user's explicit request, all seven split-stage jobs listed above were
checked pending and cancelled at 16:55:51–52 CET on 11 December, after the
[continuous single-GPU jobs](../2026-12-11-continuous-single-gpu/README.md) were
accepted and verified. No progress was lost. The replacement retains the same
loss and single-GPU profile, while running dependent stages in one allocation.
