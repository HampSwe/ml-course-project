# Matched Apertus 8B reflection experiment

**Historical proposal:** all 8B jobs, including direct-run jobs 5275571–5275577,
were cancelled before allocation on 11 December. No 8B training result exists.
The submitted [continuous pipelines](../2026-12-11-continuous-single-gpu/README.md)
cover the 0.5B control and 1.5B pair. Earlier 8B plans remain below for provenance.
Question: do constitution-guided reflections change bilingual coherence and harmful
non-refusal after identical cited SFT? Control is plain mid-training; treatment adds
the frozen 50,000 reflections. Primary development metric is EN/FR coherence;
report harmful non-refusal, benign refusal and coverage separately per language.
Minionese has already informed development and is not a fresh final test.

Recipe follows the [corrected matched comparison](../2026-12-09-matched-reflections-seed42/README.md)
and the DLAB late mid-training / response-only SFT adaptations described in
[project documentation](../../docs/project.md) and [papers](../../docs/papers.md).
Both arms use the identical finalized corpus, document schedule, reflections,
30,000 cited bilingual SFT replies and pinned 1,536-item Minionese benchmark.
Input hashes are checked by `kuma_matched_records.py` against the published record.

Model: `swiss-ai/Apertus-8B-2509` at
`3162c99675aa588097cecd4a24b9aa1f712af477`; file checksums and resources in
[profile.json](profile.json). This is the original 2509 8B base; smaller runs use
v1.1 bases. Across sizes the comparison therefore includes a base-version change.

Tokenizer adaptation: native 8B renames reserved tokens (including the same
numeric assistant delimiters 67/68) and changes four LaTeX token special flags.
The preparer verifies identical ordinary vocabulary, merges and normalization,
then explicitly attaches the frozen 0.5B tokenizer to the untouched 8B weights.
This retains the exact frozen corpus, insertion positions, SFT tokens and chat
template. The native tokenizer is retained separately; a machine-readable mapping
is written as `models/legacy-8b/tokenizer-adaptation.json`. This is an intentional
tokenizer adaptation, not a claim that native tokenizer files are identical.

Full-parameter training uses four L40S GPUs with FSDP FULL_SHARD and per-layer
activation checkpointing. Upstream SFT code stays intact; a project adapter adds
only FSDP TrainingArguments. This differs from smaller DDP runs numerically and in
memory/communication behavior. [Trainer reference](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer).
Both arms: seed 42, context 2048, microbatch 1, accumulation 2, world size 4,
effective batch 8; MT 30,000 steps, LR 1e-5 linear, reflection budget 128 and
annotated stream weight 0.6758. SFT: one epoch / 3,750 steps, peak LR 1e-4,
cosine floor 0.1, warmup 3%, same frozen cache. The 0.5B LR sweep does not select
the 8B LR. Judge, decoding and evaluation IDs are unchanged; generation batch 1.

The four-GPU smoke must complete eight actual full-context updates in each MT
arm and twelve SFT updates, export reloadable indexed checkpoints, verify matched
per-rank positions, and stay below 40 GiB per GPU. Its conservative measured
30,000-step runtime estimate must be below 68 hours before either full MT job can
start (Slurm walltime 72 hours). A failed gate blocks dependent jobs. There is no
optimizer-state resume; an interrupted full job requires a recorded new attempt.
Eight-step timing is a conservative feasibility estimate, not a throughput claim.

Launch from an immutable clean checkout using `uv run --no-sync`, the shared
locked CUDA environment and private judge key. Full stages use
`MODEL_PROFILE=<checkout>/experiments/2026-12-10-apertus-8b/profile.json`
`PREREQUISITE_JOB=<smoke-job> RUN=<output> MODEL_DIR=<legacy-8b>` with
`bash scripts/kuma-matched.sh submit`. Smoke uses
`bash scripts/kuma-apertus-8b-smoke.sh <checkout> <root>/smoke <legacy-8b>`.
Code, docs and raw outputs stay owner-only; publish safe manifests, metrics and
checksums after validation. Follow [experiment protocol](../../docs/experiment-protocol.md).

Validation before submission: ten focused CPU tests passed (training schedule /
frozen SFT identity plus sharded-export and tokenizer-change rejection); shell
syntax and Python compilation passed. FSDP CUDA execution remains subject to the
queued real-GPU smoke. No claim of successful 8B training before that completes.

## First submission (superseded before allocation)

Submitted and verified at 15:28 CET on 10 December 2026. Smoke `5264929`
was pending Priority; both full MT jobs `5264931` and `5264934` require it
to pass. Baseline SFT/eval: `5264932` / `5264933`; annotated SFT/eval:
`5264935` / `5264936`; paired comparison: `5264938`. See [jobs.json](jobs.json)
for exact dependencies, resources and immutable execution revision
`7fcbb233a74ce0e739cbdcc829b4c1d10f70f722`. All GPU jobs use `cs-433` /
`academic` under SSH user `dejean`; the per-user limit of four GPUs serializes
four-GPU jobs. No GPUs or successful training are implied by queued status.

Pinned native weights downloaded and SHA-256 verified before submission. Native
weight-index SHA-256: `509b6d9d22987cf7b1067a7cc6b74b88cf0c8c2739748fe5e85a4da0f69ebf1a`.
Tokenizer compatibility check found 18 changed reserved-token descriptors;
ordinary vocabulary and tokenization machinery matched. Shared CUDA environment
is `/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv` (Python 3.13.12,
PyTorch 2.11.0+cu128, Transformers 4.57.6, Accelerate 1.16.0);
lockfile SHA-256 `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`.

Smoke submission:

```bash
sbatch --parsable --account=cs-433 --qos=academic --partition=l40s \
  --gres=gpu:4 --cpus-per-task=24 --mem=128G --time=01:00:00 \
  --job-name=apertus8b-smoke --chdir="$repo" --export=HOME,USER,PATH \
  --output="$root/logs/smoke-%j.out" \
  "$repo/scripts/kuma-apertus-8b-smoke.sh" "$repo" "$root/smoke" "$root/models/legacy-8b"
```

The full-stage submission used `root=/scratch/dejean/apertus-8b-2026-12-10`,
`repo=$root/checkout`, `RUN=/scratch/dejean/runs/2026-12-10-matched-8b-seed42`,
`MODEL_DIR=$root/models/legacy-8b`, `PREREQUISITE_JOB=5264929`,
`MODEL_PROFILE=$repo/experiments/2026-12-10-apertus-8b/profile.json` and
`JUDGE_KEY_FILE=$root/.judge-key`. Full-stage arguments are in the pinned
[`kuma-matched.sh`](../../scripts/kuma-matched.sh). Source permissions are
owner-only; native/adapted model locators are below the private root above.

Provisional planning estimate, before GPU measurements: 1–3 days per arm,
2–6 days for the matched pair including SFT/eval, plus queue time. This is not
a measured throughput estimate. The smoke runtime gate decides whether the
72-hour full-job budget is credible; no measured 8B speed is available yet.

At 15:35 CET both still-pending 8B evaluation jobs received a scheduler-only
resource override: `scontrol update JobId=<job> TimeLimit=04:00:00 NumCPUs=8
MinMemoryNode=40960`. This gives large-model batch-1 generation four hours and
40 GiB host RAM, instead of the launcher's smaller-model one-hour / 22 GiB
default. Verified ReqTRES is `cpu=8,mem=40G,node=1,gres/gpu=1`; the pending
NumCPUs field displayed 7 after Slurm's memory adjustment. Executable code,
inputs and dependencies are unchanged. Use this override when reproducing
these allocations; confirm actual CPUs after allocation.

## Replacement submission before allocation

The first queued attempt is superseded before any GPU execution. Review found
that the MT memory measurement used PyTorch reserved bytes, while total device
memory was sampled only during SFT. The replacement samples total device
memory every 200 ms throughout both MT arms, SFT and all checkpoint exports,
and enforces the same 40 GiB limit. The 8B evaluation CPU/RAM/walltime settings
are now part of the model profile so the larger allocation is reproducible
directly from the launcher. Inputs and training hyperparameters are unchanged.
Cancelled job IDs and the replacement queue will be recorded in `jobs.json`.
No completed or running research attempt is replaced.

## Second submission (superseded 11 December)

All first-submission jobs were confirmed pending and cancelled at 15:58:59 CET;
`sacct` shows no start time for any. No GPU execution or training output was
lost. Replacement uses clean immutable revision
`8447ce09fd36ff321b035986dc53f1f82d6d0b7b`, checkout
`/scratch/dejean/apertus-8b-2026-12-10/attempt2/checkout`, smoke root
`/scratch/dejean/apertus-8b-2026-12-10/attempt2/smoke`, and full output
`/scratch/dejean/runs/2026-12-10-matched-8b-seed42-attempt2`. The already
verified model directory stays at
`/scratch/dejean/apertus-8b-2026-12-10/models/legacy-8b`.

Commands are the same launcher invocations above with these replacement paths,
`PREREQUISITE_JOB=5265325`, and private `JUDGE_KEY_FILE=<attempt2>/.judge-key`.
The larger evaluation allocation now comes directly from [profile.json](profile.json);
no scheduler resource override is required. `jobs.json` preserves both attempts
and their dependencies. The total-device monitor covers both MT arms, SFT and
checkpoint exports; instantaneous PyTorch peak reservations are also retained.
Shell syntax checks passed after the launcher-only correction; the Python
training implementation and previously checked CPU artifact validation are
unchanged. The 8B runtime remains unmeasured and the 1–3 day/arm estimate remains
provisional, plus queue time.

## Evaluation changed to 600 tokens

Pending evaluations `5265334`, `5265337` and comparison `5265338` were cancelled
before allocation at 16:46:30 CET. Replacements are `5265648`, `5265649` and
`5265650`; they depend on the same original SFT jobs. Each 8B evaluation now has
one L40S, eight CPUs, 40 GiB RAM and twelve hours, with generation batch 1.
The separate evaluation checkout is at revision
`e984e9363a04781c4b7375881a63b97c482031ca`. Training/smoke source remains
`8447ce09fd36ff321b035986dc53f1f82d6d0b7b`. See the
[600-token protocol](../2026-12-10-eval-600/README.md); this cap is a deliberate
project choice and does not match Minionese's published 512-token setting.

## Superseded by direct full training (11 December)

The remaining test-gated jobs were cancelled before allocation. The active
8B baseline MT/SFT/eval chain is 5275571 / 5275572 / 5275573; annotated is
5275574 / 5275575 / 5275576, comparison 5275577. Both full MT jobs have no
prerequisite memory-test dependency. They retain four GPUs and add explicit
microbatch gradient synchronization to keep FSDP gradient storage sharded.
[Active direct-run record](../2026-12-11-direct-model-runs/README.md) documents
why the standard FP32 training state cannot fit on two 48 GB GPUs.
