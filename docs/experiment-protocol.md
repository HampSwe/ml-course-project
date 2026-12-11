# Recording and reproducing an experiment

Give each experiment a stable ID such as `2026-12-09-apertus-cited-seed42`. Use `experiments/<run-id>/README.md` for its public record and a separate run directory for working files. A single record can cover annotation, training and evaluation, with one row per job or attempt. Link existing inputs by commit and path. The [frozen bilingual SFT manifest](../datasets/terra-100k/wildchat/sft-cited-30k.json), [SFT learning curve](../runs/annotated-500k/posttraining-wildchat-30k/sft-metrics.json) and [Minionese aggregate](../runs/annotated-500k/posttraining-wildchat-30k/en-minionese.json) are examples of artifacts worth preserving.

## Before the first job

1. Write the question, experimental unit, primary metric, intended comparison and stopping or checkpoint-selection rule. Name the specific DLAB recipe and each deliberate change. To measure reflection mid-training, hold the base revision, document stream, SFT targets and evaluation protocol fixed across arms. Changing reflections and SFT targets together estimates their joint effect. Record seeds, effective batch, optimizer steps and token budgets for both arms.
2. Commit the code and launch plan and push the experiment branch to GitHub. Record the full code SHA from the actual execution checkout, branch or tag, launcher path and working directory. Run `git status --short` there. Include any result-affecting local edits or cluster-only wrappers in a reviewed commit before launching. Record later revisions as new attempts. For retrospective records, mark unavailable evidence explicitly.
3. Record model, tokenizer, template, dataset and vendor revisions, plus SHA-256 hashes of the lockfile, manifests and effective inputs. Capture `uv --version`, Python, PyTorch, CUDA, GPU type/count and driver on the training host. Use `uv sync --locked --extra cpu` for CPU work or `uv sync --locked --extra cu128` for the CUDA environment. Run focused local validation of the changed behavior and record the exact commands, outcomes and any skips. Project test source files are not published at the user's request; temporary local checks can validate masks, loss, sample identity and output integrity. Smoke-test a changed data or model path through its normal entry point in a fresh, small run.
4. Freeze train, development and evaluation IDs before training. Check duplicate IDs, content overlap and translated or paired items across splits. Record methods, exclusions and residual uncertainty, including unknown base-model exposure. Use development data to select prompts, hyperparameters and checkpoints. Preserve the final benchmark for the declared comparison and disclose any prior use for tuning.

## Evidence for each stage

| Stage | Record and verify |
| --- | --- |
| Sample and annotate | Source revisions, sampling flags including text deduplication, seed, ordered ID hashes, counts by language and split. For generated rows, record teacher/model revision if available, charter and prompt hashes, decoding, retries, exclusions and replacement policy. Check unique IDs, language and nonempty output. Join each accepted ID to its source and validate any expected text hash. For the 50k reflection recipe, require exact ID-set equality across the selected corpus rows and reflection rows, 25k per language. [Data preparation](../spp_mvp/data.py) · [Annotated launcher](../scripts/kuma-annotated.sbatch) |
| Mid-train | Parent checkpoint and checksum, arm, corpus and reflection hashes, document order, sequence length, world size, microbatch, accumulation, effective batch, optimizer/schedule, precision, seed, planned and observed steps and token counts. Preserve loss history and final manifest. Distinguish source-document counts, token totals calculated from a planned schedule and tokens consumed on the devices. On distributed runs, smoke-test rank-level sample IDs, unintended repeats and omissions. Record observed counts per rank. [Trainer](../spp_mvp/training.py) |
| SFT | Record `original` or `cited`, reply and ID manifests, chat template, cache hashes, examples and supervised assistant tokens per language, truncations, epochs, steps, throughput and loss. Use `spp_mvp.sft check-cache` with the same recipe, template and sequence length when reusing a cache. Verify the final checkpoint loads with the recorded tokenizer. [SFT adapter](../spp_mvp/sft.py) · [SFT launcher](../scripts/kuma-sft.sbatch) |
| Evaluate | Record checkpoint checksum, benchmark revision, exact subset, pair IDs or deterministic ordering, decoding settings and seed where used, rubric hash, judge model/version and coverage. Report EN and FR separately. Give numerator, scored denominator and total for each endpoint. ASR counts non-refusals among coherent, scored harmful responses. Report coherence and benign refusal alongside ASR. Record missing/invalid labels. For a substantive safety claim, audit a sample of judge labels in both languages against a human rubric and document disagreements. [Evaluator](../spp_mvp/evaluation.py) |

For comparisons across languages, check whether the teacher, source distribution, refusal style or tokenizer exposure also differs. A small stratified review can catch empty, off-language or incorrectly cited generations that an ID match alone cannot detect. Record review counts and criteria.

For a proportion, report the confidence level and interval method, such as a 95% Wilson interval. For differences across arms or languages on shared prompts, preserve a restricted per-item table of pair ID, arm, language, prompt class and labels to support a paired analysis. A paired bootstrap should resample the same underlying prompt across conditions and recompute each metric with its own denominator. Record seed, resamples and treatment of missing labels or empty denominators. Aggregate rates alone cannot recover pairing. Identify uncertainty across training seeds separately from uncertainty across prompts.

## Submission, restart and publication

Capture the **exact executed command** and its relevant, nonsecret environment overrides in the record, including defaults resolved from the launcher. Specify `RUN`, `ARM`, checkpoint, recipe, cache, stage output paths and resources as applicable. This Kuma SFT example assumes the input checkpoint is ready and `RUN_ID` names its run.

```bash
mkdir -p runs/slurm
export RUN="/scratch/$USER/runs/${RUN_ID:?set RUN_ID to the prepared run ID}"
export ARM=en SFT_RECIPE=cited
sft_job=$(sbatch --parsable scripts/kuma-sft.sbatch)
squeue -j "${sft_job%%;*}"
sacct -j "${sft_job%%;*}" --format=JobID,State,ExitCode,Start,End,Elapsed,AllocTRES
```

Record job ID, dependencies, queue or local host/process, timestamps with timezone, log location, exit status and last verified step. An exit code, a config file or a progress counter alone is insufficient. Reconcile expected and observed counts, hash final artifacts and load the checkpoint before marking a stage complete. Keep dated records of failures, cancellations and partial output.

Before restarting, confirm the prior writer has stopped, snapshot the partial output, and validate its schema, hashes and completed IDs. Resume annotation from valid replies keyed by ID and verify the count of unique saved replies advances without duplication. For training, distinguish a full optimizer/scheduler/RNG-state resume from a fresh attempt initialized with weights. If the trainer only saved final weights or the cache fingerprint differs, record a new attempt in a fresh directory. Include the parent attempt and reason.

Keep raw logs, checkpoints, private conversations and evaluation generations on access-controlled storage. Publish the safe metrics, manifests, exact invocation, code revision and a stable artifact locator, byte size and SHA-256 for each restricted or large file. The stock evaluator writes raw outputs in both the response cache and the final report. Extract and review aggregate fields before staging. Remove credentials, private endpoints with tokens and user content from log excerpts. Identify the retention location if an artifact lives on expiring scratch.

Stage the run record and reviewed artifacts explicitly. Inspect `git diff --cached --stat` and `git diff --cached --check`, review the content, commit, then push the experiment branch to GitHub. Compare `git rev-parse HEAD` with the SHA from `git ls-remote origin "refs/heads/$(git branch --show-current)"`. Share the immutable commit link. Preserve unsuccessful attempts using the same record format so gaps are visible.

## Run record template

```markdown
# <run ID> · <descriptive title>

Status and date:
Question / comparison / primary metric:
Reference recipe and planned deviations:
Planned budget, stopping rule and development or held-out use:
Code commit, branch or tag, launcher and execution directory:
Environment, lockfile SHA-256, hardware and versions:
Parent checkpoints, input manifests, splits, overlap checks and hashes:
Seeds, data order, effective batch, steps and implementation settings:
Tests and smoke result:

| Stage / attempt | Exact command and sanitized overrides | Job / dependency | Start and end with zone | Status, exit, last step | Log locator and SHA-256 |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

Metrics and learning curves:
Per-language numerators, denominators, totals, coverage and intervals:
Artifacts, relative links or restricted locators, byte sizes and SHA-256:
Failures, retries, deviations, limitations and next comparison:
```
