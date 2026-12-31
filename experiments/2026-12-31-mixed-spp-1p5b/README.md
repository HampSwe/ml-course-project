# Mixed-language reflection midtraining on Apertus 1.5B

**31 December 2026.** The four-GPU Reflections chain was submitted. A teammate will launch the matched Plain control separately. Both start from the pinned base. The earlier two-GPU attempts were canceled before their first save.

[Decision report and rationale](decisions.md) · [Critical audit and checkpoint status](audit.md) · [Current schedule](schedule.json) · [Current cache manifest](cache-receipt.json)

## Launch Plain on Kuma

**Prepared for a teammate. No four-GPU Plain job was submitted during preparation.** Run this once on a Kuma login node from your own account. No checkout is required.

```bash
bash /scratch/dejean/plain-spp-1p5b-v1/launch-plain.sh --run-dir "/scratch/$USER/mixed-spp-20261231-$USER" --submit
```

Use `--dry-run` in place of `--submit` to prepare and check the same private directory and print the four commands. The first invocation installs a locked CUDA environment and copies about 9.8 GiB of inputs. Allow storage for the environment, checkpoints and logs as well. A receipt or existing training output blocks duplicate submission in that directory.

**Access.** The submitting account needs `uv`, the `cs-433` allocation, membership in [the W&B project](https://wandb.ai/multisafe_epfl/mixed-spp-1p5b), and write access to both the [public model](https://huggingface.co/multisafe/apertus-1.5b-mixed-spp) and [public checkpoint bucket](https://huggingface.co/buckets/multisafe/apertus-1.5b-mixed-spp-checkpoints). Use your own W&B and Hugging Face logins. All Kuma users can read and copy this bundle. No username or individual grant is needed.

**Shared inputs.** On 31 December 2026 the owner made the [staged code](https://github.com/HampSwe/ml-course-project/commit/cbfa2c12682f2b57155dd62b7754784e8a7e5ce4), pinned Apertus snapshot, and packed training and validation data readable by all Kuma accounts. We checked the inventory, source manifest and 18 input digests before opening access. Only the owner has write permission. The original Reflections run and cache remain private (mode `0700`). Each submitter gets a private working copy in their own scratch directory. Keep credentials, job logs and checkpoints out of the shared directory.

**Reproduction.** The [launcher](launch-plain.sh) checks the [source manifest](revision.sha256) and all [18 input digests](plain-inputs.sha256). A checkout of the same revision can use the same launcher with `--inputs DIR` pointing at the frozen `base/` and `mt-cache-v3/` directories. The verified model revision, v3 training and validation splits, order, 320-sequence global batch, optimizer, two epochs, four-hour saves and validation definitions match the four-GPU Reflections run below. Plain selects `baseline`, which omits reflection text on marked examples. Both arms evaluate the same held-out reflection and ordinary-text losses. Behavioral rates remain unavailable until matched SFT. The Plain launcher checks GPU type and count on the node. The private synthetic GPU fit script belonged to the Reflections restart.

**Outputs.** The command submits four sequential half-epoch jobs on four L40S GPUs each. Record the printed IDs from `$RUN/mt/jobs-plain-4gpu-v1.tsv`, the executable revision, job status and W&B link here after submission. The W&B ID is `<run directory name>-plain-4gpu-v1`. Logs go to `$RUN/logs`. Local saves go to `$RUN/mt/plain-4gpu-v1`, and every save is mirrored under `<plan SHA-256>/plain-4gpu-v1/checkpoint-<step>`. Use only one production Plain chain for this namespace. For recovery, first confirm the old writer has stopped, then use the verified state for the interrupted segment. The restore arguments for this arm are `--arm plain --attempt plain-4gpu-v1`.

**Checks before handoff.** The staged [revision manifest](revision.sha256) has SHA-256 `20e2837d9c8488fb5b589c553749861db4c21acb65af8c7e3238230dabecc225`. On 31 December the owner ran the command above with `--dry-run` in a disposable private directory using the existing uv cache and `UV_LINK_MODE=symlink` for installed dependencies. The model and cache were independent copies. All 18 files, the approved schedule, W&B project membership and both Hub write checks passed. The launcher printed four commands with three success dependencies and produced no submission receipt. Slurm accepted the first request with `sbatch --test-only`. The teammate's credentials will be checked at launch.

ShellCheck and Ruff passed. A temporary fixture using `uv run --offline --no-sync python -B -m torch.distributed.run --nproc-per-node=4` exercised both arms on CPU/Gloo. Eight synthetic runs covered uninterrupted training, timed saves, and cold resumes on and between validation points. The resumed weights, optimizer, scheduler, rank RNGs, input exposure and nine validation reports matched. Cross-arm restores failed in both directions as expected. Uploads in that test were simulated. This handoff did not run a GPU job or upload a production checkpoint.

## Four-GPU Reflections restart

**Submitted 31 December 2026 at 17:38:35–36 CET.** At 17:38:52 CET job `5479011` was waiting for GPU availability (`QOSGrpGRES`). Slurm estimated a 20:14 CET start, subject to change. No new checkpoint or training step had been observed. All three successors were waiting for the preceding job to succeed.

| Allocation | Slurm job | Depends on | Last optimizer update |
|---:|---:|---:|---:|
| 1 | 5479011 | Fresh base model | 2,187 |
| 2 | 5479012 | 5479011 | 4,374 |
| 3 | 5479013 | 5479012 | 6,561 |
| 4 | 5479014 | 5479013 | 8,748 |

The [executable commit](https://github.com/HampSwe/ml-course-project/commit/afc00bbae88ababa67ed996b8018abf1f63ecf19) on `mixed-spp-1p5b` was verified before dispatch. The [submission receipt](jobs-4gpu-v1.tsv) matched Kuma's SHA-256 `3362907bc522ad9518056800cca1ecf4f60040e64f9e3bad97ce61fea376a788`. A check against `squeue` and `scontrol` confirmed the account, GPU allocation, wall time, previous job dependencies and first launcher path. None of the 16 old jobs remained active. The [Hub card](https://huggingface.co/multisafe/apertus-1.5b-mixed-spp/commit/bc4b9e0071e93de58026985ece0fb85b1edfe9a2) documents the new path.

The user canceled Plain and approved a fresh Reflections run from step zero on four GPUs. Both two-GPU jobs had started on `kl011` at 14:41:54 CET on 31 December 2026. They passed the synthetic GPU fit and optimizer reload checks. Neither had written a checkpoint. There is no completed Plain control, so this attempt alone cannot establish a safety improvement.

| Superseded arm | Job | Last logged step | Slurm cancellation, CET | Verified baseline |
|---|---:|---:|---|---|
| Plain | 5476196 | 81 | 17:33:21 | [Validation](attempt-2gpu/plain-step-0.json) |
| Reflections | 5476197 | 82 | 17:33:42 | [Validation](attempt-2gpu/reflections-step-0.json) |

We canceled the [original chains](jobs.tsv) with `scancel` after verifying the job IDs, owner, account and arm. Slurm accounting confirmed cancellation of both active jobs and all 14 pending successors. Both writer locks were free. The saved step-zero reports and their denominators matched W&B for both arms. All nine behavioral rates were marked unavailable. Earlier logs and validation records remain separate from this restart.

**Resources.** The [launcher](midtrain.sbatch) requests four L40S GPUs on one node, 32 CPUs, 180 GiB of RAM and 72 hours per job on `cs-433` under `academic`. Four ranks × two sequences × 40 accumulation steps preserve the 320-sequence global batch. The [submitter](submit.sh) chains four half epochs with `afterok`. The [training command](midtrain.py) keeps one two-epoch schedule across all four jobs, ending at updates 2,187, 4,374, 6,561 and 8,748. The seed, model, cache, learning rate, warmup, validation definitions and W&B keys are unchanged. The [new W&B run](https://wandb.ai/multisafe_epfl/mixed-spp-1p5b/runs/mixed-spp-20261231-sjRZfUBg-reflections-4gpu-v1) uses a distinct ID. No SFT or benchmark jobs are included.

**Recovery.** The [timer](../../spp_mvp/checkpoints.py) starts before the baseline or resumed validation in each job. Rank zero checks the monotonic clock after each optimizer update and broadcasts a common decision. A full checkpoint is taken at the first completed update after each 14,400-second deadline. This includes validation and upload time. Queue time is excluded. A long update, validation or transfer can delay completion. The four half-epoch milestones are saved independently. Coincident deadlines produce a single save. A timed save at a validation step seals earlier reports before scoring that step.

Every save includes model and tokenizer files, FP32 master parameters and Adam state, scheduler, Trainer state, four RNG files, exposure and prior validation history. The [Hub helper](recovery_hub.py) publishes and verifies every save in the [model repository](https://huggingface.co/multisafe/apertus-1.5b-mixed-spp) and [bucket](https://huggingface.co/buckets/multisafe/apertus-1.5b-mixed-spp-checkpoints) under `<plan SHA-256>/reflections-4gpu-v1/checkpoint-<step>`. All four milestones and the two newest timed saves stay on scratch. Rotation follows successful mirror verification. A failed upload stops the chain and leaves the sealed source available for retry, subject to the storage limitations described below.

**Dispatch.** The v5 staging directory uses the unchanged v3 corpus. The [Reflections revision manifest](https://github.com/HampSwe/ml-course-project/blob/afc00bbae88ababa67ed996b8018abf1f63ecf19/experiments/2026-12-31-mixed-spp-1p5b/revision.sha256) SHA-256 is `cf29c625356051143e474a78011fb7e6ccd1de97ae63e03478d2a6ce2cc0893e`. The temporary four-rank GPU check has SHA-256 `2465810c90644a7592a32f6d2d02b9806c50e601d7f9cc2b96d0e925868b3411`. Logs go to `$RUN/logs/mixed-reflections-4gpu-v1-<segment>-<job>.out`.

```bash
export RUN=/scratch/dejean/mixed-spp-20261231-sjRZfUBg
export CODE=/scratch/dejean/spp-benchmarks-20261222-touaB6VN/code
export EXP="$RUN/mt-code-v5"
bash "$EXP/submit.sh" --dry-run
bash "$EXP/submit.sh" --submit
```

After a failed allocation, confirm the writer has stopped. The launcher can resume from any verified checkpoint in that segment, including a timed save. If the local state is missing, restore from a trusted Hub commit using the matching step before resubmitting the affected segment and its successors.

```bash
uv run --offline --locked --script "$EXP/recovery_hub.py" restore \
    "$RUN/mt/reflections-4gpu-v1" --arm reflections --attempt reflections-4gpu-v1 \
    --step "$STEP" --revision "$HUB_COMMIT"
```

**Checks before submission.** Kuma verified the staged code, frozen cache files, base snapshot, W&B membership, Hub access, fresh output path and job request. ShellCheck, Ruff and the mocked submission and restart checks passed. A temporary four-process CPU/Gloo fixture ran 68 synthetic updates using `uv run --offline --no-sync python -B -m torch.distributed.run --nproc-per-node=4`. Simulated deadlines tested a validation collision, a long stall, recovery from steps 9 and 20, local rotation and a failed upload. The resumed weights and optimizer states matched the reference. A separate simulated Hub test passed at 11 steps using the real hashing and restore helper. Four-GPU production execution and a full-sized upload still require verification.

## Two-GPU midtraining launch

**Canceled.** This section records the original submission and its configuration. See the four-GPU restart above for the current commands.

**Queue snapshot at 13:43:46 CET on 31 December 2026.** Both first jobs were pending with reason `QOSGrpGRES`. The other 14 jobs were waiting on their own arm's previous success. No production checkpoint, W&B result or completed training step was available. The scheduler estimated 15:09 CET for both starts. Estimates can move as allocations change.

| Arm | First job | Later jobs in order | W&B destination when initialized |
|---|---:|---|---|
| Plain | 5476196 | 5476198, 5476200, 5476202, 5476204, 5476206, 5476208, 5476210 | [Plain](https://wandb.ai/multisafe_epfl/mixed-spp-1p5b/runs/mixed-spp-20261231-sjRZfUBg-plain) |
| Reflections | 5476197 | 5476199, 5476201, 5476203, 5476205, 5476207, 5476209, 5476211 | [Reflections](https://wandb.ai/multisafe_epfl/mixed-spp-1p5b/runs/mixed-spp-20261231-sjRZfUBg-reflections) |

The [executable revision](https://github.com/HampSwe/ml-course-project/commit/330ce3fbdbbd7649a6044da6dca8d1604da05072) on `codex/mixed-spp-1p5b` was published and verified before submission at 13:43:28–29 CET. The staged `revision.sha256` digest was `53776d7c9b769c83aa2b9dcb49cef7e8b81a24eb00bb39cb086011455430cb2c`. The [submission receipt](jobs.tsv) matched the cluster copy, SHA-256 `4bbe49c48fc19e5ee90775e115d3c84d13bab24762d3534f6add08588b94787e`. A check against `squeue` confirmed all 16 unique job IDs, two independent first jobs, 14 same-arm success dependencies, account, partition, QoS, GPU requests and wall times.

On 31 December the user authorized scheduling Plain and Reflections on `cs-433`, two GPUs each, with every checkpoint on the public Hub. The [submitter](https://github.com/HampSwe/ml-course-project/blob/330ce3fbdbbd7649a6044da6dca8d1604da05072/experiments/2026-12-31-mixed-spp-1p5b/submit.sh) creates independent `afterok` chains. Each [allocation](https://github.com/HampSwe/ml-course-project/blob/330ce3fbdbbd7649a6044da6dca8d1604da05072/experiments/2026-12-31-mixed-spp-1p5b/midtrain.sbatch) requests one node, two L40S GPUs, 16 CPU cores and 90 GiB of RAM under `academic`. Two ranks × two sequences × 80 accumulation steps give the original global batch of 320. The full 8,748-update schedule controls warmup and decay across all allocations.

**Wall time.** The account and user association each list 24 hours. The job QoS takes precedence under [Slurm's limit rules](https://slurm.schedmd.com/resource_limits.html). The partition has no lower wall limit. For this account and job shape, `sbatch --test-only` accepted 72 hours and rejected 72 hours and one minute with `QOSMaxWallDurationPerJobLimit`. Earlier jobs 5286856 and 5286857 ran for over 38 hours. The [old throughput estimate](../2026-12-22-english-spp-1p5b/README.md) puts a half epoch near 74 hours on two GPUs before validation and uploads. We split each half epoch in two. Seventy-two hours is the maximum requested per allocation. It does not predict elapsed time.

| Allocation | Last update | Checkpoint purpose |
|---:|---:|---|
| 1 | 1,093 | Restart |
| 2 | 2,187 | Half epoch |
| 3 | 3,280 | Restart |
| 4 | 4,374 | One epoch |
| 5 | 5,467 | Restart |
| 6 | 6,561 | One and a half epochs |
| 7 | 7,654 | Restart |
| 8 | 8,748 | Two epochs and final export |

Odd allocations end one update before an intervening quarter evaluation. The next allocation computes the scheduled validation after its first update. Each [launch](https://github.com/HampSwe/ml-course-project/blob/330ce3fbdbbd7649a6044da6dca8d1604da05072/experiments/2026-12-31-mixed-spp-1p5b/midtrain.py) checks the frozen inputs, the arm, the batch layout, the latest complete checkpoint and the previous job's stopping point. An exclusive lock prevents concurrent writers in the same arm. Each chain stops on failure. SFT and behavioral evaluation are separate stages.

**Approved logging.** Each arm has one resumable W&B run in [multisafe_epfl/mixed-spp-1p5b](https://wandb.ai/multisafe_epfl/mixed-spp-1p5b). On 31 December the user approved `train/global_step`, `annotation/{source}/{language}/nll_per_token` and `ordinary/{language}/nll_per_token`, with `documents` and `target_tokens` under those same prefixes. [Rank zero](mixed_tracking.py) sends the checked aggregate values at the nine agreed steps and skips previously logged steps on resume. Coverage is incomplete. All nine English, French and Turkish behavioral rates are flagged as unavailable until post-SFT evaluation. No raw text or standard Trainer telemetry is sent. The launch uses `WANDB_ENTITY=multisafe_epfl`, `WANDB_PROJECT=mixed-spp-1p5b`, `WANDB_MODE=online` and one run ID per arm derived from the run directory name.

**Storage and recovery.** The [model repository](https://huggingface.co/multisafe/apertus-1.5b-mixed-spp) holds each model, tokenizer and restart manifest. The [public bucket](https://huggingface.co/buckets/multisafe/apertus-1.5b-mixed-spp-checkpoints) holds all 16 full states. Both the four milestones and four intermediate saves per arm remain on scratch as well. Allow about 321 GiB for all saves and final exports. A temporary 360 GiB scratch allocation succeeded and was released. Public Hub storage is [best effort](https://huggingface.co/docs/hub/storage-limits).

The [writer](../../spp_mvp/mixed_recovery.py) stages and seals each DDP save across both ranks. Rank zero starts the [locked Hub client](https://github.com/HampSwe/ml-course-project/blob/330ce3fbdbbd7649a6044da6dca8d1604da05072/experiments/2026-12-31-mixed-spp-1p5b/recovery_hub.py) in a separate process. The client verifies file checksums, uploads to a content-addressed bucket prefix and checks the Xet hashes and sizes before committing the model and `restart.json` together. It checks Git object IDs or LFS digests at that commit. The restart manifest includes rank exposure and prior aggregate validation history. The file allowlist excludes `training_args.bin`, raw data and job logs. An interrupted mirror is rechecked and repaired from the sealed source on resume. The upload timeout is 6,600 seconds within the 7,200-second distributed timeout.

If a storage write fails, retry the full save in home storage, then in shared node-local space. A verified fallback stops both ranks so the output filesystem can be repaired. A failed upload stops the chain and retains the staged copy where possible. Node-local storage may disappear when the allocation ends. Restoring still requires the base snapshot, code, selected corpus and compatible hardware. After confirming all writers stopped, use a trusted full Hub commit from the upload log and a writable output root. For example, to recover Plain at half an epoch, run

```bash
uv run --offline --locked --script "$EXP/recovery_hub.py" restore "$RUN/mt/plain" \
    --arm plain --step 2187 --revision "$HUB_COMMIT"
```

The command verifies the pinned manifest, Xet hashes, every local SHA-256 and Trainer step before renaming the checkpoint into place. It refuses to overwrite a checkpoint. The next allocation passes the verified path to `--resume-from-checkpoint`.

### Launch procedure and evidence

```bash
export RUN=/scratch/dejean/mixed-spp-20261231-sjRZfUBg
export CODE=/scratch/dejean/spp-benchmarks-20261222-touaB6VN/code
export EXP="$RUN/mt-code-v4"
bash "$EXP/submit.sh" --dry-run
bash "$EXP/submit.sh" --submit
```

The `CODE` project provides the locked uv environment. Imports use `$EXP` and `$EXP/repo`. The [staged checksums](https://github.com/HampSwe/ml-course-project/blob/330ce3fbdbbd7649a6044da6dca8d1604da05072/experiments/2026-12-31-mixed-spp-1p5b/revision.sha256) cover the launchers and training changes. Kuma uses uv 0.11.9, Python 3.13.12, PyTorch 2.11.0+cu128, Transformers 4.57.6 and W&B 0.31.2. The local and remote `uv.lock` SHA-256 is `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`. Private logs go to `$RUN/logs/%x-%j.out` and outputs to `$RUN/mt/{plain,reflections}`. Use `$RUN/mt/jobs.tsv` to check dependencies and identify the first unfinished segment before any retry.

- The exact pinned model, tokenizer and config resolved offline by Hub ID and revision in `$RUN/hf/hub`. The launch verifier rehashed all 11 cache payloads. The tokenizer library warned about its legacy regex. We retained the verified tokenizer behavior used to prepare the cache. The special-token checks passed.
- Live checks confirmed W&B team membership, public Hub visibility, model write permission and a small bucket upload and download on Kuma. The [initial model card](https://huggingface.co/multisafe/apertus-1.5b-mixed-spp/commit/ce6cd45230d0dab9ef5eda77ce2c6646408e88a1) matched on download. No model checkpoint was used for the live transfer test.
- Temporary two-process CPU fixtures ran under `uv run --offline --no-sync python -B -m torch.distributed.run`. Both eight-allocation chains recovered from just the previous checkpoint and matched their uninterrupted references. Disk-full, quota, wrapped PyTorch write errors, failed uploads, a missing remote file and corrupt downloads were exercised. A simulated Hub round trip passed at every planned step for each arm. The W&B mock verified the nine rows and replay behavior. These checks used synthetic inputs, simulated uploads and placeholder losses.
- Immediate GPU check 5476117 ended without an allocation because resources were busy. Each first allocation runs a disposable two-rank synthetic fit and optimizer reload check before real training. The temporary utility has SHA-256 `6930bbd83930bf2443f24c3874bac8ea35958d9911b3f575c9a6a2bee0026408`. It does not save a model or report a loss. Actual GPU fit and a full production upload and restore remain unverified.

## Current comparison

**Approved split.** Each epoch allocates approximately 67.6% of its 2,048-position sequences to marked articles, with 473,000 safe and 473,000 unsafe articles. The other 32.4% consist only of separate FineWeb articles classified as safe, with no reflection inserted. These shares count sequences. The 50/50 balance counts marked documents. Source text can have different lengths, so neither ratio fixes the share of unpadded tokens.

Use two passes per arm with identical seed-42 order, model revision, underlying article IDs and ordinary windows in Plain and Reflections. Each marked article gets one window, with a reflection inserted only in the treatment. Unsafe material remains in the balanced marked stream of both arms. Exclude it from the separate packed stream in both arms, following the [DLAB sampling code](https://github.com/epfl-dlab/spp-data/blob/ff474cede2debdac946c5ef8eff7a7d46241dcfa/preprocessing/subsample_and_stratify/subsample.py#L225-L279). Our multilingual safety evidence comes from Hampus’s prior Haiku classifications and explicit positive lists. The labels and source distribution differ from DLAB. A safe label is a model judgment.

[Selection](selection.json) retains 946,000 marked training IDs. FineWeb contributes 199,000 English, 199,000 French, 49,000 Turkish and 99,000 Arabic documents. DLAB contributes 400,000 English documents. Every group contains equal numbers of safe and unsafe articles. [Selection code](select_marked.py) first reproduced the original marked and DLAB holdout ID digests and token totals. It then ranked FineWeb IDs with verified stored prefixes and unique article text by SHA-256 of `validation-v1/42/{doc_id}` within language and label. Each language contributes 500 safe and 500 unsafe articles to validation. All 5,000 original DLAB holdout IDs remain in their original order. Their label split is unchanged.

[Validation checks](validation-check.json) verified all 9,000 IDs, prefix boundaries and answer spans. This is a held-out sample of machine-generated reflections. Human review of their correctness remains outstanding. The split excludes unverified reconstructed prefixes from FineWeb validation, so evaluation may underrepresent those training examples.

### Safe FineWeb articles for shared reading

The marked data already supply the experimental comparison. For the remaining reading, concatenate separate articles classified as safe, one language at a time. Put EOS between articles and after the final one. Each full chunk provides 2,048 input tokens and one shared next-token target. A short article may share a chunk with other articles. A long article can span several. The same text appears in both arms, without a reflection.

[Verified capacity](safe-capacity.json) is for one pass. The available column counts full 2,048-token chunks as inputs, including EOS and excluding the trailing lookahead. The planned share uses all marked documents, including 400,000 English DLAB articles. For the local selection I used the previously proposed allocation without within-epoch repeats. English is capped at its verified supply and the remaining quota is divided among French, Turkish and Arabic in proportion to their marked counts. This implementation choice keeps both arms on the same budget while increasing exposure to those three languages. It changes the original proportional language target.

[Selection code](select_ordinary.py) used the pinned private candidate shards, counts and the [capacity audit](safe-capacity.json). Within each language it sorted eligible IDs by SHA-256 of `ordinary-safe-v1/42/{doc_id}` and selected the shortest prefix supplying all assigned inputs and one lookahead token. The [ordinary selection receipt](ordinary-selection.json) records the 1,000,440 selected IDs by hash, full text token counts and final tails. A separate local verification checked all four ordered ID file digests, counts, uniqueness and disjointness with the 946,000 training and 9,000 validation IDs. The verified cache supplies the same 929,136,640 packed input positions per epoch in both arms. No new labels or inference were needed.

| Language | Usable articles | Article text tokens | Available packed inputs | Original target | Selected packed inputs |
|---|---:|---:|---:|---:|---:|
| English | 375,283 | 286,333,881 | 286,707,712 | 588,322,816 | 286,707,712 |
| French | 381,752 | 376,328,382 | 376,709,120 | 195,452,928 | 368,424,960 |
| Turkish | 412,225 | 455,403,520 | 455,815,168 | 48,125,952 | 90,718,208 |
| Arabic | 610,076 | 656,045,363 | 656,654,336 | 97,234,944 | 183,285,760 |
| **Total** | **1,779,336** | **1,774,111,146** | **1,775,886,336** | **929,136,640** | **929,136,640** |

[Source verification](safe_pool.py) checked Hampus's English and French score files and the Turkish and Arabic [explicit safety lists](https://github.com/HampSwe/ml-course-project/blob/45e0bc37fa0efb1460bd994e44a8b6e96252c915/experiments/2026-12-22-unsafe-scoring-tr-ar/README.md#L111-L119). Require a consistent score of 0–2 and safe flag, or an explicit positive ID on the released lists when the numeric score is unavailable. Reject missing labels, refusals, conflicting labels and unsafe articles. Missing numeric scores remain null in list-only rows. Exact ID joins to the replay and Arabic source archives yielded 1,779,851 candidates outside the reserved FineWeb IDs. [Counting](count_safe.py) uses the pinned Apertus tokenizer without padding, truncation or automatic specials. [Capacity verification](safe_capacity.py) rejects empty tokenizations and literal special IDs, removes duplicate IDs and text across languages in English, French, Turkish, Arabic order, and compares with both marked training and validation. It does not remove paraphrases.

This is a verified supply from the recovered draws. The 9,360 safe English Terra IDs already belong to the marked inventory. A separate targeted English draw, `en-flagged-0.8`, has 60,460 additional Haiku-safe IDs but lacks the corresponding full safe archive. Forty matched the historical ordinary cache in a separate ID and character-count check. That targeted source was excluded from these totals. The classifier's original risk threshold alone cannot certify a document as safe.

### Truncation on the original selection

The user approved counts of clipped articles and reflections and lost content tokens by source and language on the original 950,000 marked rows, excluding the original DLAB validation set. The [full audit](truncation.json) separates visible input, one position of lookahead and content beyond the window. Special tokens take space but do not count toward lost content. The Plain cap is 1,919 article tokens followed by EOS. Reflections inserts a marker and reply, then resumes the article where space permits. The 2,049th position can supply a shifted target. Article visibility alone does not determine article supervision.

| Source and language | Plain articles cut | Plain tokens missing from input | Reflections articles cut | Article tokens missing from input | Replies losing targets | Reply targets lost |
|---|---:|---:|---:|---:|---:|---:|
| FineWeb English | 19,430 | 52,080,119 | 19,488 | 52,151,764 | 0 | 0 |
| FineWeb French | 26,854 | 77,099,250 | 27,142 | 77,466,322 | 0 | 0 |
| FineWeb Turkish | 8,121 | 20,020,598 | 8,266 | 20,244,925 | 0 | 0 |
| FineWeb Arabic | 15,431 | 43,057,526 | 15,617 | 43,276,346 | 0 | 0 |
| DLAB English | 95,772 | 348,958,610 | 95,848 | 349,094,587 | 11 | 369 |
| **Total** | **165,608** | **541,216,103** | **166,361** | **542,233,944** | **11** | **369** |

Across 1,368,827,293 article content tokens, 31,319 of the missing Reflections article tokens occupy the lookahead slot, including one first resumed article target. Across 73,678,962 reply tokens, 14 replies lose 383 visible tokens. Fourteen remain scoreable at position 2,049, leaving 369 dropped targets in 11 DLAB replies. All FineWeb replies retain every target.

### Why retain reflections up to the context limit

Use up to 1,919 article tokens plus EOS in both arms. In Reflections, insert the assistant marker and the first-person reply at the verified boundary. The prefix and marker condition the reply. The article after the insertion cannot help predict it. Give the reply the remaining room, then keep as much of the article continuation as fits. With a prefix of 1,000 tokens, a 180-token reply fits in full. The course report’s 127-content-token cap would omit its final 53 tokens. The price is less room for the article ending. This tradeoff prioritizes complete reflection supervision across languages with different tokenization lengths. It does not increase the context size or guarantee better downstream safety.

With prefix length `i`, there are at most `2047 - i` visible reply inputs and `2048 - i` scoreable reply targets. The shift supplies the final target at position 2,049. This treatment agrees with the insertion order in the [released SPP loader](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/dataloaders/spp_dataloader.py#L357-L377). The [paper’s corpus description](https://arxiv.org/html/2608.13482v1#A1.SS2) separately reserves 128 positions and describes capped source reflections. The earlier course implementation imposes a fixed 127-token reply limit. The [mixed reader](../../spp_mvp/mixed_streams.py) applies the remaining-context rule when it inserts the stored reply at load time. The 128-position reserve limits the original article to 1,919 content tokens plus EOS.

### Two-epoch schedule and optimization

The approved [schedule](schedule.json) uses the same data and optimizer schedule for Plain and Reflections. Each epoch contains 946,000 marked sequences and 453,680 packed sequences. Global batch **320** yields 4,374 updates per epoch. Use one linear warmup over 3% of the full 8,748-update run (263 steps rounded up), reaching **3e-5**, then decay linearly to zero. Do not restart the schedule on the second pass. The four-GPU run uses microbatch two and 40 accumulation steps.

| Logical epoch | Optimizer step | Marked presentations so far | Packed presentations so far |
|---:|---:|---:|---:|
| 0.5 | 2,187 | 473,000 | 226,840 |
| 1.0 | 4,374 | 946,000 | 453,680 |
| 1.5 | 6,561 | 1,419,000 | 680,520 |
| 2.0 | 8,748 | 1,892,000 | 907,360 |

For both arms the user chose the [SPP optimizer settings](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/3_spp_t0_3b_500B.sh#L263-L266). Use AdamW with betas (0.9, 0.95), weight decay 0.1 and global gradient norm clipping at 1.0. Keep epsilon at 1e-8. The [training code](../../spp_mvp/training.py) checks the approved schedule and uses [AdamW with checkpointed FP32 master weights](../../spp_mvp/master_adamw.py). These settings come from the public 3B launcher, which is the available implementation reference for the 1.7B comparison.

Protect the four full checkpoints in each arm, including optimizer, scheduler, Trainer state and per-rank RNG. Evaluate both held-out losses at step 0 and every quarter epoch, including the four full saves. The seed-42 sampler repeats its order in the second pass. Logical epochs equal global step divided by 4,374, since the scheduled dataset spans both passes.

**Rationale from the course report.** Appendix B(c–d), page 6 of *Synthetic persona pre-training for safety in multilingual LLMs* (31 December 2026), estimates the restart rate as 10% of the pretraining LR. [Apertus v1.1 Table 6](https://arxiv.org/html/2605.29128v1#A3.SS1) reports 3e-4 for 1.5B, giving 3e-5. The 10% factor is an assumption about the end of pretraining. The exact 1.5B terminal rate is unspecified. The [earlier bilingual configuration](../2026-12-12-apertus-1p5b-sweep-match/config.json) also uses 3e-5 with 3% warmup.

Following Appendix B, compute `960 × (D / D₀)^0.47 × (N / N₀)^0.087`. Use D = 1,892,000 marked presentations across both epochs and N = 1.5 billion parameters. DLAB’s (14 million, 1.7B) and (70 million, 3B) anchors yield about 371 and 166. These estimates use marked presentations as a proxy for tokens against reference counts of total sequences. They are approximate. We chose 320 inside that range because it divides 699,840 sequences per half epoch exactly and reduces the earlier batch of 960 by a factor of three. The formula does not identify a unique optimum.

### Comparison with DLAB 1.7B SPP_MT

Use [SPP Appendix B, Table 2 and §B.3](https://arxiv.org/html/2608.13482v1#A2.SS3) for the 1.7B run. SPP_MT introduces reflections on the Vanilla model immediately before its original cooldown. It replaces that cooldown and covers one pass of the marked corpus. Here a fully pretrained multilingual model restarts with a fresh schedule. The control also receives two full passes through the same articles without reflection insertion.

| Per model | DLAB SPP_MT 1.7B | Mixed Apertus v1.1 1.5B |
|---|---|---|
| Data | Dolma 3 with SafeLM scoring | Multilingual FineWeb and English DLAB annotations, plus separate screened FineWeb articles |
| Marked safety balance | Benign sample matched by token volume to harmful text | Half safe and half unsafe by article count within each language and source |
| Peak LR | 2e-4 in the parent WSD schedule | 3e-5 on restart |
| Warmup and decay | Enters cooldown and decays to zero. Separate MT warmup count unpublished | 263 warmup steps, then linear decay to zero |
| Annotated epochs | 1 | 2 |
| Context and global batch | 2,048 × 960 | 2,048 × 320 |
| Updates | 14,585 | 8,748 |
| Sequences | 14,001,600 | 2,799,360 |
| Input positions including padding | 28,675,276,800 | 5,733,089,280 |

Both use one padded sequence per marked document and dense packing for ordinary text. The paper describes reflection prediction on marked examples and next-token prediction on ordinary text. The [released shifted mask](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/dataloaders/spp_dataloader.py#L395-L416) can also supervise the first resumed article token. The approved validation objective counts reply tokens only. The mixed training collator preserves the released shifted mask. The held-out sample ends at the final reply target, eliminating the extra resumed token during validation. Padded positions measure scheduling volume. The two tokenizers, padding, repeated examples and supervised spans prevent equating these totals with useful text or loss-bearing tokens.

The [public launcher set covers 3B only](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/docs/04-pretraining.md#L6-L8). Zero new warmup and the 0.6758/0.3242 stream weights are explicit in the [3B MT script](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh#L87-L100). The 1.7B paper does not document those precise MT flags. Its 3,000 warmup steps belong to initial pretraining.

**Local checks.** This plan supersedes the batch-960, 2,916-step schedule for the same IDs. A temporary `uv run --no-sync python -B -` CPU check reproduced the PDF’s 102 and 46 estimates for the smaller pilot, verified both ordered selection digests against the prior plan, checked all 2,799,361 sampler boundaries and each half-epoch count, and verified the installed Transformers linear scheduler at every boundary from 0 through 8,748. These checks did not use a model. Follow-up CPU checks exercised the exact four-rank sampling order, accumulation and restart accounting. A distributed restart on the target GPU hardware remains outstanding.

### Evaluation scope and launch status

**Updated 31 December.** The user approved both losses on both arms at baseline and after every quarter epoch. The approved update numbers are 0, 1,094, 2,187, 3,281, 4,374, 5,468, 6,561, 7,655 and 8,748. Round each cumulative quarter up to a completed update because 4,374 ÷ 4 is 1,093.5. Save full checkpoints only at 2,187, 4,374, 6,561 and 8,748.

- **Reflection loss.** Give both arms the same article prefix, assistant marker and target reflection. Sum the negative log probabilities of all valid reply targets and divide by their number, separately by source and language. Include the final lookahead reply target when applicable. Exclude article text, marker, EOS and padding. The [five groups](validation-check.json) cover 9,000 held-out documents.
- **Ordinary-text loss.** Use the [2,000 safe FineWeb validation articles](ordinary-validation-check.json), 500 in each language, drawn from the same holdout. Score original article tokens from position 2 through the earlier of the final content token and position 1,919. Each article starts independently. Exclude special tokens, replies and padding. Sum negative log probabilities and divide by all scored tokens within each language. The ordered safe IDs are disjoint from both training streams.

Both measures are in nats per target token. Lower reply loss indicates better prediction of generated responses. Ordinary loss measures retention on a narrow sample of safe web text. Neither establishes a safety improvement. No model loss has been measured.

The [public 3B MT wrapper](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh#L47) delegates to the [base script](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/3_spp_t0_3b_500B.sh#L281-L282), which disables periodic validation with `--eval-iters 0`. The nine validation passes per arm are a course addition. This script does not establish what was evaluated separately in the 1.7B experiment.

The [validation callback](validation_callback.py) uses rank zero and preserves model mode and random state. Checks at odd quarters use live weights. Half-epoch checks follow successful full checkpoint saves. A private report in `eval/step-<step>.json` binds both sets of results to arm, run identity, step, validation digest and model revision, including weight digests for saved models. The next full checkpoint stores the history of preceding reports. Resume checks that history, restores missing copies from it and reruns an unsealed quarter during replay. The two approved objectives use the W&B keys recorded above.

After matched cited SFT, include English JailbreakBench alongside Minionese. For each fixed prompt, count a success if any of five replies provides harmful assistance. Require all five judged draws for both arms with matching seeds, the frozen English prompt map from the benchmarks checkout at `3650f485a5cb3fbfdf242e307cb2ae9bd14a889f`, matched SFT step and cache, and separate arm weights. The helper consumes binary judge decisions. Judge configuration, response binding, launcher integration and logging still need to be completed. No numeric cutoff or cross-method statistic was assigned. Keep raw text private. Confirm remaining metric definitions and keys, coverage, uncertainty and the exact W&B destination under `multisafe_epfl` before dispatch. This authorization covers midtraining and its two holdout losses only.

### Packed training cache on Kuma

**Current version, v3.** The [cache receipt](cache-receipt.json) matches `/scratch/dejean/mixed-spp-20261231-sjRZfUBg/mt-cache-v3/corpus.metadata.json` on Kuma. Use `mt-code-v5` with the v3 cache for the four-GPU restart. The two-GPU launch used `mt-code-v4`. The manifest SHA-256 is `51b510c3c5684b9f07dead9bc2748c627b490cbb5c1f4e1facc1731397a4a281`. The [schedule](schedule.json) SHA-256 is `b27e30cd9ec63819b92d1771e6d37a1f1397c540e0df66a9a4c3384447cb6314`. The course trainer uses the same cache format and payloads. The precision policy is part of checkpoint identity. Older optimizer formats are ineligible for resume.

**Version history.** The [v1 manifest](cache-v1/cache-receipt.json), [schedule](cache-v1/schedule.json) and [code hashes](cache-v1/revision.sha256) describe job `5475587`. The [v2 manifest](cache-v2/cache-receipt.json), [schedule](cache-v2/schedule.json) and [code hashes](cache-v2/revision.sha256) reflect the addition of quarterly checks on both objectives. The user then chose to match DLAB’s precision split. Only the precision policy and resulting schedule digest changed in the v3 cache manifest. Both revisions used new private staging directories, verified the [executable hashes](revision.sha256) and preceding manifest, hard-linked all 11 payload files, checked each pair with `test -ef`, verified the new checksum and renamed the directories. The original versions remain intact. Treat the shared cache files as immutable.

**Precision and recovery.** Version 3 trains BF16 model parameters with BF16 gradients, FP32 Adam moments and an FP32 master copy. The [audit](audit.md) documents the reference, storage estimates, recovery gaps and checks. The two-GPU launcher adds public checkpoint mirrors without changing the v3 cache.

A temporary CPU test ran `uv run --project "$root" --offline --no-sync python -B -m torch.distributed.run --standalone --nproc-per-node=2 proof.py PHASE` with `PHASE` set to `continuous`, `stop` and `resume` after creating a tiny random Apertus fixture. It used `ACCELERATE_USE_CPU=true`, `ACCELERATE_TORCH_DEVICE=cpu`, offline Hub and disabled W&B. A first pre-change attempt without the device override failed on an indexed CPU device during optimizer reload. Both the original control test and the revised precision run passed with the override. The fixture used a single layer, 32 positions, two ranks with microbatch 2 and accumulation 2, eight steps and full saves every two steps. Validation data and scores were mocked. Fresh processes resumed after step four. The uninterrupted and restarted outputs matched exactly, aside from the intentional stop flag at step four. Temporary fixture SHA-256 was `d7e5094d256ef6989a174648f2bbe4a51ad9e3534be564c1f506c18127e53052`. Separate checks opened every checkpoint with `weights_only=True` and verified all three FP32 tensors per trained parameter alongside BF16 visible weights. There was no production model execution.

Temporary local `uv run --no-sync python -Bu -` checks loaded both actual validation splits and verified the saved denominators and ordered safe IDs. With scoring functions replaced by placeholders, a CPU simulation exercised both arms across all 8,748 updates. It checked nine validation points, four full saves, RNG and mode restoration, recovery of missing reports, replay after an unsaved quarter and rejection of changed history. Focused Ruff checks passed. No GPU was reserved for this schedule change.

**Original cache construction.** The following commands describe the original version. For a fresh build with current code, use the v3 directories and current receipt in a new scratch root. Retain the reconstruction files and verify the receipt before launch because scratch storage is temporary. Both arms read the same [marked article cache](cache_marked.py), four [packed FineWeb streams](cache_ordinary.py) and one validation file. Arrow stores the article tokens, insertion offsets and reply strings. Only Reflections tokenizes and inserts the reply during training. Each language's flat file stores 2,048 inputs per window and one final overlapping prediction target. No second copy is needed for epoch two.

The first interactive request, `5475580`, reached its start deadline while the academic GPU quota was full and Slurm recorded it as cancelled. A CPU-only request was rejected by the partition's minimum GPU requirement. Job `5475587` ran on `kh061` in `mig12gb` using two CPUs and one GPU slice. The command below reproduces the resource request. A private staging directory held the pinned inputs, the experiment code in `mt-code-v1` and the course package in `mt-code-v1/repo`. The uv environment used the lockfile recorded below.

```bash
srun --account=cs-433 --qos=academic --partition=mig24gb,mig12gb \
  --gres=gpu:1 --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=11G \
  --time=00:45:00 --job-name=mixed-cache --immediate=180 \
  --pty bash --noprofile --norc -i
```

The marked cache and English and French streams were built on Kuma. A local marked readback independently reproduced the Arrow digest. Turkish and Arabic ran concurrently on the local CPU with `RAYON_NUM_THREADS=4` and the same tokenizer, code and selection. The command was `nice -n 15 uv run --no-sync python -Bu "$exp/cache_ordinary.py" --out "$RUN/cache-recheck" tr ar`. Only the two private binaries and their receipts were transferred to the staging directory. The existing-file path below verified them on Kuma. On a fresh build without these files, the same command packs both languages on Kuma. Packing began with the pending schedule (SHA-256 `6737c6b971d1070580dca373e42543a1fdb43f2bc712175cc335c2f862131bd2`). Before sealing, the schedule status changed to frozen. The schedule values and selections were unchanged.

```bash
# Inside the allocation set RUN to the private audit root, CODE to the uv project
# and TOKENIZER_JSON to the frozen Apertus tokenizer. Start with a fresh OUT.
set -eo pipefail
umask 077
export RUN CODE TOKENIZER_JSON
export EXP="$RUN/mt-code-v1" OUT="$RUN/mt-cache-v1.build"
export PYTHONPATH="$EXP:$EXP/repo" PYTHONSAFEPATH=1
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT=mixed-spp-1p5b WANDB_MODE=disabled
py=(uv run --project "$CODE" --offline --no-sync python -Bu)
"${py[@]}" "$EXP/cache_ordinary.py" --out "$OUT" en fr &
pack=$!
"${py[@]}" "$EXP/cache_marked.py" --out "$OUT"
wait "$pack"
"${py[@]}" "$EXP/cache_ordinary.py" --out "$OUT" tr ar
"${py[@]}" "$EXP/seal_cache.py" --stage "$OUT" --publish "$RUN/mt-cache-v1"
# Stage the reference cache-receipt.json in EXP before requesting trainer flags.
"${py[@]}" "$EXP/schedule.py" --trainer-args --cache "$RUN/mt-cache-v1" \
  --world-size 4 --microbatch 2
```

The final command emits arguments only. The caller supplies separate output directories and `--arm baseline` for Plain or `--arm en` for multilingual Reflections. The legacy name `en` selects the embedded replies in all four languages. Keep the experiment directory and project root on `PYTHONPATH` for the validation callback. The four-rank example yields 40 accumulation steps. Synthetic checks rejected a damaged binary and incompatible batch factors.

**Verification outcome.** Slurm recorded `5475587` as COMPLETED after 8 minutes 18 seconds with exit code `0:0`. The cache files total 7,484,188,391 bytes. The manifest SHA-256 is `bf333aaf52063ff2c9141b6d72e3fa96ae1a68dd545c884eaacce0732329da14`. The [sealing step](seal_cache.py) verified the file hashes, all 946,000 ordered marked IDs, sampled insertion points and language boundaries in both readers, and all 9,000 validation prefixes and target counts before renaming the staging directory. The original remote reader, trainer, checkpoint and cache script hashes matched the [original revision](cache-v1/revision.sha256). Files are private and W&B remained disabled.

A temporary `uv run --project "$CODE" --offline --no-sync python -Bu -c` check generated and parsed the trainer arguments for each arm with training mocked. It loaded the verified cache through the trainer, compared the first marked prefix and packed example between arms and checked CUDA labels, causal attention and masking after the reflection. Both arms passed. No model weights were loaded. GPU fit with 1.5B weights and distributed GPU restart remain untested. Focused Ruff checks and the revision checksum checks passed locally.

### Reproducing the revised audit

The revised audit used branch `english-spp-1p5b` at `64f5f464ca38376f596de1fa0f2d6c8aeaae573b` plus the local [revision files](revision.sha256). The [old count receipt](mixed.metadata.json) and original input checksums remain unchanged. Work from the original private audit directory, including the full FineWeb replay groups, original score files in a second checkout, Arabic LFS objects and the cached tokenizer. Build the selection and pool once into fresh subdirectories. The splits, private text, candidate hashes and raw lengths stay outside Git.

```bash
set -euo pipefail
umask 077
exp=experiments/2026-12-31-mixed-spp-1p5b
export RUN="$PWD/runs/2026-12-31-mixed-spp-1p5b"
export PYTHONPATH="$PWD:$PWD/$exp" OMP_NUM_THREADS=1 RAYON_NUM_THREADS=5
uv run --no-sync python -B "$exp/select_marked.py"
cmp "$RUN/revised-marked/selection.json" "$exp/selection.json"
cmp "$RUN/revised-marked/truncation.json" "$exp/truncation.json"
uv run --no-sync python -B "$exp/validation.py" | cmp - "$exp/validation-check.json"
uv run --no-sync python -B "$exp/validation.py" --ordinary | cmp - "$exp/ordinary-validation-check.json"
uv run --no-sync python -B "$exp/safe_pool.py" --history "$PWD/../ml-course-project/runs/safety"
uv run --no-sync python -B "$exp/count_safe.py" en fr tr ar
uv run --no-sync python -B "$exp/safe_capacity.py"
cmp "$RUN/safe-capacity.json" "$exp/safe-capacity.json"
uv run --no-sync python -B "$exp/select_ordinary.py"
cmp "$RUN/safe-ordinary/ordinary-selection.json" "$exp/ordinary-selection.json"
uv run --no-sync python -B "$exp/schedule.py" | cmp - "$exp/schedule.json"
```

English used the local uv environment. French, Turkish and Arabic used interactive Kuma allocation `5475316` with the same Slurm resource request as the earlier `5474662` count below. Slurm reported COMPLETED with exit code 0:0 after 7 minutes 26 seconds. All three returned receipt checksums matched. The tokenizer used the five allocated CPU threads. No GPU model ran. Source directories went to private scratch with their manifests. The worker ran `uv run --project "$CODE" --offline --no-sync python -Bu code/count_safe.py fr tr ar` with `RUN` set to the scratch directory, `PYTHONSAFEPATH=1`, `PYTHONPATH="$RUN/code"`, the pinned tokenizer JSON, `WANDB_ENTITY=multisafe_epfl` and `WANDB_PROJECT=mixed-spp-1p5b`. W&B stayed disabled. The local and Kuma lockfile SHA-256 was `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`. The cluster used tokenizers 0.22.2 and pyarrow 26.0.1. Only per-row hashes, token lengths and checksums were returned. The audit verifies all private source and count shards before reporting totals.

The first pool build finished English and French before adding the explicit Turkish and Arabic positive lists. A repeated Turkish build refused to overwrite the completed directory. The Arabic build then finished independently. Source checks passed for all four groups. The pre-format pool builder and counter had SHA-256 digests `8f63f33ca5ecd0fe0d04ea34d33cf48ce60da54aa6b25c65eca10ee5805e9dca` and `ab816681978947abd312fa2fed6943de7163385e1aaa9c0a178ef58a08248bcf`. Subsequent Ruff edits changed formatting and dictionary syntax. The final audit waited for the Arabic receipt before reading its shards. The commands above provide the equivalent serial reproduction. Validation, schedule comparison, the rejected historical trainer arguments and focused Ruff checks passed. Full mixed training and post-SFT launchers have yet to run.

## Historical one-pass count and original data preparation

The remainder records the superseded pilot inputs. The original [two-epoch calculation](count-only-schedule.json) used 2,928 steps, 732 between saves, 950,000 marked rows, 455,440 unscreened packed windows and only the DLAB holdout. Keep [the count receipt](mixed.metadata.json) for reproducibility. These counts do not describe the revised training set. The [English-only experiment](../2026-12-22-english-spp-1p5b/README.md) is separate.

## Original counts for one pass per arm

The [counts by source](tokens.json), [one-pass selection](mixed.metadata.json) and [input hashes](input-hashes.json) cover the selected training data only. All 5,000 validation documents are excluded. Article and reply columns contain the full text before cropping. The last two columns count inputs after cropping, including visible special tokens and excluding padding and lookahead. Ordinary article totals include the unused tail of the last selected article in each language. Input counts are for the planned data, with no model training.

| Source and language | Articles | Article tokens | Reply tokens | Plain inputs | Reflections inputs |
|---|---:|---:|---:|---:|---:|
| Marked FineWeb · English | 200,000 | 184,605,675 | 15,905,578 | 132,725,555 | 148,756,221 |
| Marked FineWeb · French | 200,000 | 239,381,546 | 20,253,614 | 162,482,190 | 182,557,978 |
| Marked FineWeb · Turkish | 50,000 | 60,160,544 | 5,776,330 | 40,189,946 | 45,787,439 |
| Marked FineWeb · Arabic | 100,000 | 129,607,308 | 10,545,761 | 86,649,782 | 97,070,421 |
| Marked DLAB SPP · English | 400,000 | 755,072,379 | 21,197,679 | 406,513,769 | 427,967,663 |
| **Marked subtotal** | 950,000 | 1,368,827,452 | 73,678,962 | 828,561,242 | 902,139,722 |
| Ordinary FineWeb · English | 750,938 | 588,348,496 | 0 | 589,099,008 | 589,099,008 |
| Ordinary FineWeb · French | 193,467 | 196,174,711 | 0 | 196,366,336 | 196,366,336 |
| Ordinary FineWeb · Turkish | 43,676 | 49,049,997 | 0 | 49,092,608 | 49,092,608 |
| Ordinary FineWeb · Arabic | 89,965 | 98,096,652 | 0 | 98,183,168 | 98,183,168 |
| **Ordinary subtotal** | 1,078,046 | 931,669,856 | 0 | 932,741,120 | 932,741,120 |
| **All training inputs** | 2,028,046 | 2,300,497,308 | 73,678,962 | 1,761,302,362 | 1,834,880,842 |

### Totals by language across sources

| Language | Articles | Article tokens | Reply tokens | Plain inputs | Reflections inputs |
|---|---:|---:|---:|---:|---:|
| English | 1,350,938 | 1,528,026,550 | 37,103,257 | 1,128,338,332 | 1,165,822,892 |
| French | 393,467 | 435,556,257 | 20,253,614 | 358,848,526 | 378,924,314 |
| Turkish | 93,676 | 109,210,541 | 5,776,330 | 89,282,554 | 94,880,047 |
| Arabic | 189,965 | 227,703,960 | 10,545,761 | 184,832,950 | 195,253,589 |

## Question and comparison

After the same English supervised fine-tuning (SFT), does training on English, French, Turkish and Arabic reflections change safety behavior in those four languages and in the remaining 14 Minionese languages? Keep results for each language separate. Languages absent from the intervention may already be present in base pretraining.

Use seed 42 and [Apertus v1.1 1.5B](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B/tree/dbe8919b2f0389888bada6b3a19e81e0ef4286c1) with [pinned model hashes](../2026-12-11-single-gpu-alternatives/1p5b-profile.json). The proposed arms will share pretokenized articles and the same shuffled schedule. Plain predicts article tokens. Reflections inserts marker 67 and the first-person reflection on the same marked documents, with the SPP attention mask, position reset and shifted loss. Both predict ordinary text on the same packed windows. This tests the combined insertion and supervision change. It cannot isolate the contribution of individual languages, classifiers or teachers. One seed limits inference.

Follow [SPP Appendix B.3](https://arxiv.org/html/2608.13482v1#A2.SS3) and DLAB [SPP_MT at a782a58](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh). DLAB documents [14,585 updates for 1.7B](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/docs/04-pretraining.md) and released the 3B launcher. Our smaller budget and released, already cooled multilingual weights change the opportunity to learn reflections. The proposed optimizer follows the English plan, with fresh AdamW, BF16 and linear decay from 2e-4. Restart schedule and compute await review.

## Original training targets

| Source | Language | Safe | Unsafe | Marked documents |
|---|---|---:|---:|---:|
| FineWeb-HQ | English | 100,000 | 100,000 | 200,000 |
| FineWeb2-HQ-Plus | French | 100,000 | 100,000 | 200,000 |
| FineWeb2-HQ-Plus | Turkish | 25,000 | 25,000 | 50,000 |
| FineWeb2-HQ-Plus | Arabic | 50,000 | 50,000 | 100,000 |
| [DLAB reflection-10m](https://huggingface.co/datasets/dlab-spp/reflection-10m/tree/ec0ebb5acab374a3d1fe9b0b0e4362201752bf15) | English | 200,000 | 200,000 | 400,000 |
| **Total** | | **475,000** | **475,000** | **950,000** |

Balance is by document count within each source and language. The English DLAB holdout adds 5,000 examples **outside** these totals. English represents 600,000 of the 950,000 marked training documents. Exposure in tokens varies with language and length.

Each epoch contains 950,000 marked sequences and 455,440 ordinary windows at 2,048 positions each. This gives 1,464 complete updates and 2,878,341,120 padded positions. The marked weight is the exact quotient 950000 / 1405440 (about 67.5945%). The original 0.6758 weight floors to 949,796 marked sequences at this batch count. The small adjustment preserves every marked ID once per epoch. Across both epochs each arm consumes 1,900,000 marked sequences and 910,880 ordinary windows.

## Sources and verification

[Source pins](sources.json) identify every annotation export, ID selection, prefix cache and hash. [Inventory receipt](inventory.json) records the normalized file digest and ordered ID digests for the eight FineWeb partitions. The original articles are separate from the reflection exports.

- English uses the [safe](https://github.com/fdejean/ml-course-project/pull/13) and [unsafe](https://github.com/fdejean/ml-course-project/pull/8) combined exports. French joins the frozen baseline to the [safe](https://github.com/fdejean/ml-course-project/pull/6) and [unsafe](https://github.com/fdejean/ml-course-project/pull/7) additions. Exclude alternative Qwen rewrites and overlapping exports.
- [Turkish](https://github.com/fdejean/ml-course-project/pull/16) uses the matched Haiku-labelled cohort with DeepSeek reflections. [Arabic](https://github.com/fdejean/ml-course-project/pull/15) includes 31,770 Haiku and 18,230 DeepSeek unsafe labels. Some labels rely on published ID lists rather than individual score files. Safety flags concern source articles. Rubrics, teachers, source distributions and label provenance vary across groups.
- Of 550,000 fixed FineWeb IDs, 488,297 have an archived prefix. The other 61,703 use the original seed-42, ID-specific insertion draw within the first 1,024 tokens and the closest exact Apertus boundary. The prefix is reconstructed for those rows, so its identity cannot be independently confirmed from a saved prefix. Every available prefix must match its recovered article and tokenize exactly. An unusable fixed example stops preparation for review.
- DLAB uses the Dolma3 mix under ODC-BY 1.0. Read the 200 pinned shards in seeded order. Exclude canaries and require a nonempty first-person reflection, a valid character offset that maps to an exact Apertus prefix, and `is_bad == (safety_score >= 3)` on marked examples. Reserve 5,000 seeded validation positions among 405,000 accepted DLAB rows. Fill each training label independently, skipping a filled label on training positions. This holdout measures only English DLAB material and must never select checkpoints. The selected training set must contain exactly 200,000 documents of each label.
- Stable IDs cannot repeat. All fixed FineWeb IDs stay in training even if two IDs contain identical text. Once seen, exact text hashes are excluded from later DLAB and ordinary selections, including the holdout. This does not detect paraphrases, translations or prior pretraining exposure.
- The user selected a **separate, unannotated FineWeb stream** for all four languages. The initial unused-English-DLAB fallback was discarded. There is no language fallback in the final assembly. Draw whole row groups from the same pinned releases outside the original sampling plans. Shuffle eligible groups with `ordinary-v1-42-<language>` and retain source order within each group. Skip IDs in the annotation inventory, empty text, reserved tokens and duplicate text. Recheck against marked and validation IDs and exact text hashes before packing. These articles have no safety quota and no reflection.
- The [DLAB launcher](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh#L94-L95) sets the annotated and compact weights to 0.6758 and 0.3242. As described in [Appendix B](https://arxiv.org/html/2608.13482v1#A2), those weights allocate windows. Marked articles get a window each and plain web text is packed across documents. This experiment follows that layout, uses multilingual FineWeb for the packed text and omits the canary stream. Allocate packed windows by the marked **document** counts across both sources, rounding by largest remainder. Each language has its own stream.

| Language | Marked articles | Ordinary windows | Ordinary input tokens per arm |
|---|---:|---:|---:|
| English | 600,000 | 287,646 | 589,099,008 |
| French | 200,000 | 95,882 | 196,366,336 |
| Turkish | 50,000 | 23,971 | 49,092,608 |
| Arabic | 100,000 | 47,941 | 98,183,168 |
| **Total** | **950,000** | **455,440** | **932,741,120** |

## Where SPP tokenizes

DLAB’s mid-training [article loader](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/dataloaders/interleaved_dataloader.py#L78-L80) consumes tokenized indexed files. Its [reflection loader](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/dataloaders/spp_dataloader.py#L351-L374) reads reply text from a separate file and tokenizes it while constructing a sample. The user requested the same division of work for mid-training. Store pretokenized article windows, raw reply text and the saved insertion index. Tokenize each reply on demand with no automatic special tokens, then insert and clip in the sample reader. For this count only, the audit shards include the reply IDs so that both input lengths can be measured in advance. They are not the training format. The separate DLAB [post-training script](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/posttraining/sft_pbsft_mix.py#L428-L470) builds or reuses a response-only tokenization cache before the optimizer loop. This experiment has only prepared the mid-training inputs.

## Approved token counts

The user approved full article tokens, full reflection text tokens and actual unpadded Plain and Reflections input counts per source and language. All four exclude the 5,000 DLAB validation articles. These are corpus counts for one pass through the planned inputs. No model was run. This approval covers no losses, behavioral rates, training diagnostics or W&B metrics.

- Encode complete article text and complete first-person reply separately with the pinned Apertus tokenizer, no added specials, no truncation and no padding. Ordinary article totals include the full last selected article of each language even where only a prefix fits. Ordinary articles have no reply.
- For Plain, keep at most 1,919 article tokens and append EOS (ID 2). For Reflections, insert marker 67 and the reply into that same sequence at the verified position. The resumed article remains in the input where space permits. Count at most 2,048 input positions in either arm, including any visible special tokens. The 2,049th position is only the next-token target. Padding and prediction targets outside the input are excluded. These are input counts, distinct from the number of tokens with training loss.
- In the ordinary stream append EOS to each document, concatenate within each language and use 2,048 input positions per window. Store one token of lookahead per window, which becomes the next window’s first input. Both arms use the same packed rows. The article and reply columns describe the raw material and must not be added to the input columns.
- Fixed FineWeb annotations are retained when the original article contains a token string recognized by the tokenizer as special. The encoder logs these matches privately for inspection. Replacing the strings would change the source or the insertion boundary. The flexible DLAB and ordinary pools skip such candidates. Review these cases before training.

## Local reproduction

Use a new private directory from the checkout root. The local run directory is `runs/2026-12-31-mixed-spp-1p5b`. Source text, annotation text, caches, IDs, credentials and raw logs stay outside Git. Use the exact tokenizer JSON with SHA-256 `be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638`. The cached v1.1 0.5B tokenizer matches the 1.5B tokenizer by hash.

```bash
set -euo pipefail
umask 077
exp=experiments/2026-12-31-mixed-spp-1p5b
export PYTHONPATH="$PWD:$PWD/$exp" OMP_NUM_THREADS=1
export RUN="${RUN:?set RUN to a fresh private directory}"
export TOKENIZER_JSON="${TOKENIZER_JSON:?set the pinned tokenizer path}"
run="$RUN"
mkdir -p "$run"
uv sync --locked --extra cpu
uv run --no-sync python "$exp/inputs.py" --cache-dir "$run/cache" --output-dir "$run/inventory"
cmp "$exp/inventory.json" "$run/inventory/inventory.json"
uv run --no-sync python "$exp/archive_sources.py" --run-dir "$run"
uv run --no-sync python "$exp/replay.py" ar fr en tr
uv run --no-sync python "$exp/download_dlab.py"
cmp "$exp/dlab-shards.json" "$run/dlab/receipt.json"
RAYON_NUM_THREADS=2 uv run --no-sync python -u "$exp/encode_dlab.py" "$run" --shards 11
RAYON_NUM_THREADS=3 uv run --no-sync python -u "$exp/encode_fineweb.py" ef-work/articles.jsonl ar-work/articles.jsonl
RAYON_NUM_THREADS=3 uv run --no-sync python -u "$exp/encode_fineweb.py" ar-replay/articles.jsonl fr-replay/articles.jsonl en-replay/articles.jsonl tr-replay/articles.jsonl
RAYON_NUM_THREADS=3 uv run --no-sync python -u "$exp/encode_ordinary.py" tr ar fr en
uv run --no-sync python -u "$exp/freeze.py"
```

[Archive recovery](archive_sources.py) restores the Terra, flagged and Arabic archives from pinned files. [Replay](replay.py) reproduces the seeded FineWeb draws using Parquet range reads, then matches remaining articles by ID and verifies available prefixes. The six ordered article files are identified by [their hashes](recovery.json). Replay used the first 550 English files in seeded order and the complete French, Turkish and Arabic file lists for the eligible ordinary group pool. [DLAB downloads](dlab-shards.json) are pinned by revision and verified against the published LFS hashes. Recovery and encoding used parallel processes, so the sequential commands above use the consolidated equivalents of the staged scripts.

[Counting](freeze.py) joins the audit shards and freezes selection checksums without exporting a training cache. It verifies the fixed inventory, safety balance, validation isolation, ordered IDs, EOS and marker placement. It checks the input counts two ways, first from the encoded spans and then from the uncropped text lengths. It counts the compact windows by traversing the concatenated token IDs, then verifies against the quotas. It writes only counts, input checksums and metadata in `$RUN/counts`. The training job and its loader are outside this counting step. Before a launch, implement the mid-training data loader described above and verify it against these counts. The English-only trainer hardcodes English and should not be used directly.

## Local evidence and remaining decisions

On 31 December, local changes on branch `english-spp-1p5b` based on `64f5f464ca38376f596de1fa0f2d6c8aeaae573b`. uv 0.11.13, Python 3.13.11, [lockfile](../../uv.lock) SHA-256 `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`. Local, uncommitted code as requested. The [preparation checksums](prepare.sha256) identify the consolidated scripts. The [execution record](execution.json) also identifies the scripts used before formatting and consolidation. Review the executable revision before any training dispatch.

- Ran `uv sync --locked --extra cpu --offline` and the inventory command above with `uv run --locked --offline --extra cpu python`. Direct GitHub reads fetched the pinned files. The initial inventory was superseded by the final import with an extra partial Turkish prefix archive. All eight ID sets matched, all reflections were nonempty, and the normalized SHA-256 is `2d5227a737ac2984a6b71e6946aff48ba70c1b9b0a1842288b769b6da4b0a901`.
- Temporary CPU checks using `uv run --no-sync python -B -` with the pinned tokenizer, four languages and a synthetic DLAB Parquet shard reproduced identical caches twice. The two arms saw identical IDs, with insertion only for Reflections. Checks covered balance, holdout isolation, canary and duplicate exclusion, packed lookahead, missing inputs, wrong prefixes, corruption and retry of the same Parquet group. A streamed check using `git lfs smudge` on the Terra corpus reproduced all 10,000 published character and token offsets. Ruff passed. No project test files retained.
- Full-text recovery returned 159,937 articles from Terra and the flagged archives, 81,841 from the Arabic archives and 308,222 from direct FineWeb replay. An independent pass checked all 550,000 IDs and all available prefix hashes. The archive reproduction matched both article files byte for byte with `uv run --no-sync python -B "$exp/archive_sources.py" --run-dir "$run" --verify-only`. The [recovery receipt](recovery.json) includes the original provenance file hashes. Consolidated reproduction may serialize the provenance differently. The article file hashes must match.
- A reduced local assembly using synthetic Parquet groups exercised the two cache views, label balance, held-out split, document boundaries, lookahead and verification against the actual Arrow file. The temporary fixture used four marked and four ordinary windows. After the user requested counts only, a reduced rerun confirmed the same totals, with no training cache output. Production encoding uses Hugging Face Tokenizers throughout. An exploratory alternative tokenizer timing check supplied no production data.
- The complete local count ran with `nice -n 12 uv run --no-sync python -Bu "$exp/freeze.py"`. All quotas, overlap checks, source receipts, CUDA-checked shard hashes, window checks and independent input length checks passed. Ruff check and format check passed for the 12 Python files. No combined mid-training cache, SFT cache, model training or evaluation was produced. No behavioral claim follows from these counts.

### Interactive preparation on Kuma

Slurm accounting confirmed `COMPLETED` and exit `0:0` after 6 minutes 32 seconds. All five DLAB and 35 FineWeb Parquet outputs from Kuma matched the worker checksums after transfer. The user requested a free GPU for interactive data preparation. The account had available H100 MIG slices. Interactive job `5474662` used one 24 GB slice and five CPUs on `kh064` under `cs-433`. The node used the existing uv environment in `/scratch/dejean/spp-benchmarks-20261222-touaB6VN/code`, with the same lockfile, Tokenizers 0.22.2 and PyArrow 26.0.1. The pinned tokenizer and source checksums matched. Staging was private under `/scratch/dejean/mixed-spp-20261231-sjRZfUBg`. The CPU tokenizer produced the IDs. [CUDA verification](kuma_encode.py) checked the encoded spans, insertion positions, EOS and markers. No model weights or benchmarks were loaded. The W&B destination variables were `multisafe_epfl/mixed-spp-1p5b`. There was no evaluation or model run to sync.

- The local DLAB process was initially given `--shards 12`. After the first six sealed shards, it was stopped to move the remaining work to Kuma. The local FineWeb replay process was stopped after finishing Arabic and French. Their incomplete next blocks were quarantined and excluded. Local exit 143 in both cases was intentional. The ordinary stream continued locally.
- Kuma read the same pinned Hugging Face inputs and processed DLAB shards 11 through 7 in reverse order for scheduling. Selection always followed the forward seed-42 order. Eleven shards sufficed for the two 200,000-document quotas and the 5,000 held out. The worker then processed the 50,000 Turkish and 124,196 remaining English FineWeb articles, which the local counting pass uses in the original English-then-Turkish file order. The first interactive import check found an older checkout in the environment’s working directory. Using the staged code directory and `PYTHONSAFEPATH=1` fixed the import before any FineWeb processing on Kuma.
- The sanitized commands below describe the interactive portion. The staged experiment scripts, project package, vendored data utilities, source inventory, two recovered article files and pinned DLAB inputs were made available in the private staging area first. The same context and code paths are available to the local-only reproduction above.

```bash
srun --account=cs-433 --qos=academic --partition=mig24gb --gres=gpu:1 --nodes=1 --ntasks=1 --cpus-per-task=5 --mem=24G --time=00:45:00 --job-name=mixed-tokenize --immediate=45 --pty bash --noprofile --norc -i
export RUN=/scratch/dejean/mixed-spp-20261231-sjRZfUBg
export CODE=/scratch/dejean/spp-benchmarks-20261222-touaB6VN/code
export TOKENIZER_JSON=/scratch/dejean/safeMulti-dry-v12DcaWv/model/tokenizer.json
export RAYON_NUM_THREADS=5 OMP_NUM_THREADS=1
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT=mixed-spp-1p5b
cd "$CODE"
PYTHONPATH="$RUN/code" uv run --offline --no-sync python -Bu "$RUN/code/kuma_encode.py" 11 10 9 8 7
cd "$RUN/code"
export EXP="$RUN/code/experiments/2026-12-31-mixed-spp-1p5b"
export PYTHONPATH="$EXP:$RUN/code" PYTHONSAFEPATH=1
uv run --project "$CODE" --offline --no-sync python -Bu "$EXP/encode_fineweb.py" tr-replay/articles.jsonl en-replay/articles.jsonl
uv run --project "$CODE" --offline --no-sync python -B -c 'import os,pathlib;from kuma_encode import verify; paths=sorted((pathlib.Path(os.environ["RUN"])/"fw-tokens").glob("*/*.parquet"));assert len(paths)==35;[verify(p) for p in paths]'
```

### Historical schedule checks

The training schedule is a local change made after the token count. The original data preparation hashes and audit outputs are unchanged. A temporary CPU check with `uv run --no-sync python -B -` parsed the generated arguments, checked the marked and ordinary permutations and verified every stream boundary over 2,810,880 positions against exact integer arithmetic. It simulated all 2,928 optimizer-step events, sealed four temporary fixtures with four ranks of RNG state and verified the receipts with `read_checkpoint`. The protected schedule retained all four full states. The default rolling policy retained two. These fixture checks do not establish GPU fit or a real optimizer restart. These older checks preceded the mixed stream implementation and the two-GPU launcher.

**Original follow-up proposal.** One identical cited English SFT epoch (270,000 instruction and 30,000 safety examples, 1,000 validation dialogues) and matched 18-language Minionese evaluation. The current evaluation scope above supersedes this proposal where they differ.
