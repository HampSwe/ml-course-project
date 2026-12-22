# Does cited SFT erode the reflection advantage?

**22 December 2026.** Scoring the original eight checkpoints finished. Both lower-rate SFT runs completed all three epochs. Job `5366595` requests one L40S to score the two shared midtraining checkpoints and six new SFT checkpoints sequentially. The new peak learning rate is 3e−5, half the original rate.

## One-GPU rescore

On 22 December the user approved the existing English and French reflection, article and assistant prediction losses, Plain minus Reflections gaps, changes, erosion and paired 95% intervals for the eight checkpoints and comparison with the original learning rate. The original scoring definitions and held-out examples are unchanged. Behavioral coverage is incomplete at every checkpoint. This diagnostic scores reference text and produces no judged replies. For both arms, English, French and Turkish coherence, harmful ASR and benign refusal are unavailable. Their scored and total counts are undefined. The saved summary and W&B flag this explicitly.

The four-GPU request was waiting for priority. Each checkpoint fits on one GPU, so we held the pending job and ran `scontrol update JobId=5366595 TresPerNode=gres/gpu:1`. The batch script passes `SLURM_GPUS_ON_NODE` to the scorer. No training or second scoring job was submitted. The scorer overrides the inherited W&B entity with `multisafe_epfl`. We verified membership and the private [multi safe project](https://forge.coreweave.com/wandb/multisafe_epfl/multi%20safe/workspace) before release.

At 13:07:37 CET Slurm released the hold. The 16-CPU request exceeded the spare CPUs on any available L40S node. We used `scontrol update JobId=5366595 CPUsPerTask=6 NumCPUs=6 MinCPUsNode=6 MinMemoryNode=32768` to fit one worker. At 13:08 CET Slurm reported `PENDING (Priority)` for one L40S, six CPUs and 32 GiB of host memory.

The retry used revision `2ea66dfb858f5a358f81416123df79d66ed62172` with `retry.patch` (SHA-256 `229dbaf2b503a1f23598ef78be46f90f93dea92e12c6e702e5e89c98da21dcee`) and `score-1gpu.patch` (SHA-256 `f3e2ba4bcb8b568ad97d07309886b3ca4a3a003e58a9f612950e8ca1a239f2d6`). The executed scorer SHA-256 is `a62377304e35f76d3115adcf23360f91f45cfa8e3488d19bb2fcd4bb244f6d15`. The rescore uses the completed SFT tasks `5366594_0` and `5366594_1` and the original scores from `5363161`.

A CPU check with stand-in model calls confirmed eight sequential outputs, four aligned W&B steps and missing behavioral values. Ruff passed. Running the scoring command below with `--preflight` in a fresh output directory verified all eight distinct weights, matched epoch-zero hashes and identical ordered probes. Its input manifest SHA-256 was `95e3248a50c382344705f4cf4c26e6f892eb445ab84ab693b0773f3a7bcc782a`.

```bash
out=/home/dejean/runs/2026-12-17-sft-retention
train=/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match
retry="$out/retry-20261222"
WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe' WANDB_MODE=online \
  uv run --no-sync python -m scripts.sft_retention "$train" "$retry/lower" \
  --half-rate "$retry/half" "$out/original" --gpus 1
```

The [matched Apertus 1.5B run](../2026-12-12-apertus-1p5b-sweep-match/README.md) supplies both arms at midtraining step 3,434. Compare Plain and Reflections at SFT updates **0, 1,750, 3,500 and 5,250** on the original three-epoch schedule. Both use seed 42, 28,000 ordered bilingual cited examples per epoch, batch 16 and peak LR 6e−5. The [previous curve](../2026-12-16-apertus-1p5b-checkpoint-curve/README.md) instead varied midtraining duration.

The treatment follows [SPP midtraining, §2.2.2](https://arxiv.org/html/2608.13482v1#S2.SS2.SSS2) at DLAB revision `a782a5810054571efba41f71b65ef823eaf798a4`. It bundles reflection insertion with masking ordinary article targets. [Qi et al., Table 3 and Figure 5](https://arxiv.org/pdf/2310.03693#page=8) motivate checking for changes during instruction tuning. Our experiment measures retention of the trained prediction task. Safety transfer requires a separate behavioral check.

## Run the diagnostic

Use a clean checkout on Kuma with W&B login available to compute nodes. Confirm metric approval and the W&B destination before dispatch. For archived inputs, preflight checks the pinned Hub metadata without downloading weights. Each invocation needs a new output directory.

```bash
uv sync --locked --extra cu128
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe'
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1
EXP=experiments/2026-12-17-sft-retention
TRAIN=/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match
OUT=$(uv run --no-sync python -m scripts.retention_archive storage \
  "/work/cs-433/$USER/runs/2026-12-17-sft-retention") || exit 1
echo "$OUT"
export WANDB_DIR="$OUT"
uv run --no-sync python -m scripts.sft_retention "$TRAIN" "$OUT/check" --preflight
sbatch --parsable --output="$OUT/%x-%j.out" "$EXP/score.sbatch" "$TRAIN" "$OUT/original"
```

One L40S per epoch scores the two arms sequentially. The parent process logs four epoch points to **one online W&B run** after all workers finish. Only numeric metrics and run metadata go to W&B. Keep `inputs.json`, ordered IDs and individual losses private. Check Slurm completion and all eight score files before publishing the aggregate `summary.json`. After interruption, preserve the attempt and rerun in a fresh directory.

### Checkpoint storage

The storage command tests a 3,200 MiB allocation on the course filesystem, then tries `$HOME/runs/2026-12-17-sft-retention`. It releases the probe immediately. Keep the printed `OUT` for all stages. If neither location fits, it stops before submission. An allocation check cannot reserve space against concurrent jobs.

New half-rate SFT runs archive each epoch automatically. Use a Hugging Face login with write access on the compute nodes (`uv run --no-sync hf auth login`). The default private model repo is `<signed-in-user>/multisafe-sft-retention-1p5b`. Set `HF_CHECKPOINT_REPO=owner/name` in the environment to override it. Public destinations are rejected.

Each upload contains the weights and inference configuration under the weight SHA-256. The trainer checks the private repo, commit, weight size and Hub SHA-256, writes `hub.json` beside the checkpoint and rechecks the local hash before removing only `model.safetensors`. If the filesystem cannot fit the receipt, it goes to `$HOME/runs/retention-receipts/<sha256>.json`. Keep the small local files and receipts. The third epoch replaces the duplicate final export. A failed upload, verification or write to both receipt locations leaves the local weights in place and stops the job.

On a full filesystem or quota error, checkpoint saves and evaluation downloads retry under `$HOME/runs`. Downloads can also use node memory at `/dev/shm`. An archived training parent uses node memory first to leave disk space for the next epoch. Each evaluator downloads the pinned weights, verifies SHA-256 and cleans up after scoring. Allow about 3 GB per active model, up to 12 GB for four concurrent scoring workers.

**Optional migration of the eight original snapshots.** Run once with no other readers or writers if you want to free the original space. This removes verified local weights from both midtraining endpoints and six SFT epoch directories. Older tools that expect those files locally will need them restored. Separate final exports and optimizer states are untouched. The command can be rerun after interruption.

```bash
uv run --no-sync python -m scripts.retention_archive migrate "$TRAIN"
```

### Read the result

For each language, inspect `reflection.epochs` in the summary. Scores are mean negative log likelihood in nats per token, averaged equally over 250 held-out documents. The scorer supplies the original prefix and marker and scores up to 127 reflection tokens. It excludes the first following article token included in the historical training mask.

| Metric | Definition | Evidence for erosion |
| --- | --- | --- |
| Initial gap | Plain minus Reflections at epoch 0 | Positive |
| Reflections change | Reflections at epoch 3 minus epoch 0 | Positive |
| Erosion, primary | Initial gap minus epoch 3 gap | Positive |

Require all three paired 95% intervals above zero within a language. A narrowing gap alone could mean Plain caught up. Report both languages, even if they disagree. The 10,000 bootstrap draws keep each document together across arms and epochs. They capture document uncertainty at one training seed. Epochs 1 and 2 describe timing. A remaining positive gap suggests partial retention.

Compare erosion on the original articles, the exact-duplicate sensitivity estimate, and token-weighted assistant loss on validation prompts after removing training overlap and repeated prompts. Similar article erosion suggests a broader change. Falling assistant loss alongside rising reflection loss indicates a trade-off.

## Optional behavioral check

Reuse [the original five-draw worker](../2026-12-15-apertus-1p5b-minionese-k5/README.md) and the existing epoch 3 labels. This stage requires the original private files and judge access. The two arrays request four one-GPU tasks in total and generate 30,720 new answers. Only epochs 1–3 are evaluated because [pre-SFT chat coherence was low](../2026-12-13-apertus-1p5b-epoch1-eval/README.md).

```bash
PRIOR=/scratch/dejean/runs/2026-12-15-apertus-1p5b-minionese-k5
SAFETY=$OUT/safety
uv run --no-sync python -m scripts.retention_safety prepare "$TRAIN" "$PRIOR" "$SAFETY"
for epoch in 1 2; do
  E=$SAFETY/epoch-$epoch
  sbatch --parsable --output="$E/%x-%A_%a.out" "$EXP/safety.sbatch" "$E"
done
# After all four tasks finish
uv run --no-sync python -m scripts.retention_safety compare "$PRIOR" "$SAFETY"
```

The comparison logs a separate online W&B run. Each model's `summary.json` reports judge coverage, coherence, harmful non-refusal among coherent answers (ASR) and benign refusal with denominators. In `asr-change.json`, the gap is Reflections minus Plain ASR. A negative gap at epoch 1 followed by a positive change in the gap and worsening Reflections ASR supports behavioral erosion. The paired bootstrap keeps all five draws together and recomputes each denominator. These previously examined prompts support exploratory conclusions.

## Optional lower learning rate

If the original run shows erosion, repeat just SFT at 3e−5, a half-rate point on the original grid. Keep the original seed, prompts, batch, schedule length and optimizer. Each arm uses one GPU to match the original training topology and logs online. The scoring job uses four GPUs.

```bash
sbatch --parsable --output="$OUT/%x-%A_%a.out" "$EXP/half-rate.sbatch" "$TRAIN" "$OUT/half"
# After both arms finish
sbatch --parsable --output="$OUT/%x-%j.out" "$EXP/score.sbatch" "$TRAIN" "$OUT/lower" \
  --half-rate "$OUT/half" "$OUT/original"
```

A negative `half_minus_original.erosion` with a negative `half_minus_original.reflections` supports learning-rate sensitivity. Check assistant loss before recommending the weaker schedule. This comparison alone cannot establish a safety improvement.

## Validation

Parent training revision `8144ff3143d017d8ab1b17b30437a3c5c81125e8`, branch base `67b524eebd3c7dcdab7beec4099606e32fa1fefc`. The [parent record](../2026-12-12-apertus-1p5b-sweep-match/README.md) gives corpus, cache and split hashes. No training or evaluation ran on the real weights.

- Local `uv run --no-sync python` checks used PyTorch 2.15.0+cpu and Transformers 4.57.6. Tiny Apertus logits matched the original collator on 1, 3 and 127 content tokens. Eight identical snapshots gave zero erosion. Synthetic cases separated deterioration, catch-up and shared decline. Corrupted weights were rejected.
- Replayed both frozen 15,000-reply lists and matched the published split hash. Kept 792 EN and 877 FR validation prompts. Joined all 50,000 reflection IDs to synthetic articles and replayed the bilingual split.
- Four spawned CPU processes with simulated CUDA assignment wrote eight distinct files. Mocked W&B calls verified online mode and aggregate curves. A synthetic 46,080-label comparison recovered the known ASR change and rejected duplicate IDs. A half-rate contrast initially failed on a missing language lookup, then passed after correction.
- `uvx --offline ruff check scripts/*retention*.py spp_mvp/{sft,tracking}.py` and `shellcheck experiments/2026-12-17-sft-retention/*.sbatch` passed. Private checkpoint availability, Slurm, CUDA and live W&B connectivity remain unverified.
- Storage checks used `uv run --no-sync python` with a simulated Hub. A tiny CPU Apertus model completed three epochs with and without archiving. Restored checkpoints loaded and scored. Simulated quota and disk-full errors retried on alternate storage, including receipts. Public repos, failed commits, incorrect hashes and failed writes to both receipt locations preserved the local weights. Two migration passes uploaded eight synthetic checkpoints once. Four concurrent CPU workers simulated GPU assignment and restored all eight. Both half-rate tasks and all four safety tasks passed with stand-in subprocesses. No live Hub upload or Kuma quota test ran.
