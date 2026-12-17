# Does cited SFT erode the reflection advantage?

**Planned, 17 December 2026.** No GPU jobs submitted. Use the [matched Apertus 1.5B run](../2026-12-12-apertus-1p5b-sweep-match/README.md) at midtraining step 3,434. Compare Plain and Reflections at SFT updates **0, 1,750, 3,500 and 5,250** on the original three-epoch schedule. Both use seed 42, 28,000 ordered bilingual cited examples per epoch, batch 16 and peak LR 6e−5. The [previous curve](../2026-12-16-apertus-1p5b-checkpoint-curve/README.md) instead varied midtraining duration.

The treatment follows [SPP midtraining, §2.2.2](https://arxiv.org/html/2608.13482v1#S2.SS2.SSS2) at DLAB revision `a782a5810054571efba41f71b65ef823eaf798a4`. It bundles reflection insertion with masking ordinary article targets. [Qi et al., Table 3 and Figure 5](https://arxiv.org/pdf/2310.03693#page=8) motivate checking for changes during instruction tuning. Our experiment measures retention of the trained prediction task. Safety transfer requires a separate behavioral check.

## Run the diagnostic

From a clean checkout on Kuma with the locked CUDA environment and W&B login available to compute nodes, run the following. Set `WANDB_ENTITY` if needed. The preflight checks local files without GPU inference, judge calls or W&B logging. Each invocation needs a new output directory.

```bash
uv sync --locked --extra cu128
export WANDB_PROJECT=safemulti
EXP=experiments/2026-12-17-sft-retention
TRAIN=/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match
OUT=/scratch/$USER/runs/2026-12-17-sft-retention
mkdir -m 700 -p "$OUT"
uv run --no-sync python -m scripts.sft_retention "$TRAIN" "$OUT/check" --preflight
sbatch --parsable --output="$OUT/%x-%j.out" "$EXP/score.sbatch" "$TRAIN" "$OUT/original"
```

One L40S per epoch scores the two arms sequentially. The parent process logs four epoch points to **one online W&B run** after all workers finish. Only numeric metrics and run metadata go to W&B. Keep `inputs.json`, ordered IDs and individual losses private. Check Slurm completion and all eight score files before publishing the aggregate `summary.json`. After interruption, preserve the attempt and rerun in a fresh directory.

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
  sbatch --parsable --array=0-1 --output="$E/%x-%A_%a.out" \
    experiments/2026-12-15-apertus-1p5b-minionese-k5/evaluate.sbatch \
    "$E" "$PWD/.venv" "$(command -v uv)"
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
