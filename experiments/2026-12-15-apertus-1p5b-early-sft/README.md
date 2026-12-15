# Apertus 1.5B SFT from the best available mid-training checkpoint

This exploratory run asks how the best available mid-training checkpoint performs after cited bilingual SFT. Select the lowest arithmetic mean of the three common validation losses, giving equal weight to the English selected documents, French selected documents and packed text. The three validation sets contain 250 examples each. The selection considered the five milestones through step 2,862 from both [matched runs](../2026-12-12-apertus-1p5b-sweep-match/README.md).

| Arm at step 2,862 | English loss | French loss | Packed text loss | Mean |
| --- | ---: | ---: | ---: | ---: |
| Plain | 2.463611 | 2.204863 | 2.283118 | **2.317197** |
| Reflections | 2.497674 | 2.230636 | 2.297835 | 2.342048 |

The selected plain checkpoint at step **2,862** comes from job `5336623`. Its weights SHA-256 is `20b8779c5ac96879b96333f5449db7f40fc53411e4fbb45570a395d7f8a3269e`. The shared validation split SHA-256 is `e6a246e7ce92b0628605639cacde46892f78b39c4b83525825c949f85e2931d0`. This single selected checkpoint provides exploratory post-SFT evidence. The matched experiment's endpoints use both arms after their predeclared 3,434 updates.

## Post-training and evaluation

Use the matched experiment's pinned code `8144ff3143d017d8ab1b17b30437a3c5c81125e8` and locked CUDA environment. The [Slurm wrapper](posttrain.sbatch) calls the existing SFT and evaluation stages. It uses the same 28,000 cited English and French SFT examples, seed 42, three epochs, effective batch 16 and peak learning rate `6e-5`. Save weights at all three epoch boundaries and retain the offline W&B logs.

In the same allocation, run the final 1,536-item Minionese evaluation with greedy BF16 decoding, batch size 8 and a 600-new-token cap. Record coherence, coverage, harmful non-refusal and benign refusal by language. Report outputs under the new run root and keep raw generations restricted.

## Launch

Create a private scratch run directory. Hardlink the six checkpoint inference files into `$RUN/midtrain/baseline` and verify their hashes against the source checkpoint receipt. Verify the weights against the step-2,862 validation receipt. Link the existing cited SFT cache and private judge key as `cache` and `.judge-key`. Use the source runtime manifest with the new `root` and a 12-hour `time_limit`, reuse its cache preparation receipt, and record the source arm, step and weight hash in `source.json`. The cited SFT cache manifest SHA-256 is `a6a9d640326f2e91ccad3a9f41fad94fb94ed80c6a6bc6f0eaab9476fb15aeb5`.

The wrapper requests one L40S, eight CPU cores, 46 GiB of host memory and 12 hours under `cs-433`.

```bash
sbatch --parsable --chdir="$CHECKOUT" --export=HOME,USER,PATH,LANG \
  --output="$RUN/%x-%j.out" "$LAUNCHER" "$RUN" "$UV_PROJECT_ENVIRONMENT" "$UV_BIN"
```

## Kuma submission

Slurm accepted job **5339717** at 14:02 CET on December 15. It was pending for priority with no start estimate at submission. The wrapper is from revision `fa7158f140ebf677e0d82af0b3c793985a81e5cd` and its deployed SHA-256 is `6fec45b39d0a44f42eb43e2d11e8f8bf2378919ab4550b32dbe207649e521434`.

```bash
CHECKOUT=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
RUN=/scratch/dejean/runs/2026-12-15-apertus-1p5b-early-sft
LAUNCHER="$RUN/posttrain-fa7158f.sbatch"
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
UV_BIN=/home/dejean/.local/bin/uv
```

The preflight verified all six checkpoint files, the selected validation report SHA-256 `e9228c1fe8160c066fe36b94a53001ca713a26e8cb8b79caccdd2b9011f2e26d`, and the real cited SFT cache. The launcher passed shell and Python syntax checks, deployed checksum verification and `sbatch --test-only`. The parent jobs `5336623` and `5336624` were running at submission.
