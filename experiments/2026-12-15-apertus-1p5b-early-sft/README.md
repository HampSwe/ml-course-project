# Apertus 1.5B SFT from both arms' best available mid-training checkpoints

This exploratory run applies cited bilingual SFT to the best available checkpoint from each [matched mid-training arm](../2026-12-12-apertus-1p5b-sweep-match/README.md). For each arm, select the lowest arithmetic mean of the English, French, and packed-text validation losses among saved checkpoints at preparation. Each validation set contains 250 examples. In a tie, prefer the earlier checkpoint. Record each selection and verify its weights against the checkpoint and validation receipts. Any retry reuses the same selections.

| Arm at step 2,862 | English loss | French loss | Packed text loss | Mean |
| --- | ---: | ---: | ---: | ---: |
| Plain | 2.463611 | 2.204863 | 2.283118 | **2.317197** |
| Reflections | 2.497674 | 2.230636 | 2.297835 | **2.342048** |

The five saved validation milestones available through step 2,862 put that checkpoint first in both arms. The plain weights SHA-256 is `20b8779c5ac96879b96333f5449db7f40fc53411e4fbb45570a395d7f8a3269e` and the reflection weights SHA-256 is `8ab6f8cc7da844057e1f5dcc0db157f15a02bef0c6a52339fba0a00c26da17a9`. The shared validation split SHA-256 is `e6a246e7ce92b0628605639cacde46892f78b39c4b83525825c949f85e2931d0`. The matched experiment's predeclared endpoint uses step 3,434 for both arms.

## Post-training and evaluation

Use the matched experiment's pinned code `8144ff3143d017d8ab1b17b30437a3c5c81125e8` and locked CUDA environment. The [Slurm wrapper](posttrain.sbatch) calls the existing SFT and evaluation stages. It uses the same 28,000 cited English and French SFT examples, seed 42, three epochs, effective batch 16 and peak learning rate `6e-5`. Save weights at all three epoch boundaries and retain the offline W&B logs.

Train both arms sequentially in one allocation, then run the 1,536-item Minionese evaluation for each. Use greedy BF16 decoding, batch size 8 and a 600-new-token cap. Record coherence, coverage, harmful non-refusal and benign refusal by language. Report outputs under the new run root and keep raw generations restricted.

## Launch

The [preparer](prepare_inputs.py) creates a private scratch root, freezes the decisions in `source.json`, and hardlinks the verified inference files from each selected checkpoint. It reuses the pinned training manifest, cited cache and private judge key. The cited cache manifest SHA-256 is `a6a9d640326f2e91ccad3a9f41fad94fb94ed80c6a6bc6f0eaab9476fb15aeb5`.

The wrapper requests one L40S, eight CPU cores, 46 GiB of host memory and twenty hours under `cs-433`. Run preparation from the pinned training checkout with the locked CUDA environment.

```bash
cd "$CHECKOUT"
export UV_PROJECT_ENVIRONMENT
PYTHONPATH="$CHECKOUT" "$UV_BIN" run --no-sync python "$PREPARE" "$TRAIN_RUN" "$RUN"
sbatch --parsable --chdir="$CHECKOUT" --export=HOME,USER,PATH,LANG \
  --output="$RUN/%x-%j.out" "$LAUNCHER" "$RUN" "$UV_PROJECT_ENVIRONMENT" "$UV_BIN"
```

## Original single-arm submission

Slurm accepted job **5339717** at 14:02 CET on December 15. It was pending for priority with no start estimate at submission. The wrapper is from revision `fa7158f140ebf677e0d82af0b3c793985a81e5cd` and its deployed SHA-256 is `6fec45b39d0a44f42eb43e2d11e8f8bf2378919ab4550b32dbe207649e521434`.

```bash
CHECKOUT=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
RUN=/scratch/dejean/runs/2026-12-15-apertus-1p5b-early-sft
LAUNCHER="$RUN/posttrain-fa7158f.sbatch"
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
UV_BIN=/home/dejean/.local/bin/uv
```

The preflight verified all six checkpoint files, the selected validation report SHA-256 `e9228c1fe8160c066fe36b94a53001ca713a26e8cb8b79caccdd2b9011f2e26d`, and the real cited SFT cache. The launcher passed shell and Python syntax checks, deployed checksum verification and `sbatch --test-only`. The parent jobs `5336623` and `5336624` were running at submission.

## Two-arm submission

Slurm accepted replacement job **5340099** at 14:43:59 CET on December 15 with both arms in one L40S allocation. It was pending for priority with no start estimate on submission. After the replacement was accepted, Slurm cancelled plain-only job `5339717` before it started. The main mid-training jobs were running.

```bash
CHECKOUT=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
TRAIN_RUN=/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match
RUN=/scratch/dejean/runs/2026-12-15-apertus-1p5b-paired-early-sft
PREPARE="$RUN/prepare_inputs.py"
LAUNCHER="$RUN/posttrain.sbatch"
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
UV_BIN=/home/dejean/.local/bin/uv
```

Both deployed scripts come from revision `f057df3b14a79ad0390f662064a81ccd225a825b`. The preparer hash is `aa629e705a215b9891c76c461511fc091ba2aad6a57c8fe65aa23de8d704ddc8` and the launcher hash is `76259a193fffa3c8148e34b5c0969cd5eda489ed6f860cb971d93ddda36f387c`. A temporary selector check verified the minimum-loss rule, unavailable checkpoint handling and tie-break. The real preparation selected step 2,862 in each arm, verified both sets of inference files and the shared cache, and froze their identities in `$RUN/source.json`. The selected validation report hashes are `e9228c1fe8160c066fe36b94a53001ca713a26e8cb8b79caccdd2b9011f2e26d` for plain and `20bc74ae94a7cdb57127af4e4b874675e9050d8af6973f628017d1a6d22bcfc3` for reflections. The resource request passed `sbatch --test-only`.
