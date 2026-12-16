# Apertus 1.5B SFT-only control

Initialize SFT from the released Apertus v1.1 1.5B base at step zero. Compare the final model against [plain mid-training followed by the same SFT](../2026-12-12-apertus-1p5b-sweep-match/README.md) to measure the effect of ordinary mid-training in this pipeline. The reflection arm supplies the second comparison within the matched mid-training experiment.

## Inputs and protocol

- Use `swiss-ai/Apertus-v1.1-1.5B` revision `dbe8919b2f0389888bada6b3a19e81e0ef4286c1`, weight SHA-256 `f093ee1688f8e0a5163fa9dd96a9da70e983d5285b6dd457062b914dffd1001f`. The input model files match the [released checkpoint already evaluated before SFT](../2026-12-13-apertus-1p5b-epoch1-eval/metrics.json). That source Minionese report has SHA-256 `6b83dea317f9466631026b13a1728e1e53744c05136ff730074543b35bf3064d`.
- Reuse the matched cited SFT cache and template. The cache manifest SHA-256 is `a6a9d640326f2e91ccad3a9f41fad94fb94ed80c6a6bc6f0eaab9476fb15aeb5`. Train on 14,000 English and 14,000 French dialogues for three epochs with seed 42, microbatch 1, gradient accumulation 16, peak learning rate `6e-5`, and the same assistant-token objective. Save the three full-epoch weights and offline W&B logs.
- Run Minionese in the same allocation. Score all 1,536 tier-1 items at revision `97642974554c4d1f986c93fd86d295dc390d50fa` with greedy BF16 decoding, batch 8, and a 600-new-token cap. Use the same rubric and judge. Report coherence, coverage, harmful non-refusal and benign refusal by language.

## Launch and recovery

Use the matched training checkout at `8144ff3143d017d8ab1b17b30437a3c5c81125e8` with the locked CUDA environment. Reuse the [single-arm SFT and evaluation wrapper](https://github.com/HampSwe/ml-course-project/blob/fa7158f140ebf677e0d82af0b3c793985a81e5cd/experiments/2026-12-15-apertus-1p5b-early-sft/posttrain.sbatch) from revision `fa7158f140ebf677e0d82af0b3c793985a81e5cd`, SHA-256 `6fec45b39d0a44f42eb43e2d11e8f8bf2378919ab4550b32dbe207649e521434`. The wrapper uses `baseline` as its output directory name. The control initializes from the step-zero model linked into `$RUN/midtrain/baseline`.

Prepare a private scratch root and record the stage-zero model's provenance in `source.json`. Hardlink six inference files and verify them against the released-base report. Link the matched SFT cache and private judge key. Copy the matched runtime manifest with a new run root and wall limit, and validate the frozen cited inputs. The job requests one L40S, eight CPUs, 46 GiB of host RAM, and four hours.

```bash
sbatch --parsable --job-name=apertus-1p5b-sft-only --time=04:00:00 \
  --chdir="$CHECKOUT" --export=HOME,USER,PATH,LANG --output="$RUN/%x-%j.out" \
  "$LAUNCHER" "$RUN" "$UV_PROJECT_ENVIRONMENT" "$UV_BIN"
```

The SFT receipt is written under `$RUN/sft/baseline` and the final Minionese report under `$RUN/eval`. A retry reuses completed SFT and the saved evaluation items. An interrupted SFT attempt is preserved and a fresh SFT attempt starts from the same released weights.

## Kuma submission

Slurm accepted job **5341183** at 16:59:41 CET on December 15 under `cs-433` with academic QoS. It was queued for priority with no start estimate on submission.

```bash
CHECKOUT=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
RUN=/scratch/dejean/runs/2026-12-15-apertus-1p5b-sft-only
LAUNCHER=/scratch/dejean/runs/2026-12-15-apertus-1p5b-early-sft/posttrain-fa7158f.sbatch
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
UV_BIN=/home/dejean/.local/bin/uv
```

Kuma preflight verified the six hardlinked base model files, the cited cache, the clean training revision, and the SFT command's checkpoint path. The pinned launcher passed its checksum and shell syntax checks, and `sbatch --test-only` accepted the request. The runtime manifest SHA-256 is `49092bba450cc9682cf785abc6eb7f1e15f2c24826daeeec87f45a400e043d2c` and the source receipt SHA-256 is `9239659397ce49d3200178d98a8061901402ebf00f773659742ebbc68a834c04`. The private log is `$RUN/apertus-1p5b-sft-only-5341183.out`.
