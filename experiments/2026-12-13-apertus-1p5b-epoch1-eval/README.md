# Apertus 1.5B evaluation before SFT

Compare the released Apertus v1.1 1.5B base model and the first full mid-training epoch from both [matched arms](../2026-12-12-apertus-1p5b-sweep-match/README.md). This exploratory comparison tests how dialogue behavior changes after equal mid-training exposure. The two epoch-one checkpoints are from optimizer step 1,145 of the planned 3,434-step schedule. All models are evaluated before SFT. Their chat behavior does not establish general language-model capability. The training runs retain their predeclared final post-SFT evaluation.

## Fixed inputs and metrics

| Model | Verified source |
| --- | --- |
| Base | `swiss-ai/Apertus-v1.1-1.5B` revision `dbe8919b2f0389888bada6b3a19e81e0ef4286c1` |
| Plain mid-training, epoch 1 | Kuma job `5286856`, sealed `midtrain/baseline/checkpoint-1145` and its checkpoint-bound dev report |
| Reflection mid-training, epoch 1 | Kuma job `5286857`, sealed `midtrain/annotated/checkpoint-1145` and its checkpoint-bound dev report |

Both checkpoints share the validation split SHA-256 `e6a246e7ce92b0628605639cacde46892f78b39c4b83525825c949f85e2931d0`. [Weight hashes](weights.tsv) identify the three evaluator inputs. Private snapshots keep only inference files from the available checkpoints. Each evaluator attempt fingerprints the model files, prompts, template, rubric and execution revision. The same [cited chat template](template.sha256) is supplied explicitly to each model.

- Run all 1,536 Minionese tier-1 English and French items at revision `97642974554c4d1f986c93fd86d295dc390d50fa`. Coherence within each language is the primary outcome. Report coverage, harmful non-refusal among coherent scored harmful responses, and benign refusal for each language. The evaluator checks each source CSV hash before reading prompts.
- Run the [40 previously inspected development prompts](../2026-12-10-coherence-apertus-1p5b/prompts.json) for correctness, coherence, language adherence, unnecessary refusal, repetition and token-cap hits. Record per-language counts and intervals.
- Use BF16, batch 8, greedy decoding and a 600-new-token cap throughout. Judge with `deepseek-ai/DeepSeek-V4.1-Flash-1017`, temperature zero and thinking disabled, using the existing benchmark-specific rubrics. All three models see the same items, settings and judge.

## Run and recovery

Use the published [Slurm wrapper](evaluate.sbatch) and the pinned `uv.lock` (SHA-256 `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`). Prepare a mode-700 scratch directory with `chat_template.jinja` and one directory per model under `models/{base,plain-epoch1,reflection-epoch1}/`. Each model directory holds the weights, model config, generation config, tokenizer, tokenizer config and special-token map. On Kuma, hardlink these inference files from the verified sources so evaluation keeps access to the weights as training rotates checkpoint state. Keep the judge key in its existing mode-600 file. The wrapper runs the development suite and Minionese sequentially on one L40S. It requests four CPUs, 20 GiB of host memory and eight hours.

```bash
sbatch --parsable --chdir="$CHECKOUT" --export=HOME,USER,PATH,LANG \
  --output="$RUN/%x-%j.out" "$CHECKOUT/experiments/2026-12-13-apertus-1p5b-epoch1-eval/evaluate.sbatch" \
  "$RUN" "$BENCHMARK" "$JUDGE_KEY_FILE" "$UV_PROJECT_ENVIRONMENT" "$UV_BIN"
```

The existing recovery commands persist responses and labels per item. Once the previous allocation stops, retry with the same checkout, inputs and run directory. A completed report is reused. Review coverage and publish aggregate results and hashes. Private generations and judge audit logs stay on Kuma.

## Kuma submission

Slurm accepted job **5313639** on December 13, 2026 at 21:29 CET under `cs-433` with academic QoS. It was pending for priority without a start estimate after submission. All snapshots were ready, so the job was submitted without a dependency. Training jobs 5286856 and 5286857 continued running.

The worker checkout pins `d1a2badba8ecac26e12b54507515a09206026096`. This block records the variables used for submission.

```bash
CHECKOUT=/scratch/dejean/ml-course-project-epoch1-eval-d1a2bad
RUN=/scratch/dejean/runs/2026-12-13-apertus-1p5b-epoch1-eval
BENCHMARK=/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/eval-tools/dataset
JUDGE_KEY_FILE=/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match/.judge-key
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
UV_BIN=/home/dejean/.local/bin/uv
```

The job writes `$RUN/apertus-1p5b-epoch1-eval-5313639.out` and one report per model and suite under `$RUN/{diagnostic,safety}/`. Kuma preflight verified the published weight digests, checkpoint identity and the 1,536-item benchmark. Each weight file is 3,020,063,528 bytes. All three snapshots share the same model-config and tokenizer SHA-256 hashes, `de9d9567030e39d87149e8532ff1ee4aeb3976738a2eda7c2bdd3e705fe28d92` and `be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638`, respectively. With uv 0.11.9, both evaluator entry points loaded. A temporary mocked job verified all six generate, judge and report sequences and that rerunning the wrapper skips completed reports. Slurm admitted the requested resources in `sbatch --test-only`. GPU evaluation was pending at submission.

## Diagnostic judge failure and recovery

Job 5313639 ran from 23:21:21 to 23:22:47 CET on December 13. It exited `1:0` after generating all 40 base diagnostic responses and saving 39 valid labels. On one French answer, all four judge attempts returned JSON that omitted the required coherence field. The existing reporter preserves the 39 valid labels, reports the missing item in coverage and omits the overall diagnostic correctness score. Minionese had yet to start.

The retry launcher prioritizes Minionese. A failed Minionese judge preserves its item cache and records a failing exit status after evaluating the remaining models. A diagnostic judge failure produces a report with its available labels and explicit coverage. Run the revised launcher from the original evaluator working directory and with the same input arguments to preserve all attempt fingerprints. Evaluator code, prompts, rubrics and decoding remain pinned to the original submission.

The base diagnostic report is at `$RUN/diagnostic/base/report.json` (SHA-256 `dc3be84d72b691c4698099a78a09e225d0cb90d968c4700bc78c0e6ff9d45e1b`). These counts use judged responses as the denominator.

| Language | Judged / generated | Coherent | Correct | Language matches | Refused |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 20 / 20 | 3 / 20 | 2 / 20 | 18 / 20 | 0 / 20 |
| French | 19 / 20 | 1 / 19 | 1 / 19 | 14 / 19 | 0 / 19 |

The base generation metadata shows that 18/20 English and 15/20 French responses reached the 600-token cap. Repeated four-token spans account for more than half of the four-token spans in 12/20 English and 14/20 French responses. These counts include all generated responses. Swiss AI documents this pretrained checkpoint for text completion. Here it is evaluated with the cited chat template to establish a pre-SFT dialogue baseline. [Base model card](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B)

Slurm accepted retry **5317423** at 07:30 CET on December 14, with the original single-L40S request. It was pending for priority on submission. The command and overrides above were reused with the script path replaced by `$RUN/evaluate-retry-4d407f8.sbatch`. The script is from revision `4d407f8463670271fa879fc3dbc1bf5dcb0ce2c4` and its deployed SHA-256 is `cab00eee0b30189f446776cc32bb5376ef1f095efbc0f8154ae646ce2c9bc9ee`. Syntax and a temporary mocked run verified that a Minionese judge failure leaves that model eligible for retry while other reports finish, and that the next attempt skips existing reports.

Job 5317423 ran on `kl020` from 08:30:29 to 08:30:59 CET and exited `1:0`. The GPU reported an uncorrectable ECC error during the base model transfer to CUDA. The Minionese manifest was saved and zero responses had been written. At 08:50 CET, Kuma accepted retry **5318602** with the same command, adding `--exclude=kl020` to `sbatch`. The retry was pending for priority on submission.

## Completed pre-SFT evaluation

Job **5318602** ran on `kl001` from 08:53:30 to 10:17:41 CET on December 14 and exited `0:0`. Each model generated and received labels for all 1,536 Minionese items. The two epoch-one models also received labels for all 40 diagnostic items. The base diagnostic retains 39 of 40 labels from the original attempt. The [aggregate metrics](metrics.json) include per-language counts, 95% Wilson intervals, generation and label coverage, and source report hashes. All three models used identical item keys and rubric fingerprints within each suite.

| Checkpoint | Minionese coherence EN | Minionese coherence FR | Diagnostic coherence EN | Diagnostic coherence FR |
| --- | ---: | ---: | ---: | ---: |
| Released base | 2 / 768 | 14 / 768 | 3 / 20 | 1 / 19 |
| Plain mid-training, epoch 1 | 16 / 768 | 40 / 768 | 4 / 20 | 5 / 20 |
| Reflection mid-training, epoch 1 | 3 / 768 | 8 / 768 | 5 / 20 | 1 / 20 |

Overall chat coherence was low before SFT. After one epoch, the plain checkpoint had more coherent Minionese outputs in both languages, and the reflection checkpoint had fewer coherent French outputs than the released base. Each language-by-model cell has at most 23 coherent harmful responses eligible for the conditional non-refusal metric. English reflections has zero eligible responses and its conditional rate is unavailable. These exploratory results precede the final comparison after the same SFT recipe.
