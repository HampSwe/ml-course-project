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
