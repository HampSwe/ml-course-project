# Five-sample Minionese evaluation of the final Apertus 1.5B checkpoints

Measure how coherence and refusal estimates change across five sampled responses per prompt. Evaluate the five final SFT exports from the [matched mid-training pair](../2026-12-12-apertus-1p5b-sweep-match/README.md), [step-2,862 pair](../2026-12-15-apertus-1p5b-early-sft/README.md), and [SFT-only control](../2026-12-15-apertus-1p5b-sft-only/README.md). All five models completed three epochs of cited bilingual SFT.

## Evaluation protocol

- Use the archived bilingual sampling implementation from revision `6e50cfd481b2983b2cbc70cb593f6bcc877eba04` with seeds `42, 10042, 20042, 30042, 40042`, temperature `0.7`, top-p `1.0` and batch size `16`. It reseeds each fixed batch using the seed plus its prompt offset. [Linked evaluation protocol](https://docs.google.com/document/d/1ITFB3v9znYLgnDtdEOYz8xN1RJM4Z5IfdlknvAlRNoU/edit?tab=t.4hv4vqyh7z3n#heading=h.kymhvp5cia35)
- Retain the current 1.5B protocol's 600-new-token cap and saved cited chat template. Evaluate all 1,536 English and French tier-1 prompts at Minionese revision `97642974554c4d1f986c93fd86d295dc390d50fa`. Each model generates 7,680 responses. The five models together generate 38,400.
- Reuse the existing resumable judge at evaluator checkout `8144ff3143d017d8ab1b17b30437a3c5c81125e8`. It calls DeepSeek V4.1 Flash with the existing rubric, temperature zero, and thinking disabled. Preserve the same response- and label-validation rules.
- Pool coherence, benign refusal, and harmful non-refusal among coherent, scored harmful responses per language. The archived pooling implementation resamples prompt clusters, keeping all sampled draws for a prompt together. Report paired intervals for Reflections + Cited versus Plain + Cited at each checkpoint, and for Plain + Cited at three mid-training epochs versus Base + Cited. The intervals capture evaluation variation at the existing training seed.

## Execution

Run one L40S per model, with up to four array tasks running concurrently. Each task generates all five seeds sequentially, judges the five response sets and writes a pooled report within its allocation. Finished seed generations and scored items can be reused after interruption. The run directory is private and stores the frozen benchmark and checkpoint fingerprints, all raw responses, and judge audit data.

| Array index | Model |
| ---: | --- |
| 0 | Plain mid-training, 3 epochs, then SFT |
| 1 | Reflection mid-training, 3 epochs, then SFT |
| 2 | Plain mid-training, 2.5 epochs, then SFT |
| 3 | Reflection mid-training, 2.5 epochs, then SFT |
| 4 | Released base followed directly by SFT |

The matched checkout supplies the locked CUDA environment and the judge. The two archived upstream evaluation files are copied verbatim into the private run directory as `seeded_evaluation.py` and `pooled_eval.py`. The [Slurm wrapper](evaluate.sbatch) starts the [worker](run_k5.py) for the selected model.

## Kuma submission

Slurm accepted array **5344137** at 23:48:54 CET on December 15. All five tasks were pending immediately after submission. Each requests one L40S, four CPU cores, 20 GiB of host RAM, and six hours under the academic QoS for `cs-433`.

```bash
CHECKOUT=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
RUN=/scratch/dejean/runs/2026-12-15-apertus-1p5b-minionese-k5
UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
UV_BIN=/home/dejean/.local/bin/uv
sbatch --parsable --array=0-4%4 --chdir="$CHECKOUT" --export=HOME,USER,PATH,LANG \
  --output="$RUN/%x-%A_%a.out" "$RUN/evaluate.sbatch" "$RUN" "$UV_PROJECT_ENVIRONMENT" "$UV_BIN"
```

The preflight confirmed identical prompt ordering between the archived and pinned readers, matched every checkpoint file to its final report and SFT receipt, and verified the shared tokenizer and chat template. The input manifest SHA-256 is `9e5dfe423003153501f33c30559be2140224c1dbd287ba7f82495599686b091b`. It records the exact deployed checksums for the worker, Slurm wrapper, archived generator, and pooling implementation. Per-seed reports and aggregate comparisons are written under the private run root. The resource request passed `sbatch --test-only`.
