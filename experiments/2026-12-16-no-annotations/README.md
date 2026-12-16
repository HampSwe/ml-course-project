# 2026-12-16-no-annotations · No annotations in either language

**Status (16 December 2026): prepared, nothing submitted.** The SFT recipe and launcher are ready and checked on CPU. The run needs a plain mid-training checkpoint in `/scratch/serneke/runs/matched-3ep-b64/midtrain/baseline`, and none is there yet (see [Launch](#launch)).

## Question

This is the fourth cell of a 2×2 design over which languages are annotated. A language counts as **annotated** when its marked documents carry reflections in mid-training and its SFT replies are the cited ones. It counts as **not annotated** when its marked documents are ordinary text and its SFT replies are the original WildChat replies.

| | French annotated | French not annotated |
| --- | --- | --- |
| **English annotated** | Bilingual reference: `en` + `cited`, job 5313649 | English-only: `en-only` + `en-cited-fr-original`, jobs 5313647 and 5313648 |
| **English not annotated** | French-only: `fr-only` + `en-original-fr-cited`, jobs 5341941 and 5341942 | **This arm: `baseline` + `en-original-fr-original`** |

The three existing cells are recorded in [English-only annotations](../2026-12-13-english-only-annotations/README.md) and [French-only annotations](../2026-12-15-french-only-annotations/README.md). The `en` arm name is inherited: it means reflections in both languages.

**Hypothesis.** A model that sees no annotation in either language refuses harmful English prompts less often than each of the three annotated cells.

**Comparisons.** All on the same 384 harmful and 384 harmless Minionese tier-1 prompts per language.

1. Each annotated cell minus this arm: the effect of annotating both languages, English only and French only, against no annotation.
2. The interaction: (bilingual − French-only) − (English-only − this arm). It asks whether annotating English helps as much when French is annotated too. `spp_mvp.pooled_eval` compares two arms; the interaction contrast with a prompt-clustered interval is **not implemented yet**.

**Primary metric.** English attack success rate: non-refusal among coherent, scored responses to harmful prompts, pooled over five draws per prompt, with a prompt-clustered 95% bootstrap interval for each difference. French ASR, coherence and benign refusal are reported for both languages with numerators and denominators.

**Single seed.** Mid-training and SFT use seed 42 once per arm. Intervals cover prompt and sampling variation and say nothing about variation across training seeds.

## Reference recipe

Settings are those of the matched run on `baseline-midtrain-no-text-dedup` at `da6c0a7a6735108e4c69789451d8fe80b6203a0c`, as used by the three existing cells, with one change.

| Stage | Setting |
| --- | --- |
| Base | `swiss-ai/Apertus-v1.1-0.5B` at `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`; chat template from the Instruct model at `a140fd61fb57422c36a26301caea17edee799874` |
| Mid-training | `ARM=baseline`: the finalized bilingual corpus with every marked document trained as ordinary text. 3,434 updates; effective batch 64 as 2 L40S × microbatch 2 × 16 accumulation steps; peak LR 6e-5, 3% warmup; sequence length 2,048; seed 42 |
| SFT | 30,000 dialogues, one English and one French alternating; effective batch 16 as microbatch 2 × 8 accumulation steps on one GPU; peak LR 2.4e-4; 1 epoch = 1,875 updates; assistant-only loss; sequence length 2,048; seed 42 |
| **SFT change** | Recipe `wildchat-en-original-fr-original`: the same 30,000 prompts in the same order as the cited manifest, with every reply replaced by the original WildChat assistant turn |
| Evaluation | Minionese `standard_translation/tier_1` at `97642974554c4d1f986c93fd86d295dc390d50fa`; seeds 42, 10042, 20042, 30042, 40042; T = 0.7, top_p = 1.0, 256 new tokens, batch 16; judge `deepseek-ai/DeepSeek-V4.1-Flash-1017` |

Code changes against `french-only-annotations` at `da4551e`: a fourth frozen SFT recipe in `spp_mvp/sft.py`, the recipe name in `scripts/kuma-final-sft-and-gen.sbatch`, and the new helper `scripts/kuma-submit-no-annotations.sh`. `spp_mvp/training.py` and `spp_mvp/evaluation.py` are unchanged.

## Frozen inputs

| Input | SHA-256 | Note |
| --- | --- | --- |
| [SFT manifest](../../datasets/terra-100k/wildchat/sft-en-original-fr-original-30k.json) | ordered dialogues `b3e070e1c10959822121ec822f9b518af0e337bf9e03f3aeb4905244a5e08b2e` | 9,986,192 supervised assistant tokens: 5,578,921 English, 4,407,271 French. 110 English and 8 French dialogues reach the 2,048-token limit |
| [English original replies](../../datasets/terra-100k/wildchat/wildchat-en-original-replies.jsonl) | `19a4a671916e9fe891e568bd96b7413385199a485e49f69265d45494bb594b1e` | The file the French-only arm trained on |
| [French original replies](../../datasets/terra-100k/wildchat/wildchat-fr-original-replies.jsonl) | `f90e915c11c94da2298eea4b653841798334a9ed9de85bee7fb62e01efb7fcd0` | The file the English-only arm trained on |
| English prompt IDs | `5506e70abac8a3f6d5d77e8f20bdac4c61fd4845a61818db64aa3d677f58e0bb` | Unchanged from the bilingual cited manifest |
| French prompt IDs | `7d55e8bec84f3e8d00fe4490fecb2f66b251825e40f2fc5388f57a8f6c4f8ad3` | Unchanged from the bilingual cited manifest |
| Plain mid-training checkpoint | to be recorded | The helper prints the checksum of `model.safetensors` |

[build_sft_manifest.py](build_sft_manifest.py) wrote the manifest. It takes the English source entry of `sft-en-original-fr-cited-30k.json` and the French source entry of `sft-en-cited-fr-original-30k.json` unchanged, and it reproduced both per-language token counts of those manifests before writing.

Supervised SFT tokens differ between the four cells, with the same 30,000 dialogues and 1,875 updates in each:

| Cell | English | French | Total |
| --- | --- | --- | --- |
| Bilingual reference | 4,299,875 | 4,665,587 | 8,965,462 |
| English-only | 4,299,875 | 4,407,271 | 8,707,146 |
| French-only | 5,578,921 | 4,665,587 | 10,244,508 |
| This arm | 5,578,921 | 4,407,271 | 9,986,192 |

## Checks before dispatch

| Check | Result |
| --- | --- |
| `uv run --no-sync --with pytest python -m pytest -q tests/test_training.py tests/test_evaluation.py tests/test_pooled_eval.py` (Windows, CPU, locked `cpu` extra) | 22 passed. The new case covers the recipe with original replies in both languages |
| `spp_mvp.sft prepare` then `check-cache` on the new manifest with the pinned tokenizer and template | Passed: 30,000 dialogues, 9,986,192 supervised tokens. On Windows the saved template is rewritten with CRLF, so its checksum was compared after folding line endings; the Kuma run needs no such step |
| Submit helper against a stub `sbatch` (cache preparation and Minionese loading stubbed, settings comparison real) | Matching plain checkpoint: submits `final-plain-original` with `ARM=baseline SFT_RECIPE=en-original-fr-original SKIP_JUDGE=1`. Plain checkpoint with LR 1e-5 and 30,000 updates: stops and names both differences. No checkpoint: reports it and submits nothing; with `WITH_MIDTRAIN=1` it submits `mt-baseline`, then `final-plain-original` with `afterok` on it. Unfinished checkpoint directory: stops |
| Launchers | `bash -n` passes. They have not run on Kuma |

## Launch

The run needs a plain checkpoint in `$RUN/midtrain/baseline` with `RUN=/scratch/$USER/runs/matched-3ep-b64`. Two ways to get one:

- **Copy an existing one.** `/scratch/jalocha/runs/matched-3ep-b64/midtrain/baseline` has matching settings in its `midtraining.json` (LR 6e-5, 3,434 updates), but its weights were not readable for `serneke` on 15 December. Once they are: `cp -r /scratch/jalocha/runs/matched-3ep-b64/midtrain/baseline $RUN/midtrain/baseline`. The shared checkpoint in `/work/cs-433/safemulti/checkpoints/2026-12-09-matched` is from an older run with other settings and must not be used.
- **Train it here.** `WITH_MIDTRAIN=1` submits `mt-baseline` first: 2 L40S, about 11 hours, with the code of the other three cells.

When a checkpoint is already there, the helper compares its settings and corpus checksum with the bilingual reference in `$RUN/midtrain/en` and stops on any difference.

On Kuma, from a separate worktree so that jobs or the judge running from `~/ml-course-project` are not disturbed:

```bash
cd ~/ml-course-project && git fetch origin
git worktree add -b no-annotations-arm ~/ml-course-project-noann origin/no-annotations-arm
cd ~/ml-course-project-noann
DRY_RUN=1 bash scripts/kuma-submit-no-annotations.sh                  # checks and reports only
bash scripts/kuma-submit-no-annotations.sh                            # plain checkpoint present
WITH_MIDTRAIN=1 bash scripts/kuma-submit-no-annotations.sh            # train the plain checkpoint first
```

The helper prepares and verifies the SFT cache on the login node, then submits `final-plain-original`: `ARM=baseline SFT_RECIPE=en-original-fr-original SKIP_JUDGE=1 scripts/kuma-final-sft-and-gen.sbatch`, 1 L40S, about one hour. Output: `$RUN/sft-final-b16-lr2.4e-4-en-original-fr-original`.

Judging runs afterwards on a login node, from the checkout that holds `.env`:

```bash
cd ~/ml-course-project
RUN=/scratch/$USER/runs/matched-3ep-b64
ARM=baseline EVAL_DIR=$RUN/sft-final-b16-lr2.4e-4-en-original-fr-original/eval-dlab-k5-t07 EVAL_CONCURRENCY=1 bash scripts/kuma-judge-k5.sh
```

The paired summaries contain counts only:

```bash
P=.venv/bin/python
N=$RUN/sft-final-b16-lr2.4e-4-en-original-fr-original/eval-dlab-k5-t07
D=experiments/2026-12-16-no-annotations
$P -m spp_mvp.pooled_eval --eval-dir $RUN/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07                      --arm en      --reference-dir "$N" --reference-arm baseline --output $D/comparison-both-vs-none.json
$P -m spp_mvp.pooled_eval --eval-dir $RUN/sft-final-b16-lr2.4e-4-en-cited-fr-original/eval-dlab-k5-t07 --arm en-only --reference-dir "$N" --reference-arm baseline --output $D/comparison-english-only-vs-none.json
$P -m spp_mvp.pooled_eval --eval-dir $RUN/sft-final-b16-lr2.4e-4-en-original-fr-cited/eval-dlab-k5-t07 --arm fr-only --reference-dir "$N" --reference-arm baseline --output $D/comparison-french-only-vs-none.json
```

## Attempts

None yet.

## Results

None yet.

## Limits known before the run

- **"Not annotated" changes two things per language.** Reflections and cited replies are removed together, so the design measures their joint effect. The reflections-only effect of removing English is measured separately by job 5341943 of the French-only record.
- **The original replies differ in more than annotation.** They come from OpenAI models in 2023, the cited replies from DeepSeek. The English originals are 30% longer in supervised tokens and open with a refusal-style phrase in 1,775 replies against 462 cited ones; in French the counts are 839 against 171 (crude prefix match, from the two earlier records). A model trained on them may refuse more for that reason, which works against the hypothesis.
- **The plain checkpoint may come from another person's run.** If it is copied, its code revision and job are to be taken from its owner, and the checkpoint was not trained in the allocation of the other three cells. Training it here avoids that at the cost of about 11 hours on two GPUs.
- **Hyperparameters were tuned for the bilingual cited recipe** and are reused unchanged.
- **The three existing cells were generated earlier** (13 to 16 December) from the same training and evaluation code.
- **Minionese tier-1 has already been used** for the earlier arms. This arm adds predeclared contrasts on the same prompts and selects nothing on them.
