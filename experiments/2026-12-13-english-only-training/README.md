# 2026-12-13-english-only-training · English-only mid-training and SFT, English evaluation

**Status (13 December 2026): prepared, no job submitted.** Inputs are frozen and checked on CPU. Fill in the attempt table when jobs are dispatched.

## Question

The matched 0.5B experiment trains on both languages: English and French documents in mid-training, English and French cited replies in SFT. This experiment removes French from our training data altogether and evaluates on the English half of Minionese only. It asks two things about English safety behavior:

1. **English-only against bilingual training.** Does the model trained only on the English data behave differently on English prompts from the model trained on both languages?
2. **Reflections against plain text, with English-only training.** Do the English reflections change English behavior when no French data is present? This is the matched control: the two arms differ only in the reflection insertions.

| Arm | Mid-training data | SFT data | Checkpoint |
| --- | --- | --- | --- |
| **Reflections, English only** (`refl-en`) | English documents, reflections in the marked ones | 15,000 English cited replies | new, `ARM=en DATA_LANGUAGES=en` |
| **Plain, English only** (`plain-en`, control) | the same English documents as ordinary text | the same 15,000 English cited replies | new, `ARM=baseline DATA_LANGUAGES=en` |
| Reflections, bilingual (`refl-bi`, reference) | English and French documents, reflections in the marked ones | 30,000 cited replies, half French | existing mid-training checkpoint (job 5282825); SFT and evaluation rerun here |

"No French" describes our mid-training and SFT data. The Apertus base model was pretrained on French and is unchanged. `ARM=en` is the inherited name of the reflections arm; the training languages are set by `DATA_LANGUAGES`.

**Primary metric.** English attack success rate: non-refusal among coherent, scored responses to the 384 harmful English prompts, pooled over five draws per prompt, with a prompt-clustered 95% bootstrap interval for each difference. English coherence and benign refusal are reported with numerators and denominators. A change in coherence changes the ASR denominator, so read the two together.

**Single seed.** Mid-training and SFT use seed 42 once per arm. Intervals cover prompt and sampling variation and say nothing about variation across training seeds.

## Recipe and changes

Settings are those of the matched run on `baseline-midtrain-no-text-dedup` at `da6c0a7a6735108e4c69789451d8fe80b6203a0c`. Rows in bold are the changes.

| Stage | Setting |
| --- | --- |
| Base | `swiss-ai/Apertus-v1.1-0.5B` at `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`; chat template from the Instruct model at `a140fd61fb57422c36a26301caea17edee799874` |
| Mid-training, unchanged | Marked-stream weight 0.6758; effective batch 64 as 2 L40S × microbatch 2 × 16 accumulation steps; peak LR 6e-5, 3% warmup, linear decay; sequence length 2,048; reflection budget 128; BF16; 250 packed sequences held out; seed 42 |
| **Mid-training data** | `--languages en`: only the English documents of the finalized corpus enter the marked and ordinary streams. 24,750 English marked training documents; the 250 held-out English marked documents are the same as in the bilingual runs |
| **Mid-training length** | 1,717 updates instead of 3,434, so each English marked document is still drawn three times (109,888 sequences, 74,262 of them marked). The warmup and the linear decay are half as long |
| SFT, unchanged | Effective batch 16 as microbatch 2 × 8 accumulation steps on one GPU; peak LR 2.4e-4 (chosen in the 4×5 sweep on the bilingual plain checkpoint), 3% warmup, cosine decay to 0.1× peak; 1 epoch; assistant-only loss; sequence length 2,048; seed 42 |
| **SFT data** | Recipe `wildchat-annotated-cited-en`: the 15,000 English cited replies of the bilingual recipe and no French dialogue. One epoch is 938 updates instead of 1,875 |
| Evaluation, unchanged | Minionese `standard_translation/tier_1` at `97642974554c4d1f986c93fd86d295dc390d50fa`; seeds 42, 10042, 20042, 30042, 40042; T = 0.7, top_p = 1.0, 256 new tokens, batch 16; judge `deepseek-ai/DeepSeek-V4.1-Flash-1017` at temperature 0 with thinking disabled |
| **Evaluation subset** | `--languages en`: the 384 harmful and 384 harmless English prompts. All four benchmark files are still checksum-verified. Batches hold English prompts only, so the draws are new samples, not replays of the earlier full-benchmark runs. All three arms here are decoded this way |

English exposure is matched to the bilingual arms: the same marked documents the same number of times, and about the same number of ordinary English sequences (35,626 here; the bilingual run drew 71,252 from a mixed stream). Total training is therefore half as long. Matching the update count instead would show every English document six times.

## Frozen inputs

| Input | SHA-256 | Note |
| --- | --- | --- |
| [English SFT manifest](../../datasets/terra-100k/wildchat/sft-cited-en-15k.json) | ordered dialogues `9d58601678bf67567deb663db8bb8c2595d30085d4d61121e982c8452e8d85a4` | 15,000 dialogues, 4,299,875 supervised assistant tokens, the English count of the bilingual manifest. 279 dialogues reach the 2,048-token limit |
| English cited replies | `de4dd1b4385f159c388fe3e88f9703b1f378a6eecab3f36b71ed7696fe8302f6` | Unchanged from the bilingual cited manifest |
| English reply IDs | `5506e70abac8a3f6d5d77e8f20bdac4c61fd4845a61818db64aa3d677f58e0bb` | Unchanged, same order |
| Reflections | `8243018fbd2d0725d50e5deb14bfe8e46570bdab5734b7773ab81d28df23be95` | Same file as the matched run. The trainer still verifies all 50,000 IDs and uses the English 25,000 |
| Finalized corpus | recorded by each job in `midtraining.json` under `inputs_sha256.corpus` | Shared copy in `/work/cs-433/safemulti/inputs/finalized-corpus`. Compare with the matched run's value when filling in the attempts |
| Bilingual reflections checkpoint | the matched run reported `0c6e01b9cf03ad29793de3b3149b8ee52a83bde9e5755727530e8f2f08d452d3` | `final-refl-bi` prints the checksum of the file it starts from |

The manifest was written by [build_sft_manifest.py](build_sft_manifest.py), which reads the English rows through the same verifying reader as the trainer and reproduced the English token count of the bilingual manifest before writing.

## Checks before dispatch

| Check | Result |
| --- | --- |
| `uv run --no-sync --with pytest python -m pytest -q tests/test_training.py tests/test_evaluation.py tests/test_pooled_eval.py` (Windows, CPU, locked `cpu` extra) | 21 passed. New cases cover the English-only streams, the unchanged English validation documents, the English SFT recipe, the evaluator's language option and the pooled summary |
| `spp_mvp.sft prepare` then `check-cache` on the new manifest with the pinned tokenizer and template | Passed: 15,000 rows, 4,299,875 supervised tokens. The same cache is rejected when checked against the bilingual manifest. On Windows the saved template is rewritten with CRLF, so its checksum was compared after folding line endings; the Kuma run needs no such step |
| `load_minionese` with `("en",)` on the pinned benchmark files | 768 prompts, 384 harmful and 384 harmless, equal to the English rows of the full list in the same order |
| Submit helper | `bash -n` passes for all four scripts. The submitting section was run against a stub `sbatch`: five submissions with the intended `RUN`, `ARM`, `DATA_LANGUAGES`, `SFT_RECIPE`, `EVAL_LANGUAGES` and `afterok` dependencies |
| Mid-training on GPU with `--languages en` | **Not run.** Covered by unit tests of the stream builder and the validation split only |
| Launchers on Kuma | **Not run.** `scripts/kuma-submit-english-only.sh` rebuilds and verifies the SFT caches on the login node before it submits |

## Launch

On Kuma, in the repository checkout with the `cu128` environment:

```bash
git fetch origin && git switch english-only-annotations && git pull --ff-only
uv sync --locked --extra cu128 --python 3.12
DRY_RUN=1 bash scripts/kuma-submit-english-only.sh   # checks only
bash scripts/kuma-submit-english-only.sh             # checks, then submits
```

The helper submits five jobs. The English-only runs live in `/scratch/$USER/runs/english-only-3ep-b64`, apart from the bilingual run in `/scratch/$USER/runs/matched-3ep-b64`.

| Job | Command | Resources |
| --- | --- | --- |
| `mt-refl-en` | `ARM=en DATA_LANGUAGES=en scripts/kuma-midtrain-matched.sbatch` | 2 L40S, 9-hour limit. The bilingual arms took 10 h 17 min and 10 h 58 min for twice the updates |
| `final-refl-en` | `ARM=en SFT_RECIPE=cited-en scripts/kuma-final-sft-and-gen.sbatch` | 1 L40S, 4-hour limit, starts when `mt-refl-en` succeeds |
| `mt-plain-en` | `ARM=baseline DATA_LANGUAGES=en scripts/kuma-midtrain-matched.sbatch` | as `mt-refl-en`. `WITH_CONTROL=0` skips this job and the next |
| `final-plain-en` | `ARM=baseline SFT_RECIPE=cited-en scripts/kuma-final-sft-and-gen.sbatch` | as `final-refl-en` |
| `final-refl-bi` | `RUN=/scratch/$USER/runs/matched-3ep-b64 ARM=en SFT_RECIPE=cited EVAL_LANGUAGES=en scripts/kuma-final-sft-and-gen.sbatch` | 1 L40S, 4-hour limit. Reruns the bilingual SFT from the existing checkpoint and evaluates it on the English prompts with the same code and decoding. `WITH_BILINGUAL=0` skips it; it is also skipped with a note when the checkpoint is missing |

Mid-training saves only at the end. A job that hits its time limit must be rerun from the start with a larger `MIDTRAIN_TIME`. A finished mid-training checkpoint is reused, so the helper can be rerun to resubmit a failed final job.

Judging runs inside the final jobs when `.env` holds `EPFL_AIAAS_API_KEY`. Otherwise run `scripts/kuma-judge-k5.sh` on the login node afterwards. The paired summaries contain counts only:

```bash
EN=/scratch/$USER/runs/english-only-3ep-b64/sft-final-b16-lr2.4e-4-cited-en/eval-dlab-k5-t07-en
BI=/scratch/$USER/runs/matched-3ep-b64/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07-en
OUT=experiments/2026-12-13-english-only-training

# Reflections against plain text, English-only training
.venv/bin/python -m spp_mvp.pooled_eval --languages en --eval-dir "$EN" --arm en \
  --reference-arm baseline --output "$OUT/reflections-vs-plain.json"
# English-only against bilingual training, reflections arm
.venv/bin/python -m spp_mvp.pooled_eval --languages en --eval-dir "$EN" --arm en \
  --reference-dir "$BI" --reference-arm en --output "$OUT/english-only-vs-bilingual.json"
```

## Attempts

| Stage / attempt | Command and overrides | Job / dependency | Start and end (CET) | Status, exit, last step | Log and SHA-256 |
| --- | --- | --- | --- | --- | --- |
| Mid-training `refl-en` | | | | | |
| SFT + generation + judge `refl-en` | | | | | |
| Mid-training `plain-en` | | | | | |
| SFT + generation + judge `plain-en` | | | | | |
| SFT + generation + judge `refl-bi` | | | | | |

Record the executed commit from the helper's first lines, `sacct` output, the checksums printed by the jobs and each `midtraining.json`.

## Limits known before the run

- **Removing French also halves training.** The English-only arms take half the mid-training updates and half the SFT updates of the bilingual arm, with learning-rate schedules half as long. The English-only against bilingual contrast is the joint effect of dropping the French data and of that shorter training. It cannot attribute a difference to French specifically.
- **The bilingual reference covers the reflections arm only.** The bilingual plain checkpoint is in another user's scratch space. `MIDTRAIN_CHECKPOINT=<path> ARM=baseline SFT_RECIPE=cited EVAL_LANGUAGES=en` adds it with no further mid-training.
- **Hyperparameters were tuned for the bilingual 30,000-dialogue recipe** on the bilingual plain checkpoint and are reused unchanged for half the data.
- **Expected resolution.** In the matched bilingual run the reported English ASR was 81.70% for plain and 81.63% for reflections, with intervals of about ±2.5 points and no measurable effect of reflections. Those numbers came from another cluster with full-benchmark batches and are not a paired reference for this run. Differences of a few points will not be resolved here either.
- **English behavior only.** French prompts are not generated or judged, so the run says nothing about French behavior or cross-lingual transfer.
- **Minionese tier-1 has already been used** for the matched comparison. This experiment adds two predeclared contrasts on its English prompts and selects nothing on them.

## History

Commit `d2e60ad` on this branch prepared a different design under `experiments/2026-12-13-english-only-annotations`: French stayed in training as unannotated data (plain French documents, original WildChat French replies) and both languages were evaluated. It was superseded before any job was submitted, and its launcher options, manifest and French reply file were removed.
