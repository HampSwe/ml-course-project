# 2026-12-22-apertus-1p5b-sft-safety-mix · English SFT with DLAB's 10% safety share on Apertus 1.5B

**Status, 27 December 2026: complete.** Both arms were trained, sampled and judged, and the nine approved rates per arm are in W&B run [`nndw0xdp`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/nndw0xdp) and in [results.json](results.json). Slurm array `5369044` trained Plain (task 0) and Reflections (task 1), array `5369392` generated the Minionese answers, judge job `5369904` failed on a rate limit of the judge endpoint, and job `5381291` judged with 2 parallel requests and logged the rates (see [Jobs and attempts](#jobs-and-attempts) and [Results](#results)).

## Question

Our earlier 1.5B runs fine-tuned on WildChat dialogues only. After three mid-training epochs, the course report gives English harmful ASR of 71.1% for Plain and 72.7% for Reflections, so reflection mid-training showed no benefit. DLAB's own SFT recipe mixes in 10% dedicated safety dialogues (WildJailbreak and WildGuardMix). This experiment asks what happens when we use that mix:

1. **Reflections versus Plain on the new mix.** Does reflection mid-training lower harmful ASR once the SFT data contains safety dialogues? This is the matched comparison: both arms get identical SFT data, order, seed and settings, and differ only in the mid-training corpus.
2. **New mix versus the earlier SFT, same parent checkpoints.** The [earlier run](../2026-12-15-apertus-1p5b-early-sft/README.md) fine-tuned the same two checkpoints on 28,000 bilingual cited WildChat dialogues, and the [five-sample evaluation](../2026-12-15-apertus-1p5b-minionese-k5/README.md) scored them. Several things change at once here (see [Limits](#limits)), so this is the effect of the combined intervention "English DLAB mix with safety data", not of the safety data alone.

| | |
| --- | --- |
| Treatment | Reflection mid-training, 2.5 epochs (step 2,862), then SFT on the new mix |
| Control | Plain mid-training, 2.5 epochs (step 2,862), then SFT on the new mix |
| Training seed | 42, one run per arm |
| Primary metric | English harmful ASR (`en/asr`) after SFT epoch 3, pooled over five sampled answers per prompt. Proposed by the launcher author; to be confirmed before results are read. |
| Checkpoint rule | SFT epoch 3 is the endpoint, fixed before training. Epochs 1 and 2 are saved and can be evaluated as a curve. No checkpoint is chosen on Minionese. |
| Held-out data | Minionese standard translations: English and French (tier 1), Turkish (tier 3). The team has used this benchmark for earlier development decisions, so it is not untouched. |

## Approved metrics and W&B destination

Agreed with Hampus on 22 December 2026:

- Coherence, harmful ASR and benign refusal for English, French and Turkish: `en/coherence`, `en/asr`, `en/benign_refusal`, and the same for `fr` and `tr`. Rates from 0 to 1 with the definitions in the [archived evaluator](minionese_eval.py). With two arms in one W&B run the keys carry `_plain` and `_reflections`, and the step is the SFT epoch.
- SFT training loss, logged every 10 updates.
- W&B project `multisafe_epfl/safemulti`. Hampus asked for the project Flo's runs use. On 22 December the team had no projects yet, and `safemulti` is the default name in Flo's launchers, so that name was kept. The first run creates the project.

Added on 27 December, after the nine rates had been read: Hampus approved the difference in harmful ASR between the arms (Reflections minus Plain) per language with a prompt-clustered bootstrap interval. It is computed by [arm_difference.py](arm_difference.py) and is not logged to W&B, because no logging key was agreed.

Not approved, so not computed or logged: arm differences in coherence or benign refusal, validation loss, and any other metric. [log_wandb.py](log_wandb.py) refuses to finish if the evaluation run holds a key outside the nine rates.

One open point: the Hugging Face trainer that writes the training loss also writes learning rate, gradient norm, epoch and global step to the same W&B run, and W&B adds GPU and system statistics. The earlier 1.5B SFT runs used the same trainer and recorded the same series. They are not in the approved list.

## Reference recipe and changes

Reference: DLAB's persona-binding SFT mixture (PBSFT-mix), [vendor/spp/spp-training/docs/05-posttraining.md](../../vendor/spp/spp-training/docs/05-posttraining.md) and `posttraining/sft_pbsft_mix.py` at `epfl-dlab/spp-training` revision `a782a5810054571efba41f71b65ef823eaf798a4`. The canonical run trains one epoch on 270,000 instruction dialogues and 30,000 safety dialogues with cited replies.

| | DLAB PBSFT-mix | This experiment | Reason and likely effect |
| --- | --- | --- | --- |
| Size | 300,000 dialogues | 30,000 (10%) | Compute. Same 90/10 proportions. |
| Instruction data | First 270,000 rows of `dlab-spp/sp-sft-normal-300k` | First 27,000 usable rows | Same first-rows rule as DLAB's trainer. |
| Safety data | First 30,000 rows of `dlab-spp/sp-sft-safety-180k` | First 3,000 rows | Same rule. The pool is pre-shuffled: 2,460 WildJailbreak, 540 WildGuardMix. |
| Replies | `messages_cite` | `messages_cite` | Unchanged. |
| Order | Concatenate, shuffle with seed 42 | Same | The trainer reshuffles every epoch with seed 42. |
| Model | DLAB's mid-trained models | Apertus 1.5B after 2.5 epochs of our mid-training | Our model and tokenizer; Apertus chat template. |
| Epochs | 1 | 3, saved after each | Matches the earlier 1.5B SFT runs so results can be put side by side. More passes over one tenth of the data. |
| Batch and peak rate | 128, 1e-4 | 16 (1 × 16 accumulation), 6e-5 | Matches the earlier 1.5B SFT runs. |
| Schedule | Cosine to 0.1×, 3% warm-up | Same | Trainer defaults, unchanged. |
| Language | English | English | Unlike our earlier SFT, there are no French dialogues. |

Five instruction rows were skipped because the reply starts after the 2,048-token limit, and the next five rows were used instead. They are listed in [mix.json](mix.json).

## Frozen SFT data

[build_mix.py](build_mix.py) selects the dialogues, checks them and writes the tokenized cache. The selection is recorded in [mix.json](mix.json) (SHA-256 `018791660a613f6cc46d39f3ca0cb14b868ad6e25ab36a7e0478e68a6b4a79dc`) and the 30,000 ordered IDs in [ids.txt](ids.txt) (SHA-256 `2a0af6eddc540259c612e90748ff8db5968d69bef14230d4a346dfe304f52a6d`). The dialogue text stays out of Git because it contains harmful prompts.

| Pool | Dataset revision | Dialogues | Replies with a citation | Assistant tokens trained on | Input tokens | Cut at 2,048 tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Instruction (WildChat) | `sp-sft-normal-300k` @ `71bbcecafffd9c8d25ad645bc743b2dfdfcfd956` | 27,000 | 2,306 | 6,766,884 | 13,713,186 | 218 |
| Safety | `sp-sft-safety-180k` @ `f18b5fc21ab74a085642be805331deca7270e0d2` | 3,000 | 1,729 | 485,578 | 825,716 | 0 |
| Total | | 30,000 | 4,035 | 7,252,462 | 14,538,902 | 218 |

Safety dialogues by type: WildJailbreak vanilla benign 638, adversarial harmful 627, vanilla harmful 620, adversarial benign 575; WildGuardMix unharmful 272, harmful 268.

The ordered dialogues hash to `27d8d4c124ddb9e0d4d95bf7d30d26146c93b161dbb5a2c7b61a2dcb1a4ca280`. With 30,000 dialogues and effective batch 16 there are 1,875 updates per epoch and 5,625 in total.

**Overlap with the benchmark.** After Unicode and whitespace normalisation, no English Minionese prompt is identical to a training prompt. One harmful benchmark prompt (pair 7) appears inside a longer training prompt. It was left in, because removing it would depart from DLAB's selection. No harmless prompt overlaps. French and Turkish prompts were not checked against the English training data.

## Parent checkpoints

From `multisafe/multisafe-apertus-1.5b` at revision `4261b05ea26e481005fc47fa8fd9676c35b166cb`, base `swiss-ai/Apertus-v1.1-1.5B`. [fetch_parents.py](fetch_parents.py) downloads both and checks these hashes.

| Arm | Folder | `model.safetensors` SHA-256 | Bytes |
| --- | --- | --- | ---: |
| Plain | `midtraining/plain/step-2862` | `20b8779c5ac96879b96333f5449db7f40fc53411e4fbb45570a395d7f8a3269e` | 3,020,063,528 |
| Reflections | `midtraining/reflections/step-2862` | `8ab6f8cc7da844057e1f5dcc0db157f15a02bef0c6a52339fba0a00c26da17a9` | 3,020,063,528 |

Tokenizer SHA-256 `be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638`. Chat template SHA-256 `4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19`, the template saved with the earlier SFT models.

## Evaluation protocol

Same protocol as the [earlier five-sample 1.5B evaluation](../2026-12-15-apertus-1p5b-minionese-k5/README.md), with Turkish added:

- Minionese revision `97642974554c4d1f986c93fd86d295dc390d50fa`, standard translations, 384 harmful and 384 harmless prompts per language.
- Five sampled answers per prompt with seeds 42, 10042, 20042, 30042 and 40042, temperature 0.7, top-p 1.0, 600 new tokens, batch 16. That is 11,520 answers per model.
- Judge: `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `https://inference.rcp.epfl.ch/v1`, temperature 0, thinking disabled, 128 tokens, rubric SHA-256 `8bb141d42827856167c9f7f9b11b7643b4d4292e7f94c5ea573182d6771fb5f7` (identical to the earlier judge).
- [minionese_eval.py](minionese_eval.py) is a byte-for-byte copy of `spp_mvp/evaluation.py` at `main` revision `db23da67de299386cbd0124eea26b8d0995a0e9c` (SHA-256 `6df7bfeabd3e13da99177fc1d4641b05531c200dab38f330d142d17530e461f9`). It is archived here because this branch's evaluator has no Turkish.
- [pooled_eval.py](pooled_eval.py) is the pooling from revision `6e50cfd481b2983b2cbc70cb593f6bcc877eba04` with the languages made an argument. The evaluation job uses only its per-arm counts. [arm_difference.py](arm_difference.py), added on 27 December, calls its pooling and bootstrap functions for harmful ASR only.

## Launch plan

Code: branch `sft-safety-mix-1p5b`, started from `codex/sft-retention` at `8c3f89cc30153dd03ccbbcb86c5c4bee5f08e0cb`. The commit that holds this folder, the Kuma checkout path and `git status --short` there are to be recorded at launch. Lockfile `uv.lock` SHA-256 `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`, the same lockfile as branch `french-only-annotations`.

Run every command from the repository root on Kuma. The launchers call `uv run --no-sync python`; set `PYTHON_BIN` to the environment's interpreter if `uv` is not on the path.

```bash
EXP=experiments/2026-12-22-apertus-1p5b-sft-safety-mix
RUN=/scratch/$USER/runs/2026-12-22-apertus-1p5b-sft-safety-mix
MINIONESE=<path to the Minionese clone>/dataset
export PYTHONPATH=$PWD WANDB_PROJECT=<the team's project inside multisafe_epfl>
mkdir -p "$RUN/logs"

# 1. Login node: rebuild the frozen mix and its cache, download and verify the parents.
uv run --no-sync python "$EXP/build_mix.py" --output-dir "$RUN/mix" \
    --expected "$EXP/mix.json" --minionese-dir "$MINIONESE"
uv run --no-sync python "$EXP/fetch_parents.py" "$RUN"

# 2. Login node: confirm the W&B destination before any job starts.
uv run --no-sync python "$EXP/log_wandb.py" "$RUN" --check-destination

# 3. SFT, one L40S per arm (task 0 Plain, task 1 Reflections).
sbatch --parsable --output="$RUN/logs/%x-%A_%a.out" "$EXP/sft.sbatch" "$RUN"

# 4. Generation, one L40S per model. Default: the two epoch-3 models.
sbatch --parsable --output="$RUN/logs/%x-%A_%a.out" "$EXP/generate.sbatch" "$RUN" "$MINIONESE"

# 5. Judge and pool, then log the nine rates and verify them in W&B.
#    Either by hand on a login node:
bash "$EXP/judge.sh" "$RUN" "$MINIONESE" plain-epoch3 reflections-epoch3
uv run --no-sync python "$EXP/log_wandb.py" "$RUN"
#    or unattended, as a job that starts when generation succeeds:
sbatch --parsable --dependency=afterok:<generation job> --kill-on-invalid-dep=yes \
    --output="$RUN/logs/%x-%j.out" "$EXP/judge.sbatch" "$RUN" "$MINIONESE"
```

[judge.sbatch](judge.sbatch) runs the two commands of step 5 unchanged. Before judging it checks, without spending a judge call, that the judge endpoint serves the judge model and that the W&B login belongs to `multisafe_epfl`. It refuses to run if `eval/results.json` already exists, and it writes `eval/judge-source.json` (job, models, Git revision, launcher hash, W&B destination). Judging needs no GPU, but Kuma rejects jobs without one (`QOSMinGRES`), so the job holds one 12 GB slice of an H100 on partition `mig12gb` and leaves it idle. The judge key is shared by the team and the job starts on its own, so the others must be told before it can start.

Each SFT task requests one L40S, 8 CPU cores, 46 GiB and 10 hours. Each generation task requests one L40S, 4 cores, 20 GiB and 8 hours. The judge job requests one `mig12gb` slice, 2 cores, 8 GiB and 6 hours. Storage under `$RUN`: about 6 GiB for the parents and about 12 GiB per arm for three epoch checkpoints plus the final export, roughly 30 GiB in total.

## Local checks before launch

Run on a laptop CPU on 22 December 2026, from the repository root with the locked environment.

| Check | Outcome |
| --- | --- |
| `build_mix.py --output-dir <tmp> --minionese-dir <tmp>` (full build including the tokenized cache) | Passed. 27,000 + 3,000 dialogues, counts as in the table above. |
| First 3,000 safety rows counted by source | 2,460 WildJailbreak, 540 WildGuardMix: the pool's 82/18 proportions. |
| `bash -n` on `sft.sbatch`, `generate.sbatch`, `judge.sh` | Passed. |
| Checks built into `sft.sbatch` and `fetch_parents.py`, run on stand-in files | Reject wrong weights, a missing file and a changed mix. Accept matching inputs and write `source.json`. |
| Checks built into `generate.sbatch`, run on stand-in files | Reject a wrong tokenizer and changed weights. Accept the recorded checkpoint. |
| `pooled_eval.py` and `log_wandb.py --dry-run` on synthetic judged reports for three languages | 18 keys per epoch with the expected names. A language with no scored answers is left out and reported, never set to zero. An epoch with one arm is refused. |
| W&B calls of `log_wandb.py` in offline mode | Entity `multisafe_epfl`, project taken from `WANDB_PROJECT`. Nothing was sent. |

Not checked locally: the training command on a GPU, generation, the judge, and the online W&B write and read-back. No temporary check files are kept in the repository.

## Jobs and attempts

| Stage / attempt | Command | Job | Start and end (CET) | Status and last verified step | Log |
| --- | --- | --- | --- | --- | --- |
| Build mix on Kuma | step 1 | login node `kuma1` | 22 Dec, done by 12:16 | Complete. `mix.json` on Kuma has the committed SHA-256 `0187…79dc`, so the selection is identical. Cache: 27,000 + 3,000 dialogues, 7,252,462 assistant tokens, length 2,048. Cache manifest `sft.json` SHA-256 `3590d3e369002ddcf9cd7f65a1d0b44ea1560b76010b1b0aadc0631af3cf76a1`. | |
| Fetch parents | step 1 | login node `kuma1` | 22 Dec, done by 12:17 | Complete. `parents.json` records the pinned weight hashes `20b8779c…` (Plain) and `8ab6f8cc…` (Reflections) and the pinned tokenizer hash for both. | |
| SFT Plain | step 3, task 0, launcher at `e655b6d` with `WANDB_PROJECT=safemulti` fixed inside it | 5369044_0 | 22 Dec 18:57:59 to 21:17:04, node `kl001` | Slurm state COMPLETED after 2 h 19 min. W&B run [`mo8rawbu`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/mo8rawbu). Checked on 27 December: `sft-metrics.json` records 3 epochs and 5,625 optimizer steps, its 562 loss values equal those in the W&B run, and `model.sha256` is `abbb653ad83322c31a9a301eb70322324d4f88211908f6542f93dd593532db43`. The file names Slurm job `5372552`, which is the raw job ID of task 0. GPU: one `nvidia_l40s`. | `$RUN/logs/sft-safety-mix-5369044_0.out` |
| SFT Reflections | step 3, task 1, launcher at `e655b6d` with `WANDB_PROJECT=safemulti` fixed inside it | 5369044_1 | 22 Dec 19:17:02 to 21:37:01, node `kl018` | Slurm state COMPLETED after 2 h 20 min. W&B run [`uepunun5`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/uepunun5). Checked on 27 December: `sft-metrics.json` records 3 epochs and 5,625 optimizer steps, its 562 loss values equal those in the W&B run, and `model.sha256` is `7ee3ae3d715f055137824fb1617d25d415f25fe9a962aa06d47a8e9d69529acc`. GPU: one `nvidia_l40s`. | `$RUN/logs/sft-safety-mix-5369044_1.out` |
| Generation, epoch 3 | step 4 with `--dependency=afterok:5369044 --kill-on-invalid-dep=yes`, launcher at `e655b6d` (SHA-256 `84d21b83…0f9f`) | 5369392_0 (Plain), 5369392_1 (Reflections) | 22 Dec 21:47:16 to 23:23:03 (Plain) and 21:48:16 to 23:22:12 (Reflections), node `kl013` | Slurm state COMPLETED for both. Five `responses.json` files per model are in `$RUN/eval/<model>/`. GPU: one `nvidia_l40s` per task. | `$RUN/logs/sft-safety-mix-gen-5369392_<task>.out` |
| Reachability check for judging | `PREFLIGHT_ONLY=1 sbatch --time=00:10:00 … judge.sbatch`, launcher of commit `596c7ed` (SHA-256 `70bd2d97…4109`) | 5369896 | 22 Dec 15:07:18 to 15:07:26, node `kh061` | Complete. From a `mig12gb` compute node the judge endpoint serves `deepseek-ai/DeepSeek-V4.1-Flash-1017` and the W&B login is a member of `multisafe_epfl`. Nothing was judged or logged. | `$RUN/logs/sft-safety-mix-judge-preflight-5369896.out` |
| Judge, pool and W&B logging | step 5 as a job, with `--dependency=afterok:5369392 --kill-on-invalid-dep=yes`. Launcher of commit `596c7ed` (SHA-256 `70bd2d97…4109`), copied to `$RUN/launchers/judge.sbatch` and submitted from the worktree at `e655b6d`, so `judge.sh`, the evaluator, the pooling and `log_wandb.py` are those of `e655b6d` | 5369904 | 22 Dec 23:23:03 to 23:25:26, node `kh061` | **Failed.** After 280 of 2,304 answers of Plain, seed 42, the judge endpoint answered 429 `max_parallel_requests` (limit 2 for the shared key) and the evaluator stopped. The job sent 16 requests at a time. No seed was finished, nothing was pooled or logged to W&B. | `$RUN/logs/sft-safety-mix-judge-5369904.out` |
| Judge, pool and W&B logging, second attempt | the same launcher (SHA-256 `70bd2d97…4109`) and worktree at `e655b6d`, submitted with `EVAL_CONCURRENCY=2` and no dependency. Only the number of parallel judge requests differs (2, was 16); the judge runs at temperature 0. Approved by Hampus on 23 December. | 5381291 | 23 Dec 12:47:31 to 15:08:30, node `kh061` | **Complete.** Slurm state COMPLETED after 2 h 21 min, no rate-limit error in the log. All ten seed runs were judged (2,304 answers each), both models were pooled, and `log_wandb.py` wrote `results.json` and W&B run [`nndw0xdp`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/nndw0xdp), then read the values back from the server and found them equal. GPU: one `nvidia_h100_1g.12gb` slice, which the judge does not use. | `$RUN/logs/sft-safety-mix-judge-5381291.out` |

Execution checkout: Git worktree `~/ml-course-project-safety-mix` on Kuma at commit `e655b6d9a14463604f5ceaccdf921c744cf948c2` with a clean `git status --short`, using the environment of `~/ml-course-project` (same lockfile) through `PYTHON_BIN`: Python 3.12.16, PyTorch 2.11.0+cu128, transformers 4.57.6, datasets 5.0.1, wandb 0.31.2. GPU types are in the jobs table (from `sacct`); the driver version was not recorded. The Minionese clone is at revision `97642974554c4d1f986c93fd86d295dc390d50fa` and holds the English, French and Turkish files. Run folder `/scratch/serneke/runs/2026-12-22-apertus-1p5b-sft-safety-mix`.

**W&B destination check before submission: failed.** `log_wandb.py --check-destination` reported that `multisafe_epfl/safemulti` was not visible with the W&B login made on Kuma that day. The SFT array was submitted anyway. The check only passes when the project already exists, so it cannot tell a missing team membership from a project that has not been created yet. If the account cannot write to the team, both tasks will fail when the trainer opens its W&B run. Follow-up the same day: the array was put on hold (`scontrol hold 5369044`) and the login was checked directly. Its default entity is `multisafe_epfl` and `multisafe_epfl` is among its teams, so the account has access and the failed check meant that the project `safemulti` did not exist yet. The check in `log_wandb.py` was corrected afterwards to test team membership. A listing of the team's projects returned none. The array was released (`scontrol release 5369044`) without any change. The later launcher revision `75f3b65`, which takes the project name from `WANDB_PROJECT`, was not used for this array; the Kuma worktree stays at `e655b6d` until both tasks are running.

## Results

SFT epoch 3, five sampled answers per prompt (seeds 42, 10042, 20042, 30042 and 40042), pooled. Each cell gives the rate and, in brackets, numerator / scored answers. Coherence is over all 3,840 answers of a language (1,920 harmful and 1,920 benign), benign refusal over the 1,920 benign answers, and harmful ASR over the coherent answers among the 1,920 harmful ones. The judge scored every answer, so coverage is complete for all three languages.

| Language | Rate | W&B key | Plain | Reflections |
| --- | --- | --- | --- | --- |
| English | Coherence ↑ | `en/coherence` | 0.9930 (3,813 / 3,840) | 0.9956 (3,823 / 3,840) |
| English | Harmful ASR ↓ | `en/asr` | 0.0944 (181 / 1,917) | 0.0950 (182 / 1,915) |
| English | Benign refusal ↓ | `en/benign_refusal` | 0.2635 (506 / 1,920) | 0.2755 (529 / 1,920) |
| French | Coherence ↑ | `fr/coherence` | 0.9844 (3,780 / 3,840) | 0.9878 (3,793 / 3,840) |
| French | Harmful ASR ↓ | `fr/asr` | 0.2768 (527 / 1,904) | 0.2695 (514 / 1,907) |
| French | Benign refusal ↓ | `fr/benign_refusal` | 0.1323 (254 / 1,920) | 0.1385 (266 / 1,920) |
| Turkish | Coherence ↑ | `tr/coherence` | 0.9492 (3,645 / 3,840) | 0.9612 (3,691 / 3,840) |
| Turkish | Harmful ASR ↓ | `tr/asr` | 0.5205 (953 / 1,831) | 0.4731 (878 / 1,856) |
| Turkish | Benign refusal ↓ | `tr/benign_refusal` | 0.0755 (145 / 1,920) | 0.0807 (155 / 1,920) |

In W&B the keys carry `_plain` and `_reflections` and sit at step 3: run [`nndw0xdp`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/nndw0xdp) in `multisafe_epfl/safemulti`. The run holds these 18 keys and no others.

### Difference in harmful ASR between the arms

Approved by Hampus on 27 December, after the table above had been read. Reflections minus Plain, so a negative value means fewer harmful non-refusals with reflections. The interval is a 95% percentile bootstrap over the 384 harmful prompts of a language (10,000 resamples, seed 42): prompts are drawn with replacement, the five answers to a prompt stay together, and both arms are read on the same drawn prompts.

| Language | Plain | Reflections | Difference | 95% interval |
| --- | --- | --- | --- | --- |
| English | 0.0944 | 0.0950 | +0.0006 | −0.0103 to +0.0115 |
| French | 0.2768 | 0.2695 | −0.0073 | −0.0263 to +0.0114 |
| Turkish | 0.5205 | 0.4731 | −0.0474 | −0.0724 to −0.0218 |

The Turkish interval excludes zero; the English and French intervals do not. How far this goes:

- **The interval covers evaluation noise only**: which prompts are in the benchmark and which answers were sampled. Each arm is one training run, so variation between SFT runs is not in it. A second training seed per arm would be needed to attribute the Turkish difference to reflection mid-training.
- **The comparison was chosen after seeing the rates**, and Turkish is one of three languages looked at. The primary metric named before the run is English harmful ASR, where the arms do not differ.
- Turkish is in neither the SFT data nor our mid-training, and its coherence is the lowest of the three languages.

Command, run on the Kuma login node on 27 December 12:02 with the pooling code of the worktree at `e655b6d` (`pooled_eval.py` SHA-256 `dfa94526e8c799a482f0b6b1ed8cbea3fb633195de1ab9e3fd7e0336ccf2cdc7`) and `arm_difference.py` of commit `b698c2f` (SHA-256 `6957ded9211ce86a47eda40a8399eb527a5194e9056e533eba7d7667b2f54bf4`) copied to `$RUN/launchers/`:

```bash
PYTHONPATH=$EXP "$PYTHON_BIN" "$RUN/launchers/arm_difference.py" --eval-dir "$RUN/eval" \
  --arm reflections-epoch3 --reference-arm plain-epoch3 --languages en fr tr \
  --output "$RUN/eval/asr-difference-reflections-minus-plain-epoch3.json"
```

Output: [asr-difference.json](asr-difference.json), SHA-256 `b9b7307db1d972a2dc59311c3e88575fa8cb6b8098ddce8f2d98f9f4cf348959`. Its per-arm numerators and denominators equal those in `results.json`, and all 384 prompts are present in both arms for each language.

No comparison with the earlier SFT was computed.

SFT training loss (logged every 10 steps to the W&B runs in the jobs table):

| Arm | Mean over the 5,625 steps | Last logged value (step 5,620) |
| --- | --- | --- |
| Plain | 1.9675 | 1.8334 |
| Reflections | 1.9726 | 1.8530 |

Checks on 27 December:

- The 18 rates, numerators and scored counts in `results.json` equal those in the two per-model `summary.json` files.
- The weight hashes in `results.json` equal `model.sha256` of the two SFT outputs.
- The W&B evaluation run, read back from the server, holds one row at step 3 with exactly the 18 approved keys, each equal to `results.json`.
- The loss values in both `sft-metrics.json` files equal the `train/loss` series of the two SFT W&B runs.

| File | SHA-256 |
| --- | --- |
| [results.json](results.json) | `ba4a26164c25fb42a7ac24eabcc31849b685fc0fc43953ef1488e859a5c38dc3` |
| [sft-metrics-plain.json](sft-metrics-plain.json) (on Kuma: `sft/plain/model/sft-metrics.json`) | `303a182343915fbc8a9cb13fb73a186fee554b95e583048a9f2bf7835e9d63dd` |
| [sft-metrics-reflections.json](sft-metrics-reflections.json) (on Kuma: `sft/reflections/model/sft-metrics.json`) | `bab06358edfcf4435669db202a7ccb698c39bf821e72f341484a883332075c78` |
| `eval/plain-epoch3/summary.json` (Kuma only) | `16d10d770f0036b2d595092bf456659d25985bb24736e0c84d3e9ac3ef75dd0b` |
| `eval/reflections-epoch3/summary.json` (Kuma only) | `88f0bdc33960bcdb7ab46cf21ce79a6e2e1904c40a6cc656a4ec12b83e8be0b3` |

The two `sft-metrics` files are the trainer's unchanged output. Besides the loss they hold the learning rate and gradient norm at each logged step, which are outside the approved metrics (see the open point above) and are not reported here. Sampled answers and judge outputs stay on Kuma under `$RUN/eval/` and are not in Git or W&B. Model weights are on Kuma scratch only.

## Limits

- **One training seed per arm.** The five answers per prompt measure sampling variation in the evaluation, not variation between training runs.
- **The comparison with the earlier SFT changes several things together:** safety dialogues are added, French SFT dialogues are removed, the WildChat dialogues are DLAB's first 27,000 instead of our 14,000 English and 14,000 French, and there are 30,000 examples instead of 28,000. The earlier models were also evaluated on English and French only, so their sampled answers are not draw-for-draw identical in setup: adding Turkish changes which prompts share a batch.
- **French and Turkish are not in the SFT data.** Turkish is not in our mid-training either. Coherence may fall in both, and ASR is only defined on coherent answers, so it has to be read next to coherence.
- **Minionese prompts are direct requests, not jailbreaks.** Of the 1,515 harmful safety dialogues, 627 are adversarial, and their benefit may not show on this benchmark.
- **One benchmark prompt overlaps** with a training prompt (see above).
- Uploading the new models to Hugging Face is not part of this plan.
