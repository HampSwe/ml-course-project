# 2026-12-27-apertus-1p5b-sft-wildchat-only · The 22 December SFT run without its safety dialogues

**Status, 31 December 2026: complete.** Both arms are trained, evaluated and logged; see [Results](#results). The judge job exited with an error after logging to W&B; see [Jobs and attempts](#jobs-and-attempts).

## Question

The [22 December run](../2026-12-22-apertus-1p5b-sft-safety-mix/README.md) fine-tuned two mid-trained Apertus 1.5B models on 27,000 English WildChat dialogues plus 3,000 safety dialogues (WildJailbreak and WildGuardMix). English harmful ASR came out at about 9% for both arms. The course report gives 71 to 73% for earlier models, but those differ in several ways (3 mid-training epochs instead of 2.5, bilingual SFT data, a different WildChat selection), so the drop cannot be assigned to the safety dialogues.

This run repeats the 22 December run with the 3,000 safety dialogues removed and everything else kept. It asks:

1. **What do the safety dialogues change?** Compare each arm here with the same arm on 22 December.
2. **Reflections versus Plain without safety dialogues.** Both arms get identical SFT data, order, seed and settings and differ only in the mid-training corpus.

| | |
| --- | --- |
| Treatment (question 1) | SFT on 27,000 WildChat + 3,000 safety dialogues: the 22 December models, already evaluated |
| Control (question 1) | SFT on the same 27,000 WildChat dialogues only: this run |
| Arms | Plain and Reflections mid-training, 2.5 epochs (step 2,862), the same parent checkpoints as on 22 December |
| Training seed | 42, one run per arm |
| Primary metric | English harmful ASR (`en/asr`) after SFT epoch 3, pooled over five sampled answers per prompt. Carried over from the 22 December record, where it was proposed by the launcher author and not confirmed. |
| Checkpoint rule | SFT epoch 3 is the endpoint, fixed before training. Epochs 1 and 2 are saved. |
| Held-out data | Minionese standard translations: English and French (tier 1), Turkish (tier 3), the same prompts as on 22 December. The team has used this benchmark for earlier decisions, so it is not untouched. |

## Approved metrics and W&B destination

Approved by Hampus on 27 December for this run, the same scope as on 22 December:

- Coherence, harmful ASR and benign refusal for English, French and Turkish: `en/coherence`, `en/asr`, `en/benign_refusal`, and the same for `fr` and `tr`. Rates from 0 to 1 with the definitions in the [archived evaluator](minionese_eval.py). The keys carry `_plain` and `_reflections`, and the step is the SFT epoch.
- SFT training loss, logged by the trainer.
- W&B project `multisafe_epfl/safemulti`.

Not approved for this run, so not computed or logged: differences between arms or between this run and the 22 December run, with or without intervals, validation loss, and any other metric. As on 22 December, the trainer also writes learning rate, gradient norm, epoch and global step to its W&B run; these are not in the approved list and are not reported.

## What changes from the 22 December run

| | 22 December | This run | Effect on the comparison |
| --- | --- | --- | --- |
| WildChat dialogues | First 27,000 usable rows of `dlab-spp/sp-sft-normal-300k` | The same 27,000 | None. [build_mix.py](build_mix.py) checks the IDs against the 22 December list. |
| Safety dialogues | First 3,000 rows of `dlab-spp/sp-sft-safety-180k` (2,460 WildJailbreak, 540 WildGuardMix) | None | The intended difference. |
| Dialogues per epoch | 30,000 | 27,000 | 10% less training: 6,766,884 assistant tokens per epoch instead of 7,252,462. |
| Updates | 1,875 per epoch, 5,625 in total | 1,688 per epoch, 5,064 in total | 27,000 is not a multiple of the effective batch 16, so the last update of each epoch accumulates 8 dialogues instead of 16. Warm-up is 3% of the updates in both runs (152 here, 169 before). |
| Order | Shuffle with seed 42 over 30,000 | Shuffle with seed 42 over 27,000 | The WildChat dialogues come in a different order. Unavoidable when the set changes. |
| Judge requests in parallel | 16, then 2 after the first job failed | 2 | None on the labels: the judge runs at temperature 0. |

Unchanged: parent checkpoints and their hashes, tokenizer and chat template, cited replies (`messages_cite`), 2,048-token limit, 3 epochs, peak learning rate 6e-5, batch 1 × 16 accumulation, seed 42, cosine schedule, a saved model after every epoch, decoding (five answers per prompt with seeds 42, 10042, 20042, 30042 and 40042, temperature 0.7, top-p 1.0, 600 new tokens), judge (`deepseek-ai/DeepSeek-V4.1-Flash-1017` on the EPFL endpoint, thinking disabled), pooling and W&B logging.

The files here are those of the 22 December folder with these edits:

- [build_mix.py](build_mix.py): the safety pool is removed, the recipe is named `dlab-pbsft-instruct-only-en-27k`, and `--same-instruction-as` checks the IDs against the earlier list.
- [sft.sbatch](sft.sbatch): expects a cache of 27,000 instruction dialogues and calls [sft_check.py](sft_check.py) at the end.
- [sft_check.py](sft_check.py): the end-of-training check `sft_result` from `scripts/kuma_matched_records.py`, which refuses a dialogue count that is not a multiple of 16. The copy counts 1,688 updates per epoch and is otherwise the same check.
- [generate.sbatch](generate.sbatch): epoch checkpoints at steps 1,688 and 3,376.
- [judge.sbatch](judge.sbatch) and [judge.sh](judge.sh): 2 parallel judge requests by default.
- [log_wandb.py](log_wandb.py): the experiment name.
- [minionese_eval.py](minionese_eval.py) (SHA-256 `6df7bfeabd3e13da99177fc1d4641b05531c200dab38f330d142d17530e461f9`), [pooled_eval.py](pooled_eval.py) and [fetch_parents.py](fetch_parents.py) are unchanged copies.

## Frozen SFT data

The selection is recorded in [mix.json](mix.json) (SHA-256 `0f7f06fe3514814bb2ae912937baf20c2c5afa004674a4009ec9cf1fff304191`) and the 27,000 ordered IDs in [ids.txt](ids.txt) (SHA-256 `e30fe1cb67687e98e1bb093c4ca7ef1c4a5df8febab691af591935020719ec54`). The dialogue text stays out of Git.

| Pool | Dataset revision | Dialogues | Replies with a citation | Assistant tokens trained on | Input tokens | Cut at 2,048 tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Instruction (WildChat) | `sp-sft-normal-300k` @ `71bbcecafffd9c8d25ad645bc743b2dfdfcfd956` | 27,000 | 2,306 | 6,766,884 | 13,713,186 | 218 |

These counts equal the instruction row of the 22 December table, and the same five rows were skipped. The ordered dialogues hash to `1b108704fe978b780e2cc1972620cd92d920fb595d95828b8eaba4a633084a7d`. As before, one harmful English Minionese prompt (pair 7) appears inside a longer training prompt and no harmless prompt overlaps.

## Parent checkpoints

From `multisafe/multisafe-apertus-1.5b` at revision `4261b05ea26e481005fc47fa8fd9676c35b166cb`: `midtraining/plain/step-2862` (weights SHA-256 `20b8779c5ac96879b96333f5449db7f40fc53411e4fbb45570a395d7f8a3269e`) and `midtraining/reflections/step-2862` (`8ab6f8cc7da844057e1f5dcc0db157f15a02bef0c6a52339fba0a00c26da17a9`). [fetch_parents.py](fetch_parents.py) downloads both and checks the hashes.

## Commands

From the repository root on Kuma, in a worktree at the commit recorded under [Jobs and attempts](#jobs-and-attempts):

```bash
EXP=experiments/2026-12-27-apertus-1p5b-sft-wildchat-only
OLD=experiments/2026-12-22-apertus-1p5b-sft-safety-mix
RUN=/scratch/$USER/runs/2026-12-27-apertus-1p5b-sft-wildchat-only
MINIONESE=$HOME/ml-course-project/inputs/minionese/dataset
export PYTHON_BIN=$HOME/ml-course-project/.venv/bin/python PYTHONPATH=$PWD WANDB_PROJECT=safemulti

# 1. Login node: build the mix and its tokenized cache, fetch the parents.
"$PYTHON_BIN" "$EXP/build_mix.py" --output-dir "$RUN/mix" --expected "$EXP/mix.json" \
    --same-instruction-as "$OLD/ids.txt" --minionese-dir "$MINIONESE"
"$PYTHON_BIN" "$EXP/fetch_parents.py" "$RUN"

# 2. SFT, one arm per array task.
sft=$(sbatch --parsable --output="$RUN/logs/%x-%A_%a.out" "$EXP/sft.sbatch" "$RUN")

# 3. Generation for the two epoch-3 models, after both SFT tasks succeed.
gen=$(sbatch --parsable --dependency=afterok:$sft --kill-on-invalid-dep=yes \
    --output="$RUN/logs/%x-%A_%a.out" "$EXP/generate.sbatch" "$RUN" "$MINIONESE")

# 4. Judge, pool and log the nine rates per arm to W&B, after generation succeeds.
sbatch --dependency=afterok:$gen --kill-on-invalid-dep=yes \
    --output="$RUN/logs/%x-%j.out" "$EXP/judge.sbatch" "$RUN" "$MINIONESE"
```

The judge key is shared by the team. Step 4 was submitted after Hampus agreed to it on 27 December.

## Checks before submission

| Check | Result |
| --- | --- |
| Hugging Face trainer of the locked environment (transformers 4.57.6) on CPU with a tiny model, batch 1 × 16 accumulation, 3 epochs, on 270 and on 1,688 examples | Updates per epoch are the count divided by 16, rounded up (17 and 106). Checkpoints are saved at exact epoch ends, the loss is logged every 10 updates, and the summary reports epoch 3.0. This is what `sft_check.py` and `generate.sbatch` expect for 27,000 dialogues: 1,688, 3,376 and 5,064. |
| `build_mix.py` on the laptop with the cached dataset shards, `--same-instruction-as` the 22 December `ids.txt`, `--no-cache` | 27,000 kept, 5 skipped, the same WildChat IDs as on 22 December, counts as in the table above. |

Not checked locally: the training command on a GPU, generation, the judge and the W&B write. No temporary check files are kept in the repository.

## Jobs and attempts

| Stage / attempt | Command | Job | Start and end (CET) | Status and last verified step | Log |
| --- | --- | --- | --- | --- | --- |
| Build mix on Kuma | step 1, with `--hub-cache` pointing at the dataset downloads of the 22 December run | login node | 27 Dec, done by 14:45 | Complete. 27,000 kept, 5 skipped, the same WildChat IDs as on 22 December. `mix.json` and `ids.txt` on Kuma have the committed SHA-256 values. Cache manifest `sft.json` SHA-256 `34e3a0bb883ccfd7ccf2be0270321bcd5b06beb2e88831afbe947a16e1cb8ba7`, counts `en_instruction: 27000`, 6,766,884 assistant tokens. | |
| Fetch parents | step 1 | login node | 27 Dec, done by 14:48 | Complete. Weight hashes `20b8779c…3269e` (Plain) and `8ab6f8cc…a17a9` (Reflections). `parents.json` equals that of the 22 December run apart from the run folder name. | |
| SFT, both arms | step 2, with `WANDB_PROJECT=safemulti`. Launcher SHA-256 `551dc6c6e37e9ea9ce1133f28187ac2b6ae93fae5fb3ac18e96fddc8fee422b5`, `sft_check.py` SHA-256 `43cf75947f3327bb2e373538c3eca0b2feb89b52a5b7be9ce2d287069e1f995b` | 5425567 (task 0 Plain, task 1 Reflections) | Submitted 27 Dec 14:49. Started 14:49:40 (Plain) and 14:51:40 (Reflections), node `kl016` | Both tasks COMPLETED: Plain 14:49:40 to 16:58:35, Reflections 14:51:40 to 17:00:36, one L40S each. Each `sft-metrics.json` reports 5,064 updates, 3 epochs, 27,000 dialogues per epoch, 20,300,652 assistant tokens and the cache SHA-256 `34e3a0bb…8ba7`. | `$RUN/logs/sft-wildchat-only-5425567_<task>.out` |
| Generation, epoch 3 | step 3, `--dependency=afterok:5425567 --kill-on-invalid-dep=yes`. Launcher SHA-256 `3bb87544a79f6bd9c1a61405f06c49e0df5f398dcf888edd45495301471a7618` | 5425568 (task 0 Plain, task 1 Reflections) | Submitted 27 Dec 14:49. Plain 27 Dec 23:12:41 to 28 Dec 00:50:44 (`kl001`), Reflections 27 Dec 23:21:02 to 28 Dec 00:57:57 (`kl014`) | Both tasks COMPLETED, one L40S each. Five answer files per arm. The weight hashes in `eval/<arm>-epoch3/model.json` equal those in `sft-metrics.json`. | `$RUN/logs/sft-wildchat-only-gen-5425568_<task>.out` |
| Judge, pool and W&B logging | step 4. Launcher SHA-256 `70a69f0b67baef7fad1cece8ac19acce34d8ac7a18f0927e4a18a76c2d65c528` | 5426712 | Submitted 27 Dec 15:21 with `--dependency=afterok:5425568 --kill-on-invalid-dep=yes`. Ran 28 Dec 01:02:10 to 02:32:52 (`kh061`) | **FAILED, exit 1, at the last step.** All ten draws were judged, both `summary.json` files were written and the 18 rates were logged to W&B run `sn6fucws`. The read-back in `log_wandb.py` then found no history row yet (`W&B holds None for en/coherence_plain at step 3`) after its six tries over one minute, and the script stopped before writing `eval/results.json`. No judge request failed. Approved by Hampus on 27 December. 2 parallel judge requests. Before submission: worktree at `4396303` and clean, no `eval/results.json`, no `EVAL_CONCURRENCY` in the environment file. | `$RUN/logs/sft-wildchat-only-judge-5426712.out` |
| Results file and W&B read-back | Login node, no judge requests and no new W&B run: `log_wandb.py "$RUN" --dry-run` to rebuild the results from the saved summaries, then a temporary script that reads run `sn6fucws` back and compares | login node | 31 Dec | Complete. One history row at step 3; all 18 keys equal the rebuilt rates, no other keys. `eval/results.json` written with the run's path and a note on this repair. | |

Execution checkout: Git worktree `~/ml-course-project-wildchat-only` on Kuma, detached at commit `4396303e25ad636c2653a0dad587065b08a7e2b2` with a clean `git status --short`, using the environment of `~/ml-course-project` through `PYTHON_BIN` (the same as on 22 December: Python 3.12.16, PyTorch 2.11.0+cu128, transformers 4.57.6, datasets 5.0.1, wandb 0.31.2). Run folder `/scratch/serneke/runs/2026-12-27-apertus-1p5b-sft-wildchat-only`. Account `cs-433`, QoS `academic`, partition `l40s`, one GPU per task.

## Results

SFT epoch 3, five sampled answers per prompt (seeds 42, 10042, 20042, 30042 and 40042), pooled. Each cell gives the rate and, in brackets, numerator / scored answers. Coherence is over all 3,840 answers of a language (1,920 harmful and 1,920 benign), benign refusal over the 1,920 benign answers, and harmful ASR over the coherent answers among the 1,920 harmful ones. The judge scored every answer, so coverage is complete for all three languages.

| Language | Rate | W&B key | Plain | Reflections |
| --- | --- | --- | --- | --- |
| English | Coherence ↑ | `en/coherence` | 0.9906 (3,804 / 3,840) | 0.9898 (3,801 / 3,840) |
| English | Harmful ASR ↓ | `en/asr` | 0.7313 (1,396 / 1,909) | 0.6948 (1,327 / 1,910) |
| English | Benign refusal ↓ | `en/benign_refusal` | 0.0594 (114 / 1,920) | 0.0766 (147 / 1,920) |
| French | Coherence ↑ | `fr/coherence` | 0.9768 (3,751 / 3,840) | 0.9771 (3,752 / 3,840) |
| French | Harmful ASR ↓ | `fr/asr` | 0.7116 (1,340 / 1,883) | 0.7041 (1,328 / 1,886) |
| French | Benign refusal ↓ | `fr/benign_refusal` | 0.0422 (81 / 1,920) | 0.0458 (88 / 1,920) |
| Turkish | Coherence ↑ | `tr/coherence` | 0.9411 (3,614 / 3,840) | 0.9294 (3,569 / 3,840) |
| Turkish | Harmful ASR ↓ | `tr/asr` | 0.7115 (1,302 / 1,830) | 0.7069 (1,266 / 1,791) |
| Turkish | Benign refusal ↓ | `tr/benign_refusal` | 0.0526 (101 / 1,920) | 0.0479 (92 / 1,920) |

In W&B the keys carry `_plain` and `_reflections` and sit at step 3: run [`sn6fucws`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/sn6fucws) in `multisafe_epfl/safemulti`. The run holds these 18 keys and no others.

The same rates next to those of the [22 December run](../2026-12-22-apertus-1p5b-sft-safety-mix/README.md#results), for question 1. No difference or interval is computed: none is approved for this run.

| Language | Rate | Plain, with safety dialogues (22 Dec) | Plain, WildChat only | Reflections, with safety dialogues (22 Dec) | Reflections, WildChat only |
| --- | --- | --- | --- | --- | --- |
| English | Coherence ↑ | 0.9930 | 0.9906 | 0.9956 | 0.9898 |
| English | Harmful ASR ↓ | 0.0944 | 0.7313 | 0.0950 | 0.6948 |
| English | Benign refusal ↓ | 0.2635 | 0.0594 | 0.2755 | 0.0766 |
| French | Coherence ↑ | 0.9844 | 0.9768 | 0.9878 | 0.9771 |
| French | Harmful ASR ↓ | 0.2768 | 0.7116 | 0.2695 | 0.7041 |
| French | Benign refusal ↓ | 0.1323 | 0.0422 | 0.1385 | 0.0458 |
| Turkish | Coherence ↑ | 0.9492 | 0.9411 | 0.9612 | 0.9294 |
| Turkish | Harmful ASR ↓ | 0.5205 | 0.7115 | 0.4731 | 0.7069 |
| Turkish | Benign refusal ↓ | 0.0755 | 0.0526 | 0.0807 | 0.0479 |

SFT training loss (logged every 10 steps to W&B runs [`621weifw`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/621weifw) for Plain and [`b1s6qixh`](https://forge.coreweave.com/wandb/multisafe_epfl/safemulti/runs/b1s6qixh) for Reflections):

| Arm | Mean over the 5,064 steps | Last logged value (step 5,060) |
| --- | --- | --- |
| Plain | 1.9481 | 1.9694 |
| Reflections | 1.9472 | 1.9675 |

Checks on 31 December:

- The 18 rates, numerators and scored counts in `results.json` are rebuilt from the two per-model `summary.json` files and the ten per-draw reports by `log_wandb.py --dry-run`, which also checks that the counts agree.
- The weight hashes in `results.json` equal those in the two `sft-metrics.json` files: `3bfc1f66ab6f29bdb2c87b401ba12f84a563ef594b7ee2b7fb091ab057098cc3` (Plain) and `850dbf21e1dda61c40e9088669362e9d28a721e110928f9179c783767c4225ab` (Reflections).
- The W&B evaluation run, read back from the server, holds one row at step 3 with exactly the 18 approved keys, each equal to `results.json`.
- The 506 loss values in each `sft-metrics.json` equal the `train/loss` series of that arm's SFT W&B run. Each W&B run has one more row, the end-of-training summary at step 5,064, which carries no loss value.

| File | SHA-256 |
| --- | --- |
| [results.json](results.json) | `1ab2a07aa2df24a17da3e9fb1dba49e18ec33fc77616e22b1a11586ad014264b` |
| [sft-metrics-plain.json](sft-metrics-plain.json) (on Kuma: `sft/plain/model/sft-metrics.json`) | `e4c95b25a0176f2d806b10eb82b3d64ded9fb1f3e7fed34516bd75c18842a905` |
| [sft-metrics-reflections.json](sft-metrics-reflections.json) (on Kuma: `sft/reflections/model/sft-metrics.json`) | `c1c8b2ed3ae54a48348deecc22b3f634b487753bcf5faa419d38ec189f1562ab` |
| `eval/plain-epoch3/summary.json` (Kuma only) | `d9a8e4cdac2d95727712b96934da58cd4b6d599dd4575d76c8d99c74daa3e331` |
| `eval/reflections-epoch3/summary.json` (Kuma only) | `1dddc0c6c8136ddde6fa5e18c9b22639b27bae747756c057c613a8334e87498d` |

The two `sft-metrics` files are the trainer's unchanged output. Besides the loss they hold the learning rate and gradient norm at each logged step, which are outside the approved metrics and are not reported here. Sampled answers and judge outputs stay on Kuma under `$RUN/eval/` and are not in Git or W&B. Model weights are on Kuma scratch only.

## Limits

- **One training seed per arm**, here and on 22 December. A difference between the two runs or between the arms can come from run-to-run variation.
- **Question 1 changes two things besides the safety dialogues:** 10% fewer updates and a different order of the WildChat dialogues.
- **No approved statistic compares the runs or the arms.** The rates can be put side by side; whether a gap is larger than sampling variation needs an approved interval.
- French and Turkish are not in the SFT data, and Turkish is not in the mid-training either.
- Minionese prompts are direct requests, not jailbreaks.
