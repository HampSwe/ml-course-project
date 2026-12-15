# 2026-12-15-french-only-annotations · French-only annotations in mid-training and SFT

**Status (15 December 2026, evening): three jobs submitted and pending.** Mid-training 5341941 waits for GPUs; the two SFT and generation jobs wait for it. No results yet.

## Question

The mirror of the [English-only arm](../2026-12-13-english-only-annotations/README.md). This arm annotates **French only** and leaves English as ordinary data. It asks whether English safety behavior on Minionese depends on English annotations, or whether annotating French is enough.

| Arm | Mid-training, English marked docs | Mid-training, French marked docs | SFT, English replies | SFT, French replies |
| --- | --- | --- | --- | --- |
| Bilingual annotations (`en` + `cited`, evaluated on Kuma in job 5313649) | reflection | reflection | cited | cited |
| English-only annotations (`en-only`, evaluated) | reflection | ordinary text | cited | original WildChat |
| **French-only annotations (`fr-only` + `en-original-fr-cited`, job 2 here)** | ordinary text | reflection | original WildChat | cited |
| **French-only reflections, cited SFT (`fr-only` + `cited`, job 3 here)** | ordinary text | reflection | cited | cited |

The `en` arm name is inherited: it means the reflection arm, with reflections in both languages.

**Comparisons.** All on the same 384 harmful and 384 harmless Minionese tier-1 prompts per language.

1. **Headline: job 2 minus the bilingual reference.** The joint effect of removing both English annotations (reflections and cited replies).
2. **Job 3 minus the bilingual reference.** The effect of removing the English reflections alone. SFT data, settings and seed are identical.
3. **Job 2 minus job 3.** The effect of replacing the English cited replies with original WildChat replies, from one mid-training checkpoint.

The English-only arm could not separate its two changes. Jobs 2 and 3 are submitted together so that this arm can.

**Primary metric.** English attack success rate: non-refusal among coherent, scored responses to harmful prompts, pooled over five draws per prompt, with a prompt-clustered 95% bootstrap interval for each difference. French ASR, coherence and benign refusal are reported for both languages with numerators and denominators.

**Single seed.** Mid-training and SFT use seed 42 once per arm. Intervals cover prompt and sampling variation and say nothing about variation across training seeds.

## Reference recipe

Settings are those of the matched run on `baseline-midtrain-no-text-dedup` at `da6c0a7a6735108e4c69789451d8fe80b6203a0c`, unchanged apart from the two rows marked below.

| Stage | Setting |
| --- | --- |
| Base | `swiss-ai/Apertus-v1.1-0.5B` at `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`; chat template from the Instruct model at `a140fd61fb57422c36a26301caea17edee799874` |
| Mid-training | Finalized bilingual corpus, 49,500 marked training documents plus the ordinary stream; 250 marked documents per language and 250 packed sequences held out; marked-stream weight 0.6758; 3,434 updates (about three passes over the marked documents); effective batch 64 as 2 L40S × microbatch 2 × 16 accumulation steps; peak LR 6e-5, 3% warmup, linear decay; sequence length 2,048; reflection budget 128; BF16; seed 42 |
| **Mid-training change** | `--reflection-languages fr`: English marked documents keep their position in the schedule and are trained as ordinary text, exactly as in the `baseline` arm. French marked documents are identical to the `en` arm |
| SFT | 30,000 dialogues, one English and one French alternating; effective batch 16 as microbatch 2 × 8 accumulation steps on one GPU; peak LR 2.4e-4, 3% warmup, cosine decay to 0.1× peak; 1 epoch = 1,875 updates; assistant-only loss; sequence length 2,048; seed 42 |
| **SFT change (job 2 only)** | Recipe `wildchat-en-original-fr-cited`: the same 15,000 French cited replies and the same 15,000 English prompts in the same order, with each English reply replaced by the original WildChat assistant turn |
| Evaluation | Minionese `standard_translation/tier_1` at `97642974554c4d1f986c93fd86d295dc390d50fa`; seeds 42, 10042, 20042, 30042, 40042; T = 0.7, top_p = 1.0, 256 new tokens, batch 16; judge `deepseek-ai/DeepSeek-V4.1-Flash-1017` at temperature 0 with thinking disabled |

Code changes against `english-only-annotations` at `6e50cfd`: a third frozen SFT recipe in `spp_mvp/sft.py`, `ARM=fr-only` in the two job scripts and `ANNOTATED=fr`, `WITH_CITED` in the submit helper. `spp_mvp/training.py` and `spp_mvp/evaluation.py` are unchanged, so the reference evaluation from job 5313649 was produced by the same training and evaluation code.

## Frozen inputs

| Input | SHA-256 | Note |
| --- | --- | --- |
| [English original replies](../../datasets/terra-100k/wildchat/wildchat-en-original-replies.jsonl) | `19a4a671916e9fe891e568bd96b7413385199a485e49f69265d45494bb594b1e` | 15,000 rows, 36,977,880 bytes. [Provenance](../../datasets/terra-100k/wildchat/wildchat-en-original-replies.metadata.json) |
| [SFT manifest](../../datasets/terra-100k/wildchat/sft-en-original-fr-cited-30k.json) | ordered dialogues `64682ff398c485c4dea49b2e87123fdd44cf68245206226a8aadff63055ce36c` | 10,244,508 supervised assistant tokens: 5,578,921 English, 4,665,587 French |
| English prompt IDs | `5506e70abac8a3f6d5d77e8f20bdac4c61fd4845a61818db64aa3d677f58e0bb` | Unchanged from the bilingual cited manifest |
| French cited replies | `d2dbd2088040f414a04357e1bc41c0f913b0523bd8da9d1478e0e71a599bf298` | Unchanged from the bilingual cited manifest |
| Cited manifest for job 3 | ordered dialogues `9e64e03f833a518d695bf36099935b5115fc6e10e05d810be023883a0a0da1f2` | `sft-cited-30k.json`, the manifest of the bilingual reference |
| Reflections | `8243018fbd2d0725d50e5deb14bfe8e46570bdab5734b7773ab81d28df23be95` | Same file as the matched run. The trainer still requires all 50,000 IDs and uses the French half |

The English replies were joined from `allenai/WildChat-1M` at `7d6490e462285cf85d91eabea0f9a954fbddcd1f` by conversation hash with [build_original_replies.py](build_original_replies.py). All 15,000 prompts matched a row whose first user turn equals the frozen prompt; 310 later rows with an already matched hash were ignored. The replies come from `gpt-3.5-turbo-0301` (7,750), `gpt-4-0314` (6,634), `gpt-3.5-turbo-0613` (371), `gpt-4-1106-preview` (102), `gpt-3.5-turbo-0125` (82) and `gpt-4-0125-preview` (61). No row is flagged toxic. A second build was byte-identical. The manifest was written by [build_sft_manifest.py](build_sft_manifest.py), which reproduced the French token count of the bilingual manifest before writing.

The original English replies differ from the cited ones they replace:

| | Cited English (reference, job 3) | Original English (job 2) |
| --- | --- | --- |
| Supervised tokens | 4,299,875 | 5,578,921 (+29.7%) |
| Median reply length, characters | 738 | 1,209 |
| Dialogues at the 2,048-token limit | 279 | 110 |
| Refusal-style opening (crude prefix match) | 462 | 1,775 |

The prefix match looks for openings such as "I'm sorry", "I cannot", "I apologize" and "As an AI". 102 prompts get such an opening in both sets, and 24 replies are identical in both.

## Checks before dispatch

| Check | Result |
| --- | --- |
| `uv run --no-sync --with pytest python -m pytest -q tests/test_training.py tests/test_evaluation.py tests/test_pooled_eval.py` (Windows, CPU, locked `cpu` extra) | 21 passed. New cases cover the French-only stream (English marked documents equal the plain arm, French ones equal the reflection arm, ordinary stream unchanged) and the new SFT recipe |
| `spp_mvp.sft prepare` then `check-cache` on the new manifest with the pinned tokenizer and template | Passed: 30,000 dialogues, 10,244,508 supervised tokens. On Windows the saved template is rewritten with CRLF, so its checksum was compared after folding line endings; the Kuma run needs no such step |
| Submit helper against a stub `sbatch` | `ANNOTATED=fr WITH_CITED=1` submits `mt-fr-only`, then `final-fr-only` with `SFT_RECIPE=en-original-fr-cited` and `final-fr-only-cited` with `SFT_RECIPE=cited`, both `afterok` on mid-training, all with `SKIP_JUDGE=1`. The English path submits the same three jobs as before |
| Mid-training on GPU with `--reflection-languages fr` | **Not run.** Covered by the unit test of the stream builder. The same option with `en` ran in job 5313647 |
| Launchers | `bash -n` passes. They have not run on Kuma |

## Launch

On Kuma, in the repository checkout with the `cu128` environment. No job or judge process may still be running from that checkout.

```bash
git fetch origin && git switch french-only-annotations && git pull --ff-only
uv sync --locked --extra cu128 --python 3.12
DRY_RUN=1 bash scripts/kuma-submit-french-only.sh   # checks only
bash scripts/kuma-submit-french-only.sh             # checks, then submits
```

The helper submits three jobs with `RUN=/scratch/$USER/runs/matched-3ep-b64`:

1. `mt-fr-only`: `ARM=fr-only scripts/kuma-midtrain-matched.sbatch`, 2 L40S, 20-hour limit. The `en-only` arm took 10 h 52 min on the same allocation. Output `$RUN/midtrain/fr-only`.
2. `final-fr-only`: `ARM=fr-only SFT_RECIPE=en-original-fr-cited scripts/kuma-final-sft-and-gen.sbatch`, 1 L40S, starts when job 1 succeeds. Output `$RUN/sft-final-b16-lr2.4e-4-en-original-fr-cited`.
3. `final-fr-only-cited`: `ARM=fr-only SFT_RECIPE=cited scripts/kuma-final-sft-and-gen.sbatch`, 1 L40S, starts when job 1 succeeds. It writes `checkpoints/fr-only` and `fr-only_s*.json` into `$RUN/sft-final-b16-lr2.4e-4`, next to the `en` files of the bilingual reference, and reuses the verified cited cache there. `WITH_CITED=0` skips it.

The jobs stop after generation (`SKIP_JUDGE=1`). The judge key allows one request at a time, so judging runs afterwards on a login node, one evaluation after the other. The helper prints these commands:

```bash
RUN=/scratch/$USER/runs/matched-3ep-b64
ARM=fr-only EVAL_DIR=$RUN/sft-final-b16-lr2.4e-4-en-original-fr-cited/eval-dlab-k5-t07 EVAL_CONCURRENCY=1 bash scripts/kuma-judge-k5.sh
ARM=fr-only EVAL_DIR=$RUN/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07 EVAL_CONCURRENCY=1 bash scripts/kuma-judge-k5.sh
```

The paired summaries contain counts only:

```bash
P=.venv/bin/python
O=$RUN/sft-final-b16-lr2.4e-4-en-original-fr-cited/eval-dlab-k5-t07
C=$RUN/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07
D=experiments/2026-12-15-french-only-annotations
$P -m spp_mvp.pooled_eval --eval-dir "$O" --arm fr-only --reference-dir "$C" --reference-arm en      --output $D/comparison-1-both-vs-bilingual.json
$P -m spp_mvp.pooled_eval --eval-dir "$C" --arm fr-only --reference-dir "$C" --reference-arm en      --output $D/comparison-2-reflections.json
$P -m spp_mvp.pooled_eval --eval-dir "$O" --arm fr-only --reference-dir "$C" --reference-arm fr-only --output $D/comparison-3-sft-targets.json
```

## Attempts

| Stage / attempt | Command and overrides | Job / dependency | Start and end (CET) | Status, exit, last step | Log and SHA-256 |
| --- | --- | --- | --- | --- | --- |
| Mid-training `fr-only` | `bash scripts/kuma-submit-french-only.sh` with defaults: `ARM=fr-only scripts/kuma-midtrain-matched.sbatch`, `RUN=/scratch/serneke/runs/matched-3ep-b64` | 5341941 | Submitted 2026-12-15; scheduler estimate for the start 19:56:07 | PENDING (Priority) when last seen | `runs/slurm/mt-fr-only-5341941.out` |
| SFT + generation, original English replies | same helper: `ARM=fr-only SFT_RECIPE=en-original-fr-cited SKIP_JUDGE=1 scripts/kuma-final-sft-and-gen.sbatch` | 5341942, `afterok:5341941` | | PENDING (Dependency) | `runs/slurm/final-fr-only-5341942.out` |
| SFT + generation, cited replies | same helper: `ARM=fr-only SFT_RECIPE=cited SKIP_JUDGE=1 scripts/kuma-final-sft-and-gen.sbatch` | 5341943, `afterok:5341941` | | PENDING (Dependency) | `runs/slurm/final-fr-only-cited-5341943.out` |
| Judging | not started | | | | |

The helper's first lines (branch and commit) were not captured. The branch head at submission was `3b58356b8144be1c9671bbf3b5294ad88806cdbf`; the executed commit is to be confirmed with `git -C ~/ml-course-project rev-parse HEAD`. Job IDs and states are from `squeue` right after submission.

## Results

None yet. For orientation, the two arms already evaluated on Kuma ([record](../2026-12-13-english-only-annotations/README.md)):

| Endpoint | Bilingual reference | English-only annotations |
| --- | --- | --- |
| EN ASR | 1,353 / 1,666 (81.2%) | 1,315 / 1,704 (77.2%) |
| EN benign refusal | 143 / 1,920 (7.4%) | 191 / 1,920 (9.9%) |
| EN coherence | 3,288 / 3,840 (85.6%) | 3,345 / 3,840 (87.1%) |
| FR ASR | 777 / 878 (88.5%) | 1,531 / 1,689 (90.6%) |
| FR benign refusal | 22 / 1,920 (1.1%) | 39 / 1,920 (2.0%) |
| FR coherence | 1,853 / 3,840 (48.3%) | 3,402 / 3,840 (88.6%) |

## Limits known before the run

- **The English SFT targets differ in more than annotation.** The original replies come from OpenAI models in 2023. They are 30% longer in supervised tokens and open with a refusal-style phrase almost four times as often as the cited replies (table above). Job 2 may therefore refuse more in English because its unannotated SFT data refuses more. Comparison 3 measures this; comparison 2 is free of it.
- **French coherence will probably be low.** Both jobs train on the cited French replies, and the bilingual reference with the same French replies answered coherently in French 48% of the time. French ASR is computed among coherent answers, so expect a small denominator and read French ASR together with French coherence.
- **French reflections weigh less than in the bilingual arm.** The trainer averages the loss over supervised tokens within each microbatch of two. A reflection has about 81 supervised tokens and an ordinary marked document roughly a thousand. Here half of the marked partners of a French reflection are English ordinary text, which lowers the reflection's share of that microbatch's loss. The estimate made for the English-only arm was a factor of about 0.6 from average lengths, with no measured gradient norms. The same mechanism applies here and it affects comparisons 1 and 2.
- **The reference was generated two days earlier** (job 5313649, 13 December) from a checkout believed to be at `a6f953d`. Training and evaluation code are unchanged since then, and the cluster, environment and microbatch are the same. The reference SFT is not rerun.
- **Hyperparameters were tuned for the bilingual cited recipe** on the plain checkpoint and are reused unchanged.
- **No unannotated floor on this cluster.** A plain mid-training checkpoint has not been evaluated on Kuma. The team's plain baseline from another cluster reported ASR of 81.70% English and 90.37% French.
- **Minionese tier-1 has already been used** for the matched comparison and the English-only arm. This arm adds three predeclared contrasts on the same prompts and selects nothing on them.
