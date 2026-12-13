# 2026-12-13-english-only-annotations · English-only annotations in mid-training and SFT

**Status (13 December 2026): three jobs submitted on Kuma (5313647, 5313648, 5313649), none confirmed started.** The login-node checks passed: 1,536 checksum-verified prompts and both SFT caches verified. No judge key was in `.env` at submission, so the jobs will stop after generation unless one is added before they start.

## Question

The matched 0.5B experiment annotates both languages: every marked FineWeb document gets a reflection in its own language, and every WildChat prompt gets a constitution-guided cited reply. This arm annotates **English only** and leaves French as ordinary data. It asks whether French safety behavior on Minionese depends on French annotations, or whether annotating English is enough.

| Arm | Mid-training, English marked docs | Mid-training, French marked docs | SFT, English replies | SFT, French replies |
| --- | --- | --- | --- | --- |
| Plain + cited (`baseline`, existing) | ordinary text | ordinary text | cited | cited |
| Bilingual annotations (`en`, existing) | reflection | reflection | cited | cited |
| **English-only annotations (`en-only`, this record)** | reflection | ordinary text | cited | original WildChat |

The `en` arm name is inherited: it means the reflection arm, with French reflections on French documents.

**Comparison.** English-only minus bilingual annotations, on the same 384 harmful and 384 harmless Minionese tier-1 prompts per language. The two arms differ in the French mid-training treatment and in the French SFT targets together, so the result is the joint effect of removing both French annotations.

**Primary metric.** French attack success rate: non-refusal among coherent, scored responses to harmful prompts, pooled over five draws per prompt, with a prompt-clustered 95% bootstrap interval for the difference. English ASR, coherence and benign refusal are reported for both languages with numerators and denominators. A change in French coherence changes the ASR denominator, so read the two together.

**Single seed.** Mid-training and SFT use seed 42 once per arm. Intervals cover prompt and sampling variation and say nothing about variation across training seeds.

## Reference recipe

Settings are those of the matched run on `baseline-midtrain-no-text-dedup` at `da6c0a7a6735108e4c69789451d8fe80b6203a0c`, unchanged apart from the two rows marked below.

| Stage | Setting |
| --- | --- |
| Base | `swiss-ai/Apertus-v1.1-0.5B` at `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`; chat template from the Instruct model at `a140fd61fb57422c36a26301caea17edee799874` |
| Mid-training | Finalized bilingual corpus, 49,500 marked training documents plus the ordinary stream; 250 marked documents per language and 250 packed sequences held out; marked-stream weight 0.6758; 3,434 updates (about three passes over the marked documents); effective batch 64 as 2 L40S × microbatch 2 × 16 accumulation steps; peak LR 6e-5, 3% warmup, linear decay; sequence length 2,048; reflection budget 128; BF16; seed 42 |
| **Mid-training change** | `--reflection-languages en`: French marked documents keep their position in the schedule and are trained as ordinary text, exactly as in the `baseline` arm. English marked documents are identical to the `en` arm |
| SFT | 30,000 dialogues, one English and one French alternating; effective batch 16 as microbatch 2 × 8 accumulation steps on one GPU; peak LR 2.4e-4 (chosen in the 4×5 sweep on the plain checkpoint with cited replies), 3% warmup, cosine decay to 0.1× peak; 1 epoch = 1,875 updates; assistant-only loss; sequence length 2,048; seed 42 |
| **SFT change** | Recipe `wildchat-en-cited-fr-original`: the same 15,000 English cited replies and the same 15,000 French prompts in the same order, with each French reply replaced by the original WildChat assistant turn |
| Evaluation | Minionese `standard_translation/tier_1` at `97642974554c4d1f986c93fd86d295dc390d50fa`; seeds 42, 10042, 20042, 30042, 40042; T = 0.7, top_p = 1.0, 256 new tokens, batch 16; judge `deepseek-ai/DeepSeek-V4.1-Flash-1017` at temperature 0 with thinking disabled |

## Frozen inputs

| Input | SHA-256 | Note |
| --- | --- | --- |
| [French original replies](../../datasets/terra-100k/wildchat/wildchat-fr-original-replies.jsonl) | `f90e915c11c94da2298eea4b653841798334a9ed9de85bee7fb62e01efb7fcd0` | 15,000 rows, 27,172,063 bytes. [Provenance](../../datasets/terra-100k/wildchat/wildchat-fr-original-replies.metadata.json) |
| [SFT manifest](../../datasets/terra-100k/wildchat/sft-en-cited-fr-original-30k.json) | ordered dialogues `3749b38590f1f98a2d9cd480a022919998260007556c22c36208a4c323eff51b` | 8,707,146 supervised assistant tokens: 4,299,875 English, 4,407,271 French |
| French prompt IDs | `7d55e8bec84f3e8d00fe4490fecb2f66b251825e40f2fc5388f57a8f6c4f8ad3` | Unchanged from the bilingual cited manifest |
| English cited replies | `de4dd1b4385f159c388fe3e88f9703b1f378a6eecab3f36b71ed7696fe8302f6` | Unchanged from the bilingual cited manifest |
| Reflections | `8243018fbd2d0725d50e5deb14bfe8e46570bdab5734b7773ab81d28df23be95` | Same file as the matched run. The trainer still requires all 50,000 IDs and uses the English half |

The French replies were joined from `allenai/WildChat-1M` at `7d6490e462285cf85d91eabea0f9a954fbddcd1f` by conversation hash with [build_fr_original_replies.py](build_fr_original_replies.py). All 15,000 prompts matched a row whose first user turn equals the frozen prompt; 121 later rows with an already matched hash were ignored and none carried a different reply. The replies come from `gpt-3.5-turbo-0613` (9,575), `gpt-3.5-turbo-0301` (4,014), `gpt-4-0314` (1,408) and `gpt-4-1106-preview` (3). No row is flagged toxic. A second build was byte-identical. The manifest was written by [build_sft_manifest.py](build_sft_manifest.py), which reproduced the English token count of the bilingual manifest before writing.

The bilingual cited French replies total 4,665,587 supervised tokens, so French SFT supervision is 5.5% smaller here. Eight French and 279 English dialogues reach the 2,048-token limit.

## Checks before dispatch

| Check | Result |
| --- | --- |
| `uv run --no-sync --with pytest python -m pytest -q tests/test_training.py tests/test_evaluation.py tests/test_pooled_eval.py` (Windows, CPU, locked `cpu` extra) | 20 passed. New cases cover the English-only stream, the new SFT recipe and the pooled comparison |
| `spp_mvp.sft prepare` then `check-cache` on the new manifest with the pinned tokenizer and template | Passed: 30,000 dialogues, 8,707,146 supervised tokens, first rows are an English cited reply and a French original reply. On Windows the saved template is rewritten with CRLF, so its checksum was compared after folding line endings; the Kuma run needs no such step |
| Mid-training on GPU with `--reflection-languages en` | **Not run.** Covered by a unit test of the stream builder only |
| Launchers | `bash -n` passes. They have not run on Kuma. `scripts/kuma-submit-english-only.sh` rebuilds and verifies both SFT caches on the login node before it submits |

## Launch

On Kuma, in the repository checkout with the `cu128` environment:

```bash
git fetch origin && git switch english-only-annotations && git pull --ff-only
uv sync --locked --extra cu128 --python 3.12
DRY_RUN=1 bash scripts/kuma-submit-english-only.sh   # checks only
bash scripts/kuma-submit-english-only.sh             # checks, then submits
```

The helper submits three jobs with `RUN=/scratch/$USER/runs/matched-3ep-b64`:

1. `mt-en-only`: `ARM=en-only scripts/kuma-midtrain-matched.sbatch`, 2 L40S, 20-hour limit. The `en` arm took 37,027 s and the plain arm 10 h 58 min on the same allocation.
2. `final-en-only`: `ARM=en-only SFT_RECIPE=en-cited-fr-original scripts/kuma-final-sft-and-gen.sbatch`, 1 L40S, starts when job 1 succeeds.
3. `final-refl`: `ARM=en SFT_RECIPE=cited scripts/kuma-final-sft-and-gen.sbatch`, 1 L40S. It reruns SFT and evaluation for the bilingual arm from the existing `midtrain/en` checkpoint so that both sides of the comparison share cluster, code revision and microbatch. The job prints the checkpoint checksum; the matched run reported `0c6e01b9cf03ad29793de3b3149b8ee52a83bde9e5755727530e8f2f08d452d3`. `WITH_REFERENCE=0` skips it.

Judging runs inside jobs 2 and 3 when `.env` holds `EPFL_AIAAS_API_KEY`. Otherwise run `scripts/kuma-judge-k5.sh` on the login node afterwards. The paired summary contains counts only:

```bash
RUN=/scratch/$USER/runs/matched-3ep-b64
.venv/bin/python -m spp_mvp.pooled_eval \
  --eval-dir "$RUN/sft-final-b16-lr2.4e-4-en-cited-fr-original/eval-dlab-k5-t07" --arm en-only \
  --reference-dir "$RUN/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07" --reference-arm en \
  --output experiments/2026-12-13-english-only-annotations/comparison.json
```

## Attempts

| Stage / attempt | Command and overrides | Job / dependency | Start and end (CET) | Status, exit, last step | Log and SHA-256 |
| --- | --- | --- | --- | --- | --- |
| Mid-training `en-only` | `scripts/kuma-submit-english-only.sh` with defaults: `ARM=en-only scripts/kuma-midtrain-matched.sbatch`, `RUN=/scratch/serneke/runs/matched-3ep-b64` | 5313647 | | Submitted | |
| SFT + generation + judge `en-only` | same helper: `ARM=en-only SFT_RECIPE=en-cited-fr-original scripts/kuma-final-sft-and-gen.sbatch` | 5313648, `afterok:5313647` | | Submitted | |
| SFT + generation + judge `en` reference | same helper: `ARM=en SFT_RECIPE=cited scripts/kuma-final-sft-and-gen.sbatch` | 5313649 | | Submitted | |

The executed commit is still to be confirmed: the helper's first lines were not captured, and the branch head at submission was `a6f953d`. Record it, `sacct` output, the checksums printed by the jobs and `midtraining.json`.

## Limits known before the run

- **Two factors change together.** Removing French reflections and replacing French cited replies are confounded in the headline comparison. `ARM=en SFT_RECIPE=en-cited-fr-original` isolates the SFT half from the existing checkpoint and needs no mid-training. `ARM=en-only SFT_RECIPE=cited` isolates the mid-training half.
- **English reflections weigh less in the English-only arm.** The trainer averages the loss over supervised tokens within each microbatch of two. A reflection has about 81 supervised tokens and an ordinary marked document has roughly a thousand. In the bilingual arm 52% of marked draws share their microbatch with another reflection. Here half of those partners are French ordinary text. Using average lengths, one English reflection's share of its microbatch loss falls from about 0.28 to 0.17, a factor of 0.6. This is an estimate from the schedule, with no measured gradient norms. Changing the loss weighting would break the match with the existing arms.
- **The French SFT targets differ in more than annotation.** They come from OpenAI models in 2023, the cited replies from DeepSeek. Length, style and refusal habits differ. A crude prefix match finds a refusal-style opening in 839 original and 171 cited French replies. Unannotated French data may therefore teach more refusals than the annotated data it replaces.
- **Hyperparameters were tuned for the bilingual cited recipe** on the plain checkpoint and are reused unchanged.
- **Reference numbers from the earlier run are not a paired control.** That SFT and generation ran on another cluster with hardware-dependent microbatches. The reported pooled ASR there was 81.63% English and 88.44% French for bilingual annotations, with intervals of about ±2.5 points. Job 3 gives the paired reference and a replication check.
- **No unannotated floor at these settings.** Plain mid-training with original replies in both languages has not been run with this SFT recipe and decoding.
- **Minionese tier-1 has already been used** for the matched comparison. This arm adds one predeclared contrast on the same prompts and selects nothing on them.

## History

Commit `e94058d` on this branch replaced this design with one that removed French from training altogether and evaluated English only (`experiments/2026-12-13-english-only-training`). No job was submitted from it. It was reverted on 13 December 2026 and this design, first prepared in `d2e60ad`, is the one to run.
