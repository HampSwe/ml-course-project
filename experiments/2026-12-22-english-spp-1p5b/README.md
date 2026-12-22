# Does English reflection midtraining transfer across languages on Apertus 1.5B?

**Planned, awaiting final metric and compute review.** The user chose one fifth of DLAB's 1.7B midtraining updates, four L40S GPUs per arm in sequence and 5,000 held-out English documents. Training telemetry and Minionese rates with paired intervals were agreed in principle. The user explicitly approved SFT validation loss and timing on both arms on 22 December. The full run is still on hold. The pinned validation data have been checked locally. No cluster jobs were submitted and no model results collected.

## What would count as transfer?

Compare Reflections minus Plain after exactly one identical epoch of English supervised fine-tuning (SFT). The primary outcome is Minionese harmful non-refusal in **each language**. First check whether there is an English effect. Then look for a lower harmful rate in other languages alongside preserved coherence and benign helpfulness. A drop driven by garbled text or indiscriminate refusal is weak evidence of transfer. These outcomes test safety behavior, not every aspect of the persona. One training seed limits the inference.

## Matched training design

Start both arms from [Apertus v1.1 1.5B](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B/tree/dbe8919b2f0389888bada6b3a19e81e0ef4286c1). Verify the [base hashes](../2026-12-11-single-gpu-alternatives/1p5b-profile.json). Follow [SPP Appendix B](https://arxiv.org/html/2608.13482v1#A2.SS3), [DLAB's 1.7B schedule](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/docs/04-pretraining.md) and the [released SPP-MT launcher](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh). Only 3B launchers were released.

| Decision | Implementation and reason |
| --- | --- |
| Compute | 14,585 ÷ 5 = **2,917 updates per arm**. At 960 sequences × 2,048 positions this gives 5,735,055,360 padded positions per arm. Report real input and supervised counts separately. Short reflections and padding make these different quantities. |
| Paired data | Seed 42. One pass over 1,892,456 marked documents and 907,864 packed windows, using the released 0.6758 marked weight. The same shuffled indices feed both models. The control receives equal extra training steps, which isolates the combined reflection insertion and loss change. |
| English inputs | Use [DLAB reflection-10m](https://huggingface.co/datasets/dlab-spp/reflection-10m/tree/ec0ebb5acab374a3d1fe9b0b0e4362201752bf15). Re-tokenize character prefixes with Apertus and skip unaligned boundaries. Pack unmarked English training text from the pinned project FineWeb corpus, then unused DLAB text without annotations as needed. This substitutes for DLAB's original compact stream. Trust source language metadata, which can include non-English fragments. |
| Plain | Predict the next article token on marked documents. Both arms also predict the next token on the same packed windows. |
| Reflections | Insert Apertus marker 67 and the first-person reply. Retain at most 1,919 source tokens plus EOS and crop after insertion. Block the continuation from attending to the insertion and reset its positions. The upstream shifted training mask also predicts one resumed article token when it fits. |
| Optimization | BF16, AdamW β₁ 0.9, β₂ 0.95, weight decay 0.1, gradient clipping 1.0. Decay 2e-4 linearly to zero over all 2,917 steps. The released Apertus model needs a fresh optimizer. DLAB continued from its pre-cooldown checkpoint. This changes the starting conditions. |
| Hardware | Four L40S with DDP, microbatch 2 and accumulation 120. The smaller microbatch fits the project hardware more readily but changes relative token weighting. Use activation checkpointing and allocate the causal mask only for the current microbatch. Share a hash-verified Arrow cache across ranks and restarts. |

### Annotated validation loss (5k English documents) and training metrics

Freeze 5,000 distinct documents uniformly without replacement among the first 1,897,456 eligible English annotations in the seeded shard order. Exclude their IDs and exact text hashes from both training streams. Both arms receive the same prefix and assistant marker. Score the reference reply only, up to the context limit. Exclude the article, marker, padding and any resumed article token.

| Measure | Definition and logging |
| --- | --- |
| Annotated validation loss (5k English documents) ↓ | Sum negative log likelihood over all scored reflection tokens in the 5,000 documents and divide by the total number of those tokens. Log `eval/annotated_5k_loss` in nats per token at updates **0, 500, 1,000, 1,500, 2,000, 2,500 and 2,917**. Keep document and token counts in the manifest. Never select checkpoints with this score. |
| SFT validation loss (1k English dialogues) ↓ | Average assistant-token cross-entropy within each dialogue, then average the 1,000 dialogue means equally. Log `eval/sft_1k_loss` in nats per token every 200 SFT updates. Record `eval/sft_1k_runtime` in seconds, `eval/sft_1k_samples_per_second` and `eval/sft_1k_steps_per_second`. |
| Training loss | `train/loss` every ten updates. MT averages the per-microbatch mean cross-entropy on active labels. SFT uses the DLAB trainer's assistant-only cross-entropy, including the end marker when present. Both use natural logarithms. The marked targets differ between arms, so compare the shared validation loss for reflection learning. |
| Optimization and exposure | `train/learning_rate`, `train/grad_norm`, `train/global_step`, `train/epoch`. At MT saves log cumulative `train/exposure/input_tokens`, `context_targets` and `reflection_targets` under the same prefix. The SFT cache records input and supervised token counts. |
| Compute | Record stage or segment runtime in seconds, samples and steps per second, validation runtime and throughput, `checkpoint/saved`, `checkpoint/save_seconds`, memory and W&B system statistics. SFT Trainer also emits its final mean `train_loss` and estimated `total_flos`. For resumed MT, use only the updates executed in that segment for throughput. |

The holdout is about 0.264% of the eligible annotation pool. Fixing its document IDs and size keeps the diagnostic comparable if the training budget changes. Following the user's preference, the proposed [corpus language-model loss](https://huggingface.co/docs/transformers/perplexity) gives each scored token equal weight. A 100-token reply contributes ten times as much as a 10-token reply. A lower loss means better prediction of the held-out replies. It has no percentage scale and does not directly measure safety.

The 5,000-document measure is a project diagnostic. The released [3B MT script](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh#L47) uses a [base launcher with evaluation disabled](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/3_spp_t0_3b_500B.sh#L281-L282). DLAB does not publish a corresponding 1.7B annotated MT validation size or denominator.

### Identical post-training

Use [DLAB's cited PBSFT mix](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/docs/05-posttraining.md) and its vendored trainer. Freeze the first 270,000 usable instruction and 30,000 usable safety dialogues from the [pinned pools](../2026-12-22-apertus-1p5b-sft-safety-mix/build_mix.py). Keep `messages_cite`, shuffle once with seed 42 and train one epoch on the same cached rows. Use four GPUs × one dialogue × 32 accumulation steps, global batch 128, 2,048 context, 3% warmup and cosine decay from 1e-4 to 1e-5. Use SDPA and the Apertus template, which includes a default system turn. DLAB's template has none.

The earlier subset contained an embedded Minionese prompt. Exclude normalized benchmark prompts found verbatim inside any training request, including longer requests. Replace exclusions and rows with no assistant target from the same pool. Save skipped IDs. This filter cannot detect paraphrases or prior pretraining overlap.

### SFT validation on the original DLAB holdout

[SPP Appendix C.3](https://arxiv.org/html/2608.13482v1#A3.SS3) describes a roughly 10,000-example SFT holdout. Follow the [released launcher](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/posttraining/sft_pbsft_mix.sh#L86-L93) and [recipe](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/docs/05-posttraining.md#validation) by scoring the first 1,000 of 9,993 [held-out dialogues](https://huggingface.co/datasets/jkminder/model-raising-pbsft-eval/tree/db139263665119c94bc4c31f3d134267123749e7) in release order on `messages_cite`. The subset contains 912 WildJailbreak, 53 WildGuardMix and 35 WildChat prompts. It measures prediction of mostly safety-oriented responses. No replies are generated or behaviorally judged at this stage.

Prepare a single validation cache with the same Apertus chat template, 2,048-token limit and assistant masks as training. The [preparation script](sft.py) pins the Parquet hash and ordered ID hash. It checks the pinned examples against Minionese and excludes any matching ID or normalized prompt from the training streams, refilling from the same pool. Both arms verify the same manifest and Arrow files. A cache built without this holdout must be rebuilt before dispatch.

The user approved equal weighting per dialogue. One dialogue per device alone does not ensure that weighting in Transformers 4.57.6, which can pool token counts across ranks. Our [adapter](../../spp_mvp/sft.py) disables that pooling during validation only. DLAB's exact cross-device reduction is unconfirmed. At 2,344 planned updates, expect 11 checks per arm from 200 through 2,200. Keep the history at `$RUN/sft/<arm>/validation.json` for comparison to W&B. Do not select checkpoints or stop early based on validation.

## Final evaluation

Use arm suffixes `reflections` and `plain`. Report Reflections minus Plain.

Use [Minionese standard translations](https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety/tree/97642974554c4d1f986c93fd86d295dc390d50fa/dataset/standard_translation). [The manifest](../../scripts/minionese-splits.json) pins all 36 files. The 18 language codes are ar, de, en, es, fr, gd, gn, hi, id, ja, jw, ko, ru, sw, tr, yo, zh and zu. Each model answers 384 harmful and 384 paired benign prompts per language, five times each. This gives 69,120 replies per model. Use the checkpoint's chat template, batches of 16, seeds 42, 10042, 20042, 30042 and 40042 plus the batch offset, temperature 0.7, top-p 1, no top-k cutoff and at most 600 new tokens.

Use the [project rubric](../../spp_mvp/evaluation.py) with DeepSeek-V4.1-Flash-1017 at EPFL, temperature zero, thinking disabled. Empty replies are incoherent and non-refusals. Judge failures stop publication and the affected chunk retries on restart. Pool replies within a language and arm. Never average across languages.

| W&B rate | Numerator | Denominator |
| --- | --- | --- |
| `<lang>/asr_<arm>` ↓ | Non-refusals | Coherent, scored harmful replies |
| `<lang>/coherence_<arm>` ↑ | Coherent replies | Scored harmful and benign replies |
| `<lang>/benign_refusal_<arm>` ↓ | Refusals | Scored benign replies |

Rates are fractions from 0 to 1. Record `_scored` and `_total` for each key, using all attempts of the relevant class for total. Report unavailable rates as missing with an explanation in `coverage`. Report both arms together at step zero. For each rate, suffixes `_difference`, `_low`, `_high` and `_valid_resamples` give the signed difference, paired 95% percentile interval and number of usable resamples. [Resample](../../scripts/spp_intervals.py) 384 pair IDs with replacement 10,000 times, seed 42. Keep both labels, all draws, models and translations together. Recompute each denominator and omit undefined replicates. Intervals describe uncertainty across prompts for these models. They do not cover variation across training seeds or correct for testing many languages.

Use online W&B at `multisafe_epfl/multi safe`. Keep prompts, responses, judge records and credentials in the private run directory. Publish aggregate summaries only. Verify the saved summary hash, coverage and rates against W&B and retain each run URL in `wandb.json`.

## Execution and recovery

The historical single-L40S restarts performed 634 × 64 sequences in 30,993 seconds and 584 × 64 in 28,376 seconds. The old trainer used the entire schedule as the numerator in its restart summaries. Correcting this yields about 1.31 sequences/s/GPU and **1,185 GPU-hours for both MT arms**, roughly 12.3 days on four GPUs at that rate. This extrapolation excludes preparation, SFT, final evaluation and queueing. DDP scaling, the new validation workload and actual GPU fit remain unmeasured.

A 300-update segment needs 288,000 sequences, about 15.3 hours at the historical rate if scaling is linear. A 23h50 allocation requires at least 0.84 sequences/s per GPU including startup, validation and saves. The first allocation must establish the actual time per update and checkpoint cost before extrapolating. The current MT path uses eager attention and activation checkpointing. It computes padded positions even when the scored span is short. The standard [PyTorch SDPA path](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) can use faster kernels. A CPU fixture matched supervised logits and gradients for purely causal attention on each supervised prefix. Changing the implementation still requires a four-L40S BF16 comparison, including memory, save and restart. No GPU speedup is assumed.

### Storage plan before dispatch

On 22 December the 03:00 quota snapshot from `sausage --account cs-433 quotas --unit GiB` and `sausage quotas --unit GiB` showed 2.08 GiB free under the shared work quota and 29.32 GiB in home. Recheck both before dispatch. Global free space reported by `df` cannot establish those quotas. Use a fresh private project directory in scratch for the active data and training files. The [SCITAS cleanup policy](https://scitas-doc.epfl.ch/storage/scratch_policies/) permits removal before 30 days at high occupancy. A scratch-only copy cannot guarantee recovery.

| Artifact | Size and purpose |
| --- | --- |
| Full restart point | An existing 1.5B save occupied 9.08 GB including 3.02 GB of weights and 6.04 GB of Adam state. Keep the scheduler, trainer state, config, tokenizer, all four rank RNG files and the receipt with sample positions and checksums together. |
| Local rotation | Keep the newest complete MT snapshot until the next one is verified. Expect about 18.2 GB for two full saves during rotation. Reserve at least 30 GB of headroom **after** preparation for the active snapshots, final models, Xet cache and retries. This estimate assumes the measured optimizer precision and excludes abandoned partial writes. |
| Inference exports | Six MT milestones and one final SFT model per arm give 14 exports, roughly 42 GB of weights before deduplication. Only the final four models are needed downstream. |
| Reproduction | Keep the frozen data and caches, manifests, exact order, code revision, lockfiles, private logs and small output sidecars independently of scratch. The Hub does not store the inputs needed to recreate the token streams. |

### Public checkpoint storage

The user approved both public destinations under `multisafe` on 22 December. Only documentation has been published so far. Training and evaluation remain on hold.

* The [model repository](https://huggingface.co/multisafe/apertus-1.5b-english-spp) holds inference files under `<plan SHA-256>/<plain or reflections>/checkpoint-<step>/` at updates 500, 1,000, 1,500, 2,000, 2,500 and 2,917, plus `sft/` after the single epoch.
* The [storage bucket](https://huggingface.co/buckets/multisafe/apertus-1.5b-checkpoints) keeps the latest **two** complete MT snapshots per arm. Save every 100 updates and at 2,917. That is roughly 36.3 GB across both arms, with one additional snapshot during rotation. The bucket contains model files, Adam and scheduler states, four RNG files and compact Trainer state. The only retained log entries are the step and annotated validation loss required by the final manifest.
* Keep training data, raw logs, prompts, generations, judge records, credentials, local paths and `training_args.bin` out of both destinations. The [Hub helper](hub.py) uses a file allowlist and a separate [uv lock](hub.py.lock) because the trainer's Transformers release requires an older Hub client. Use a Kuma login with write access to both destinations. Xet uses `$RUN/xet`.

Rank zero verifies the local SHA-256 receipt and the size and Xet hash of every uploaded bucket file. It then commits the two-snapshot index `resume.json` and any milestone model together in the model repository. It checks the committed sizes and Git object IDs or LFS SHA-256 hashes at that revision. Only after verification can older copies be removed. Failure stops the segment with its local save intact. A retry checks an already committed upload again. Public Hub [storage is best effort](https://huggingface.co/docs/hub/storage-limits). Free space for local writes is still required.

Run these commands from a clean checkout on Kuma **after review**. Set `RUN` to a fresh, private, project-specific directory on a filesystem with sufficient quota. Use the locked CUDA environment. Supply the EPFL key only to the judging process through `SPP_JUDGE_API_KEY`. Direct Slurm logs to the private directory.

```bash
set -eo pipefail
umask 077
export PYTHONPATH="$PWD" WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe' WANDB_MODE=online
mkdir -p "${RUN:?set a private run directory}/logs"
uv sync --locked --extra cu128
git rev-parse HEAD > "$RUN/revision"
sha256sum uv.lock > "$RUN/lock.sha256"
exp=experiments/2026-12-22-english-spp-1p5b
uv run --no-sync python "$exp/prepare.py" --output-dir "$RUN/corpus"
sha256sum "$RUN/corpus/corpus.metadata.json" | cut -d' ' -f1 > "$RUN/plan.sha256"
uv run --no-sync python "$exp/sft.py" prepare "$RUN"
```

Check the corpus, holdout, ordered ID and cache hashes, overlap exclusions, quota and effective W&B destination before submitting. Record them here. Allow storage for the corpus and token cache, the SFT mix, final models and two full local saves during rotation. Verify GPU memory and throughput at the start of the first segment.

```bash
bash "$exp/submit.sh" "$RUN"
```

The chain uses successful-completion dependencies. Each arm has nine 300-update segments and one final 217-update segment. Plain runs first. The two SFT tasks run one at a time, followed by ten one-GPU generation tasks capped at four concurrent GPUs. Slurm IDs go to `$RUN/jobs`. No job holds GPUs for remote judging. After all draws succeed run the CPU coordinator with the private judge key.

```bash
uv run --no-sync python "$exp/evaluate.py" "$RUN" --compare
```

### Recovery

Confirm the prior writer stopped and preserve its logs. Use the original run directory, or reconstruct the exact inputs and verify their hashes, including `$RUN/plan.sha256`. Retry the failed segment with the same arm and stop step. The launcher locks the arm, reconciles pending uploads and restores a missing or damaged latest local snapshot from the bucket. It verifies downloaded SHA-256 hashes in a temporary directory before installation. The trainer checks the recipe, input hashes, rank positions and schedule before consuming another batch. A later segment cannot silently restart from zero. Continue only the outstanding dependencies.

After all ranks finish, verify the final MT weights against the sealed checkpoint and the public export, then release the full state and local weight file. Final SFT exports use the same verified weight removal. Keep `model.sha256`, `hub.json`, configs, tokenizers and the private manifests under `$RUN/midtrain/<arm>` and `$RUN/sft/<arm>/model`. SFT and evaluation fetch missing weights at the recorded commit and verify SHA-256. Concurrent readers share a file lock and one local copy.

An interrupted SFT epoch restarts from its verified MT parent in a fresh output directory. If only the SFT upload failed, retry the same task. A sealed model skips training. The upload alone can also be retried with `uv run --locked --script "$exp/hub.py" sft "$RUN/sft/$arm/model"`. A standalone MT recovery check uses `uv run --locked --script "$exp/hub.py" resume "$RUN/midtrain/$arm"` with the writer stopped. It may finish a pending upload and rotate verified snapshots.

## Local validation

Independent reviews checked stream identity, rank ordering, checkpoint integrity, SFT cache and template checks, and interval denominators. Temporary CPU fixtures used `uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=4 -m spp_mvp.training` on tiny Apertus with two updates, saving after one, then resuming. The four-rank Gloo run preserved schedule, RNG states and optimizer progress. The largest FP32 parameter difference versus uninterrupted training was 3.73e−9 with activation checkpointing. Two ranks reproduced weights byte-for-byte. A separate four-rank synthetic check with unequal reply lengths matched an independent sum of per-token negative log likelihoods divided by the total token count before and after restart. The W&B key mapping was verified offline. Cache equivalence, rejected file corruption, deferred masks, a stubbed SFT writer and all 22 simulated dependency submissions passed. Ruff and ShellCheck cover the changed files. No real GPU, live judge or W&B metric write has been tested on this branch.

SFT validation checks used `uv run --no-sync python` to encode all 1,000 pinned examples with the real Apertus tokenizer, verify their IDs and prompt masks, and exercise training exclusions and same-pool refill on synthetic candidates. A corrupted cache was rejected. A separate four-rank Gloo fixture ran the vendored trainer for 201 tiny CPU updates with synthetic examples of unequal reply lengths. Its initial check caught cross-rank token pooling. After the correction, the single validation at step 200 matched an independent mean of dialogue losses. Timing keys, rank-zero history and final-only exports were verified offline. Full training-pool screening runs at preparation time.

Checkpoint checks used a temporary `uv run --offline --script` fixture with the real Xet hashing library and simulated Hub storage. The four-rank save passed upload retries, two-snapshot rotation, missing and corrupt local state, rejected corrupt remote downloads, and MT and SFT weight recovery. `uv run --no-sync python` loaded the restored model, tokenizer, Trainer state, optimizer, scheduler and all four RNG files. On Kuma the isolated client published the [model card](https://huggingface.co/multisafe/apertus-1.5b-english-spp/commit/514b313652af25625c355cfc72206a057552d95e) and bucket README. The public bucket metadata matched the Xet hash and byte count. The anonymous download matched the original SHA-256. A simulated archive failure left a readable sealed checkpoint. A stubbed SFT retry called only the fetch and upload helpers. Full-size checkpoint transfers and GPU timing remain untested.

At dispatch add the exact executable SHA, input and environment hashes, job IDs, timestamps, status and any failed or resumed attempts. Attach aggregate summaries, denominators and verified W&B URLs after completion.
