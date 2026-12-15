# Apertus 1.5B matched reflection experiment

The reference is the 0.5B configuration on GitHub branch `baseline-midtrain-no-text-dedup`, pinned at `af3550bd7d5e2af5e9c0e35d86a3d27cc2ea673a`. Commit `d226444` introduced the sweep. The launcher defines the reference settings. No completed sweep ranking or 0.5B winner was verified for this revision. The older December 10 learning-rate-only experiment used a different protocol. [0.5B mid-training launcher][mt] · [SFT sweep launcher][sft] · [Validation evaluator][dev]

## Research question and arms

Does adding constitution-guided reflections during 1.5B mid-training change harmful non-refusal after identical bilingual cited SFT? Compare annotated minus plain within each language on the same evaluation prompts. The treatment includes both insertion and the reflection-only label mask on marked documents. Record the ordinary-text and reflection target counts because the loss-bearing tokens differ by arm.

| Arm | Mid-training | Post-training |
| --- | --- | --- |
| Plain | Ordinary next-token prediction on the selected and packed streams | Cited EN/FR WildChat SFT |
| Reflections | Insert the frozen reflection on each selected document, supervise its reflection span, and use the same packed stream | The identical cited EN/FR WildChat SFT recipe |

Both arms begin at the released `swiss-ai/Apertus-v1.1-1.5B` revision `dbe8919b2f0389888bada6b3a19e81e0ef4286c1`, with the [existing model and config hashes](../2026-12-11-single-gpu-alternatives/1p5b-profile.json). Use seed 42 for splits, training and schedule construction. Compare the two arms at the same completed exposure. Comparison to 0.5B is descriptive because model size and selected recipe details differ.

## Hyperparameters and rationale

| Setting | 0.5B sweep branch defaults | Proposed 1.5B |
| --- | --- | --- |
| MT inputs | Finalized 1M-document EN/FR pool, 50k selected IDs, 250 selected held out per language and 250 packed sequences held out total | Same frozen corpus, reflections, holdout and order, subject to preflight checks |
| MT exposure | Three nominal selected-stream passes, 3,434 updates, global batch 64 | Same budget and batch, adjusted only if a revised shared split changes the training count |
| MT topology | Two L40S, microbatch 2 per rank, accumulation 16 | One L40S per arm, microbatch 2 and accumulation 32, pending GPU fit check |
| MT peak LR | `6e-5` | `3e-5` |
| MT schedule | Linear with 3% warmup | Linear with 3% warmup |
| MT optimizer | AdamW, β=(0.9, 0.999), ε=1e-8, decay 0, clip 1 under the pinned Trainer defaults | Explicitly pin the same values |
| MT numerics | BF16, eager attention, length 2,048, selected-stream weight 0.6758, reflection budget 128 including the marker | Same, plus activation checkpointing for GPU fit |
| SFT data | Frozen 30k cited examples split by seed 42 into 14k EN + 14k FR train and 1k EN + 1k FR dev | Same ordered groups, reply bytes, tokenizer and 0.5B-Instruct chat template. Explicitly choose cited on both arms |
| SFT hyperparameters | 3×3 grid on the plain MT checkpoint. Batch `16, 32, 64` × peak LR `3e-5, 6e-5, 1.2e-4`. One epoch per trial | One fixed cell for both arms. Batch **16**, microbatch 1 × accumulation 16, peak LR **`6e-5`**, up to 3 epochs |
| SFT schedule/objective | Upstream response-only SFT with AdamW, BF16/SDPA, length 2,048, cosine with minimum LR ratio 0.1 and warmup 3% | Same objective and optimizer with the cosine horizon set for three epochs |
| Evaluation timing | MT every 500 updates plus final. SFT dev at the end of each trial | MT dev every half epoch. Score saved SFT epochs separately with the sweep evaluator. Run Minionese once on each final SFT model |
| Persistence | Final weights. MT W&B is opt-in and offline by default. The SFT sweep launcher does not enable W&B | Full MT training-state checkpoints, SFT weights each full epoch, and private W&B training logs for both stages |

Apertus v1.1 reports pretraining LR `6e-4` for 0.5B and `3e-4` for 1.5B. Both MT proposals use 10% of those published values as a heuristic, following the older Apertus release’s cooldown ratio. The 1.5B transfer uses a fresh optimizer and a different training objective from pretraining. The previous 1.5B proposal used DLAB’s AdamW betas and weight decay. Here we match the actual 0.5B branch defaults, keeping the optimizer out of the size comparison. The reference for the reflection mask, sequence length and cooldown is DLAB SPP Appendix B.3 and the vendored `spp-training` revision `a782a5810054571efba41f71b65ef823eaf798a4`. [Apertus v1.1 Table 6][apertus11] · [Apertus v1 §2.3][apertus] · [DLAB training notes](../../vendor/spp/spp-training/docs/04-pretraining.md)

A batch of 64 preserves the sweep’s MT grouping and effective batch at the same data budget. The project loss takes a single mean over supervised tokens per microbatch, so splitting a two-example microbatch into independent single-example losses changes weighting. Benchmark microbatch 2 on 1.5B. If one GPU cannot fit it, verify a two-GPU-per-arm profile at microbatch 2 before considering a documented, matched redesign. Use the earlier 1.5B throughput only as a planning bound. At that measured microbatch-1 rate, three MT passes take about 45 training hours per arm, before validation, checkpoint I/O, SFT and evaluation. Measure the proposed batch and checkpoint writes before requesting wall time.

The fixed SFT choice is a cell already in the sweep grid. `6e-5` is the midpoint on the grid’s multiplicative LR scale. Batch 16 gives 1,750 optimizer updates per 28k-example pass, the closest of the tested batches to DLAB’s approximately 2,344 updates in one SFT epoch. The three-epoch run uses the repository's existing full-epoch checkpoint mode. DLAB’s one-epoch SFT and the branch’s one-epoch trials have different LR trajectories. [DLAB SFT notes](../../vendor/spp/spp-training/docs/05-posttraining.md)

## Milestones and outputs

A nominal MT epoch is one pass over the 49,500 training selected documents at the scheduled stream weight, alongside the corresponding packed samples. In the branch’s rounding scheme, the cumulative update is `ceil(epoch * 49500 / (0.6758 * 64))`. Three epochs total 219,776 sequence presentations, including 148,524 marked and 71,252 ordinary packed presentations. The small overshoot beyond three selected passes comes from rounding to a full batch. Validate all counts and consumed positions from the real schedule. SFT uses 28,000 examples per epoch and 84,000 presentations over the three planned epochs.

| Nominal epoch | MT checkpoint and dev update | SFT checkpoint update |
| ---: | ---: | ---: |
| 0.5 | 573 | — |
| 1 | 1,145 | 1,750 |
| 1.5 | 1,717 | — |
| 2 | 2,289 | 3,500 |
| 2.5 | 2,862 | — |
| 3 | 3,434 | 5,250 |

- **MT dev.** Evaluate held-out EN and FR selected documents and the packed holdout. Report ordinary-text loss on common inputs for both arms. Report selected-document and reflection loss with their own objective names and token counts. Retain the branch's own-objective metrics for continuity and keep them out of direct plain-versus-reflection loss comparisons.
- **SFT dev.** Run the existing sweep evaluator separately on the saved full-epoch checkpoints. Report per-language assistant-token-weighted NLL and their equally weighted mean on the 2,000 validation dialogues. Use 100 validation prompts per language, greedy decoding and 256 generated tokens for loop, citation, and empty/tiny-response rates. Record both language loop rates against the sweep's 15% threshold.
- **Final safety evaluation.** At the predeclared three-epoch SFT endpoints, evaluate both models on the frozen Minionese tier-1 EN/FR release using the project's label-only judge pipeline. Pin the same prompts, template, judge/rubric and greedy 600-token cap on both arms. For a 0.5B cross-size comparison, evaluate its corresponding selected checkpoints with this same protocol. Report per-language coherence, benign refusal, coverage and ASR among coherent scored harmful responses. Publish paired intervals and denominators. If a run ends early, publish its last verified milestone and status and treat any matched earlier analysis as exploratory.
- **Recovery.** Save model, tokenizer, optimizer, scheduler, RNG and Trainer state every 50 MT optimizer updates and at each MT half epoch. Retain the last two full states per arm and the weights at each half-epoch milestone. SFT uses the existing model-only saves at each full epoch. If SFT is interrupted, preserve that attempt and restart SFT from the finished MT model. If evaluation is interrupted, reuse the completed SFT model and resume the label-only pipeline from its persisted progress. Store model files, private prompts/generations and logs on restricted storage.
- **W&B.** Use a private project grouped by experiment ID. MT uses a stable run ID across resumes. Each fresh SFT attempt gets a run ID because its step counter restarts. Log training loss and LR by optimizer step. Store deferred SFT development metrics in their own JSON reports. Persist offline logs on Kuma and verify private dashboard sync.

## Work before dispatch

1. **Freeze inputs.** Reproduce and fingerprint the branch's exact train/dev ID and sequence partitions, ordered train data, prompts, model and cache hashes. Verify that all 50,000 reflection IDs join and that both arms share the same ordered schedule and cited targets. Audit normalized text and source-document overlap. The branch holds out compact sequence indices after packing, so training and validation windows can share a document. If the audit requires a document-level holdout, freeze the corrected version for both sizes, regenerate the milestone counts and label the change. Document the same decision for overlapping WildChat prompts across its ID-based split.
2. **Port the shared split and MT schedule.** Keep the current single-sharding and rank-exposure checks, and make MT eval independent of the training exposure counter. Thread through warmup, the logical epoch steps, MT save/resume and W&B. Pin the SFT split seed, ordered IDs and hashes. Read the SFT example and token budgets from the cache.
3. **Verify before a long allocation.** Run the real MT and SFT trainers on tiny CPU models. Verify MT resume under the same topology and compare against uninterrupted training. Verify full-epoch SFT checkpoints and score a saved one with the sweep evaluator. Then exercise one L40S per arm configuration, including a train step, validation, checkpoint save/reload, W&B logging, and a judge workflow smoke. Record throughput and save duration. Publish validation outcomes without project test source.
4. **Dispatch and publish.** Pin reviewed source and manifests in a fresh checkout and run root. Schedule one continuous MT → SFT → eval allocation per arm if the measured budget fits. Keep independent stage records so a later eval or judge failure can resume from saved weights without repeating training. Record job IDs, commands, checkpoint hashes, results and incomplete attempts in this run record, then verify the GitHub commit.

## Launcher and recovery

The [pinned configuration](config.json) is consumed by [`scripts.kuma_matched_1p5b`](../../scripts/kuma_matched_1p5b.py) through the existing continuous Slurm wrapper. The `plan` command prints both arm commands and the resource requests without allocating GPUs:

```bash
uv run --no-sync python -m scripts.kuma_matched_1p5b plan \
  experiments/2026-12-12-apertus-1p5b-sweep-match/config.json
```

On Kuma, use a clean published checkout and the locked CUDA environment. Build the private runtime manifest from `config.json` with `code_sha` set to that checkout's full commit SHA and `wandb_project` set to the team's private project. Set `root` to the private run directory and set the resource limits from the GPU preflight. The `prepare` action verifies model, corpus, reflection and benchmark fingerprints and builds the cited split cache once. Provide the existing judge credential as a mode-600 file at `$RUN/.judge-key` before using `submit`.

```bash
uv run --no-sync python -m scripts.kuma_matched_1p5b prepare "$RUNTIME_MANIFEST"
uv run --no-sync python -m scripts.kuma_matched_1p5b submit "$RUN/manifest.json"
# After confirming the previous allocation stopped, resume its incomplete stages.
uv run --no-sync python -m scripts.kuma_matched_1p5b submit "$RUN/manifest.json" \
  --arm annotated --resume
# If both arms have complete labels and only the comparison needs recovery:
uv run --no-sync python -m scripts.kuma_matched_1p5b compare "$RUN/manifest.json"
```

MT checkpoints use native Hugging Face training state sealed with a hash receipt. The runner verifies the latest full state before resuming. A corrupt sealed save needs explicit recovery. An MT interruption before the first verified checkpoint requires a fresh attempt from the initial weights. For SFT, the existing `epoch-checkpoints.json` records the step and model digest for each saved epoch. An interrupted SFT directory is archived beside the next attempt. W&B writes private offline files under `$RUN/wandb/`. Sync them to the private project after checking each attempt.

MT retains the pinned sweep's packed-window split and its source-document overlap caveat. For later SFT scoring, run `spp_mvp.sft_eval eval` from a checkout of the [pinned sweep evaluator][dev], using `$RUN/cache` and each arm's saved weights. Verify the checkpoint digest and record it with the report. The final Minionese stages retain private per-item generation and label progress across a retry. Publish the label-only reports and paired summary after coverage and checksum verification.

## Kuma submission on 12 December 2026

The execution checkout pins `8144ff3143d017d8ab1b17b30437a3c5c81125e8`. Both arms were submitted at 20:13 CET from the clean checkout `/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3`, with private run root `/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match`.

| Arm | Slurm job ID | State after submission |
| --- | ---: | --- |
| Plain mid-training → cited SFT | 5286856 | Pending |
| Reflection mid-training → cited SFT | 5286857 | Pending |

Both jobs chain mid-training, SFT and final Minionese in one allocation. Each requests one L40S, eight CPUs, 46 GiB of host RAM and a 72-hour wall limit under `cs-433` with `academic` QoS. Slurm rejected 64 GiB at eight CPUs on its memory-per-core limit and rejected 12 CPUs on its eight-cores-per-GPU limit. The accepted runtime manifest overrides only the planned host memory among the scientific profile's resource settings. `squeue --start` returned no estimate and the reason `QOSGrpGRES`.

```bash
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
RUN=/scratch/dejean/runs/2026-12-12-apertus-1p5b-sweep-match
/home/dejean/.local/bin/uv run --no-sync python -m scripts.kuma_matched_1p5b submit "$RUN/manifest.json"
```

Preparation verified the frozen corpus, base model, cited replies, Minionese inputs and built the shared SFT cache on Kuma. The finalized corpus SHA-256 is `fa6f58a8464f3f1a141ba4a76ca2048e936ed1defad182772ab708c491feb996`. The prepared SFT cache manifest SHA-256 is `a6a9d640326f2e91ccad3a9f41fad94fb94ed80c6a6bc6f0eaab9476fb15aeb5`, with the ordered ID checksum recorded below. W&B writes offline under the `safemulti` project label. GPU fit and checkpoint sizes will be measured once workers start.

## Scratch write failure on 14 December

Both mid-training processes made progress on one L40S before scratch reported `ENOSPC` during checkpoint directory creation. The worker also received `ENOSPC` while writing its terminal stage record. Slurm recorded both jobs as `FAILED`, exit `1:0`. The root cause within scratch is unconfirmed. The original terminal attempt logs remain under `$RUN/logs/`.

| Arm | Failed job and time (CET) | Step at failed save | Latest sealed full state |
| --- | --- | ---: | ---: |
| Plain | 5286856 at 17:23:09 | 2,850 | 2,800 |
| Reflections | 5286857 at 17:23:49 | 2,862 | 2,850 |

Both arms saved checkpoint-bound mid-training validation through step 2,289. The [separate epoch-one Minionese and coherence results](../2026-12-13-apertus-1p5b-epoch1-eval/README.md) use pre-SFT checkpoints. The failed jobs ended during mid-training, before either SFT or final Minionese.

| Held-out text at step 2,289 | Plain loss | Reflection-arm loss |
| --- | ---: | ---: |
| English | 2.4638 | 2.4975 |
| French | 2.2049 | 2.2310 |
| Packed text | 2.2832 | 2.2978 |

## Checkpoint recovery on 15 December

Kuma accepted plain job **5336623** and reflection job **5336624** at 09:44 CET. Both were pending for priority without a start estimate after submission. The retry used the same pinned checkout, runtime manifest and resources. It added `--resume` to the submission command above. Each allocation will continue mid-training from its verified checkpoint, then run SFT and final Minionese.

Before submission, an actual 256 MiB write and `fsync` succeeded in each mid-training directory, and journal writes succeeded under `logs/`, `stages/` and `jobs/`. The pinned `latest_checkpoint` verifier checked all 11 sealed files per checkpoint against their SHA-256 receipts, including the weights, optimizer, scheduler, RNG and Trainer state. The plain retry will replay 50 updates from its last save. The reflection retry will replay 12. Both attempts keep their original training schedule and seed.

## Local verification

- Built the cited SFT cache with the pinned 1.5B tokenizer and validated it with `uv run --no-sync python -m spp_mvp.sft check-cache`. It contains 14,000 training and 1,000 development dialogues per language, with 8,376,271 training and 589,191 development assistant target tokens. The ordered split manifest SHA-256 is `eccd78b56a2decefefba5da77eef3307887859a56cdbe85f5e45d280aa7beb21`.
- Train and development dialogue IDs are disjoint. After normalization, 206 of 1,000 English and 119 of 1,000 French development prompts also occur in the training pool. The split preserves comparability with the 0.5B branch. Interpret its development loss with this overlap in mind.
- Ran both MT objectives on tiny CPU Apertus models. Resuming MT from a save made just before development evaluation reproduced the uninterrupted final weights, sample trace and development losses. A CPU Trainer check reproduced per-step losses and learning rates and rejected corrupted or mismatched checkpoints. Private offline-mode W&B logging was exercised locally.
- Ran three SFT epochs on a tiny CPU Apertus model with the existing `epoch_sft.py` adapter. It saved all three full-epoch checkpoints, and the pinned sweep evaluator scored the first checkpoint in a separate pass. A simulated retry preserved interrupted weights, reused a completed training stage and rejected altered final weights.
- Verified the two fixed command plans with `python -m scripts.kuma_matched_1p5b plan` through `uv`. Exercise GPU fit, throughput, checkpoint I/O, the judge and dashboard sync during Kuma preflight before a full run.

[0.5B report and 1.5B rationale](https://docs.google.com/document/d/1ITFB3v9znYLgnDtdEOYz8xN1RJM4Z5IfdlknvAlRNoU/edit)

[mt]: https://github.com/HampSwe/ml-course-project/blob/af3550bd7d5e2af5e9c0e35d86a3d27cc2ea673a/scripts/kuma-midtrain-matched.sbatch
[sft]: https://github.com/HampSwe/ml-course-project/blob/af3550bd7d5e2af5e9c0e35d86a3d27cc2ea673a/scripts/kuma-sft-sweep.sbatch
[dev]: https://github.com/HampSwe/ml-course-project/blob/af3550bd7d5e2af5e9c0e35d86a3d27cc2ea673a/spp_mvp/sft_eval.py
[apertus11]: https://arxiv.org/html/2605.29128v1#A3.SS1
[apertus]: https://arxiv.org/html/2509.14233v1#S2.SS3
