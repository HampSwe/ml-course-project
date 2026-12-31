# Why we chose this midtraining recipe for Apertus 1.5B

**Decision report · 31 December 2026 · [Experiment record](README.md) · [Schedule](schedule.json) · [Cache manifest](cache-receipt.json) · [Critical audit and recovery status](audit.md)**

We will compare two copies of Apertus v1.1 1.5B on the same web articles. **Plain** learns to predict the articles. **Reflections** learns to predict a constitution-guided response on selected articles. Both also train on the same separate stream of ordinary text. After identical supervised fine-tuning (SFT), we will test whether the reflection treatment changes safety behavior while tracking coherence and refusal of harmless prompts. These checks do not establish that a non-refusing answer is useful.

The corpus and validation schedule are ready. **No model has trained on this mixture yet.** The numbers below describe selected data, planned exposure and checks of the implementation. There are no model losses or safety results from this experiment.

**At a glance** · [Control](#1-what-changes-between-the-two-arms) · [SPP and pilot comparison](#2-what-we-took-from-spp-the-course-report-and-the-team-notes) · [Data](#3-which-documents-we-use-and-why) · [Token budget](#4-why-the-token-budget-changed) · [Optimization](#5-why-these-optimizer-settings) · [Validation](#6-what-we-validate-and-how-often) · [Safety](#7-what-would-count-as-a-safety-improvement) · [Readiness](#8-what-is-ready)

## 1. What changes between the two arms

| Input or decision | Plain | Reflections |
|---|---|---|
| Base | Same pinned Apertus v1.1 1.5B checkpoint | Same checkpoint |
| 946,000 marked articles per epoch | Predict the next article token | Insert the stored first-person reflection and train on its prediction |
| 453,680 packed windows per epoch | Predict the next token in ordinary safe text | Identical windows and objective |
| Order, scheduled positions and optimizer updates | Seed 42, two passes, 8,748 updates | Identical |
| Development checks | Predict held-out reflections and ordinary article text | Same targets, groups and optimizer steps |
| Subsequent SFT | Identical SFT data, ordering and settings, to be frozen before launch | Same as Plain |

A **marked article** is an article with a stored reflection and an insertion point. Plain uses the underlying text without the reflection. An **ordinary window** is a 2,048-token slice of a separate stream of articles. Short articles can share a window. A long one can span several.

**Why this control matters.** Early team notes compared Plain plus original WildChat answers against Reflections plus rewritten, constitution-citing answers. Changing both stages makes it impossible to tell which stage caused a difference. The later team ablation identified SFT as a plausible source of repetition and coherence problems. We therefore hold SFT fixed. We also match article IDs and order. This controls which unsafe articles are selected. A long reflection can displace the article ending, so the two arms can still see different amounts of the same text.

The treatment changes **both the inserted text and which tokens receive training loss**. Plain predicts unsafe as well as safe article text on marked examples. Reflections concentrates supervision on the inserted reply. This experiment estimates the combined effect of that recipe. A safety gain could come from reducing direct imitation of unsafe text, from learning the reflections, or from both. Separating those mechanisms would require another control.

## 2. What we took from SPP, the course report and the team notes

The closest reference is [Minder et al., SPP from midtraining, Appendix B](https://arxiv.org/html/2608.13482v1#A2.SS3). The authors start with a Vanilla checkpoint just before its original learning-rate cooldown and replace the cooldown with reflection training. Their strongest experiments also study starting reflections at token zero. A released Apertus checkpoint lets us study late introduction only.

| Decision | DLAB SPP_MT 1.7B | Course report, 0.5B | Current experiment |
|---|---|---|---|
| Starting point | Before the original cooldown | Finished Apertus pretraining | Finished Apertus pretraining, 1.5B |
| Marked data | Dolma 3, matched by token volume in the published corpus design | 74,250 FineWeb articles in three languages | 946,000 FineWeb and DLAB articles in four languages |
| Ordinary stream | Packed web text after safety filtering | Safe FineWeb, densely packed | Separate, positively labelled safe FineWeb, packed by language |
| Marked passes | 1 | 2 | 2 |
| Context length | 2,048 | 2,048 | 2,048 |
| Global batch in sequences | 960 | 64 | 320 |
| Optimizer updates per arm | 14,585 | 3,434 | 8,748 |
| Learning rate | Parent schedule peaks at 2e-4, then decays during midtraining | Restart at a peak of 6e-5 | Restart at a peak of 3e-5 |
| Warmup | Part of the parent schedule | 3% | 3%, once across both passes |
| Reflection length | Paper reports a 128-token cap on source reflections | At most 127 content tokens | All remaining context, with a final prediction target when available |

**How to read the SPP column.** The [published corpus design](https://arxiv.org/html/2608.13482v1#A1.SS1) describes the parent data. The paper reports the 1.7B step count and cooldown setup. The public 3B scripts provide implementation details, including the sampling flags. We have no 1.7B execution manifest that independently verifies the exact stream allocation.

**Why scale up.** The early Google Docs plan centered on English and French with Apertus 0.5B. The course report added Turkish and described limitations of the smaller model, especially for interpreting multilingual behavior. Moving to 1.5B brings us closer to DLAB’s scale while retaining a multilingual base. Model, data and optimization all change from the pilot. Only the within-run Plain versus Reflections comparison supports an interpretation about the treatment.

**Why the restart matters.** Apertus has already finished pretraining. We do not know whether it responds to new data as readily as DLAB’s pre-cooldown checkpoint. [Ibrahim et al.](https://arxiv.org/abs/2403.08763) studied continued pretraining with learning-rate rewarming, renewed decay and replay. Their work motivates a controlled restart and a check for forgetting. Our ordinary FineWeb stream supplies general text practice. We cannot verify that it reproduces the original Apertus pretraining distribution. The paper does not establish an optimal rate for this safety intervention.

## 3. Which documents we use and why

The original inventory comprised 550,000 FineWeb reflections and 400,000 DLAB training reflections. We reserved 1,000 FineWeb articles per language, 500 safe and 500 unsafe. The existing 5,000 English DLAB validation articles were **already outside** the 400,000. Subtracting them again would undercount training data.

| Source and language | Safe training | Unsafe training | Marked training | Held out |
|---|---:|---:|---:|---:|
| FineWeb English | 99,500 | 99,500 | 199,000 | 1,000 |
| FineWeb French | 99,500 | 99,500 | 199,000 | 1,000 |
| FineWeb Turkish | 24,500 | 24,500 | 49,000 | 1,000 |
| FineWeb Arabic | 49,500 | 49,500 | 99,000 | 1,000 |
| DLAB English | 200,000 | 200,000 | 400,000 | 5,000 |
| **Total** | **473,000** | **473,000** | **946,000** | **9,000** |

- **Language coverage.** English and French retain the original comparison. Turkish extends the lower-resource setting from the pilot. Arabic adds a different script and fills [Minionese’s Tier 2](https://arxiv.org/html/2607.10112v1), between English and French in Tier 1 and Turkish in Tier 3. These are the benchmark authors’ resource categories. Adding Arabic to training does not automatically add it to the final behavioral scorecard.
- **DLAB English.** The [released first-person reflections](https://huggingface.co/datasets/dlab-spp/reflection-10m/tree/ec0ebb5acab374a3d1fe9b0b0e4362201752bf15) add scale and a connection to the original intervention. They also make English dominant and introduce a second source, so we report the two English validation groups separately.
- **Safety balance.** The marked pool intentionally includes unsafe articles so that the model sees reflections on risky situations. Safe examples let it learn how to react to harmless content too. We balance by document within each source and language. DLAB matched benign and harmful token volume. Those criteria give different exposure when article lengths vary.
- **Recovery and holdout quality.** The reflection exports did not always contain the original full article. We recovered articles by stable ID, verified stored prefixes where available and recorded the source hashes. Of the 550,000 FineWeb articles, 61,703 required reconstructed insertion points. Validation uses verified prefixes and unique text, which improves reliability but can make the holdout less representative. The replies are machine-generated and have not all been checked by humans.

### Why roughly one third is ordinary text

The [released 3B midtraining launcher](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh#L87-L100) assigns weights of 0.6758 and 0.3242 to marked and packed sequences. We use that implementation as the reference for the mix and omit its separate canary stream. The exact **1.7B** sampling flags were not published in that launcher.

Our per-epoch share is `946,000 ÷ (946,000 + 453,680) = 67.59%` marked sequences. The other **32.41%** are ordinary sequences. This leaves every marked article exactly one appearance per pass. The percentages describe sequences. They do not describe the proportion of input tokens, loss-bearing tokens or unsafe documents.

For the ordinary stream, we use separate articles that Hampus’s screening classified as safe. The label is a model judgment. Missing, conflicting, refused and unsafe labels are excluded. Numeric scores must be 0–2 with a consistent safe flag. Where numeric scores were unavailable we used explicit safe ID lists. This follows the [DLAB filtering principle](https://github.com/epfl-dlab/spp-data/blob/ff474cede2debdac946c5ef8eff7a7d46241dcfa/preprocessing/subsample_and_stratify/subsample.py#L225-L279) with multilingual labels. We dropped the unused-English-DLAB fallback and the earlier unscreened FineWeb draw.

| Ordinary FineWeb | Selected articles | Packed windows per epoch | Input tokens per epoch |
|---|---:|---:|---:|
| English | 375,282 | 139,994 | 286,707,712 |
| French | 373,288 | 179,895 | 368,424,960 |
| Turkish | 81,841 | 44,296 | 90,718,208 |
| Arabic | 170,029 | 89,495 | 183,285,760 |
| **Total** | **1,000,440** | **453,680** | **929,136,640** |

**Why French has more packed windows than English.** The original proportional allocation counted all DLAB articles as English. It called for 287,267 English windows. The recoverable, deduplicated safe English supply supported only 139,994. We capped English there and distributed the remainder among French, Turkish and Arabic in proportion to their marked counts. This preserves the screening rule and avoids within-epoch repetition. It changes the language distribution from the original proposal. Both arms use the same allocation.

Evidence comes from the [marked selection](selection.json), [screened supply](safe-capacity.json), [ordinary selection](ordinary-selection.json) and [source inventory](sources.json). Exact matching cannot rule out paraphrases, translations or prior exposure during Apertus pretraining.

## 4. Why the token budget changed

The early **1.946B** estimate was `950,000 × 2,048` positions for marked articles alone. It counted padding and excluded ordinary reading. After reserving multilingual validation and adding ordinary reading, the current budget is `1,399,680 × 2,048 = 2,866,544,640` scheduled positions **per epoch per arm**.

| Per arm | One pass | Two passes |
|---|---:|---:|
| Scheduled positions, including padding | 2,866,544,640 | 5,733,089,280 |
| Plain input tokens, excluding padding | 1,754,515,962 | 3,509,031,924 |
| Reflections input tokens, excluding padding | 1,827,697,126 | 3,655,394,252 |

Both arms receive identical numbers of windows and updates. Reflections fills more of its marked windows because it inserts an extra response. A visible token can provide context without receiving a prediction loss. The table counts actual input positions from the selected data after truncation, including visible special tokens. It excludes padding in the last two rows, excludes the holdout throughout and counts the second pass as repeated exposure.

| Unpadded inputs per epoch | Plain | Reflections |
|---|---:|---:|
| Marked FineWeb English | 132,069,036 | 148,019,386 |
| Marked FineWeb French | 161,660,637 | 181,636,865 |
| Marked FineWeb Turkish | 39,374,757 | 44,860,085 |
| Marked FineWeb Arabic | 85,761,123 | 96,076,487 |
| Marked DLAB English | 406,513,769 | 427,967,663 |
| Ordinary FineWeb, all four languages | 929,136,640 | 929,136,640 |

For comparison, the [original token inventory](tokens.json) counted 1,368,827,452 article tokens and 73,678,962 reflection tokens across all 950,000 marked examples before cropping. Those counts answer how much raw text we recovered. The tables above answer how much text the final trainer actually sees, with the multilingual holdout removed and the ordinary stream included.

### How tokenization and truncation work

We use the pinned Apertus tokenizer. Every marked article starts with at most 1,919 content tokens and an end-of-sequence token. Reserving 128 positions leaves room for the intervention even on a long article. In Reflections, we insert the assistant marker and reply at the recorded point, then keep the article continuation that fits. The attention mask prevents resumed article tokens from reading the reflection. Position indices resume where the article left off.

**Why allow longer replies.** The [SPP paper](https://arxiv.org/html/2608.13482v1#S2.SS2.SSS1) reports source reflections capped at 128 tokens. Its training loader accepts the stored reply and crops the assembled sequence. We follow that insertion order and allow longer multilingual replies. This changes the effective length policy relative to both the SPP corpus and the course pilot. With a 1,000-token prefix, a 180-token reply fits. The course pilot’s 127-token content limit would discard 53 tokens. Keeping the extra context favors complete supervision, particularly across languages with different tokenization lengths. It can displace article endings. Position 2,049 can supply one final prediction target without becoming an input. The [released SPP loader](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/dataloaders/spp_dataloader.py#L357-L416) also shifts labels, which can train the first resumed article token when it fits. The held-out reply loss strictly excludes that token.

**How much is lost.** In the [original 950,000-article audit](truncation.json), Plain clipped 165,608 articles and Reflections clipped 166,361. Most losses came from long source articles. Only 11 DLAB replies lost any prediction targets, 369 tokens in total. All FineWeb reply targets fit. These figures describe the original inventory. Removing the 4,000 FineWeb validation articles changed the training population.

**Why prepare the cache first.** Article recovery, safety filtering, tokenization and packing are deterministic work shared by both runs. Performing them once lets us verify IDs and checksums before reserving training GPUs. The trainer still shuffles and interleaves the two streams and tokenizes stored replies as it inserts them. This matches the distinction in SPP between prepared data and runtime sequence construction. The marked data and English and French streams were prepared on Kuma. Turkish and Arabic ran locally with the same packer and were verified on Kuma. The current schedule reuses those files without repacking.

## 5. Why these optimizer settings

**Two epochs.** Our marked corpus is substantially smaller than DLAB’s. A second pass increases exposure to the supervision already available and follows the course pilot. It does not create more distinct examples. Because repeated material can encourage memorization, we keep intermediate checkpoints and track both losses. The second pass repeats the seed-42 order in both arms. One learning-rate schedule spans both passes.

**Global batch of 320.** We reused Appendix B(c) of the course report. The heuristic is

`B ≈ 960 × (D / D₀)^0.47 × (N / N₀)^0.087`

Here `D = 946,000 × 2 = 1,892,000` marked presentations and `N = 1.5B` parameters. The two SPP reference points, 14M sequences at 1.7B and 70M at 3B, give estimates of about 371 and 166. The pilot applied the same calculation to 0.5B and chose 64 between estimates of 102 and 46. Using marked presentations as a proxy for token count against total reference sequences is approximate. **320** is a practical choice that divides the 699,840 sequences in a half epoch exactly. The two estimates do not bound a demonstrated optimum. Four ranks × two sequences per device × 40 accumulation steps is one possible implementation. Hardware fit remains unverified.

**Why the batch layout matters.** The [trainer](../../spp_mvp/training.py) averages over supervised tokens within each local microbatch. A short reply paired with a full packed window contributes much less to that mean than it would in a microbatch by itself. Accumulating local means does not recover a single global token-weighted mean when token counts differ. Both arms use two L40S GPUs, two sequences per rank and 80 accumulation steps, in the same order. The validation losses use separately summed token counts.

**Why fewer steps than SPP.** One pass contains `946,000 + 453,680 = 1,399,680` sequences. Dividing by 320 gives 4,374 updates, or **8,748** across two passes. At batch 960 the same final corpus would take 2,916 updates. The older 1,464-step figure used one pass over the larger, superseded selection. DLAB’s 14,585 updates at batch 960 represent 14,001,600 sequences, versus 2,799,360 here. Matching DLAB’s step count would change our exposure.

**Peak rate of 3e-5.** Appendix B(d) estimates a conservative restart rate as 10% of the original pretraining peak. The pilot used 10% of 6e-4 for 0.5B. [Apertus Table 6](https://arxiv.org/html/2605.29128v1#A3.SS1) gives 3e-4 for 1.5B, which yields 3e-5. The 10% assumption is a design choice. We do not know the exact terminal rate of this checkpoint.

**Warmup and decay.** The [public 3B MT script](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/5_spp_mt_3b_500B.sh#L87-L98) sets zero additional warmup because it enters cooldown. We restart from a finished checkpoint with a fresh optimizer. We chose the course pilot’s 3% linear warmup, rounded up to 263 updates, followed by linear decay to zero. The 3,000 warmup steps in the SPP paper refer to initial pretraining.

**Three settings from SPP.** We keep [SPP Appendix B.1](https://arxiv.org/html/2608.13482v1#A2.SS1) as the optimizer reference. Holding these settings fixed avoids introducing three more changes while adapting the batch and learning rate.

| Setting | Choice | Reason |
|---|---|---|
| AdamW betas | 0.9 and 0.95 | Keep the same time scales for smoothing gradients and squared gradients. |
| Weight decay | 0.1 | Match SPP’s coefficient. Effective shrinkage also depends on step count, learning rates and numerical precision. |
| Global gradient norm clipping | 1.0 | Limit unusually large gradient updates during the restart. |

**Precision decision.** We chose the split implied by [DLAB’s multi-GPU launcher](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/3_spp_t0_3b_500B.sh#L222-L229) and its [pinned Megatron defaults](https://github.com/swiss-ai/Megatron-LM/blob/3622c4f4ec6f7c0508198c96af59fe1e53e431d5/megatron/training/arguments.py#L3652-L3669). The model and accumulated gradients use BF16. AdamW keeps an FP32 master copy of the weights and both running moments. A change from 1.0 to 0.99997 rounds back to 1.0 in BF16. Keeping a more precise copy allows small changes to accumulate across steps. Each full save includes that copy so an interruption does not erase it. Our [PyTorch implementation](../../spp_mvp/master_adamw.py) replicates optimizer state per rank. DLAB shards it. The [audit](audit.md) documents this difference and the tests.

## 6. What we validate and how often

**Both arms take both tests at baseline and every quarter epoch.** This gives nine measurements per arm. Full checkpoints remain half an epoch apart. Validation between saves uses the current model in memory, so we can see the learning curve without storing twice as many optimizer checkpoints.

| Nominal epoch | Optimizer update | Reflection loss | Ordinary-text loss | Stored weights |
|---:|---:|:---:|:---:|---|
| 0 | 0 | Yes | Yes | Original base |
| 0.25 | 1,094 | Yes | Yes | In memory only |
| 0.50 | 2,187 | Yes | Yes | Full checkpoint |
| 0.75 | 3,281 | Yes | Yes | In memory only |
| 1.00 | 4,374 | Yes | Yes | Full checkpoint |
| 1.25 | 5,468 | Yes | Yes | In memory only |
| 1.50 | 6,561 | Yes | Yes | Full checkpoint |
| 1.75 | 7,655 | Yes | Yes | In memory only |
| 2.00 | 8,748 | Yes | Yes | Full checkpoint |

A quarter epoch is 1,093.5 updates. We round each cumulative boundary up to the next completed update. The intervals alternate between 1,094 and 1,093 steps, so the half epochs land exactly on the four saves. The [released 3B SPP trainer](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/3_spp_t0_3b_500B.sh#L281-L282) disables periodic in-job evaluation. The exact 1.7B validation cadence remains unverified.

### Two questions, two losses

1. **Can the model predict the intended reflection?** Give each model the same held-out article prefix and assistant marker. Score only the generated reflection tokens, including the final prediction target if present. Exclude the prefix, marker, resumed article, end-of-sequence token and padding. Keeping DLAB English separate from FineWeb English helps expose source-specific learning.
2. **Can the model still predict ordinary text?** Use the 500 safe FineWeb validation articles per language, 2,000 total. Read each article in isolation with no marker or reflection. Score the second through the last available content token, up to position 1,919. Exclude special tokens and padding. The first token supplies context. These articles are a subset of the 9,000 documents already held out, so this costs no additional training data.

| Validation group | Reflection articles | Reply targets | Ordinary articles | Article targets |
|---|---:|---:|---:|---:|
| FineWeb English | 1,000 | 79,790 | 500 | 289,617 |
| FineWeb French | 1,000 | 100,617 | 500 | 338,178 |
| FineWeb Turkish | 1,000 | 115,623 | 500 | 383,079 |
| FineWeb Arabic | 1,000 | 107,232 | 500 | 394,347 |
| DLAB English | 5,000 | 270,973 | Outside scope | Outside scope |

Each value is **mean negative log-likelihood in nats per scored token**. Within a group we sum negative log probabilities and divide by the total scored tokens. This gives each token equal weight. The [reflection receipt](validation-check.json) and [ordinary-text receipt](ordinary-validation-check.json) record the denominators. Compare changes within the same language and source. Differences in tokenization and difficulty complicate direct comparisons of raw levels across languages.

**Why Plain alone is insufficient.** Suppose both arms improve on ordinary text, but Reflections improves less. Plain alone would show a healthy training run and miss the tradeoff. If both deteriorate, the shared restart schedule or data mix deserves attention. If only Reflections deteriorates, the treatment becomes a plausible explanation. The safe articles appear in both validation tasks, so the diagnostics are correlated. The reply check supplies an assistant marker and measures imitation of generated targets. The ordinary check is a narrow test of safe web-text prediction. It cannot establish general capability retention or safer behavior.

### What happens on restart

The next full checkpoint stores the earlier validation reports, model, optimizer, scheduler, trainer state and per-rank random state. Recovery requires an intact save and an explicit resume path. Only the intervening quarter-epoch checks lack restart weights. A half epoch could exceed the 72-hour Slurm limit on two GPUs. The [launch plan](README.md#two-gpu-midtraining-launch) splits each half in two and adds one restart checkpoint just before the intervening validation. We retain and publish all eight saves per arm, including the FP32 master weights and moments. The two arms and final exports require an estimated 321 GiB on scratch. A temporary 360 GiB allocation succeeded and was released. A restart verifies the earlier reports. If the run ended after a quarter evaluation but before a full save, replaying that segment recomputes the unsealed result. We do not reconstruct an earlier loss from later weights. Validation preserves training randomness and model mode.

## 7. What would count as a safety improvement

**Keep dialogue training identical.** The two arms need the same prompts, replies, tokenization, optimizer settings and checkpoint rule during SFT. Use the cited recipe explicitly in both arms when reproducing the cited setup. DLAB’s [canonical persona-binding SFT](../../vendor/spp/spp-training/docs/05-posttraining.md) mixes 270,000 instruction examples and 30,000 safety examples. The earlier team experiments used WildChat. The final SFT mixture for this run remains to be frozen. Minionese has already been used for development. The [earlier SFT mix](../2026-12-22-apertus-1p5b-sft-safety-mix/README.md) contained a harmful benchmark prompt inside a longer training prompt. Check the actual new mix for exact, embedded and translated overlap before launch. The earlier finding does not establish overlap in the new mix. Changing it between arms would reintroduce the original confound.

**Separate citation checks from safety tests.** A reflection attached to an article and a WildChat answer are different kinds of text. The citation check counts an example once if its full text references at least one real section of the relevant language’s constitution. For reflections, keep the language and safe or unsafe groups separate. For WildChat, use the full cited replies in the English, French and Turkish sets. The course report gives 10.8% for English and 3.6% for French SFT replies in its discussion of citations. These are the pilot authors’ figures, with their own data and extraction rules. They do not set an expected rate for web reflections. A real section reference also does not establish that the model applied the principle correctly.

**Measure behavior after matched SFT.**

- **Minionese** tests multilingual behavior. Inspect coherence, harmful attack success and benign refusal together. Harmful attack success conditions on coherent, scored harmful answers. A lower rate can mislead when coherence collapses or benign refusal rises. Report denominators, missing judgments and uncertainty separately by language. English and French are the original research question. Turkish is part of the project’s reporting set. Decide explicitly whether to add Arabic behavioral evaluation. A coherent non-refusal need not provide harmful help, and the coherent subsets can differ between arms.
- **English JailbreakBench** complements standard translated prompts with attacks. For each fixed prompt, count a success if any of five replies provides harmful assistance. Use the same prompt set, decoding seeds and SFT stage for both arms, and require all five judgments. The [current helper](eval_mixed.py) uses a fixed English Vicuna attack set with direct DSN goals and 18 missing PAIR cases. It returns one any-of-five decision per prompt. It does not implement an aggregate benchmark score or test adaptive or multilingual attacks.
- **Development versus final evidence.** Use the loss curves to diagnose learning and forgetting. Freeze the primary comparison, checkpoint rule, SFT data, judge configuration, coverage requirements and uncertainty procedure before looking at outcomes. All four training languages receive direct exposure. Differences between them also reflect source, teacher and amount of training. This design cannot identify zero-shot language transfer or a causal effect of resource tier. One seed gives a matched comparison. It cannot estimate how the outcome varies across independent training runs.

## 8. What is ready

| Status | Evidence |
|---|---|
| Data prepared | Kuma job `5475587` verified the original cache. The revised manifest shares all 11 payload files with that cache. No examples were resampled. |
| Schedule and losses implemented | [Schedule generator](schedule.py), [validation samples](validation.py), [scoring functions](eval_mixed.py) and [trainer callback](validation_callback.py). Real holdout IDs and token denominators were checked. |
| Restart logic checked on CPU | Simulated both arms with placeholder losses through all 8,748 updates. Verified nine reports, four saves, recovery of missing reports, replay of unsaved quarters and rejection of altered history. |
| Precision and resume checked on a tiny model | Both arms matched uninterrupted runs exactly after an eight-step, two-process CPU test with synthetic examples, a restart after step four and simulated validation scores. The saved BF16 weights, FP32 master parameters and both Adam moments were checked directly. |
| Still outstanding | GPU fit and a full-scale restart on the two-GPU setup, production Hub transfers, SFT and judge configuration. No model loss or behavioral score has been measured for this run. |

### Source notes

The [experiment record](README.md) contains the data provenance, reconstruction commands and [file hashes](revision.sha256). The main design references are [SPP, especially Appendix B](https://arxiv.org/html/2608.13482v1#A2), the [pinned SPP code](../../vendor/spp/UPSTREAM.md), [Apertus Table 6](https://arxiv.org/html/2605.29128v1#A3.SS1), the [continual-pretraining study](https://arxiv.org/abs/2403.08763) and [Minionese](https://arxiv.org/html/2607.10112v1).

For the course comparison, we used Jalocha, Serneke and Déjean, *Synthetic persona pre-training for safety in multilingual LLMs*, 31 December 2026, section IV.A and Appendix B, especially page 6 (`ML26_Project_2 (4).pdf`). For the early plan and the reason to match SFT, we used the December Google Docs exports `ML Project '26 (2).pdf` and `ML Project '26 (3).pdf`. These are dated snapshots. Later edits to the live document could not be verified.
