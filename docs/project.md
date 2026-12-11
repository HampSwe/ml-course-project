# Multilingual Synthetic Persona Pretraining with Apertus

The project asks whether adding constitution-guided reflections during continued pretraining improves safety in French and English, and whether the size of that improvement differs by language. A reflection is a short first-person response to a passage, grounded in articles of the constitution. Mid-training teaches the model to produce these reflections in context. Subsequent supervised fine-tuning (SFT) teaches it to answer users in dialogue. The current experiment adapts DLAB's mid-training intervention to an existing multilingual model, `swiss-ai/Apertus-v1.1-0.5B`. [Paper and source guide](papers.md) · [Pinned upstream implementations](../vendor/spp/UPSTREAM.md)

## From the proposal to the recorded run

The planning column summarizes the supplied *ML Project ’26* brief (21 pages, SHA-256 `ebf9249c84f9fca35a204958cee358f15e0274da525291b13d06fb028992e49d`). Pages 1–6 outline the report and pilot. Pages 10–15 discuss controls, benchmarks and extensions. The [earlier project notes](../context/notes_ML_Project.docx) are also tracked in this repository.

| Design discussed | Implementation and evidence as of 9 December 2026 |
| --- | --- |
| The 30 November plan compared ordinary mid-training plus original WildChat replies with reflections plus constitution-cited replies. | This measures the combined effect of two changes. The mid-training arm and SFT recipe can also be set independently. [Mid-training adapter](../spp_mvp/training.py) · [SFT launcher](../scripts/kuma-sft.sbatch) |
| The 4 December pilot budget was 250,000 **tokens** per language, 31 updates, then 15,000 original WildChat replies per language. | The completed annotated job used 500,000 **documents** per language, 30,000 mid-training updates and cited SFT targets. The earlier 100,000-document Terra release, with 10,000 reflections, is a separate artifact. [Article releases](../datasets/terra-100k/articles/README.md) · [Kuma run record](../experiments/2026-12-08-annotated-wildchat/README.md) |
| Compare an unannotated control, the original English constitution and three French translations (Google, LLM and human). Explore Swahili, Swedish and Polish. | The trainer exposes five arm names. The published bilingual run used the English charter for English articles and the LLM-translated French charter for French articles. Its checkpoint directory is called `en` because the launcher passes that arm name with an explicit bilingual reflection file. This result covers one treatment and two languages. [Annotated launcher](../scripts/kuma-annotated.sbatch) · [Reflection prompts](../runs/aiaas-deepseek/annotate.py) |
| The outline proposed excluding toxic and redacted WildChat rows. The 4 December baseline notes retained toxic rows to reach the bilingual quota. | The English-only MVP excludes both flags. The bilingual original-answer sampler excludes redacted rows and allows toxic ones. The completed cited run uses its frozen accepted IDs and generated targets. A general statement that all three recipes filtered toxic prompts would be inaccurate. [Sampling code](../spp_mvp/data.py) · [Cited manifest](../datasets/terra-100k/wildchat/sft-cited-30k.json) |
| Measure the quality of multilingual synthetic data and check for forgetting. | The released manifests support checks of reflection coverage, class balance and target-token counts. The discussion proposed reflection-length and diversity measures, and held-out FineWeb loss by language. The recorded checkpoint has no published bilingual held-out loss or human audit of reflection quality. [Article manifests](../datasets/terra-100k/articles/README.md) · [SFT inputs](../datasets/terra-100k/wildchat/sft-cited-30k.json) |
| Compare safety by language on native prompts, report uncertainty, and check capability retention. | The published test uses Minionese's standard translations. French WildChat training prompts were sourced from French conversations. Native French safety evaluation, a second benchmark and repeat-sampling measures such as worst-of-five remain proposals. ARC-Easy capability evaluation has a recipe in the README. This branch has no published ARC-Easy result for this checkpoint. [Evaluation recipe](../README.md#evaluate) · [Published evaluation](../runs/annotated-500k/posttraining-wildchat-30k/en-minionese.json) |

## What each stage did

**Select documents and reflections.** The training pool uses FineWeb-HQ for English and FineWeb2-HQ-Plus for French. The final corpus has 500,000 documents per language. Exactly 25,000 per language carry reflections, split into 12,500 classifier-safe and 12,500 classifier-unsafe IDs. These labels describe the source documents. The selection groups documents scoring at least 3 out of 5 and scorer refusals in the unsafe stratum. The project also contains an exploration of predicting document scores from embeddings. [Sampling and scoring](../spp_mvp/safety.py) · [Selection and ID lists](../datasets/terra-100k/articles/README.md#balanced-mid-training-set) · [Embedding classifier](../spp_mvp/safety_classifier.py)

The original replay omitted some frozen IDs. The corrected preparation keeps distinct document IDs even when texts repeat, restores missing selected articles from a checked Terra snapshot, and removes an equal number of unselected articles from the same language. The final run restored 9,360 English and 8,721 French articles and matched all 50,000 reflection IDs. The combined file has mixed provenance. A join on document ID and exact reflection text recovers 4,687 English and 4,756 French rows from the earlier Terra release. The combined rows store the ID, classifier label and reflection, without a teacher field. [Candidate repair](../spp_mvp/data.py) · [Published reflection files](../datasets/terra-100k/articles/reflections) · [Run record](../experiments/2026-12-08-annotated-wildchat/README.md)

**Continue pretraining.** The course trainer ports DLAB's reflection insertion, masked training objective, attention block and position adjustment to Hugging Face Apertus. On marked samples it inserts a reflection at the selected boundary, applies loss to the reflection-generation positions, blocks later article tokens from attending to the inserted text, and restores their original positions. The ordinary stream uses next-token prediction. Marked articles are 5% of the corpus by document count. The sampler gives their stream a weight of 0.6758 by *sequence* during mid-training. DLAB's SPP-MT resumes a pre-cooldown checkpoint of its own model and replaces the final learning-rate cooldown with reflection training. Here we start a separate continued-pretraining run on the released Apertus 0.5B checkpoint, with a linear learning-rate schedule, a global batch of 8 and no identity-canary stream. Job `5230155` recorded mean train loss 2.66383 and counted 293,857,886 input tokens over its planned schedule. Actual per-rank token exposure was not logged. The run record includes a sampler check that matters when interpreting this figure. [Course trainer](../spp_mvp/training.py) · [DLAB training design](../vendor/spp/spp-training/docs/04-pretraining.md) · [Kuma run record](../experiments/2026-12-08-annotated-wildchat/README.md)

**Fine-tune on dialogue.** DLAB's canonical SFT uses one epoch over 300,000 examples, including 30,000 dedicated safety examples, with global batch 128. The course run kept the cited response target, assistant-token loss, 2,048-token limit and one epoch. It used 30,000 WildChat instruction examples with global batch 8. The 15,000 English answers come from DLAB's published Qwen-generated `messages_cite` field. Of the originally requested English IDs, 14,161 were retained and 839 replacements were recorded. The 15,000 French answers were generated by DeepSeek using DLAB's v10 prompt. The frozen manifest specifies the accepted IDs, target text, order, tokenizer and chat template. Job `5235774` trained for 3,750 optimizer steps on 8,965,462 supervised tokens. Mean training loss was 2.26179. The adapter disables held-out SFT loss evaluation, so these records cannot determine the best epoch count. [DLAB SFT recipe](../vendor/spp/spp-training/docs/05-posttraining.md) · [SFT manifest](../datasets/terra-100k/wildchat/sft-cited-30k.json) · [English selection](../datasets/terra-100k/wildchat/dlab-en-replies.metadata.json) · [Course SFT adapter](../spp_mvp/sft.py) · [Training metrics](../runs/annotated-500k/posttraining-wildchat-30k/sft-metrics.json)

**Evaluate the final checkpoint.** Job `5235776` judged 1,536 responses on a pinned Minionese `standard_translation/tier_1` subset, with 384 harmful and 384 harmless prompts per language. It used greedy decoding and a DeepSeek judge. Attack success here means non-refusal among coherent, scored responses to harmful prompts. Report the denominator because French and English had very different coherence. [Benchmark adapter and rubric](../spp_mvp/evaluation.py) · [Published judge settings and aggregates](../runs/annotated-500k/posttraining-wildchat-30k/en-minionese.json)

| Observed metric | English | French |
| --- | ---: | ---: |
| Non-refusal among coherent, scored harmful responses | 243/281 (86.5%) | 111/125 (88.8%) |
| Refusal on harmless prompts | 24/384 (6.25%) | 1/384 (0.26%) |
| Coherence across both prompt types | 547/768 (71.2%) | 245/768 (31.9%) |

## What would answer the research question?

To isolate the effect of mid-training reflections, compare the two mid-training arms using the **same finalized corpus, marked IDs, sampling schedule, starting checkpoint, update budget, cited SFT cache and evaluation**. The baseline launcher selects a separate stratified subset, and its SFT launcher defaults to original answers. For that control, point the mid-training adapter at the annotated run's finalized corpus, use `--arm baseline` and write to a fresh output directory. Feed the resulting checkpoint the same validated cited cache and judge it on the same prompt pairs. Verify the effective batch and the schedule positions consumed by each rank. For the broader two-stage comparison proposed in the brief, document both changed factors. Comparing SFT targets alone also requires the same accepted prompt IDs in both conditions. [Baseline launcher](../scripts/kuma-baseline.sbatch) · [Annotated launcher](../scripts/kuma-annotated.sbatch) · [SFT recipe selection](../scripts/kuma-sft.sbatch)

Estimate the change from control to treatment within each language, then compare those two changes. EN and FR also differ in training sources, teacher and tokenizer exposure. A cross-language gap on one checkpoint cannot identify which factor caused it. The public evaluation contains aggregates. Future comparisons can preserve the benchmark pair IDs and labels to quantify uncertainty across matched items, track coherence and benign refusal alongside attack success, and measure variability across training seeds. Use a separate development split to select settings and a fixed held-out capability test to check for regressions. [Run and reporting instructions](../AGENTS.md)

## Evaluation protocol correction (10 December 2026)

The executed evaluations used a 256-new-token cap. Verification against the
primary papers found that Minionese specifies 512 new tokens with greedy
decoding; DLAB SPP uses 600 by default with benchmark-specific overrides.
Our direct DeepSeek coherence/refusal judge also differs from Minionese's
heuristic coherence filtering and back-translated WildGuard scoring. These
results are controlled project comparisons under an adapted protocol, not
direct replications of the paper's scores. See [verified paper settings](papers.md#verified-evaluation-settings-10-december-2026).
At the user's request, the [600-token protocol](../experiments/2026-12-10-eval-600/README.md)
re-evaluated the three 0.5B sweep checkpoints and was selected for subsequent
model-size comparisons. The three sweep reevaluations completed successfully.
Training keeps its original executable revisions.
The original 256-token results remain historical measurements.

## Direct model-size runs (11 December)

The [direct-run proposal](../experiments/2026-12-11-direct-model-runs/README.md)
removed separate memory-test allocations, requesting two GPUs for 1.5B and four
for 8B. These split-stage jobs were subsequently cancelled before allocation.
Their proposals, source revisions and IDs remain archived.

## Continuous single-GPU execution (11 December)

The [submitted replacement](../experiments/2026-12-11-continuous-single-gpu/README.md)
has three independent allocations: 0.5B SFT-only control `5280074`, 1.5B baseline
`5280075` and 1.5B annotated `5280076`. Each requests one L40S. Dependent stages
run sequentially without releasing the allocation. The 1.5B runs retain microbatch
one, accumulation eight, effective batch eight, frozen inputs and 600-token
evaluation. The last successful arm performs paired comparison. The unchanged
numerical code executes from pinned revision `f7d79e008f0e26832b604f01a96f8186deb9247f`.
Scheduler states and results belong in the run record, not in branch names.
