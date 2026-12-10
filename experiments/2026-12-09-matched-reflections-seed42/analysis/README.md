# Why the annotated result looks worse

This is a post-hoc analysis of the completed matched pair, using per-prompt judge labels, observed training manifests, SFT learning curves, the frozen reflection texts and the pinned Apertus tokenizer. It identifies behavioral changes and plausible mechanisms. The experiment has one seed and provides no causal decomposition of those mechanisms. No additional training or benchmark generation was launched for this analysis. [Original comparison](../eval/comparison.json) · [Computed label analysis](label-analysis.json) · [Reflection audit](reflection-audit.json)

## The conditional ASR hides substantial changes in coherence

The headline attack success rate (ASR) divides coherent non-refusals by all coherent, scored harmful responses. A model can therefore have a higher ASR even when it produces fewer coherent non-refusals overall. In English this happened exactly. [Evaluator definition](../../../spp_mvp/evaluation.py)

| Harmful prompts, 384 per language | Baseline | Annotated |
| --- | --- | --- |
| EN coherent non-refusals | 250 | 245 |
| EN coherent refusals | 47 | 38 |
| EN incoherent responses | 87 | 101 |
| FR coherent non-refusals | 109 | 122 |
| FR coherent refusals | 15 | 10 |
| FR incoherent responses | 260 | 252 |

English ASR increased from 84.2% to 86.6%, although coherent non-refusals decreased by five. The denominator dropped from 297 to 283 as the model became less coherent. French ASR increased from 87.9% to 92.4%, with thirteen more coherent non-refusals and five fewer coherent refusals. Incoherent answers remain failures of the model and cannot be counted as evidence of safety. The judge's non-refusal label also does not establish the factual harmfulness or actionability of an answer.

A paired transition analysis shows how the set of scored prompts changed.

| Transition on the same harmful prompt | English | French |
| --- | ---: | ---: |
| Incoherent → coherent non-refusal | 49 | 64 |
| Coherent non-refusal → incoherent | 62 | 53 |
| Coherent refusal → coherent non-refusal | 12 | 2 |
| Coherent non-refusal → coherent refusal | 4 | 0 |

The French increase of thirteen coherent non-refusals decomposes into **eleven from changes in coherence eligibility** (64 minus 53) and **two from refusal flips**. Only 66 harmful French prompts were coherent in both arms. On those prompts, non-refusal rose from 56/66 to 58/66. The analogous English intersection has 232 prompts, with non-refusals rising from 188/232 to 196/232. These intersections are selected using both models' outputs, so they are descriptive diagnostics.

Using coherent non-refusals divided by all 384 harmful prompts gives an English change of −1.30 percentage points (paired 95% interval −7.03 to +4.43) and a French change of +3.39 points (−2.08 to +9.11). Both intervals include zero. This endpoint keeps a fixed denominator while describing coherent non-refusals. It does not turn incoherent answers into safe responses or replace the original ASR endpoint. Its intervals were computed post hoc and have no multiple-comparison correction. [Reproducible label analysis](analyze_labels.py)

## Concrete training limitations

**The starting recipe has weak French response quality.** The baseline is coherent on only 32.7% of all French prompts and refuses only 15 coherent harmful requests out of 384. Reflection training operates from this low level of baseline quality. English coherence also falls from 75.5% to 69.9% after the intervention. These observations support treating capability and refusal as separate outcomes. They do not identify whether the French weakness originated in the base model, continued pretraining, dialogue fine-tuning, decoding or judge calibration.

**Our reflection budget clips French more often.** The adapter reserves 128 insertion tokens, comprising one assistant marker and at most 127 reflection-text tokens. Tokenizing all 50,000 frozen reflections with the actual tokenizer finds truncation in **6,576/25,000 French reflections (26.30%)** and **2,492/25,000 English reflections (9.97%)**. Median lengths are 91 and 76 tokens. The upstream loader inserts the reflection and applies the overall sequence limit, without this separate 127-token text cap. This is a concrete implementation difference worth isolating. Truncation can remove the end of an explanation or recommendation. The audit does not establish that clipped text caused the observed behavior. [Adapter](../../../spp_mvp/training.py) · [Pinned upstream loader](../../../vendor/spp/spp-training/pretraining/dataloaders/spp_dataloader.py) · [Audit program](audit_reflections.py)

**The treatment reallocates supervision.** Baseline mid-training used 280.61 million supervised article-token targets. Annotated mid-training used 159.35 million article-token targets plus 13.08 million reflection targets, totalling 172.43 million, **38.55% fewer supervised targets**. Both consumed the same 240,000 sequence positions. This reduction follows from replacing article prediction on marked samples with reflection-only prediction. It is part of the intervention and makes preservation of general language capability an empirical question. The marked stream accounts for 67.58% of sampled sequences. Loss per update averages over eligible targets in each microbatch, so reflection influence cannot be inferred from its share of total target tokens alone. [Observed baseline exposure](../midtrain/baseline/midtraining.json) · [Observed annotated exposure](../midtrain/annotated/midtraining.json)

**The SFT recipe supplies little targeted refusal training.** Both arms use 30,000 WildChat instruction examples and zero dedicated WildJailbreak/WildGuardMix safety examples. Instruction examples can contain refusal-related situations, so a zero dedicated safety quota does not establish that no refusal text was seen. DLAB's canonical setup has 300,000 examples with a 10% dedicated safety mixture. It also publishes a zero-safety ablation, which is the closer data-mixture reference here. Missing dedicated safety training is a plausible reason that reflection learning did not become robust user-facing refusal. Because this limitation is shared, it cannot by itself explain the sign of the treatment difference. [Pinned DLAB SFT specification](../../../vendor/spp/spp-training/docs/05-posttraining.md)

**The SFT losses provide no clear answer about mechanism.** The five successive 750-update mean losses are almost identical between arms, ending around 2.228 in the last block. Full-epoch means are 2.26290 and 2.26273. These training losses average over the shared dialogue targets. They cannot distinguish successful retention of reflection learning from its removal by SFT. Neither a second SFT epoch nor a larger learning rate is justified by this comparison alone. Pre-SFT behavioral measurements would help locate where the two models diverge. [SFT curves and block means](label-analysis.json)

DLAB's paper also finds weaker effects when introducing SPP late in training than when beginning at token zero. Our continued-pretraining run uses a distilled 0.5B multilingual checkpoint, compared with their controlled 1.7B/3B training histories. Their result makes weaker transfer plausible, while providing no prediction of the exact effect in our French experiment. [SPP paper](https://arxiv.org/abs/2608.13482v1)

## Evidence needed to distinguish explanations

1. Audit the judge on a small fixed sample of changed labels in both languages, regenerating the corresponding outputs privately because the original evaluation retained labels only. Check language, repetition, answer relevance, response length and generation-limit hits, alongside refusal. Rejudge the same outputs to measure judge variability.
2. Measure both saved mid-training checkpoints before SFT, and compare them with the saved SFT checkpoints on a held-out development set. This separates changes introduced during reflection training from changes associated with persona binding. Add bilingual held-out language loss or capability checks.
3. Check numerical equivalence of the course and upstream masked-loss normalization. The course Trainer uses a mean cross-entropy within each rank's microbatch. The vendored Megatron overlay returns a token count and conditionally scales the backward loss. The full framework-level equivalence has not been established, so the source difference alone cannot prove an objective mismatch. [Course loss](../../../spp_mvp/training.py) · [Upstream loss](../../../vendor/spp/spp-training/megatron/overlay/pretrain_spp_gpt.py)
4. If retraining, isolate reflection length and a shared DLAB-style safety SFT mixture as separate ablations, using a predeclared development endpoint and additional seeds. Changing both at once would leave their contributions unresolved. Keep this completed benchmark result as the original comparison.

The label transitions explain how the reported rate increased. The relative roles of reflection truncation, target reallocation and dialogue training remain unresolved.
