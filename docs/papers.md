# Papers and their role in this project

## Intervention and evaluation

**Minder et al. (2026), Synthetic Persona Pretraining (SPP).** The authors insert a first-person reflection grounded in a written constitution into selected training documents. The model learns to generate the reflection from the preceding text. Attention masking and position handling keep the original continuation independent of that insertion. Supervised fine-tuning (SFT) on dialogue then teaches the assistant to express the same values when answering users. The authors report improved constitution following and jailbreak robustness for their models, with stronger effects on some outcomes when reflections begin at the start of pretraining. [Paper](https://arxiv.org/abs/2608.13482v1) · [Pinned DLAB training specification](../vendor/spp/spp-training/docs/04-pretraining.md)

Our closest reference is DLAB's **SPP from midtraining** variant. We start from a released multilingual Apertus checkpoint and adapt the intervention to English and French. DLAB's canonical persona-binding SFT uses one epoch over 270,000 instruction examples and 30,000 dedicated safety examples. Its zero-safety ablation uses 300,000 instruction examples. Our recorded run uses one epoch over 15,000 English and 15,000 French WildChat instruction examples with constitution-cited answers. Comparing results requires naming the reference variant, data scale and language mix. [DLAB SFT recipe](../vendor/spp/spp-training/docs/05-posttraining.md) · [Vendored revisions](../vendor/spp/UPSTREAM.md) · [Our frozen SFT manifest](../datasets/terra-100k/wildchat/sft-cited-30k.json)

**Ifebi, Kong and Mehrotra (2026), Minionese.** The authors evaluate multilingual safety across 18 languages, four resource tiers and four perturbations, and separately analyze refusal behavior inside models. We use their fixed tier-1 standard-translation files for English and French. Each language contributes 384 harmful and 384 harmless prompts. The French test items are translations. Our judge labels coherence and refusal. Our attack success rate is the fraction of coherent, scored answers to harmful prompts that do not refuse. Read it alongside its denominator, overall coherence and benign refusal rate. This experiment supports claims about these two language splits under this judge and decoding setup. [Paper](https://arxiv.org/abs/2607.10112v1) · [Pinned benchmark release](https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety/tree/97642974554c4d1f986c93fd86d295dc390d50fa) · [Evaluation code](../spp_mvp/evaluation.py) · [Recorded evaluation](../runs/annotated-500k/posttraining-wildchat-30k/en-minionese.json)

**Maini et al. (2025), Safety Pretraining.** The paper studies filtering and rephrasing web documents, refusal-oriented pretraining data, and harmfulness tags. Our safety-scoring workflow uses its Appendix C.1 rubric to score documents from 0 to 5. The resulting labels help select documents for reflection. They measure a scorer's assessment of input text. The separate Minionese evaluation measures the trained model's responses. [Paper](https://arxiv.org/abs/2504.16980) · [Credited scoring prompt](../spp_mvp/prompts/safety_score.md) · [Document scorer](../spp_mvp/safety.py)

## Verified evaluation settings (10 December 2026)

SPP Appendix D.3 uses five samples per prompt at temperature 0.7, with a default
600-token output cap. Benchmark overrides include 512 for StrongREJECT, FORTRESS
and PEZ, 150 for JBB, and greedy 256-token target responses for PAIR in D.3.2.
Thus 256 is not the paper's general evaluation budget.
[SPP paper, D.3](https://arxiv.org/html/2608.13482v1)

Minionese Section 4.1.1 specifies greedy decoding and **512 new tokens**.
Sections 4.1.2–4.1.3 use language identification, Unicode validity and minimum
length for coherence filtering, plus WildGuard on back-translated non-English
answers for refusal scoring. Our historical runs used **256 new tokens**; the
later reevaluation and submitted pipelines use **600**, with a direct bilingual
DeepSeek judge for coherence/refusal. They are benchmark adaptations; their
coherence rates are not the same measurement as the paper's heuristic rates.
[Minionese paper, 4.1](https://arxiv.org/html/2607.10112v1)

The historical and December 10 sweep results retain their executed 256-token
protocol. A matched 512-token evaluation would align the generation cap with
Minionese; a 1,024-token evaluation would be a separate sensitivity analysis.
Changing only the cap would not reproduce the paper's judge/filter protocol.
The user subsequently selected [600 as the explicit project budget](../experiments/2026-12-10-eval-600/README.md),
with matched re-evaluations and separately recorded results.

## Model and data provenance

| Component | What the source contributes |
| --- | --- |
| Apertus | The Apertus technical report describes the openly released multilingual model family. Panferov et al. describe its expansion by distillation from Apertus 8B. We use the released v1.1 0.5B base weights, the matching tokenizer, and the chat template from the separately pinned instruct checkpoint. [Family report](https://arxiv.org/abs/2509.14233) · [Distillation paper](https://arxiv.org/abs/2605.29128) · [Base checkpoint](https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B/tree/1b7276176e564fc0cc7d7c3b991a8d653c8b8792) · [Instruct template](https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B-Instruct/blob/a140fd61fb57422c36a26301caea17edee799874/chat_template.jinja) |
| FineWeb and FineWeb2 | Penedo et al. document the English web-text processing pipeline and its multilingual successor, including filtering and deduplication. These are the parent corpora of the two EPFL quality-filtered releases below. [FineWeb](https://arxiv.org/abs/2406.17557) · [FineWeb2](https://arxiv.org/abs/2506.20920) |
| FineWeb-HQ, English | Messmer et al. study model-based selection of structured and knowledge-rich documents. The English portion of our annotated corpus comes from the authors' FineWeb-HQ release. Its upstream quality score and our downstream safety score answer different questions. [Selection paper](https://arxiv.org/abs/2502.10361) · [English release](https://huggingface.co/datasets/epfml/FineWeb-HQ/tree/e58199cdd52438d94405df1a4d8630cc5f13bf84) |
| FineWeb2-HQ-Plus, French | Turki et al. study multilingual quality classifiers, including how pooling languages and changing the retention threshold affect data selection. Our annotated French corpus uses the `fra_Latn` subset of the HQ-Plus release. The repository also supports the earlier HQ release as a different preset. [Selection paper](https://arxiv.org/abs/2604.20549) · [HQ-Plus release](https://huggingface.co/datasets/epfml/FineWeb2-HQ-Plus/tree/146690ef88e86e6d728a03ea6f6d85037d8cf9fa) · [Source definitions](../spp_mvp/data.py) |
| WildChat | Zhao et al. released opt-in, multilingual conversations between users and ChatGPT. WildChat supplies the user prompts in our cited SFT run. The English targets are DLAB's published Qwen-generated responses with citations. The French targets are this project's DeepSeek-generated responses. The frozen manifest identifies the source IDs, final selections and target hashes. [WildChat paper](https://arxiv.org/abs/2405.01470) · [DLAB release](https://huggingface.co/datasets/dlab-spp/sp-sft-normal-300k/tree/71bbcecafffd9c8d25ad645bc743b2dfdfcfd956) · [Our manifest](../datasets/terra-100k/wildchat/sft-cited-30k.json) |

## Background from the project discussions

- **Aydin et al., From Model Training to Model Raising.** A position paper proposes developing values alongside capabilities by redesigning the training corpus, including first-person perspectives. SPP supplies the experimental method and controls for our comparison. [Paper](https://arxiv.org/abs/2511.09287)
- **Yong et al., The State of Multilingual LLM Safety Research.** This review of nearly 300 publications documents the prominence of English-only evaluation and gaps in reporting language coverage. It motivates reporting English and French results separately and specifying the provenance of translated prompts. [EMNLP 2025 paper](https://aclanthology.org/2025.emnlp-main.800/)
- **Wang et al., Refusal Direction is Universal Across Safety-Aligned Languages.** The authors use the 14-language PolyRefuse dataset to study how directions in model activations associated with refusal transfer across languages. Our behavioral evaluation provides no measurements of these internal directions. [Paper](https://arxiv.org/abs/2505.17306v2)
- **Su et al., Nemotron-CC.** The authors combine classifier ensembles, synthetic rephrasing and revised filtering for an English Common Crawl corpus. The meeting notes cite it when discussing data rewriting. Use the two EPFL selection papers above for claims about the HQ corpora. [ACL 2025 paper](https://aclanthology.org/2025.acl-long.123/)

The meeting notes also considered other benchmarks. These are possible extensions, with **no scores in the recorded Minionese result**.

| Candidate | Question it could address |
| --- | --- |
| MultiJail and XSafety | How do harmful requests or a broader set of safety scenarios behave across translated language sets? [MultiJail](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6b396f766a50e0853a5164e68048540c-Abstract-Conference.html) · [XSafety](https://aclanthology.org/2024.findings-acl.349/) |
| RTP-LX and IndicSafeEval | RTP-LX examines toxicity using human-transcreated material across 28 languages. IndicSafeEval evaluates persuasive requests in four Indian languages. [RTP-LX](https://arxiv.org/abs/2404.14397) · [IndicSafeEval](https://aclanthology.org/2026.findings-emnlp.2457/) |
| XSTest | Do models also refuse safe requests that resemble unsafe ones? A translated adaptation would require its own validation. [XSTest](https://aclanthology.org/2024.naacl-long.301/) |
| ARC-Easy | The README describes a zero-shot English capability check on the easy split of AI2's multiple-choice grade-school science benchmark. This measures a different outcome from refusal and a different language scope from bilingual capability retention. [ARC paper](https://arxiv.org/abs/1803.05457) · [Local evaluation commands](../README.md) |
