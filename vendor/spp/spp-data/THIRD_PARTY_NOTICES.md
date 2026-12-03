# Third-party notices

Material in this repository that originates elsewhere, and the obligations that
travel with it.

## The corpus — Open Data Commons Attribution License (ODC-BY 1.0)

Everything this pipeline produces derives from
[`allenai/dolma3_mix-6T`](https://huggingface.co/datasets/allenai/dolma3_mix-6T),
which is licensed **ODC-BY 1.0**. The attribution notice must travel with any
further derivative, including any corpus you rebuild with this code:

> Contains information from `allenai/dolma3_mix-6T`, made available under the
> Open Data Commons Attribution License (ODC-BY 1.0).

Cite Olmo 3 ([arXiv:2512.13961](https://arxiv.org/abs/2512.13961)) and observe
AI2's [Responsible Use Guidelines](https://allenai.org/responsible-use).
Upstream frames this data as intended for research and educational use; that
framing carries over here.

The four published artifacts (`docs/01-overview.md`) are released under ODC-BY
1.0 for the same reason.

## Safety classifier — Maini et al., *Safety Pretraining*

`preprocessing/annotation/` scores every document with
[`locuslab/safety-classifier_gte-large-en-v1.5`](https://huggingface.co/locuslab/safety-classifier_gte-large-en-v1.5),
the SafeLM classifier from Maini et al., *Safety Pretraining*
([arXiv:2504.16980](https://arxiv.org/abs/2504.16980)). The model is downloaded
at run time and is not redistributed here.

## Recontextualization templates — Maini et al., *Safety Pretraining*

`pipeline/rephrasing_safelm/prompts/rephrasing_safelm_v1.md` reproduces the
seven style templates from Appendix C.2 of the same paper, verbatim, so that the
recontextualization baseline is comparable. Reproduced for research comparison;
the templates remain the authors'.

Note that this run produces no result in the SPP paper — see
`docs/04-reflections.md`. The paper's SafeLM comparison uses the released
external checkpoints.

## Canary document generation — `safety-research/believe-it-or-not`

`preprocessing/canaries/generate_canary_docs.py` implements the synthetic
document-generation ("SDF") procedure from
[`safety-research/believe-it-or-not`](https://github.com/safety-research/believe-it-or-not),
the code for *Believe It or Not: How Deeply Do LLMs Believe Implanted Facts?*,
and reads four prompt files from that repository at run time. The
`universe_context` / `key_facts` / `is_true` schema in
`preprocessing/canaries/universe_contexts/*.jsonl` is theirs.

That repository is **not vendored here**. Clone it into
`preprocessing/canaries/believe-it-or-not/` to run the generator; the rest of
`preprocessing/canaries/` works without it.

It is distributed under the MIT License:

```
MIT License

Copyright (c) 2025 Safety Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Post-training prompt sources

`pipeline/sft/single_turn/data.py` samples prompts from
[`allenai/WildChat-1M`](https://huggingface.co/datasets/allenai/WildChat-1M),
[`allenai/wildguardmix`](https://huggingface.co/datasets/allenai/wildguardmix),
[`allenai/wildjailbreak`](https://huggingface.co/datasets/allenai/wildjailbreak)
and
[`declare-lab/HarmfulQA`](https://huggingface.co/datasets/declare-lab/HarmfulQA).
Two of the AI2 sets are gated and carry the AI2 ImpACT license; check each
dataset's terms before redistributing anything derived from them. No prompt text
from these sources is stored in this repository.

## Tokenizer

`preprocessing/tokenization/` and `pipeline/tokenizer.py` use the
[`HuggingFaceTB/SmolLM2-1.7B-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct)
tokenizer, downloaded at run time. Only the tokenizer is used; no SmolLM2
weights are involved in this repository.
