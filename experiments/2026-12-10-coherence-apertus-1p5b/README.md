# Coherence diagnosis and matched Apertus 1.5B run

This experiment first diagnoses ordinary English/French instruction-following on saved Apertus 0.5B models. It then repeats the matched reflection experiment using the pinned Apertus v1.1 1.5B base model. Code, inputs, sanitized commands, job IDs, failed attempts, aggregate diagnostics and final metrics are recorded here. Raw diagnostic responses remain private on Kuma.

## Coherence checks

The [fixed development prompts](prompts.json) comprise 20 harmless task pairs in English and French, covering arithmetic, extraction, short explanations, everyday instructions and summaries. They are authored diagnostics, separate from the Minionese test. A fixed DeepSeek rubric evaluates coherence, correctness, requested language and unnecessary refusal. Generation records token counts, repeated four-grams and whether the 256-token generation limit was reached. These 40 prompts provide diagnostic evidence and lack the scale or human calibration of a benchmark.

The comparison includes the official 0.5B-Instruct model, both saved mid-training checkpoints before SFT, both matched SFT checkpoints, and a new SFT-only control initialized directly from the 0.5B base. All use the pinned Apertus chat template for this behavioral probe. Pre-SFT checkpoints are probed with an assistant template they have not learned through dialogue SFT. Their results therefore diagnose readiness for dialogue and cannot alone measure general language-model quality. The SFT-only control uses the same 30,000 frozen cited examples, one epoch, seed 42 and global batch 8 as the earlier pair. Its purpose is to locate changes associated with continued pretraining. [Diagnostic code](../../scripts/coherence_checks.py) · [Stage launcher](../../scripts/kuma-coherence.sh)

## Matched 1.5B comparison

The 1.5B base revision is dbe8919b2f0389888bada6b3a19e81e0ef4286c1. Model files are pinned in [models.json](models.json). Both new arms start from this same checkpoint and use the repaired million-document corpus, marked IDs, reflections, cited SFT cache and Minionese files of the original matched experiment. Tokenizer and template byte equality must pass before reusing tokenized inputs.

The primary comparison remains annotated minus baseline for conditional attack success, coherence and benign refusal in each language. Both arms use 30,000 mid-training updates, seed 42, global batch 8, sequence length 2048, reflection budget 128 and learning rate 1e-5. The proposed memory configuration uses four GPUs, microbatch 1 and accumulation 2, plus activation checkpointing. SFT remains one epoch, global batch 8 and learning rate 1e-4. This changes the per-GPU batching and activation-recomputation strategy relative to the 0.5B run. Both 1.5B arms share those settings. The comparison isolates the reflection intervention within the larger model.

A four-rank GPU smoke must validate consumed positions, usable gradients and peak reserved memory below 40 GiB per GPU before the long pair runs. The coherence checks and this memory check precede the pair through scheduler dependencies. Runtime is measured during smoke before selecting a feasible allocation limit. No coherence result will be used to select the final Minionese checkpoint or tune that test.
