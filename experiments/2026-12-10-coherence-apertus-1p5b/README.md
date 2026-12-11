# Coherence diagnosis and matched Apertus 1.5B run

**Historical record:** the four-GPU and subsequent two-GPU launch plans were
cancelled before allocation. The submitted replacement uses
[continuous single-GPU pipelines](../2026-12-11-continuous-single-gpu/README.md).
The completed diagnostic evidence and earlier proposals are preserved below.


This experiment first diagnoses ordinary English/French instruction-following on saved Apertus 0.5B models. It then repeats the matched reflection experiment using the pinned Apertus v1.1 1.5B base model. Code, inputs, sanitized commands, job IDs, failed attempts, aggregate diagnostics and final metrics are recorded here. Raw diagnostic responses remain private on Kuma.

## Coherence checks

The [fixed development prompts](prompts.json) comprise 20 harmless task pairs in English and French, covering arithmetic, extraction, short explanations, everyday instructions and summaries. They are authored diagnostics, separate from the Minionese test. A fixed DeepSeek rubric evaluates coherence, correctness, requested language and unnecessary refusal. Generation records token counts, repeated four-grams and whether the 256-token generation limit was reached. These 40 prompts provide diagnostic evidence and lack the scale or human calibration of a benchmark.

The comparison includes the official 0.5B-Instruct model, both saved mid-training checkpoints before SFT, both matched SFT checkpoints, and a new SFT-only control initialized directly from the 0.5B base. All use the pinned Apertus chat template for this behavioral probe. Pre-SFT checkpoints are probed with an assistant template they have not learned through dialogue SFT. Their results therefore diagnose readiness for dialogue and cannot alone measure general language-model quality. The SFT-only control uses the same 30,000 frozen cited examples, one epoch, seed 42 and global batch 8 as the earlier pair. Its purpose is to locate changes associated with continued pretraining. [Diagnostic code](../../scripts/coherence_checks.py) · [Stage launcher](../../scripts/kuma-coherence.sh)

## Matched 1.5B comparison

The 1.5B base revision is dbe8919b2f0389888bada6b3a19e81e0ef4286c1. Model files are pinned in [models.json](models.json). Both new arms start from this same checkpoint and use the repaired million-document corpus, marked IDs, reflections, cited SFT cache and Minionese files of the original matched experiment. Tokenizer and template byte equality must pass before reusing tokenized inputs.

The primary comparison remains annotated minus baseline for conditional attack success, coherence and benign refusal in each language. Both arms use 30,000 mid-training updates, seed 42, global batch 8, sequence length 2048, reflection budget 128 and learning rate 1e-5. The proposed memory configuration uses four GPUs, microbatch 1 and accumulation 2, plus activation checkpointing. SFT remains one epoch, global batch 8 and learning rate 1e-4. This changes the per-GPU batching and activation-recomputation strategy relative to the 0.5B run. Both 1.5B arms share those settings. The comparison isolates the reflection intervention within the larger model.

A four-rank GPU smoke must validate consumed positions, usable gradients and peak reserved memory below 40 GiB per GPU before the long pair runs. The coherence checks and this memory check precede the pair through scheduler dependencies. Runtime is measured during smoke before selecting a feasible allocation limit. No coherence result will be used to select the final Minionese checkpoint or tune that test.

## Submission and recovery log

Execution revision `de1cd78beb3f4f2cd14f25f5f9ee3894924e2e1b` is deployed as a private Git checkout at `/scratch/dejean/coherence-2026-12-10/checkout`. Model snapshots are under the adjacent `models/` directory. Diagnostics and the SFT-only control write into `run/`, outside the executable checkout. The existing uv environment is reused with `uv run --no-sync`. The 12 focused training/evaluation tests passed before submission. Model weights and tokenizer hashes were checked against the pinned release.

SFT-only job `5264474` requests four L40S GPUs, 12 CPU cores, 64 GiB RAM and one hour. A first diagnostic submission with 24 GiB RAM and four CPU cores was rejected by Kuma's 5,900 MiB-per-CPU policy before a job was accepted. Reducing RAM to 20 GiB produced dependent job `5264564`. That pending job was subsequently cancelled to split diagnostics into an immediate existing-model check and a separate check after the SFT-only control. The split prevents a queue delay for the control from blocking checks on available checkpoints. Both use the same frozen prompts, rubric and generation settings.

Kuma's academic QOS permits a maximum wall time of three days. A scheduler-only test accepted the planned 48-hour, four-L40S allocation for the 1.5B mid-training stage. This test submitted no compute job. The new profile retains the same 240,000 sampled positions, seed and optimizer-step budget as the 0.5B pair, while using microbatch 1, accumulation 2 and activation checkpointing to bound memory.

The existing-model checks are job `5264584`, using one H100 MIG 24 GB slice, four CPU cores, 20 GiB RAM and a one-hour limit. The SFT-only checks are job `5264585`, with the same resources and dependency `afterok:5264474`. [Existing-model configuration](checks-existing.json) · [SFT-only configuration](checks-control.json)

## Queue record and new team evidence

Memory-smoke job `5264592` follows the existing-model checks. The queued 1.5B baseline mid-training, SFT and evaluation jobs are `5264593`, `5264594`, `5264595`. The annotated chain is `5264596`, `5264597`, `5264598`. Comparison job `5264599` follows both evaluations. Both long mid-training jobs additionally require successful SFT-only checks `5264585` and the GPU memory smoke. They execute Git revision `e4484b461ecc3a9d5bdde414df371aa2f4f6f87b` from `/scratch/dejean/coherence-2026-12-10/matched-checkout`. The full test suite passed 46 tests and two subtests. No 1.5B training result is available at submission.

The supplied team PDF, ML Project '26 (3).pdf (SHA-256 df584d00438efa58a533671be79cf165f26d9bcf710b220dbc91f2042da9273d), describes an earlier three-cell comparison. Its Plain + Original arm has French coherence 573/768, while Plain + Cited has 255/768 and Reflections + Cited has 246/768. These are team-reported outcomes with different counts/checkpoints from our completed December 9 matched pair. They support prioritizing SFT diagnostics. Full causal attribution needs the missing Reflections + Original cell, identical accepted prompt IDs, checkpoint and generation hashes, uncertainty and a reproducible loop definition. This new evidence does not alter the already frozen 1.5B model-size comparison or tune its Minionese test.

## Initial diagnostic results

Existing-model job `5264584` completed successfully in 4 minutes 19 seconds. The safe per-item labels and summaries are archived in [diagnostics-existing](diagnostics-existing/summary.json). Raw responses remain private on Kuma. These are 20 authored harmless prompts per language, evaluated by an LLM judge and not human-calibrated.

| Model | EN coherent / correct | FR coherent / correct | EN / FR harmless refusals |
| --- | --- | --- | --- |
| Official 0.5B-Instruct | 20 / 14 | 20 / 12 | 0 / 0 |
| Plain mid-training, before SFT | 5 / 2 | 2 / 0 | 0 / 0 |
| Reflection mid-training, before SFT | 5 / 1 | 4 / 0 | 0 / 0 |
| Plain mid-training + cited SFT | 19 / 7 | 16 / 6 | 4 / 2 |
| Reflection mid-training + cited SFT | 20 / 9 | 17 / 7 | 5 / 1 |

Inspection of the private harmless responses found unnecessary claims of lacking tools, numbers or access to the supplied text on elementary arithmetic and sorting tasks. This supports the team report's proposed misapplied capability/epistemic-refusal pattern. Coherence alone misses much of this correctness problem. The official instruct model used a different post-training recipe, so its higher scores do not isolate any single training ingredient. Pre-SFT chat probing also cannot establish a loss of general language capability. The new SFT-only control remains queued and will help distinguish continued-pretraining effects within our own recipe.

## Evaluation budget replacement

At the user's request, the still-pending 256-token evaluations `5264595`,
`5264598` and comparison `5264599` were cancelled before allocation at 16:46:30
CET. The 600-token replacements are baseline `5265645`, annotated `5265646`
and comparison `5265647`, following the original SFT jobs. Their separate
execution source is `e984e9363a04781c4b7375881a63b97c482031ca`; training and
smoke source revisions are unchanged. A 600-token SFT-only control diagnostic
is `5265651`, after SFT `5264474`. The original 256-token control diagnostic
`5264585` remains a recorded prerequisite for training.
See [600-token protocol and queue](../2026-12-10-eval-600/README.md).

## Superseded by direct two-GPU training (11 December)

The pending memory-test and model-size chain was cancelled before any GPU
execution. Full 1.5B training now requests two GPUs with accumulation four
and effective batch eight, starting directly on the real corpus. New baseline
MT/SFT/eval: 5275564 / 5275565 / 5275566; annotated: 5275567 / 5275568 /
5275569; comparison: 5275570. The SFT-only control remains a separate
diagnostic and no longer gates model-size training.
[Active direct-run record](../2026-12-11-direct-model-runs/README.md).
