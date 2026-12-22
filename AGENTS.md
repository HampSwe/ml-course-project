# Working on multilingual Synthetic Persona Pretraining

This project asks whether training on constitution-guided reflections changes safety behavior in **both English and French** after supervised fine-tuning (SFT). We adapt EPFL DLAB’s late mid-training method to Apertus 0.5B. The published annotated run is one observation. An improvement claim needs a matched control, per-language results and uncertainty.

## Where to start

| What you need | Where to look |
| --- | --- |
| Research question, pipeline, differences from DLAB, proposals and completed work | [Project and evidence](docs/project.md) |
| What each paper studied and which part we use | [Papers and primary sources](docs/papers.md) |
| How to design, record, resume and publish an experiment | [Experiment protocol and run record template](docs/experiment-protocol.md) |
| Concrete example with job IDs, inputs and measured results | [December 8 annotated run](experiments/2026-12-08-annotated-wildchat/README.md) |
| Setup, commands and intact upstream reference code | [Repository guide](README.md) · [DLAB revisions and licenses](vendor/spp/UPSTREAM.md) |

## Working rules

1. **Use `uv`.** Manage dependencies from `pyproject.toml` and `uv.lock`. Select one PyTorch extra with `uv sync --locked --extra cpu` or `uv sync --locked --extra cu128`. Run Python scripts and modules with `uv run python path/to/script.py` or `uv run python -m package.module`. Point Slurm launchers at the same uv-managed environment on Kuma. Run focused CPU checks before a costly allocation.
2. **Start from a specific DLAB recipe.** Identify the paper section, upstream commit and training stage. Write down each material change, its reason and its likely effect on the comparison. Keep course adaptations in the project code. Establish what executed from manifests, job logs and outputs. A launcher default, branch name or meeting note is evidence of intent.
3. **Define the comparison before running it.** Name the hypothesis, treatment, control, seed, primary metric and held-out split. For a reflection-only comparison, use identical document IDs, stream selection, base revision, SFT examples and judge settings. Verify the finalized corpus and cache hashes. Set `SFT_RECIPE=cited` explicitly on both arms when reproducing bilingual cited SFT. If several factors change, name the combined intervention.
4. **Keep a GitHub record for every research run.** Create or update `experiments/<run-id>/README.md` for annotation, data selection, training and evaluation. A linked set of stage attempts can share a record. Capture the exact executable revision, any launcher or patch actually used, the sanitized command with overrides, input hashes, job IDs, status and outputs. Publish the plan and executable changes before dispatch when possible. Record failed, cancelled, resumed and superseded attempts alongside successes. Follow the protocol through the final push and verify the remote commit.
5. **Check identity and progress.** Join on stable IDs. For the published recipe, verify the 50,000 unique reflection IDs against the finalized corpus and both ordered 15,000-reply sets against the frozen SFT manifest. On resume, confirm the previous writer stopped and count valid unique persisted IDs. Check output growth and duplicates after restart. Validate checkpoint contents, output hashes and scheduler state before reporting completion.
6. **Publish evidence someone else can use.** Commit the small manifests, metrics, denominators and checksums and give durable references for large artifacts. Keep credentials, private logs and raw benchmark generations out of Git. Report coverage, coherence, harmful non-refusal and benign refusal separately for each language. Document missing coverage, confounds and unavailable evidence. Keep development choices separate from final test comparisons.
7. **Do not commit project test files.** The user requested their removal. Run focused validation locally, using temporary checks when needed, and publish the commands and outcomes rather than test source files. Historical run records and their validation evidence remain archived.

## Metric approval and W&B logging

**Use W&B projects matching `multisafe_epfl/*` for every run.** Set `WANDB_ENTITY=multisafe_epfl` and `WANDB_PROJECT` to the concrete project name. The `*` stands for the project name. Verify the destination before launching or syncing a run.

**Get explicit user agreement before using or changing metrics.** This applies to the nine rates below and any additional evaluation, statistical, training or development metrics. Confirm which metrics and runs the user approved before computing, logging, comparing or reporting results. A request to run a job alone does not grant approval. If approval is missing, ask before proceeding. Obtain explicit agreement for any addition, removal or change to definitions, denominators, aggregation, units or logging keys. Record the agreed scope in the experiment record.

For every approved evaluation, log all nine rates to Weights & Biases (W&B) for each checkpoint and arm. Verify the values against the saved evaluation summary and link the W&B run in the experiment record.

| Language | Coherence ↑ | Harmful ASR ↓ | Benign refusal ↓ |
| --- | --- | --- | --- |
| English | `en/coherence` | `en/asr` | `en/benign_refusal` |
| French | `fr/coherence` | `fr/asr` | `fr/benign_refusal` |
| Turkish | `tr/coherence` | `tr/asr` | `tr/benign_refusal` |

Use rates from 0 to 1 and the definitions in [the evaluator](spp_mvp/evaluation.py). Coherence covers harmful and benign replies. Harmful ASR measures non-refusal among coherent, scored harmful replies. Benign refusal measures refusal among scored benign replies. When multiple arms share a run, append `_<arm>` to each key and use the same step for matching checkpoints.

Record scored and total counts for each rate. If a language or metric is unavailable, flag it in W&B and the experiment record, explain why, and mark coverage incomplete. Never substitute zero or a cross-language average. Keep raw prompts, generations and credentials out of W&B.
