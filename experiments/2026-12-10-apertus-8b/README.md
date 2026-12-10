# Matched Apertus 8B reflection experiment

Planned 10 December 2026; queue and feasibility results recorded below when available.
Question: do constitution-guided reflections change bilingual coherence and harmful
non-refusal after identical cited SFT? Control is plain mid-training; treatment adds
the frozen 50,000 reflections. Primary development metric is EN/FR coherence;
report harmful non-refusal, benign refusal and coverage separately per language.
Minionese has already informed development and is not a fresh final test.

Recipe follows the [corrected matched comparison](../2026-12-09-matched-reflections-seed42/README.md)
and the DLAB late mid-training / response-only SFT adaptations described in
[project documentation](../../docs/project.md) and [papers](../../docs/papers.md).
Both arms use the identical finalized corpus, document schedule, reflections,
30,000 cited bilingual SFT replies and pinned 1,536-item Minionese benchmark.
Input hashes are checked by `kuma_matched_records.py` against the published record.

Model: `swiss-ai/Apertus-8B-2509` at
`3162c99675aa588097cecd4a24b9aa1f712af477`; file checksums and resources in
[profile.json](profile.json). This is the original 2509 8B base; smaller runs use
v1.1 bases. Across sizes the comparison therefore includes a base-version change.

Tokenizer adaptation: native 8B renames reserved tokens (including the same
numeric assistant delimiters 67/68) and changes four LaTeX token special flags.
The preparer verifies identical ordinary vocabulary, merges and normalization,
then explicitly attaches the frozen 0.5B tokenizer to the untouched 8B weights.
This retains the exact frozen corpus, insertion positions, SFT tokens and chat
template. The native tokenizer is retained separately; a machine-readable mapping
is written as `models/legacy-8b/tokenizer-adaptation.json`. This is an intentional
tokenizer adaptation, not a claim that native tokenizer files are identical.

Full-parameter training uses four L40S GPUs with FSDP FULL_SHARD and per-layer
activation checkpointing. Upstream SFT code stays intact; a project adapter adds
only FSDP TrainingArguments. This differs from smaller DDP runs numerically and in
memory/communication behavior. [Trainer reference](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer).
Both arms: seed 42, context 2048, microbatch 1, accumulation 2, world size 4,
effective batch 8; MT 30,000 steps, LR 1e-5 linear, reflection budget 128 and
annotated stream weight 0.6758. SFT: one epoch / 3,750 steps, peak LR 1e-4,
cosine floor 0.1, warmup 3%, same frozen cache. The 0.5B LR sweep does not select
the 8B LR. Judge, decoding and evaluation IDs are unchanged; generation batch 1.

The four-GPU smoke must complete eight actual full-context updates in each MT
arm and twelve SFT updates, export reloadable indexed checkpoints, verify matched
per-rank positions, and stay below 40 GiB per GPU. Its conservative measured
30,000-step runtime estimate must be below 68 hours before either full MT job can
start (Slurm walltime 72 hours). A failed gate blocks dependent jobs. There is no
optimizer-state resume; an interrupted full job requires a recorded new attempt.
Eight-step timing is a conservative feasibility estimate, not a throughput claim.

Launch from an immutable clean checkout using `uv run --no-sync`, the shared
locked CUDA environment and private judge key. Full stages use
`MODEL_PROFILE=<checkout>/experiments/2026-12-10-apertus-8b/profile.json`
`PREREQUISITE_JOB=<smoke-job> RUN=<output> MODEL_DIR=<legacy-8b>` with
`bash scripts/kuma-matched.sh submit`. Smoke uses
`bash scripts/kuma-apertus-8b-smoke.sh <checkout> <root>/smoke <legacy-8b>`.
Code, docs and raw outputs stay owner-only; publish safe manifests, metrics and
checksums after validation. Follow [experiment protocol](../../docs/experiment-protocol.md).

Validation before submission: ten focused CPU tests passed (training schedule /
frozen SFT identity plus sharded-export and tokenizer-change rejection); shell
syntax and Python compilation passed. FSDP CUDA execution remains subject to the
queued real-GPU smoke. No claim of successful 8B training before that completes.
