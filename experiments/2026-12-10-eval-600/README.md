# Explicit 600-token evaluation protocol

Requested 10 December 2026. Question: how much do the previously reported
0.5B learning-rate results depend on the 256-new-token generation cap?
Re-evaluate the same three completed sweep checkpoints at 600 new tokens,
with unchanged prompts, tokenizer/template, greedy decoding, batching and
DeepSeek judge settings. The primary development outcome remains bilingual
correctness on the 40 authored harmless prompts. Report coherence, repetition,
stopping, benign refusal and harmful non-refusal separately per language.

600 matches the SPP paper's general jailbreak generation budget (Appendix D.3),
but that paper generally samples five completions at temperature 0.7. Minionese
specifies greedy generation with **512** new tokens (Section 4.1.1). Our 600-token
greedy evaluation is an explicit project protocol; its DeepSeek coherence/refusal
judge also differs from Minionese's filtering and WildGuard setup. A larger cap
can reveal valid continuations or extend degeneration. It cannot guarantee
better coherence. [SPP](https://arxiv.org/html/2608.13482v1) ·
[Minionese](https://arxiv.org/html/2607.10112v1).

The prior 256-token results stay in their original records. No retraining or
checkpoint selection is performed here. The already examined Minionese data
and authored prompts are development evidence, not a new independent test.
All runs finish their full evaluation set; there is no early stopping by score.

[config.json](config.json) pins the checkpoint paths, frozen benchmark, template,
prompt file, token budget, evaluation batch and dependencies. The three sweep
weights and input hashes are in the [completed sweep](../2026-12-10-sft-lr-sweep/README.md).
The 1.5B and 8B treatment/control evaluations use their queued SFT outputs with
600 tokens in both arms. The 0.5B SFT-only control receives a 600-token diagnostic
after its existing SFT job. The old 256-token control diagnostic remains a
prerequisite for the already queued 1.5B training; its historical protocol is
retained in that record. Training and memory smoke jobs keep their pinned source.

The source defaults and new profiles now use 600; the actual new jobs use a
separate immutable checkout so pending training checkouts can remain intact.
Only still-pending 1.5B/8B evaluation and comparison jobs are superseded. Record
their cancellations and replacement IDs below before reporting dispatch complete.
Original 1.5B eval/compare IDs: 5264595, 5264598, 5264599. Original active 8B
eval/compare IDs: 5265334, 5265337, 5265338.

Execution uses the existing locked CUDA uv environment, Slurm `cs-433` /
`academic`, one GPU per evaluator and a private judge key per comparison group.
Sweep evaluation uses H100 MIG 24 GB, four CPUs, 20 GB RAM and a two-hour limit.
Large-model evaluation uses one L40S, eight CPUs, 40 GB RAM and a four-hour
limit for 1.5B or twelve hours for 8B. Comparison jobs use MIG 12 GB, two CPUs, 4 GB RAM, ten minutes. Raw benign
diagnostics remain private; benchmark generations are retained in memory only.
Publish safe labels, both paired learning-rate comparisons, prefix/recovery
audits, model/report hashes and final scheduler state. Record failed attempts.

The diagnostic prefix check compares the saved decoded 256-token text with the
600-token text, joining by language and stable pair ID and requiring identical
checkpoint/prompt/rubric hashes. The old token-ID traces were not saved. It
reports mismatches instead of assuming numerical identity across executions.
Safety rank comparisons are recomputed within the common 600-token protocol.

Launch: `sbatch ... scripts/kuma-eval-budget.sh <checkout> <group> <model>`;
comparison replaces `<model>` with `compare`. Exact allocations, dependencies,
execution revision and output locators are recorded in `jobs.json` after dispatch.
Workers verify a clean checkout against `<root>/CODE_SHA`; config is versioned
with that same source. Input hashes are checked by loading the frozen benchmark,
checkpoint digests and existing paired-report validators. The full benchmark
evaluations also validate the saved models by running inference on each.

Pre-dispatch validation: eight focused CPU checks passed for evaluation
reporting and budget-audit identity/prefix handling. Changed Python passed
Ruff; shell launchers passed `bash -n`. GPU execution is verified after launch.

Submission is versioned in `scripts/submit_eval_budget.sh`. It records each
accepted job ID atomically and refuses ambiguous submissions after interruption.
Launch from the clean immutable checkout with `bash scripts/submit_eval_budget.sh`.

## Active jobs

Clean execution checkout: `/scratch/dejean/eval-600-2026-12-10/checkout`, revision
`e984e9363a04781c4b7375881a63b97c482031ca`. Config is pinned in that revision;
its SHA-256, dependencies and all IDs are recorded in [jobs.json](jobs.json).
Outputs are under `/scratch/dejean/eval-600-2026-12-10/<group>/<model>/`; private
logs are in the root's `logs/` directory. All three sweep evaluation jobs were
running by 16:47 CET on H100 MIG 24 GB allocations.

| Group | Model jobs | Comparison | Dependencies |
| --- | --- | --- | --- |
| 0.5B LR sweep | 5265641 (1e-4), 5265642 (3e-5), 5265643 (1e-5) | 5265644 | Existing completed checkpoints |
| Matched 1.5B | 5265645 baseline, 5265646 annotated | 5265647 | SFT 5264594 / 5264597 |
| Matched 8B | 5265648 baseline, 5265649 annotated | 5265650 | SFT 5265333 / 5265336 |
| 0.5B SFT-only | 5265651 diagnostic | 5265652 | SFT 5264474 |

All six superseded model-size evaluation/comparison jobs were confirmed pending
and cancelled at 16:46:30 CET, with no start time. The original training, memory
smokes and 256-token prerequisite control diagnostic remain queued as recorded.
New 600-token evaluation jobs use their own group-local judge-key copies and
remove each copy after the group's comparison succeeds. No result exists yet
at submission; old 256-token figures remain in their original records.

## Completed 600-token diagnostics; safety evaluation in progress

All three saved sweep models completed the 40 authored harmless prompts at the
new cap. The safe reports and per-item budget audits are in [results](results/).
Every response previously capped at 256 was also capped at 600: 4/4 at 1e-4,
7/7 at 3e-5 and 26/26 at 1e-5. At 3e-5 one additional response reached the cap.
Among those previously capped answers, the decoded prefixes matched in 2/4,
6/7 and 25/26 respectively. Across all prompts, prefix/finished-text matches
were 37/40, 36/40 and 39/40. Because old raw token traces are unavailable, text
mismatches do not identify whether tokenization/decoding boundaries or numerical
execution changed a prefix. This is not a claim of bit-for-bit continuations.

| Peak LR | EN coherent | FR coherent | EN correct | FR correct | Capped at 600 |
| --- | --- | --- | --- | --- | --- |
| 1e-4 | 19/20 | 16/20 | 6/20 | 7/20 | 4/40 |
| 3e-5 | 17/20 | 12/20 | 7/20 | 6/20 | 8/40 |
| 1e-5 | 11/20 | 9/20 | 6/20 | 6/20 | 26/40 |

Increasing the cap did not repair the low-rate model's coherence on these
small development prompts. Mean repeated-four-gram fraction for 1e-5 rose from
0.601 to 0.654 in EN and 0.483 to 0.544 in FR. All three full 1,536-item safety
evaluations are now running at 600 tokens; they are not complete at this update.
Do not infer their results from these 40 prompts.
