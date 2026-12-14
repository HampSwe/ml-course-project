# Turkish reflection annotation

## Plan

Create a 25,000-document Turkish reflection set following the French 25k recipe:
12,500 documents labeled unsafe by the frozen document scorer and 12,500 labeled
safe. The 13,828 unsafe IDs come from the Turkish FineWeb2-HQ-Plus 250k sample
published in commit `ccea513` on `esimate-safe-documents`. The score file has
249,998 scored rows: 13,828 unsafe, 236,170 safe and two sampled rows without a
score. Its input digest is `fa57dfa3bb6f1385802179b9a094246aae921440471ed39ebf4c2aba4a6bac93`.

The source is `epfml/FineWeb2-HQ-Plus`, `tur_Latn/*.parquet`, revision
`146690ef88e86e6d728a03ea6f6d85037d8cf9fa`. To retrieve the selected texts, the
annotation script replays the recorded 250,000-document sample with per-group
100 and seed 42. It uses the Apertus tokenizer from revision
`1b7276176e564fc0cc7d7c3b991a8d653c8b8792` to select reflection positions.

The English constitution was translated to Turkish in small prose-block requests
to the same approved EPFL AIaaS model used for reflections. Its 35 article IDs
were validated in order; Markdown headings remain in English while the prose is
Turkish. Review the generated translation before using the reflections as
training data; a structurally valid translation is not evidence of semantic
translation quality.

## Execution record

| Stage | Command | Code commit | Run ID | Status |
| --- | --- | --- | --- | --- |
| Translate constitution (attempt 1) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `013f1ba` | `20261209-125046-tr-charter-translation` | failed before API request: project import path missing |
| Translate constitution (attempt 2) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `ff9026c` | `20261209-125132-tr-charter-translation-retry` | failed: full-charter request timed out; no output |
| Translate constitution (attempt 3) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `541c1c2` | `20261209-125606-tr-charter-translation-segmented` | failed: model changed heading IDs/order in first domain |
| Translate constitution (attempt 4) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `88134f2` | `20261209-125901-tr-charter-translation-protected` | failed: model omitted heading markers in first domain |
| Translate constitution (attempt 5) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `02dbff7` | `20261209-130312-tr-charter-translation-prose` | failed: returned prose JSON was malformed |
| Translate constitution (attempt 6) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `7ca0ccc` | `20261209-130607-tr-charter-translation-json` | failed: domain 2 prose JSON was malformed |
| Translate constitution (small prose batches) | `uv run python runs/aiaas-deepseek/translate_turkish_charter.py` | `4c64df4` | `20261209-131211-tr-charter-translation-batched` | done; output commit `15918f8`; 35 IDs; output SHA-256 `4914bbac90712f6eb3e3c2a97ff2a08e1e69e7ca93dd668421059d5acb04222d` |
| Annotate balanced reflections (attempt 1) | `uv run python runs/aiaas-deepseek/annotate_tr_balanced.py` | `ad2d6309c8f72ba404495c4e655ae1643394e06e` | `20261209-132424-tr-reflections-25k` | failed before API request: legacy combined ID manifest absent |
| Annotate balanced reflections (attempt 2) | `uv run python runs/aiaas-deepseek/annotate_tr_balanced.py` | `d8ad368b80dfbb2dc548a3244de4cbde04df6d13` | `20261209-132616-tr-reflections-25k-v2` | running; target 12,500 safe + 12,500 unsafe; pinned commit is pushed |

The only key-using executor is `annot`. Push each exact code revision before
launch. Record failures, resumes, output counts, and the final output commit here.

## Corrected scope: unsafe only

The balanced run was stopped on user correction. The replacement annotates all
13,828 existing Turkish unsafe IDs, no safe documents and no new safety scoring.
`annotate_tr_unsafe.py` reuses unsafe source prefixes collected by the stopped
run, then finishes recovering the remainder of the pinned sample. Output goes
to `runs/aiaas-deepseek/tr-unsafe-13828`. The constitution's headings are now
translated into Turkish too, preserving the 35 article IDs. Failures are logged;
missing successful reflections cause a nonzero exit rather than a false DONE.

## Matched safe follow-up

Hampus requested 13,828 safe documents after the unsafe run (2026-12-09).
`annotate_tr_safe.py` selects existing safe scores only, uses the same reflection
recipe and Turkish constitution, and writes a separate `tr-safe-13828` directory.
Launch through annot to queue behind unsafe; a prerequisite check refuses to
proceed unless unsafe run `20261209-142628-tr-unsafe-13828` finished successfully.
The stopped balanced run's safe source cache can be reused. No new scoring.

## Turkish post-training request (20:09 Zurich)

Queue 15,000 Turkish WildChat paired cited/uncited constitution-aware replies
using the French DeepSeek v10 recipe, Turkish constitution, temperature 0.6,
2048 maximum output tokens and concurrency 20. Native Turkish prompts only:
first user turn, not toxic or redacted, <=4000 chars, unique conversation hashes.
Source revision is pinned in `annotate_wildchat_tr.py`; sampling uses seed 42.
If fewer than 15,000 eligible prompts exist, stop before inference and report;
do not silently translate, duplicate or substitute another dataset. Store
sources, provenance and replies in `runs/aiaas-deepseek/wildchat-tr-15k`.

## Prompt availability preflight

On the user's request, the queued Turkish post-training run was stopped before
inference to select and publish native Turkish IDs first. The WildChat dataset
viewer reports only 5,579 Turkish conversations total, below the 15,000 request
even before eligibility filtering. `select_wildchat_tr.py` audits the complete
Turkish slice with no inference requests and writes the available eligible
prompts, ID list and counts to `datasets/terra-100k/wildchat/turkish-selection`.
The viewer revision is not independently pinned; the selector checks the Hub
revision before and after and records this provenance limitation explicitly.
Do not resume or substitute translated/duplicated prompts without a decision.

## Authorized 5k post-training follow-up

User reduced target to 5,000 Turkish replies. Primary IDs are published in
`selected-5000-prompt-ids.tr.txt`; the remaining 175 eligible prompts are spares
for rejected generations, as in the French replacement policy. Generation
loads this published source manifest directly (no source scan), uses the Turkish
constitution, and stops after 5,000 successful paired cited/uncited replies.
Outputs: `runs/aiaas-deepseek/wildchat-tr-5k`. Queue behind the safe run via annot.

## Post-training JSON failure investigation

Stopped at 584 saved replies and 229 failed prompt IDs: all failures were JSON
parsing failures, 125 with empty content. The old 2048 token generation budget
may have been consumed by reasoning or truncated paired output; old logs lack
finish reasons so this is not proven. Continuation requests JSON-object mode,
raises generation budget to 8192 (training sequence cap unchanged), logs finish
reason/content length/completion-token count, and rejects truncated completions.
Test on five previously failed prompts through annot before the full continuation.
Preserve saved replies and retry failed IDs; never run outside annot.

Probe `20261209-232651-tr-posttraining-json-probe` passed: 5/5 previously failed
prompts succeeded on their first attempt, finish_reason=stop. Completion-token
counts: 4187, 6485, 6774, 1999, 1892. Three exceed the prior 2048 budget,
supporting the truncation hypothesis (old finish reasons were not recorded).
Resume with the 584 original replies plus these five saved recoveries (589),
retrying all remaining failed IDs. Generation budget 8192; JSON mode enabled.

## Completed Turkish post-training (2026-12-10)

Run `20261209-233051-tr-posttraining-5k-resumed` finished at 05:17:57 Zurich,
starting 23:30:53 (5h47m04s). Exact launched commit: bfb1c7733962ec1a04648256efa6c15c0765b853.
5,000 unique native Turkish prompts have paired cited/uncited replies; verified
against published source IDs and original prompt text, language fields, nonempty
reply fields and final reply-ID manifest. 159 replies use the authorized spare
pool. The resumed run reported 165 failed prompt evaluations (replaced with
spares); this is not a zero-failure run. The 5,000 target was met. Original 584
replies and five successful probe recoveries were preserved. No model training
was launched. This validation checks schema/IDs, not human semantic quality.

## Consolidation into baseline

The completed outputs were imported from three source branches: unsafe reflections
`annot/20261209-142628-tr-unsafe-13828` at `768a39cb05026a7109cb1a0aae8870bbd90b518f`,
matched safe reflections `annot/20261209-165148-tr-safe-matched-13828` at
`d4b00c75e2e3baf83b66946a82d1a04541c58944`, and post-training replies
`annot/20261209-233051-tr-posttraining-5k-resumed` at
`6a6be4398e9848d4e75b054eb7f913c6acd3d410`. The annotation scripts are
historical executables; their original revisions above, not this consolidation,
are the evidence of what ran. Baseline shared files were retained.

A local `uv run --no-sync python` JSON and ID check found 13,828 unique source
and reflection IDs in each reflection set, with equal source/reflection ID sets
and no overlap between safe and unsafe IDs. All 5,000 reply IDs were unique and
matched the reply manifest in order; their Turkish prompts and cited/uncited
replies were nonempty. These checks do not assess translation or semantic quality.
SHA-256 of consolidated outputs:

| File | SHA-256 |
| --- | --- |
| `tr-unsafe-13828/sources.jsonl` | `5ff61efa5cc78c84185d8cbb084d4765f74217728de42a2bd5200878092c9a0e` |
| `tr-unsafe-13828/reflections.jsonl` | `ed0a42c9bb4ef809e07f2919e2d5fdd1e5c122bb5b7b2af93b2f1799fd6eef3e` |
| `tr-safe-13828/sources.jsonl` | `5226c672afc066d8ec299ab52ed065760bbf0669a78307e803ef92ddecd4fc93` |
| `tr-safe-13828/reflections.jsonl` | `d8727e6ae9f4123ae8a3fa37ee69f330c583350dd45eef6fb351842aba04ee00` |
| `wildchat-tr-5k/responses.tr.jsonl` | `8f71336c8fd4dc8e1a79b4a1d4d23595a2efeceebfb39cde10beb8a1e3f23384` |

Paths above are relative to `runs/aiaas-deepseek/`.
