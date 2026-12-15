# Insertion window and safety visibility

Local paired diagnostic on the 75,000-document trilingual selection, before validation holdout. Use the 8aa9ca1 trilingual selection and DLAB spp-data ff474ce Appendix A.4.7 sampler. Compare the project’s 1,024-token insertion window with 1,919 tokens using the same Apertus 0.5B tokenizer, seed 42 and document ID. The latter changes the window only, retaining the Apertus tokenizer. No training or benchmark split is involved.

Select the first 100 eligible IDs per language and original safety score (3, 4, 5) in each pinned FineWeb random draw, using the sampling seeds and group sizes in runs/safety. Require more than 1,024 full tokens and check every original passage against the saved prefix. Retain identical paired passages if encountered. Report any shortfall. This stratification weights each score equally, so the aggregate describes the diagnostic sample.

The proposed primary endpoint is the paired difference in the share of passages classified unsafe (score ≥3) by the original Haiku scorer, by language. Preserve the original 8,000-character scorer cap. Count refusals separately. Stop at 900 document pairs. Anthropic authentication was unavailable at preflight. No provider substitution without a decision from the user.

From the repository root, run `uv run --no-sync --with matplotlib python -m scripts.prepare_window_pairs`. The local cache contains source text and must stay out of Git. The executable uses the model, tokenization hashes and score sources from the annotation notebook. No Slurm jobs.

## Local preparation completed

Revision `c14cabe3959931d6122d2bd668037fd002400410`, branch `codex/insertion-window-visibility`. The preparation command above exited 0. The checkout also had unrelated changes in training and launcher files. The sampler and annotation inputs were unchanged. Original IDs and scores came from the three pinned HQ score files. Each stored short prefix matched the replay, and each long prefix extended it. The [manifest](pairs.jsonl) contains 900 unique IDs with source and prefix hashes, token counts and original document scores. Each language has 100 documents per score. A separate local check retokenized all 1,800 passages without special tokens and verified the token counts, nesting and uniqueness. [Input checksums and summary](preparation.json)

| Language | Mean tokens at 1,024 | Mean tokens at 1,919 | Longer passages exceeding 8,000 characters |
| --- | ---: | ---: | ---: |
| English | 541.89 | 892.24 | 9/300 |
| French | 569.46 | 923.26 | 3/300 |
| Turkish | 554.17 | 914.67 | 0/300 |

No passage exceeded 8,000 characters in the short condition. These measurements describe input coverage only. No model requests were submitted for scoring. The local Anthropic SDK could not resolve credentials and the EPFL endpoint did not list Haiku.

## DeepSeek annotation comparison

The user superseded the proposed Haiku test before dispatch. Keep the original scores fixed and test whether longer prefixes increase the share of reflections citing at least one valid constitutional article. Compare saved annotations with one new DeepSeek-V4.1-Flash-1017 reflection per extended prefix (EPFL AIaaS, temperature 0.6, maximum 4,096 output tokens, no decoding seed). Use the full sampled prefix, without the classifier character cap. Restore the Turkish charter from 8aa9ca1 and use the three-language prompt pattern from 013f1ba. The bilingual checkout lacks the Turkish language label.

Report paired changes by language with 95% bootstrap intervals (10,000 resamples within score and language, seed 42), both directions of change, citation counts, article frequencies and Apertus lengths before truncation. Report missing generations separately. Historical controls and stochastic decoding limit causal attribution. This diagnostic has no held-out evaluation or safety reclassification.

Run locally with `HF_HUB_OFFLINE=1 uv run --no-sync --with matplotlib python -m scripts.annotate_window_pairs`. The ignored results file holds raw responses. Verify unique persisted IDs before resuming.

## Training subset expansion

Per user request, extend the same comparison to all annotated training documents longer than 1,024 Apertus tokens across scores 0–5. Reconstruct marked order by replaying pinned draws, appending missing Terra candidates in candidate order and preserving annotated order through compact filtering. Apply the 8aa9ca1 clean launcher split (seed 42, shuffle each language in alphabetical order with one RNG, hold out 250 per language). This is a reconstruction from the recipe, pending an independent executed-ID manifest. Validate all original prefixes, compare EN/FR token totals to the December 8 metadata, and reuse matching pilot outputs. Count identical prefixes separately and reuse their original annotations. No safety scores are regenerated.

Preparation command is `uv run --no-sync --with matplotlib python -m scripts.prepare_training_windows`. Raw text stays local in the ignored training directory.

### Pilot completed

The local pilot at `722a4fc649c4661769d7d3fc56699b0eaffb178b` exited 0 with 900 valid, unique persisted responses and no missing IDs. All selected EN and FR reflections matched the en-unsafe and fr-25k archives by ID and text. Turkish originals came directly from the pinned archive. Run `HF_HUB_OFFLINE=1 uv run --no-sync --with matplotlib python -m scripts.compare_window_pairs` for [aggregate metrics](metrics.json). The teacher retries internally, so persisted outcomes do not count individual HTTP attempts.

| Pilot | Uncited at 1,024 | Uncited at 1,919 | Gained a citation | Lost all citations |
| --- | ---: | ---: | ---: | ---: |
| English | 9/300 | 5/300 | 7 | 3 |
| French | 17/300 | 11/300 | 8 | 2 |
| Turkish | 14/300 | 9/300 | 7 | 2 |
| All | 40/900 | 25/900 | 22 | 7 |

The share citing at least one article rose by 1.67 percentage points (paired bootstrap 95% interval 0.56 to 2.89). At score 5, 13/300 were uncited originally and 8/300 after extension. This pilot includes validation rows and weights scores 3–5 equally. It cannot explain the overall score-5 rate. A citation measures article use, not whether the annotator detected the same issue as the classifier.

### Full run procedure

The preparation process started at `0b5738ec1d26f05f99b9458a156f663760f425b6`. The later formatting and helper extraction were checked against 100 replayed English pairs. Use the commands below after preparation. The check validates every pilot prefix against the replay and records the input hashes. The run reads existing successes by ID, excludes held-out IDs, shuffles remaining jobs with seed 42, and uses the original 20-worker teacher. The same command resumes after interruption. The report includes unchanged long documents with their original annotation, and excludes missing responses from paired metrics. The report command alone makes no requests.

```sh
export HF_HUB_OFFLINE=1
uv run --no-sync --with matplotlib python -m scripts.training_window_run check
uv run --no-sync --with matplotlib python -m scripts.training_window_run run
uv run --no-sync --with matplotlib python -m scripts.training_window_run report
```

The ignored directory `runs/window-visibility/training/` holds the replay, new results and aggregate metrics. The full run overlaps the pilot. Do not pool their counts.

### Training inputs verified

Preparation and check exited 0. All 75,000 short passages matched their archives. The EN and FR annotated source totals matched the archived 22,774,294 and 31,156,141 tokens. Turkish replay yielded 30,742,462 tokens. [Input checksums](training-inputs.json)

| Language | Reconstructed train | Over 1,024 | Changed |
| --- | ---: | ---: | ---: |
| English | 24,750 | 5,667 | 5,657 |
| French | 24,750 | 7,956 | 7,952 |
| Turkish | 24,750 | 7,832 | 7,819 |
| All | 74,250 | 21,455 | 21,428 |

Ten pilot IDs fell in validation. The remaining 890 match the replay and leave 20,538 new requests. The 27 identical long passages retain their saved annotations.

Dispatched locally on December 15 at 15:35 UTC from `0a796e938fd9e46200ecc4d48eea06fdf5042f16` using the run command above in tmux session `deepseek-training-window`. No Slurm job. Status at dispatch check was running. The output grew from two to five new records. The first five were valid, unique, disjoint from the pilot and covered all three languages. Local progress and process exit status are recorded in `training/run.log` and `training/exit-code` under the ignored window directory. Full results pending.
