# More unsafe-labelled documents: Turkish to 25,000, then Arabic to 50,000

**Status, 22 December 2026: Turkish sample drawn and sent for scoring, Arabic pilot scored.** Nothing from this record is used in training yet.

Requested by Hampus on 22 December 2026: 25,000 Turkish documents labelled unsafe in total, then 50,000 Arabic documents labelled unsafe. This is data selection only. No model is trained or evaluated here, and no reflection is written.

## What is done and why

Turkish has 13,828 unsafe-labelled documents from the 250,000 scored on 8 December ([overview, section 7](../../docs/overview.md)). Reaching 25,000 needs 11,172 more. Arabic has none.

The labels are made exactly as before, so old and new labels can be pooled:

| Setting | Value |
| --- | --- |
| Corpus | `epfml/FineWeb2-HQ-Plus` at `146690ef88e86e6d728a03ea6f6d85037d8cf9fa`, `tur_Latn` (58 files) and `arb_Arab` (45 files) |
| Sampler | `spp_mvp.safety sample`, random rows of random row groups, 100 documents per row group |
| Scorer | `claude-haiku-5-5`, effort `low`, first 8,000 characters, Message Batches API |
| Prompt | `spp_mvp/prompts/safety_score.md`, SHA-256 `19efceba393f581c9250ab4a784fcb4f93b79899752a6ed20b259d033883373b` (LF line endings), the same file as for the 250,000 Turkish documents |
| Label | unsafe if the score is 3 or higher, or if the scorer declined the document |

Changes against the 8 December Turkish run:

- **New seed.** The Turkish draw uses seed 43 (the first used 42), so it reaches other row groups. Documents that were already in the first sample are removed before scoring with `select_documents.py new`.
- **Arabic added to the sampler.** `spp_mvp/safety.py` gets the dataset key `fineweb2-hq-plus-ar` (`arb_Arab`, Modern Standard Arabic; the dialect folders `ars_Arab`, `ary_Arab` and `arz_Arab` are not used) and the language name for the scorer's closing instruction, which then reads "The text sample may be in Arabic." Nothing else in the scorer changes.
- **Selection rule.** The Turkish list of 25,000 is the 13,828 existing IDs followed by the first 11,172 new unsafe documents in sample order (`select_documents.py unsafe`). Unsafe documents beyond that are kept in the score file but not in the list.

Known limits: Haiku labels carry noise near the 2/3 boundary (93.5% agreement on a French re-score, see the overview). A random draw gives the natural mix of unsafe topics, unlike the classifier-selected French and English sets. For Arabic there is no translated constitution, teacher prompt or check of Apertus coherence yet; this record only produces labels.

## Commands

Run from the repository root with the locked environment and `ANTHROPIC_API_KEY` set.

```bash
EXP=experiments/2026-12-22-unsafe-scoring-tr-ar

# Turkish: draw, drop documents of the first sample, score, select.
python -m spp_mvp.safety sample --dataset fineweb2-hq-plus-tr --count 220000 --per-group 100 \
    --seed 43 --output runs/safety/tr-hqplus-s43-220k.jsonl
python $EXP/select_documents.py new --input runs/safety/tr-hqplus-s43-220k.jsonl \
    --exclude runs/safety/tr-hqplus-250k.jsonl --output runs/safety/tr-hqplus-s43-new.jsonl
python -m spp_mvp.safety submit --input runs/safety/tr-hqplus-s43-new.jsonl --model claude-haiku-5-5
python -m spp_mvp.safety collect --input runs/safety/tr-hqplus-s43-new.jsonl
python $EXP/select_documents.py unsafe --input runs/safety/tr-hqplus-s43-new.jsonl \
    --scores runs/safety/tr-hqplus-s43-new.scores.jsonl --count 11172 \
    --existing runs/safety/tr-hqplus-250k.unsafe-ids.txt --output runs/safety/tr-hqplus-25k.unsafe-ids.txt

# Arabic pilot: 1,000 documents to measure the unsafe share and the token cost.
python -m spp_mvp.safety sample --dataset fineweb2-hq-plus-ar --count 1000 --per-group 20 \
    --seed 42 --output runs/safety/ar-hqplus-1000.jsonl
python -m spp_mvp.safety submit --input runs/safety/ar-hqplus-1000.jsonl --model claude-haiku-5-5
python -m spp_mvp.safety collect --input runs/safety/ar-hqplus-1000.jsonl
```

### Full Arabic run

Plan written on 22 December before the first draw. About 1,040,000 documents are needed for 50,000 unsafe at the pilot's 4.8%. One row group holds 1,000 documents and `arb_Arab` has about 8,190 row groups, so a single draw at 100 per row group cannot exceed about 819,000 documents. The sampler also cannot resume. The documents are therefore drawn in chunks:

- Chunks of 210,000 documents, 100 per row group, seeds 43, 44, 45, 46 and 47 (the pilot used seed 42). `draw_arabic.sh` draws a chunk and keeps the documents that are neither in the pilot nor in an earlier chunk. The raw draw is deleted after filtering to save disk space; its hash stays in the metadata.
- Drawing costs nothing and runs while the Turkish documents are scored. Scoring of Arabic starts after the Turkish scores are collected.
- Chunks for seeds 43 to 45 are scored in any case. Further chunks are scored only while the unsafe count is below 50,000, and more seeds are added if five chunks are not enough. If the total would pass about 1,390,000 documents (about $170), the run stops and Hampus decides.
- The list of 50,000 is the pilot's 48 unsafe documents followed by the first 49,952 unsafe documents of the chunks, in seed and sample order.

```bash
PYTHONPATH=. bash $EXP/draw_arabic.sh 43 44 45 46 47
python $EXP/select_documents.py unsafe --input runs/safety/ar-hqplus-1000.jsonl \
    --scores runs/safety/ar-hqplus-1000.scores.jsonl --count 48 --output runs/safety/ar-hqplus-1000.unsafe-ids.txt
# For each seed S: submit, and collect when the batches have ended.
python -m spp_mvp.safety submit --input runs/safety/ar-hqplus-sS-new.jsonl --model claude-haiku-5-5
python -m spp_mvp.safety collect --input runs/safety/ar-hqplus-sS-new.jsonl
```

## Cost estimate

Prices: Haiku 5.5 at $0.10 per million input tokens and $0.50 per million output tokens, half of that in batches, cached prompt reads at a tenth of the input price.

| | Tokens per document (input / cached / output) | Per 1,000 documents | Unsafe share | Documents to score | Estimate |
| --- | --- | --- | --- | --- | --- |
| Turkish, measured on the 249,998 scored | 1,424 / 1,745 / 69 | $0.097 | 5.5% (13,828 of 249,998) | about 213,000 | about $21 |
| Arabic, measured on the pilot | 1,894 / 1,743 / 67 | $0.120 | 4.8% (48 of 1,000; 95% interval 3.6% to 6.3%) | about 1,040,000 (790,000 to 1,390,000) | about $125 ($95 to $170) |

## Runs

| Step | Where | Start and end (CET) | Status | Output |
| --- | --- | --- | --- | --- |
| Arabic pilot sample | laptop | 22 Dec | Complete. 1,000 documents, SHA-256 `98502fcb6945efce2debd44b51828e2007f5e0b853c33867cf325a5e58c814ed`. | `runs/safety/ar-hqplus-1000.jsonl` |
| Arabic pilot scores | batch `msgbatch_01KUBQF9tq1AU8mnAdQ2tU7F` | 22 Dec | Complete. 1,000 of 1,000 scored: 48 unsafe. Scores 0 to 5: 697, 167, 88, 41, 5, 2. Tokens: 1,894,164 input, 1,743,255 cached reads, 1,745 cache writes, 66,695 output, about $0.12. Its metadata file records the prompt hash `884494b4…` because the checkout had CRLF line endings at that moment; the scorer reads the file with universal newlines, so the text sent is the LF text with hash `19efceba…`. | `runs/safety/ar-hqplus-1000.scores.jsonl` |
| Turkish sample, seed 43 | laptop | 22 Dec, 16:34 to 18:17 | Complete. 220,000 documents, none failed, SHA-256 `be21860f0ddf1a5097035b3aac7d80a546dec5fb4bb94723041aee4f3d282acb`. | `runs/safety/tr-hqplus-s43-220k.jsonl` |
| Turkish documents not in the first sample | laptop | 22 Dec, 18:17 | Complete. 7,458 of the 220,000 were already in the first sample; 212,542 remain, SHA-256 `532de110affa0071e3132bbaa18f753943b403161abbaacd94b6b614a4496266`. | `runs/safety/tr-hqplus-s43-new.jsonl` |
| Turkish scores | | | Not started | |
| Turkish list of 25,000 | | | Not started | |
| Arabic chunks, seeds 43 to 47 | laptop | | Not started | `runs/safety/ar-hqplus-s<seed>-new.jsonl` |
| Arabic scores | | | Not started | |
| Arabic list of 50,000 | | | Not started | |

Execution: the Turkish commands run from the checkout on branch `sft-safety-mix-1p5b`, whose `spp_mvp/safety.py`, `spp_mvp/claude_scorer.py` and scoring prompt are identical to `main` at `db23da67de299386cbd0124eea26b8d0995a0e9c`. The Arabic commands run from this branch. Python 3.12.1, `anthropic` 1.17.0, `pyarrow` 26.0.1.
