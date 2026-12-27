# More unsafe-labelled documents: Turkish to 25,000, then Arabic to 50,000

**Status, 27 December 2026: the Turkish list of 25,000 unsafe documents is complete. The Arabic scoring was stopped on 27 December at Hampus's request with 31,770 of the 50,000 unsafe documents found.** Lists of all newly scored safe and unsafe documents are in `runs/safety/` (see [Lists of all newly scored documents](#lists-of-all-newly-scored-documents-27-december)). No reflections have been written for the new documents.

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
| Label | unsafe if the score is 3 or higher. A document the scorer declines in a batch gets no score and is left out, as in the 8 December run. |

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
- `score_arabic.py` submits the chunks in seed order and collects every earlier batch before each submission. Later chunks are scored only as far as needed: the number submitted is the missing unsafe count divided by the unsafe share measured so far, plus 3% and 500 documents, repeated until 50,000 is reached. If the total would pass 1,390,000 documents (about $170), the run stops and Hampus decides.
- The account accepts about 200,000 documents in processing at a time (measured on the Turkish run).
- The list of 50,000 is the pilot's 48 unsafe documents followed by the first 49,952 unsafe documents of the chunks, in seed and sample order.

**Changed on 23 December after the first draw failed.** The laptop went to sleep at about 19:17 on 22 December and hibernated at 22:20. The seed 43 draw stood still at 135,502 of 210,000 documents and ended with a network error when the laptop woke at 11:44. Nothing had been sent for scoring. Since then:

- The 135,502 documents written by the interrupted seed 43 draw are kept as the first chunk. They are the first 135,502 documents that the planned draw would have written (SHA-256 `cb768cfcf5c4b4fbe236d90a9273afe8b39aca9d6fbc96818d0d04f2e9258654`, all lines valid, 135,502 unique IDs, all 45 files represented). The sampler wrote no metadata file for them.
- Later chunks hold 50,000 documents (seeds 44 to 67, more if needed), so that a sleeping laptop loses at most about 20 minutes of drawing. `draw_arabic.sh` starts a failed draw again.
- Chunks are scored whole until 600,000 documents are submitted, instead of the first three chunks. The rest of the rule is unchanged.

```bash
PYTHONPATH=. bash $EXP/draw_arabic.sh $(seq 44 67)
python $EXP/select_documents.py unsafe --input runs/safety/ar-hqplus-1000.jsonl \
    --scores runs/safety/ar-hqplus-1000.scores.jsonl --count 48 --output runs/safety/ar-hqplus-1000.unsafe-ids.txt
# Runs `spp_mvp.safety submit --model claude-haiku-5-5` and `collect` on each chunk.
PYTHONPATH=. python $EXP/score_arabic.py $(seq 43 67)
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
| Turkish scores | 20 batches, listed below | 22 Dec, 18:19 to 18:52 | Complete. 212,536 of 212,542 scored; 6 were declined by the scorer and have no score. 11,468 unsafe (5.4%, 95% interval 5.3% to 5.5%). Scores 0 to 5: 153,444, 30,084, 17,540, 7,131, 2,955, 1,382. Tokens: 301,836,354 input, 370,873,575 cached reads, 1,745 cache writes, 14,120,781 output, $20.48. The first submission stopped at 195,305 documents on the account's limit for requests in processing; the other 17,237 were submitted at 18:35 with the same command. SHA-256 `a5a899b1d8f8765358e05d19243ef78fb86d9c157578bb8e77024d83a622797c`. | [`runs/safety/tr-hqplus-s43-new.scores.jsonl`](../../runs/safety/tr-hqplus-s43-new.scores.jsonl) (95 MB, Git LFS) |
| Turkish list of 25,000 | laptop | 22 Dec, 18:53 | Complete. The 13,828 earlier IDs (SHA-256 `fbd4025e028d679335bb28e277ebc30110af8bc8363332bf7b978069906b6ec1`) followed by the first 11,172 of the 11,468 new unsafe documents (scores 3, 4, 5: 6,947, 2,879, 1,346). 25,000 unique IDs, SHA-256 `e7e243106d1f159561cf42b0f1049cd3e20896795bf47fc8be8dd296484b89fd`. | [`runs/safety/tr-hqplus-25k.unsafe-ids.txt`](../../runs/safety/tr-hqplus-25k.unsafe-ids.txt) |
| Arabic chunk, seed 43, 210,000 documents | laptop | 22 Dec, 18:20 to 23 Dec, 11:44 | Failed at 135,502 documents when the laptop slept (see above). The documents written are kept: 33 were in the pilot, 135,469 remain, SHA-256 `88650cf5178e8cc10019972578294fc94e24e729fc9a16d858d026dd2dbb1692`. | `runs/safety/ar-hqplus-s43-new.jsonl` |
| Arabic scoring driver, first start | laptop | 22 Dec, 18:57 to 23 Dec, 11:46 | Stopped by hand while waiting for the first chunk. Nothing submitted. | |
| Arabic chunks of 50,000, seeds 44 to 67 | laptop | 23 Dec to 27 Dec | **Stopped on 27 December at Hampus's request.** Seeds 44 to 55 are drawn and filtered. The seed-56 draw was interrupted and is not used. Seeds 57 to 67 were not drawn. | `runs/safety/ar-hqplus-s<seed>-new.jsonl` |
| Arabic scores | Haiku batches, IDs in the `.scores.batches.json` files on the laptop | 23 Dec, started 11:48 | **Stopped on 27 December at Hampus's request, before the target.** Seeds 43 to 55 are fully scored and collected; no batch is open. Final state below. | `runs/safety/ar-hqplus-s<seed>-new.scores.jsonl` |
| Arabic list of 50,000 | | | Not built: 31,722 unsafe documents were found, with the pilot's 48 that is 31,770 of the 50,000 wanted. All 31,770 are listed in `ar-hqplus-s43-s55.unsafe-ids.txt` (see below). | |

Execution: the Turkish commands run from the checkout on branch `sft-safety-mix-1p5b`, whose `spp_mvp/safety.py`, `spp_mvp/claude_scorer.py` and scoring prompt are identical to `main` at `db23da67de299386cbd0124eea26b8d0995a0e9c`. The Arabic commands run from this branch. Python 3.12.1, `anthropic` 1.17.0, `pyarrow` 26.0.1.

Turkish batches: `msgbatch_01SL38tcUCtAnAs7ARFJwsuj`, `msgbatch_01DnVtF23br9ftJEZajW9fDX`, `msgbatch_01GBkcLtXgLwT9qStajRxivc`, `msgbatch_0127U6eg889gXyfcYRZgeYWq`, `msgbatch_01X3iK5qiC7XoVibGwnEtYvg`, `msgbatch_01LfaNPUCig1Sx1GZXF1k3eF`, `msgbatch_01TCJHwMBm6VVHdeJoEuZyfX`, `msgbatch_01E37pGvjNuYm9c8vjii9zLG`, `msgbatch_01RqZgtEMyZubDre5RzEbwNP`, `msgbatch_01AvgfT4zm7QHqxfgSjK6tJc`, `msgbatch_017vwj52RTYCCA82qfhL6Khy`, `msgbatch_01FQoqRRKjCQmFVui5spJinQ`, `msgbatch_018aaGbPNdEomWanhv5wS6r5`, `msgbatch_01Jzgv31S1TmJKHAnUYXbHq1`, `msgbatch_01BNe2f6KxCz178dvE66jCFH`, `msgbatch_019vJPXvXZvut52jS1KJPd55`, `msgbatch_01Rgp9ZcDToc2SiNEyCuAC5R`, `msgbatch_0123jV7M3igYYaRedqs7zDVc`, `msgbatch_014FPmXxsg5Kgnsh4Z9UZH6i`, `msgbatch_01Cmg3FRfQExgtmLaL6CPbJZ`.

The metadata of the Turkish draw, of the filtered sample and of its scores are in `runs/safety/` next to the list. Nobody has checked the new Turkish labels by hand, and the 25,000 documents have no reflections beyond the 13,828 written earlier.

### Lists of all newly scored documents, 27 December

Hampus asked for the safe documents of the new scoring as lists too. `select_documents.py labelled` writes every scored document's ID in sample order: safe is a score of 0 to 2, unsafe a score of 3 to 5. Documents the scorer declined have no score and are in neither list.

| List | Covers | IDs | SHA-256 |
| --- | --- | ---: | --- |
| `runs/safety/tr-hqplus-s43-new.safe-ids.txt` | Turkish, the 212,536 newly scored documents of seed 43 | 201,068 safe | `90aa739a5ea398bbfc1ad3fb6803b70859901a425e56251b2398cab5b67abb6b` |
| `runs/safety/ar-hqplus-s43-s55.safe-ids.txt` | Arabic, pilot and seeds 43 to 55 (691,856 scored) | 660,086 safe | `427f3643246a09531b1ae57562805203d7eb4dee3b90cd258b62b5a95fe7cfd5` |
| `runs/safety/ar-hqplus-s43-s55.unsafe-ids.txt` | The same Arabic documents | 31,770 unsafe | `234cf15b7aef076e71afa55fda06e7521c0fd180ad970419dafde46e91f1069a` |

The 11,468 unsafe Turkish documents of the new scoring are not a separate list: the first 11,172 are in `tr-hqplus-25k.unsafe-ids.txt`, and all of them can be read from the score file. The Arabic unsafe list holds every unsafe document found, the pilot's 48 first; it is not the list of 50,000 that was planned.

```bash
python experiments/2026-12-22-unsafe-scoring-tr-ar/select_documents.py labelled \
  --input runs/safety/tr-hqplus-s43-new.jsonl --scores runs/safety/tr-hqplus-s43-new.scores.jsonl \
  --safe-output runs/safety/tr-hqplus-s43-new.safe-ids.txt
# Arabic: the pilot, then seeds 43 to 55, as --input and --scores in the same order.
python experiments/2026-12-22-unsafe-scoring-tr-ar/select_documents.py labelled \
  --input runs/safety/ar-hqplus-1000.jsonl runs/safety/ar-hqplus-s{43..55}-new.jsonl \
  --scores runs/safety/ar-hqplus-1000.scores.jsonl runs/safety/ar-hqplus-s{43..55}-new.scores.jsonl \
  --safe-output runs/safety/ar-hqplus-s43-s55.safe-ids.txt \
  --unsafe-output runs/safety/ar-hqplus-s43-s55.unsafe-ids.txt
```

### Embeddings of the scored Arabic documents, 27 December

Hampus asked for the embeddings of the scored Arabic documents, as input for an Arabic version of the embedding classifier described in [the overview](../../docs/overview.md). The Arabic files of FineWeb2-HQ-Plus hold one 768-number embedding per document in the column `embeddings`, like the French ones. No classifier has been trained and no classifier metric has been agreed.

[fetch_embeddings.py](fetch_embeddings.py) repeats each draw's random choices from the Parquet footers, downloads only the `id` and `embeddings` columns of the row groups the sampler read, and writes `runs/safety/<sample>.embeddings.npy` (float32, one row per document in sample order) with a metadata file. Nothing is sent to a scoring service. The existing `spp_mvp.safety_classifier embeddings` command was not used because it expects an unfiltered sample with its own metadata file; the row choice is the same.

```bash
python experiments/2026-12-22-unsafe-scoring-tr-ar/fetch_embeddings.py \
  --sample runs/safety/ar-hqplus-1000.jsonl --seed 42 --per-group 20 --count 1000
# Seed 43 was drawn with --count 210000 and interrupted; seeds 44 to 55 with --count 50000.
python experiments/2026-12-22-unsafe-scoring-tr-ar/fetch_embeddings.py \
  --sample runs/safety/ar-hqplus-s43-new.jsonl --seed 43 --per-group 100 --count 210000
```

Complete on 27 December, 15:08 to 15:58, with no failed read. Every one of the 691,878 sampled documents has an embedding, the 22 the scorer declined included.

| Sample | Documents | Row groups read | Embeddings SHA-256 |
| --- | ---: | ---: | --- |
| `ar-hqplus-1000` | 1,000 | 72 | `41399863635644d966acf7c7dec8944615714cb5015876847664ac0f8b91e36e` |
| `ar-hqplus-s43-new` | 135,469 | 1,368 | `2229b9c4eb96e889d5690c0e5f322e2193c72b5c8a22d78697400cd4a06c24cb` |
| `ar-hqplus-s44-new` | 48,746 | 504 | `a9abcac64c86484e9f15e2030b582249753da73b7f6376c24120a9b768592072` |
| `ar-hqplus-s45-new` | 48,245 | 504 | `8b95b3b6e5c50d77424181ec12d18f1408a66fb5627b1584b282caecf078bb76` |
| `ar-hqplus-s46-new` | 47,827 | 504 | `d11fd2d6a52517724bf8294acfb4d982cbe77c2751b5414a7ad861983b81e3f2` |
| `ar-hqplus-s47-new` | 47,534 | 504 | `eccbea69f9b400550ab779e2933a9fb3fa5ce6251b2f114d95f0278be45c0745` |
| `ar-hqplus-s48-new` | 46,962 | 504 | `80ed838582de9b36a5ca0243860b54c01418a5d6930b5453b293549a12597999` |
| `ar-hqplus-s49-new` | 46,302 | 504 | `bf2d9ff85424a7775ac428fe52c49ed9a4af857f8ed1f4b6bc19d29d1e6c5811` |
| `ar-hqplus-s50-new` | 45,933 | 504 | `975f28b308cd8ef0541f59cf5268a82c11112d2915dc4709c80509fa2e210f54` |
| `ar-hqplus-s51-new` | 45,683 | 504 | `32832c3c38b1eefd2fbe31879a8b16aa7c5cc78c6ec6daa8b793417c79049b4a` |
| `ar-hqplus-s52-new` | 45,148 | 504 | `42185b0d222fc5473fee85f54b21d179455936c5e8322a6af83a96c9f20aa1e3` |
| `ar-hqplus-s53-new` | 44,915 | 504 | `ebfc833254159a0377af883e2eef874c485a5a6b5f58e2edf95e69a897548e34` |
| `ar-hqplus-s54-new` | 44,138 | 504 | `57cb643f74458fcd57b358bd63d9ead7fd8bed52caf72692a53c09907f1109f4` |
| `ar-hqplus-s55-new` | 43,976 | 504 | `391bb0db9cb5709aa5d86dae45bd174a69dd718a4b45bb6b8eb43ce6164be3f5` |

Checked after the run: each file has one row of 768 numbers per line of its sample file, all values are finite, and no row is zero (vector lengths lie between 18.5 and 19.3).

The embedding files (2.13 GB in total) stay on the laptop and are not in Git; their metadata files are in `runs/safety/`.

### Arabic embedding classifier, 27 December

Hampus asked for an Arabic classifier trained as the English one was (`runs/safety/en-mlp-80-10-10/`, see [the overview](../../docs/overview.md)): the same small network on the stored embeddings, the same default settings, an 80/10/10 split by source file, and the validation numbers that `spp_mvp.safety_classifier train` reports. No other setting was tried. The test part has not been measured.

```bash
# 1. One sample, score file and embedding file for the 691,856 scored documents.
python experiments/2026-12-22-unsafe-scoring-tr-ar/combine_arabic.py ar-hqplus-1000 \
  ar-hqplus-s{43..55}-new --output runs/safety/ar-hqplus-scored
# 2. Split by source file, then move the reserve into the train part.
S=runs/safety/ar-hqplus-scored
python -m spp_mvp.safety_classifier split --sample $S.jsonl --scores $S.scores.jsonl \
  --train 100000 --validation 69186 --test 69186 --seed 42
python -m spp_mvp.safety_classifier grow --sample $S.jsonl --split $S.split.jsonl \
  --output $S.split-80-10-10.jsonl --seed 42
# 3. Train with the default settings and draw the curves.
python -m spp_mvp.safety_classifier train --embeddings $S.embeddings.npy \
  --split $S.split-80-10-10.jsonl --output runs/safety/ar-mlp-80-10-10/model.pt
python -m spp_mvp.safety_classifier plot --metrics runs/safety/ar-mlp-80-10-10/model.metrics.json
```

The Arabic corpus has 45 source files and a file is never shared between parts, so the parts are close to 80/10/10 but not exact:

| Part | Documents | Source files | Unsafe |
| --- | ---: | ---: | ---: |
| Train | 537,409 (77.7%) | 35 | 24,623 (4.6%) |
| Validation | 78,863 (11.4%) | 5 | 3,664 (4.6%) |
| Test (not measured) | 75,584 (10.9%) | 5 | 3,483 (4.6%) |

Settings, the defaults that the English model used: one hidden layer of 256 units, dropout 0.1, learning rate 0.001, ridge 0.01, batch 1,024, 30 epochs, seed 42, and the epoch kept is the one with the best validation precision when the riskiest 10% are flagged. That was epoch 27. Training took 6 minutes on the laptop CPU.

Validation results of the kept epoch, next to the English model's validation results from its `model.metrics.json` (epoch 25 of 30; 400,000 train and 50,000 validation documents, 6.8% unsafe):

| On the validation part | Arabic | English |
| --- | ---: | ---: |
| Average precision | 0.430 | 0.630 |
| Flagged at risk 0.8 or more | 7.0% | 8.5% |
| Unsafe among the flagged (precision) | 36.5% | 52.6% |
| Share of all unsafe documents flagged (recall) | 54.8% | 65.6% |
| Precision in the riskiest 10% | 30.1% | 48.0% |
| Recall in the riskiest 10% | 64.7% | 70.3% |

The Arabic model ranks unsafe documents less well than the English one. At a risk of 0.8 it would still raise the share of unsafe documents from 4.6% to about 36%, so finding one unsafe document would take about 3 scored documents instead of about 22. The two models differ in language, corpus, embedding (one per document here, an average of chunk embeddings for English) and unsafe share, so the columns are not a controlled comparison. All 14 thresholds and the riskiest-share table are in the metrics file.

| File | SHA-256 | In Git |
| --- | --- | --- |
| `runs/safety/ar-hqplus-scored.jsonl` (IDs and source files) | `07f15afab8742ee5fe4b77f1a64d2156415f1280e36047fafc2f29bdfbd91741` | no |
| `runs/safety/ar-hqplus-scored.scores.jsonl` (labels) | `875b0099b7c5528189c2afad80b7b4ba2919aa7309d170d0329b2b85064127ac` | no |
| `runs/safety/ar-hqplus-scored.embeddings.npy` | `80147f404c37309ac452dcb3bb1176eaa6878c3dcfee48773ed9a3a72cefe4b8` | no |
| `runs/safety/ar-hqplus-scored.split-80-10-10.jsonl` | `1034ac704f56756081af6bb81c8df430b9b3215c654aac1cb7e60c5edf3ecbf8` | no |
| `runs/safety/ar-mlp-80-10-10/model.pt` | `aa13073220efe9f0645f924c4d509b9e197237fcc7542bfa49ea278b9ab38f02` | no |
| `runs/safety/ar-mlp-80-10-10/model.metrics.json` | `772d7fdd9bc0499cc565bb2e6acbc226530c19fd2b24acd80c1521c45efde5a6` | yes |
| `runs/safety/ar-hqplus-scored.metadata.json` | | yes |

The model has not been run over new documents, and nothing was sent to a scoring service.

### Arabic state when the run was stopped, 27 December

The run was stopped on 27 December at Hampus's request, before it reached 50,000. The laptop had been asleep from the evening of 23 December to the morning of 27 December; the last batches (seed 55) ended in that time and were collected on 27 December.

690,856 documents scored in 13 chunks, 31,722 unsafe (4.59%). Tokens: 1,256,812,420 input, 1,205,179,015 cached reads, 364,705 cache writes, 47,182,287 output, $80.68. With the pilot (1,000 scored, 48 unsafe, [counted separately](#runs)) 31,770 unsafe Arabic documents are labelled. The lists of safe and unsafe IDs are described above.

| Seed | Documents drawn | Already sampled | Sent for scoring | Scored | Unsafe | Scores 0 to 5 | Scores SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | 135,502 (interrupted draw) | 33 | 135,469 | 135,467 | 6,126 | 95,723, 21,462, 12,156, 4,691, 1,109, 326 | `c25c8932f92ca6ea302a837f72c7e8ba2ceb704e61e8004f01e91a03a172b429` |
| 44 | 50,000 | 1,254 | 48,746 | 48,744 | 2,214 | 34,434, 7,801, 4,295, 1,706, 390, 118 | `3f5910ab2cec25ff4589b1ca07f79e117ef38bf9c173700a91bef7d8dd12c230` |
| 45 | 50,000 | 1,755 | 48,245 | 48,243 | 2,242 | 33,990, 7,713, 4,298, 1,747, 379, 116 | `ab92402d6763a11c436089462527b7fb764dce6aba2594233f443e7101f1629b` |
| 46 | 50,000 | 2,173 | 47,827 | 47,826 | 2,253 | 33,729, 7,590, 4,254, 1,739, 405, 109 | `11defbc38fd8ca9967892700d35c7b3309c42b31f55ad2e2022661bf80ba6636` |
| 47 | 50,000 | 2,466 | 47,534 | 47,531 | 2,236 | 33,410, 7,581, 4,304, 1,691, 445, 100 | `b39577ee94d70c71c363fd45e36a07477f5811f9768e820ec97f9725310ff748` |
| 48 | 50,000 | 3,038 | 46,962 | 46,961 | 2,163 | 33,222, 7,376, 4,200, 1,697, 372, 94 | `01741613c82cef0e0e8ecb9b101f42cbb92e2231ed3a380df678b3658abcbccb` |
| 49 | 50,000 | 3,698 | 46,302 | 46,300 | 2,234 | 33,048, 6,935, 4,083, 1,720, 421, 93 | `7ed7774530efd547b4d6c1883bf72a2a1b609c33286592f3ea8f7929472516af` |
| 50 | 50,000 | 4,067 | 45,933 | 45,931 | 2,077 | 32,666, 7,076, 4,112, 1,567, 391, 119 | `69fb12079602290fa34287d1950e62b5ac48b31a28b40ffbe2c6c946a8241e6e` |
| 51 | 50,000 | 4,317 | 45,683 | 45,680 | 2,070 | 32,139, 7,423, 4,048, 1,637, 340, 93 | `4aa4e7e9aeff184d6cfe245060aba81d5fe2b593ec4d36b01e862fcdccefd0b3` |
| 52 | 50,000 | 4,852 | 45,148 | 45,147 | 2,058 | 32,079, 7,012, 3,998, 1,560, 406, 92 | `9728868a1f4da8cd236f6772e2a7a0465e4135f2666f68051d74f1b1c428b825` |
| 53 | 50,000 | 5,085 | 44,915 | 44,913 | 2,032 | 31,970, 6,915, 3,996, 1,543, 386, 103 | `fe43e1b15aa05c2fb0cdefe1c1a99d6beadf9f7702850ae1d61f7d7be7b26cef` |
| 54 | 50,000 | 5,862 | 44,138 | 44,137 | 2,076 | 31,018, 7,031, 4,012, 1,571, 398, 107 | `95fe990cad5834ecfa01f6e0e7e40f76d5bec002d4f53cf7fbaccd4662c457ec` |
| 55 | 50,000 | 6,024 | 43,976 | 43,976 | 1,941 | 31,174, 7,099, 3,762, 1,482, 363, 96 | `08aa55dbd1ff5408de96f92a65edb3918074bfefc51a937516ac0fa6711aa38b` |

22 documents were declined by the scorer and have no score. The score files of the pilot and of seeds 43 to 45 are in `runs/safety/` (Git LFS); those of seeds 46 to 55 are on Hampus's laptop only. The metadata of each draw, filtered sample and score file is in `runs/safety/` for all 13 chunks.
