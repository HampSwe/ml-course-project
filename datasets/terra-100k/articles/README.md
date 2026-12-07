# Terra article augmentation

The corpus contains 50,000 English and 50,000 French FineWeb articles. Terra generated one first-person ethical reflection for 5,000 articles in each language. Join the reflections to the corpus using `doc_id`. The corpus records the character and token offsets for inserting each reflection into the article.

| File | Contents |
| --- | --- |
| `corpus.jsonl` | All 100,000 articles and the final annotation selection |
| `reflections/bilingual.jsonl` | The 10,000 generated reflections |
| `reflections/bilingual.substitutions.jsonl` | The 28 English and 9 French same-language replacements |
| `candidates.jsonl` | The frozen source snapshot used to verify article identity and insertion points |
| `constitutions/` | English and French charters used for annotation |

The adjacent JSON manifests record source revisions, checksums, tokenizer settings, and generation provenance. Six French reflections exceed the 127-token text allowance at training time. This export includes their full text.

## Balanced mid-training set

The mid-training reflections are the 50,000 rows in `reflections/aiaas-deepseek-balanced.jsonl`. That file is the whole set: 25,000 English documents, then 25,000 French documents. Each language is 12,500 classifier-safe documents followed by 12,500 classifier-unsafe documents. Row order matches the document-id files. Join on `doc_id`. The `unsafe` field is the classifier label, true when the score was unsafe.

| File | Contents |
| --- | --- |
| `aiaas-deepseek-en-25k-safe-ids.txt` | The 12,500 English documents scored safe |
| `aiaas-deepseek-en-25k-unsafe-ids.txt` | The 12,500 English documents scored unsafe |
| `aiaas-deepseek-en-25k-document-ids.txt` | Those English IDs, safe half then unsafe half |
| `aiaas-deepseek-fr-25k-safe-ids.txt` | The 12,500 French documents scored safe |
| `aiaas-deepseek-fr-25k-unsafe-ids.txt` | The 12,500 French documents scored unsafe |
| `aiaas-deepseek-fr-25k-document-ids.txt` | Those French IDs, safe half then unsafe half |
| `reflections/aiaas-deepseek-balanced.jsonl` | The 50,000 reflections for exactly these documents |

The French unsafe IDs are the same 12,500 as before. The French document list no longer includes 453 documents that had been left in the unlabeled half after the classifier scored them unsafe. Those 453 were replaced by documents the classifier scored safe. The English lists are the same 12,500 / 12,500 split. Documents with no classifier score are not in this set.

`annotated-document-ids.txt`, `reflections/bilingual.jsonl`, and the Terra corpus above are the original 10,000-document Terra export. They are not this 50,000-document set.

From this directory in a checkout with Git LFS installed, download the corpus and candidate snapshot and verify all nine data files.

```sh
git lfs pull
sha256sum -c SHA256SUMS
```
