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

From this directory in a checkout with Git LFS installed, download the corpus and candidate snapshot and verify all nine data files.

```sh
git lfs pull
sha256sum -c SHA256SUMS
```
