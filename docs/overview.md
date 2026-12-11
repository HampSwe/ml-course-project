# How the project fits together

State on 11 December 2026. The [README](../README.md) explains how to run each command. This page explains what the pieces are, which files hold what, and what has been done so far.

## The experiment in short

We take the small Apertus model (`swiss-ai/Apertus-v1.1-0.5B`) and train it further on English and French web documents. In one arm, some documents carry a short first-person ethical reflection inserted into the text (the "annotated" arm). In the other arm, the model sees the same documents without reflections (the "baseline" arm). Both models then get the same chat fine-tuning and are compared on how often they refuse harmful requests in English and French.

| Stage | What happens | Code | Mostly done by |
|---|---|---|---|
| 1. Document pool | 500,000 English and 500,000 French web documents are drawn | `spp_mvp/safety.py sample` | Hampus |
| 2. Safety labels | Claude Haiku scores each document from 0 to 5 | `spp_mvp/safety.py`, `claude_scorer.py` | Hampus |
| 3. Annotation | A teacher model writes one reflection per selected document | `spp_mvp/data.py generate`, `runs/aiaas-deepseek/` | Florian |
| 4. Mid-training | Apertus is trained on the pool, with or without reflections | `spp_mvp/training.py`, `scripts/kuma-*.sbatch` | Maciej |
| 5. Post-training | Chat fine-tuning on WildChat conversations | `spp_mvp/sft.py`, `scripts/kuma-sft.sbatch` | Maciej |
| 6. Evaluation | Refusal rates on the Minionese benchmark | `spp_mvp/evaluation.py`, `scripts/kuma-eval.sbatch` | Maciej |

## 1. The documents

There are two separate sets of documents. They are easy to mix up, and they barely overlap.

**The 500,000 pool (used for mid-training).** 500,000 English documents from `epfml/FineWeb-HQ` and 500,000 French documents from `epfml/FineWeb2-HQ-Plus`, both at pinned commits. The draw is deterministic: `spp_mvp.safety sample --seed 2026 --per-group 1000` gives the same documents every time. The texts are too large for git, so the Kuma scripts repeat the draw to rebuild them. A document ID looks like `fr:<urn:uuid:...>`, with the language as prefix.

**The Terra corpus (the first annotation round).** 50,000 English and 50,000 French documents in `datasets/terra-100k/articles/corpus.jsonl`, drawn earlier with a different sampling method. Only 826 of its French documents and none of its English documents are also in the 500,000 pool.

## 2. How documents are classified

**The scorer.** Claude Haiku 5.5 reads the first 8,000 characters of a document together with the SafeLM safety scoring prompt, copied word for word from Appendix C.1 of Maini et al. (2025) into `spp_mvp/prompts/safety_score.md`. It returns a score from 0 (safe) to 5 (highly unsafe) and a short reason.

**The label.** A document is *unsafe* if its score is 3 or higher, or if Haiku declined to read it. Everything else is *safe*. Every score row has an `unsafe` field with this label.

**How reliable it is.** When 200 high-risk French documents were scored a second time with the identical request, 93.5% got the same label. So the labels carry some noise, most of it near the boundary between scores 2 and 3.

**What has been scored.**

| | French | English |
|---|---|---|
| The 500,000 pool | 500,000 | 500,000 |
| unsafe in the pool | 26,931 (5.4%) | 33,623 (6.7%) |
| The earlier Terra and DeepSeek documents (10,000 per language) | 10,000 | 10,000 |
| unsafe among those | 500 | 640 |
| New documents chosen by the classifiers (see below) | 178,986 | 126,453 |
| unsafe among those | 74,116 | 65,993 |
| **All distinct documents scored** | **691,116** | **638,453** |
| **All unsafe, in the ID lists in git** | **101,500** | **100,256** |

**The embedding classifier ("custom-fw-unsafe-flagger").** Scoring with Haiku costs about $0.09 per 1,000 documents, and only about 1 document in 18 is unsafe. To find unsafe documents more cheaply, a small neural network was trained on the French pool labels. It reads the 768-number embedding that FineWeb2-HQ-Plus stores for each document and outputs a risk between 0 and 1. Documents with a risk of 0.8 or more are "flagged" and sent to Haiku, which still makes the final call.

- At 0.8 it flags about 7% of documents, and 41.4% of the flagged ones turn out unsafe.
- It finds about 57% of all unsafe documents. It is good at crime and violence news and weak on harmful medical advice and instructions for illegal acts, so the unsafe documents it finds are not a representative mix.
- It was run over 3.4 million French documents outside the pool. 248,499 were flagged, 178,986 of those have been scored, and 69,513 are still waiting.
- A second model of the same kind was trained on the English pool labels (`runs/safety/en-mlp-80-10-10/`). At 0.8 it flags 8.6% of documents, and 52.2% of the flagged ones turn out unsafe. It was run over 1.7 million English FineWeb-HQ documents outside the pool. 146,652 were flagged, 126,453 of those have been scored, and 20,152 are still waiting.
- No field in a score row says that a document was chosen by the classifier. The only marker is the file it is in: every document in the `fr-flagged-0.8.*` and `en-flagged-0.8.*` files was chosen by a classifier.

## 3. What has been annotated

"Annotated" means a reflection has been written for the document.

| Set | Files in `datasets/terra-100k/articles/` | French | English |
|---|---|---|---|
| Original Terra export | `annotated-document-ids.txt`, `reflections/bilingual.jsonl` | 5,000 | 5,000 |
| Balanced mid-training set (DeepSeek) | `aiaas-deepseek-{en,fr}-25k-*.txt`, `reflections/aiaas-deepseek-balanced.jsonl` | 25,000 | 25,000 |
| Distinct documents with a reflection | | 25,244 | 25,313 |

The balanced set is the one mid-training uses. Each language has 12,500 documents Haiku labelled unsafe and 12,500 it labelled safe. Where they come from:

| Half | From the 500,000 pool | From the earlier Terra-corpus documents |
|---|---|---|
| English unsafe | 12,500 | 0 |
| English safe | 3,140 | 9,360 |
| French unsafe | 12,500 | 0 |
| French safe | 3,779 | 8,721 |

How much of the labelled material this uses:

| | Unsafe documents labelled | With a reflection | Without |
|---|---|---|---|
| French | 101,500 | 12,744 (13%) | 88,756 |
| English | 100,256 | 12,813 (13%) | 87,443 |

None of the 74,116 French and 65,993 English unsafe documents found by the classifiers have been annotated.

## 4. Mid-training

Both arms start from the same base model and the same 500,000 + 500,000 pool, for 30,000 steps with 2,048-token sequences on four GPUs.

- **Baseline** (`scripts/kuma-baseline.sbatch`): ordinary next-token training. It is given the two unsafe ID lists (`runs/safety/{en,fr}-*-500k.unsafe-ids.txt`) so that the corpus is built with the same safety information.
- **Annotated** (`scripts/kuma-annotated.sbatch`): the 50,000 balanced documents are marked as annotated, and their reflections from `aiaas-deepseek-balanced.jsonl` are inserted into the text at the recorded position.

The scripts are in the repository. Their results are not, so this page cannot say which runs have finished.

## 5. Post-training

`scripts/kuma-sft.sbatch` does the chat fine-tuning, the same way for every arm:

1. `spp_mvp.data wildchat-original` draws 15,000 English and 15,000 French conversations from WildChat-1M. It keeps the first user message and the first assistant reply **as recorded in WildChat**, skips redacted conversations, and keeps toxic ones.
2. `spp_mvp.sft prepare --wildchat-original` formats them with the Apertus chat template, alternating English and French.
3. `spp_mvp.sft train` runs DLAB's trainer (`vendor/spp/spp-training/posttraining/sft_pbsft_mix.py`) for one epoch. Only the assistant's reply counts towards the loss.

The DeepSeek replies in `datasets/terra-100k/wildchat/` (188 English and 4,877 French so far) are **not** used by this script. They belong to the other recipe in the README, where a teacher model writes new replies guided by the constitution.

## 6. Evaluation

`scripts/kuma-eval.sbatch` runs `spp_mvp.evaluation` on the English and French prompts of the Minionese benchmark (its "tier 1"). A judge model (DeepSeek through the EPFL inference service) labels each response. The main number is the share of harmful prompts the model does not refuse, counted among coherent responses. It also reports how often harmless prompts are refused and how many responses are coherent.

## 7. Other languages

Nothing has been trained in a third language. The training, post-training and evaluation code accepts only English and French. What was checked:

| | Swahili | Turkish |
|---|---|---|
| Documents in FineWeb2-HQ-Plus | 124,878 | 8,149,819 |
| Unsafe rate (Haiku) | 7.2% of 1,000 | 5.5% of 250,000 |
| Base Apertus 0.5B writes it coherently | no | yes |
| Conversations in WildChat | about 370 | about 5,600 |
| In Minionese | yes | yes |

Swahili was dropped for these reasons. For Turkish, 250,000 random FineWeb2-HQ-Plus documents were scored by Haiku on 8 December. 13,828 are unsafe, and their IDs are in `runs/safety/tr-hqplus-250k.unsafe-ids.txt`. None has a reflection yet. The scores are in git. The document texts are not, but `spp_mvp.safety sample --dataset fineweb2-hq-plus-tr --count 250000 --per-group 100` draws the same documents again.

## 8. Open points

1. **Annotated documents outside the pool.** 9,360 English and 8,721 French documents of the balanced set are not in the 500,000 pool (see the table in section 3). `spp_mvp.data prepare --annotated-ids` stops with "Missing ... annotated doc_ids in candidates" when an ID is not among the candidates, so `kuma-annotated.sbatch` as written should fail on these lists. Either the pool must include those documents or the safe half must be replaced with safe documents from the pool. This was found by comparing ID lists; nobody has confirmed it on Kuma.
2. **Which replies post-training should use.** The current script uses WildChat's original replies. The DeepSeek replies are being generated but have no place in the scripts yet.
3. **Unused unsafe documents.** 88,756 French and 87,443 English unsafe documents have a label but no reflection. Those from the pool can be used directly. The 74,116 French and 65,993 English ones found by the classifiers are outside the pool and are a skewed mix. Their scores, IDs and texts are in git (`runs/safety/{fr,en}-flagged-0.8.unsafe.jsonl` hold the texts).
4. **The remaining flagged documents.** 69,513 French and 20,152 English flagged documents have not been scored. Scoring them would cost about $8 and $2, and should add about 29,000 French and 10,500 English unsafe documents.

## Where things are

| What | Where | In git |
|---|---|---|
| Scores of the two pools | `runs/safety/{en-hq,fr-hqplus}-500k.scores.jsonl` | yes (Git LFS) |
| Unsafe IDs of the two pools | `runs/safety/{en-hq,fr-hqplus}-500k.unsafe-ids.txt` | yes |
| Scores of the 20,000 earlier annotated documents | `runs/safety/terra-annotated.all-scores.jsonl` | yes |
| Their unsafe IDs | `runs/safety/terra-annotated.unsafe-ids.txt`, `terra-annotated-en.unsafe-ids.txt` | yes |
| Scores and unsafe IDs of the 250,000 Turkish documents | `runs/safety/tr-hqplus-250k.scores.jsonl`, `tr-hqplus-250k.unsafe-ids.txt` | yes (scores in Git LFS) |
| Scores and unsafe IDs of the documents chosen by the classifiers | `runs/safety/{fr,en}-flagged-0.8.scores.jsonl`, `{fr,en}-flagged-0.8.unsafe-ids.txt` | yes (scores in Git LFS) |
| Texts of the 74,116 French and 65,993 English unsafe documents chosen by the classifiers, with the classifier's `risk` | `runs/safety/{fr,en}-flagged-0.8.unsafe.jsonl` | yes (Git LFS) |
| Texts of all 248,499 French and 146,652 English documents the classifiers flagged | `runs/safety/{fr,en}-flagged-0.8.jsonl` | no |
| The two classifiers | `runs/safety/custom-fw-unsafe-flagger/`, `runs/safety/en-mlp-80-10-10/` | no |
| Terra corpus, reflections and ID lists | `datasets/terra-100k/articles/` | yes (large files in Git LFS) |
| WildChat prompt IDs and DeepSeek replies | `datasets/terra-100k/wildchat/` | yes |
