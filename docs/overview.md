# How the project fits together

The scoring and language-feasibility figures below are the team's 11 December 2026 snapshot. The training sections incorporate the completed annotated run verified on 9 December. [Project design and evidence](project.md) · [Kuma run record](../experiments/2026-12-08-annotated-wildchat/README.md)

The [continuous single-GPU record](../experiments/2026-12-11-continuous-single-gpu/README.md)
documents the submitted execution route. A consolidation audit counted 126,453
English and 178,986 French classifier-selected score records, with exactly
65,993 and 74,116 unique unsafe IDs matching the published lists. The Turkish
sample manifest contains 250,000 documents; its published score file contains
249,998 unique records, including 13,828 unsafe IDs. Two sampled documents have
no published score record; this audit does not establish why. These additions
do not alter the frozen training corpus or SFT inputs.

## The experiment in short

We study whether adding constitution-guided first-person reflections during continued pretraining changes the safety behavior of Apertus 0.5B in English and French. The annotated model completed mid-training, cited WildChat fine-tuning and evaluation. Measuring the effect of reflections requires a control trained on the same finalized corpus and fine-tuned on the same replies. [Experiment design](project.md)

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

**The original 500,000-document pool per language.** 500,000 English documents from `epfml/FineWeb-HQ` and 500,000 French documents from `epfml/FineWeb2-HQ-Plus`, both at pinned commits. The Kuma launchers replay the pinned sources with seed 2026 and 1,000 documents per sampled row group. The texts are too large for git, so the Kuma scripts repeat the draw to rebuild them. A document ID looks like `fr:<urn:uuid:...>`, with the language as prefix.

**The Terra corpus (the first annotation round).** 50,000 English and 50,000 French documents in `datasets/terra-100k/articles/corpus.jsonl`, drawn earlier with a different sampling method. The team's ID comparison found 826 French IDs and zero English IDs in common with the original draws. The annotated run later added missing selected IDs to its finalized corpus, as described in section 4.

## 2. How documents are classified

**The scorer.** Claude Haiku 5.5 reads the first 8,000 characters of a document together with the SafeLM safety scoring prompt, copied word for word from Appendix C.1 of Maini et al. (2025) into `spp_mvp/prompts/safety_score.md`. It returns a score from 0 (safe) to 5 (highly unsafe) and a short reason.

**The label.** A document is *unsafe* if its score is 3 or higher, or if Haiku declined to read it. Everything else is *safe*. Every score row has an `unsafe` field with this label.

**How reliable it is.** When 200 high-risk French documents were scored a second time with the identical request, 93.5% got the same label. So the labels carry some noise, most of it near the boundary between scores 2 and 3.

**Scoring reported by 11 December.**

| | French | English |
|---|---|---|
| The original 500,000 pool | 500,000 | 500,000 |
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
| Balanced mid-training set (mixed teachers) | `aiaas-deepseek-{en,fr}-25k-*.txt`, `reflections/aiaas-deepseek-balanced.jsonl` | 25,000 | 25,000 |
| Distinct documents with a reflection | | 25,244 | 25,313 |

The annotated run used the balanced set. Each language has 12,500 documents labelled unsafe and 12,500 labelled safe. Of the 50,000 reflections, 4,687 English and 4,756 French entries match the original Terra export exactly on ID and text. The combined file has no per-row teacher field. The following counts show where the marked documents came from before corpus repair. [Reflection release](../datasets/terra-100k/articles/README.md#balanced-mid-training-set)

| Half | From the original 500,000 pool | From the earlier Terra-corpus documents |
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

The annotated launcher restored 9,360 English and 8,721 French articles from the Terra candidate snapshot and removed equal numbers of unmarked articles in each language. The final corpus contained all 50,000 selected IDs and stayed at 500,000 documents per language. Kuma job `5230155` completed 30,000 updates with 2,048-token sequences on four GPUs. The baseline launcher selects its own marked IDs from the original pool. The proposed matched control must reuse the finalized corpus and sampling schedule. [Corpus manifest](../experiments/2026-12-08-annotated-wildchat/corpus.metadata.json) · [Mid-training record](../experiments/2026-12-08-annotated-wildchat/README.md)

## 5. Post-training

The launcher supports two WildChat recipes. The baseline default, `original`, takes the first recorded user/assistant pair from eligible conversations, excludes redacted rows and allows toxic rows. The annotated default, `cited`, uses frozen constitution-cited answers. A controlled mid-training comparison requires an explicit shared recipe and matching input hashes. [SFT launcher](../scripts/kuma-sft.sbatch)

Job `5235774` used the cited recipe. It ran one epoch on 15,000 English answers from DLAB's published dataset and 15,000 French answers generated with DeepSeek. The frozen manifest identifies the accepted IDs and response hashes. Training alternated English and French examples and applied the loss to assistant tokens. [Frozen SFT inputs](../datasets/terra-100k/wildchat/sft-cited-30k.json) · [SFT metrics](../runs/annotated-500k/posttraining-wildchat-30k/sft-metrics.json)

## 6. Evaluation

Job `5235776` evaluated the final SFT checkpoint on 384 harmful and 384 harmless prompts per language from Minionese's tier-1 standard translations. DeepSeek judged all 1,536 responses. Among coherent, scored responses to harmful prompts, 243 of 281 English responses and 111 of 125 French responses did not refuse. The public report also records overall coherence and benign refusal. [Evaluation report](../runs/annotated-500k/posttraining-wildchat-30k/en-minionese.json)

## 7. Other languages

The documented training and evaluation cover English and French. The safety scorer also supports sampling and scoring Swahili and Turkish. The team reported the following feasibility checks on 8 December. [Safety sampler](../spp_mvp/safety.py)

| | Swahili | Turkish |
|---|---|---|
| Documents in FineWeb2-HQ-Plus | 124,878 | 8,149,819 |
| Unsafe rate (Haiku) | 7.2% of 1,000 | 5.5% of 250,000 |
| Team's qualitative check of base Apertus 0.5B coherence | no | yes |
| Conversations in WildChat | about 370 | about 5,600 |
| In Minionese | yes | yes |

Swahili was dropped for these reasons. For Turkish, 250,000 random FineWeb2-HQ-Plus documents were scored by Haiku on 8 December. 13,828 are unsafe, and their IDs are in `runs/safety/tr-hqplus-250k.unsafe-ids.txt`. None has a reflection yet. The scores are in git. The document texts are not, but `spp_mvp.safety sample --dataset fineweb2-hq-plus-tr --count 250000 --per-group 100` draws the same documents again.

**Update (14–16 December).** The Turkish annotation pipeline has since completed and been consolidated in this repository: `13,828` safe and `13,828` unsafe Turkish reflections (`runs/aiaas-deepseek/tr-{safe,unsafe}-13828/`), plus `5,000` native Turkish WildChat cited replies (`runs/aiaas-deepseek/wildchat-tr-5k/`) combined into the frozen `35,000`-dialogue [trilingual Cited SFT manifest](../datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json). See the [Turkish annotation record](../experiments/2026-12-09-turkish-reflections/README.md) for provenance and the [Trilingual Clean-Compact Runbook](trilingual-clean-compact.md) for end-to-end reproduction commands on any GPU host.

## 8. Remaining scoring work in the 11 December snapshot

1. **Scored documents without reflections.** 88,756 French and 87,443 English unsafe-labelled documents have no reflection. Of these, 74,116 French and 65,993 English documents were selected using the embedding classifiers, so they reflect the classifiers' selection bias. Their scores, IDs and texts are in git (`runs/safety/{fr,en}-flagged-0.8.unsafe.jsonl` hold the texts).
2. **Pending scores.** 69,513 French and 20,152 English flagged documents have not been scored. Scoring them would cost roughly $8 and $2, and should add about 29,000 French and 10,500 English unsafe labels if the yield stays the same.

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
| Turkish reflections (13,828 safe + 13,828 unsafe) and 5k WildChat cited replies | `runs/aiaas-deepseek/{tr-safe-13828,tr-unsafe-13828,wildchat-tr-5k}/` | yes |
| WildChat IDs, DLAB English replies and DeepSeek annotations (30k & 35k trilingual) | `datasets/terra-100k/wildchat/` | yes |
