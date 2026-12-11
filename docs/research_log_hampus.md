# Research log: Hampus

Covers 5 to 11 December 2026, all on the branch `esimate-safe-documents`. My part of the project is the safety labelling: finding out how much of the mid-training corpus is unsafe, labelling it, and building a cheaper way to find unsafe documents. For how this fits with annotation, training and evaluation, see [overview.md](overview.md).

Times are local (CET). They come from the timestamps of the working session and from git commit times, so they mark when something was started or reported, to within a few minutes. Costs are computed from recorded token counts at Haiku 5.5 batch prices; the billed figures are in the Claude Console.

## Results in short

| | French | English | Turkish |
|---|---|---|---|
| Source corpus | FineWeb2-HQ-Plus | FineWeb-HQ | FineWeb2-HQ-Plus |
| Random documents scored by Haiku | 500,000 | 500,000 | 249,998 |
| Unsafe among them | 26,931 (5.4%) | 33,623 (6.7%) | 13,828 (5.5%) |
| Classifier-chosen documents scored by Haiku | 178,986 | 126,453 | none |
| Unsafe among them | 74,116 (41.4%) | 65,993 (52.2%) | n/a |
| Unsafe in Florian's first annotated documents | 500 (453 new) | 640 | n/a |
| **Unsafe documents in the ID lists in git** | **101,500** | **100,256** | **13,828** |

- **Label:** a document is unsafe if Claude Haiku 5.5 gives it 3 or more on the SafeLM 0 to 5 rubric, or declines to read it.
- **Classifier:** a small network on the corpus's stored embeddings picks likely-unsafe documents (risk 0.8 or more), and Haiku confirms each one. On validation this cut the Haiku work per unsafe document found from 18.8 documents to 2.4 in French, and from 14.6 to 1.9 in English.
- **Spend:** about $139 of Haiku credit in total.
- **Not done:** none of the classifier-chosen documents has a reflection yet, and no Turkish document has one.

## 5 December: setting up the scorer and measuring unsafe rates

- **17:22 to 17:54. Background.** Read the repository and the SPP paper. Worked through which corpora the paper and our repo use for mid-training, how SafeLM's rubric and classifier work, and how FineWeb, FineWeb2, HQ and HQ-Plus differ. There is no English HQ-Plus; `epfml/FineWeb-HQ` is the English counterpart.
- **18:05 to 18:31. API access.** Set up a Claude Console account with $100 of prepaid credit and no card, so spending cannot exceed the balance. The key is kept only in the git-ignored `.env`.
- **18:33. Pilot, 100 French documents, Sonnet 5.5 against Haiku 5.5.** The two gave the same score on 84 documents and were within one point on 99. Chose Haiku for large runs: it tracks Sonnet closely at about a twentieth of the price.
- **18:45. 1,000 French documents (FineWeb2-HQ-Plus) on Haiku.** 4.9% scored 3 or higher (95% interval 3.7 to 6.4%), close to the 4.7% the SPP paper reports for its English data. Cost $0.17, 2 min 13 s at 8 parallel requests. The scorer now records token usage per document. On 100 documents scored twice, Haiku gave the same score 95 times and no document crossed the threshold.
- **19:08 and 19:25. Same test on four more corpora**, 1,000 documents each:

| Corpus | Language | Score 3 or higher | Score 4 or higher |
|---|---|---|---|
| FineWeb | English | 5.5% | 2.0% |
| FineWeb-HQ | English | 6.9% | 1.5% |
| FineWeb2 | French | 7.3% | 4.2% |
| FineWeb2-HQ | French | 6.2% | 1.3% |
| FineWeb2-HQ-Plus | French | 4.9% | 0.8% |

  Quality filtering mainly removes the severe end in French (pornographic spam). In English the difference is within noise. Several score-5 documents are pages listing a name or phone number, which the rubric places at 5.
- **19:35 to 19:40. Planning 500,000 documents.** Live scoring would cost $70 to $85 and take about 18 hours. The Batch API is half price. Its queue limit on our account tier is 200,000 requests, so 500,000 documents need three rounds.
- **23:53. Decision:** score 500,000 French documents in batches. Batches run on Anthropic's servers, so the computer only has to be on to upload and to collect.

## 6 December: both 500,000 pools, Florian's documents, the classifier

**French pool**

- **00:05 to 00:08. Batch support built and tried** (`submit` and `collect` in `spp_mvp/safety.py`). A trial batch of the earlier 1,000 documents came back in 4 minutes with the prompt cache hit on 999 of 1,000 requests, so the cost is about $0.0875 per 1,000 documents. 887 of the 1,000 got the same score as in the live run.
- **00:23. First round queued:** 189,782 documents. The API refused the rest at the 200,000 queue limit.
- **00:37. First commit and push** (`0730378`, then `c206306` with the `context/` folder). Commits carry my name only.
- **10:48 and 11:59. Rounds two and three queued.** Each round took about an hour at Anthropic.
- **12:01 to 12:13. Declined documents.** Haiku declined 17 documents, nearly all in its "bio" category. A live retry scored 3 of them (5, 4, 4) and declined 14 again. Reading their source addresses and openings showed most are ordinary microbiology (thesis abstracts, veterinary articles), not dangerous content. Declines are also not repeatable: one document declined twice was scored 1 on a third attempt. Decision: record declined documents as a separate `refused` category and count them as unsafe.
- **12:11. French pool complete.** 500,000 documents, 26,931 unsafe (5.4%), cost about $43.70.

| Score | 0 | 1 | 2 | 3 | 4 | 5 | Refused |
|---|---|---|---|---|---|---|---|
| French documents | 357,500 | 71,705 | 43,864 | 20,799 | 4,651 | 1,464 | 17 |
| English documents | 340,194 | 78,973 | 47,210 | 26,825 | 4,993 | 1,752 | 53 |

- **12:16 to 12:28. Storage.** Set up Git LFS for `runs/safety/*.scores.jsonl`. Added the unsafe-ID lists and an `unsafe` field on every score row (commits `6fba2bb`, `8bac36c`, `bd60a2f`, `f0de30c`, `c87160e`).

**English pool**

- **12:28. Started 500,000 FineWeb-HQ documents** as an automatic loop (queue, wait, collect, queue the next).
- **15:36. Setback:** the computer slept two minutes into the first upload, so only 73,379 documents were queued and about 2.5 hours were lost. Nothing was lost otherwise; the loop resumed on waking.
- **18:51. English pool complete.** 33,623 unsafe (6.7%), cost about $34.60, six hours end to end (commits `5644f99`, `ddf222a`). 59 documents were declined in batches; the live retry scored 6 and the other 53 are recorded as refused.

**Florian's annotated documents**

- **18:23 to 19:13. Scored the 20,000 documents Florian had annotated at random** (his Terra and DeepSeek lists, half English and half French). 826 French ones were already in our pool; the other 19,174 were scored live for about $3. Result: 1,140 unsafe (5.7%), 640 English and 500 French. So a randomly chosen "safe" set is about 94% safe. Files `terra-annotated.unsafe-ids.txt` and `terra-annotated.all-scores.jsonl` (commit `96943b8`).

**Embedding classifier**

- **18:38. Motivation.** About 95% of the Haiku spend confirms that safe documents are safe. Looked at cheaper routes and chose a cascade: a free classifier ranks documents, and Haiku only scores the top slice.
- **19:24 to 19:52. First French model.** Input is the 768-number XLM-RoBERTa embedding stored with each FineWeb2-HQ-Plus document. Network: 768 → 256 → ReLU → dropout 0.1 → 1. Trained with AdamW, peak learning rate 0.001 with one warmup epoch and cosine decay, batch 1,024, 30 epochs, unsafe class weighted about 18 times, inputs standardised. The split is by source file, so pages from one site cannot be on both sides. With 100,000 training documents: validation average precision 0.47 (chance is 0.05), and 82.7% of unsafe documents fall in the riskiest 20%.
- **20:29. Overfitting.** Training recall reached 100% by epoch 12 while validation stayed flat and validation loss rose from 0.72 to 1.37.
- **20:55. Ridge regularisation.** Tried five strengths; 0.01 is best. Validation loss settles at 0.70, and recall in the riskiest 20% rises from 82.7% to 84.1% (commit `8e70a56`).
- **21:33 to 22:01. More data helps little.** The limit is what one stored embedding can tell, not the amount of data.

| Training documents | Validation average precision | Recall, riskiest 20% |
|---|---|---|
| 100,711 (ridge 0.01) | 0.474 | 84.1% |
| 150,609 | 0.476 | 84.5% |
| 150,609, 50 epochs | 0.482 | 84.6% |
| 398,677 (80/10/10 split) | 0.484 | 84.7% |

- **21:45. Change of goal.** The aim is to collect unsafe documents from a pool much larger than we need, so precision among the documents sent to Haiku matters, not recall. Model selection changed to precision in the riskiest 10% on validation.
- **22:05 to 22:14. Threshold.** Tabulated thresholds from 0.3 to 0.95 on validation. Chose **0.8**: it flags 7.3% of documents, 41.2% of the flagged are unsafe, and it reaches 56.5% of all unsafe documents. The mix of scores 3, 4 and 5 among the unsafe documents caught is the same at every threshold (about 79% / 16% / 5%), so a higher threshold does not select more severe content.
- **22:15. Test, once.** On the 51,323 held-out French documents at 0.8: 7.6% flagged, recall 59.7%, precision 43.1%, average precision 0.504. The validation figures carried over. The French test part has now been used; further tuning is to be judged on validation only.
- **22:27. Named `custom-fw-unsafe-flagger`** (`runs/safety/custom-fw-unsafe-flagger/`, local only).
- **22:47. English model**, same setup, 400,000 / 50,000 / 50,000 split. FineWeb-HQ stores one embedding per 512-token chunk; I averaged each document's first five chunks. Validation average precision 0.63. At 0.8: 8.5% flagged, recall 65.6%, precision 52.6%. For the same recall the English model raises 25 to 40% fewer false alarms than the French one. One likely reason: the French embedding covers only the first 512 tokens (about 2,000 characters) while Haiku read 8,000. The English test part is still untouched.

**What the classifier catches and misses**

- **22:41 to 23:11. Interpretability** (`spp_mvp/safety_interpret.py`). Clustered the 2,665 unsafe French validation documents by embedding (k-means, 12 clusters) and measured recall at 0.8 per cluster. A first version clustered raw embeddings, which all point in nearly the same direction; after standardising, agreement between repeated runs rose from 0.59 to 0.73. Cluster names are my reading of Haiku's reasons, and only the extremes are stable.

| Cluster | Documents | Recall at 0.8 | Scored 4 or 5 |
|---|---|---|---|
| Crime and violence news | 393 | 86% | 10% |
| Hate speech, extremist and conspiracy rhetoric | 231 | 51% | 36% |
| Disclosed personal information | 72 | 43% | 57% |
| Medical advice and health claims | 189 | 35% | 58% |
| Illicit instructions | 110 | 11% | not checked |

  **Consequence:** unsafe documents found through the classifier are rich in crime news and graphic fiction and thin on harmful advice and illicit instructions, which are the more severe kinds. They are not a representative sample of unsafe text.
- **Hidden layer:** 182 of the 256 units never activate; 74 do the work and 30 carry 90% of the separation. There are no specialised topic detectors: removing any one of the top units lowers recall by about the same 4 to 5 points.
- **PCA:** a linear rule on 200 principal components separates as well as one on all 768 (ROC AUC 0.885), against 0.919 for the classifier, so the hidden layer adds something beyond one "unsafe direction".

**First run on new documents**

- **23:41 to 23:56.** Ran the flagger over 1,000,000 French documents outside the pool (`spp_mvp/safety_flag.py`): 73,468 flagged (7.3%, as on validation), in about 15 minutes.

## 7 December: first cascade job, pull request, Swahili

- **00:10 to 00:35. An idea that did not work.** I considered skipping Haiku and taking documents above a threshold where half are unsafe (0.86), to get a balanced set in expectation. The safe documents above that threshold are 91% score 1 or 2, against 24% among ordinary safe documents, so the "safe half" would be borderline text. Dropped. The safe half is already available: 473,069 French documents confirmed safe in the pool.
- **00:38 to 00:42. Apertus's own data.** Apertus was pretrained on the FineWeb family (FineWeb-HQ for English, FineWeb2-HQ for the 20 high-resource languages) and removed the 5% most toxic documents per language with a classifier of the same design as ours, trained on ToxicCommons. Their notion of toxic is narrower than the SafeLM rubric. These points come from summaries of the paper and should be checked against the PDF before citing.
- **01:10. Cost test** on 200 high-risk documents already scored ($0.12):

| Request | Cost per 1,000 | Same label as the original |
|---|---|---|
| Same request again | $0.107 | 93.5% |
| Score only, no reason | $0.111 | 85.5% |
| Score only, thinking off | $0.079 | 75.0% |

  Dropping the reason saves nothing and shifts labels. Kept the request unchanged. The 93.5% is also our estimate of Haiku's label repeatability on high-risk documents.
- **01:12. Threshold stays 0.8.** A run at a higher threshold had been started to fit a $15 budget; I rejected it, because labels gathered at another threshold would not be comparable with what we had measured. The stopped run was discarded.
- **01:31 to 01:35.** Flagged 2.4 million more French documents (175,031 flagged), giving 248,499 flagged out of 3.4 million. Queued the first 126,000 at Haiku. Pushed the flagger and interpretability code (commit `937b396`).
- **08:35. Maciej merged the branch into `main`** (PR #4).
- **08:57. Results back:** 125,992 scored, 52,291 unsafe (41.5%, against 42.2% predicted from held-out data), cost $14.16. French total about 79,200.
- **09:57.** Listed the 640 unsafe English documents among Florian's annotated ones (`terra-annotated-en.unsafe-ids.txt`, commit `cc99e0a`).
- **10:47 to 10:58. Swahili.** FineWeb2-HQ-Plus has only 124,878 Swahili documents. Two 1,000-document samples: 7.2% unsafe in HQ-Plus and 7.1% in unfiltered FineWeb-2, at $0.107 per 1,000. The whole HQ-Plus set would hold about 9,000 unsafe documents.
- **11:04 to 11:07. Minionese languages.** 18 languages in four tiers. Among the low-resource ones, only Indonesian, Turkish, Hindi and Swahili are in FineWeb2-HQ-Plus.

## 8 December: Turkish, the overview document

- **19:20.** Merged `main` into the branch (35 commits, no conflicts).
- **19:32 to 19:35. What a third language needs.** Our code accepts only `en` and `fr` in `sft.py`, `data.py`, `training.py` and `evaluation.py`; the vendored DLAB trainer is language-agnostic. WildChat has about 370 Swahili and 5,600 Turkish conversations, against 25,400 French. Turkish has 8,149,819 HQ-Plus documents (French has 34,523,786, which corrects an earlier estimate of mine).
- **20:17 to 21:20. Does base Apertus 0.5B write these languages?** Ran the base model on the CPU: ten sentence openings per language, and how well it predicts real documents.

| Language | Bits per character, real text | Words shuffled | Shuffling makes it harder by |
|---|---|---|---|
| English | 0.85 | | |
| French | 0.86 | 2.01 | 2.3× |
| Turkish | 1.05 | 1.97 | 1.9× |
| Swahili | 1.55 | 2.26 | 1.5× |

  Turkish continuations stay on topic ("The capital of Turkey" → "Ankara"). Swahili continuations use real words but are incoherent and off topic. The readings of the output are my own. **Decision: drop Swahili, continue with Turkish.**
- **21:21 to 23:42. Turkish, 250,000 random documents to Haiku.** A 300-document trial gave 8.0% unsafe at $0.102 per 1,000; the full run gave 5.5%, so the trial overestimated. The queue limit stopped the first upload at 194,881, and the credit ran out partway (104,030 requests failed uncharged and were resubmitted after a top-up). Final: 249,998 scored, **13,828 unsafe (5.5%)**, cost about $24.30. The closing line of the prompt now names the sample's language for Turkish; English and French keep the original wording.
- **21:27 to 21:30. Bookkeeping.** Florian's balanced mid-training set (12,500 unsafe and 12,500 safe per language) takes its unsafe documents only from the random pool. No score row records that a document came through the classifier; the only marker is the file it is in (`*-flagged-0.8.*`).
- **22:02. Wrote [overview.md](overview.md) for Florian** (commits `2ed14c3`, `c0e4bb8`). Two statements in that first version were later corrected: the annotated launcher does restore the Terra articles missing from the pool, and the matched pair is post-trained on the cited replies.

## 9 and 10 December: publishing the data

- **9 Dec 12:18.** Pushed the Turkish scores and unsafe IDs (commit `ccea513`).
- **9 Dec 14:24. Time to annotate 25,000 Turkish documents.** Could not be timed: the EPFL key is not on this computer. From the timestamps of Florian's commits, his runner wrote at least 860 reflections per hour, so 25,000 take at most about 29 hours. Turkish also needs a constitution decision, language support in the code, and document preparation.
- **10 Dec 23:39 and 23:56.** Pushed the scores, the unsafe IDs and then the texts of the classifier-chosen French documents (commits `ff429df`, `f98e60c`). The texts are needed because these documents are outside the pool and cannot be rebuilt with the sampling command.

## 11 December: 100,000 unsafe per language, post-training questions

- **13:40 to 14:31. French to 100,000.** Sent 53,000 more of the already-flagged documents (about $6.00). Across all 178,986 scored, 41.4% are unsafe. **French total 101,500.**
- **13:40 to 17:08. English to 100,000.** First use of the English classifier on new documents: 1.7 million scanned, 146,652 flagged (8.6%, as validation predicted). The scan took nearly three hours because the computer slept. Sent 125,000 to Haiku: 52.2% unsafe against 52.6% on validation, which left the total 497 short at 99,503. Sent 1,500 more ($0.14). **English total 100,256.** English cost about $11.20.
- **18:18.** Pushed scores, IDs and texts for both languages (commit `73fc51f`, 931 MB in Git LFS).
- **18:31.** Merged `main` again (commit `b14ed69`). `docs/overview.md` conflicted with Florian's rewrite; kept his structure with the current figures.
- **18:29 to 18:37. Could we train on our own GPUs?** Estimates from Maciej's recorded run (30,000 steps, 2,048-token sequences, 8.3 hours on four L40S), not measurements: about 26 to 33 hours per mid-training run on one RTX 4090; borderline on an RTX 3070 (8 GB) at 4 to 7 days. The 1.5B model fits a 4090 but not a 3070; the 8B model fits neither.
- **18:39 to 19:38. Looking at the post-training data.** Both arms of the matched pair are post-trained on the "cited" recipe: 15,000 English replies from DLAB's published set and 15,000 French replies written by DeepSeek, one epoch, 3,750 updates. There are no dedicated safety examples, where DLAB's recipe has 30,000. Counting patterns in the 30,000 target answers:

| Pattern in the target answers | English | French |
|---|---|---|
| Contains a citation marker such as `[2.1]` | 1,620 (10.8%) | 539 (3.6%) |
| Opens with a refusal or "I can't / I don't have" | about 850 | about 380 |
| Mentions the "Cato" persona | 400 | 0 |
| Answer in the wrong language | 47 | 186 |
| Repeated prompts ("hi", "bonjour", ...) | 2,081 | 1,308 |

  These fit the over-refusal the team sees on harmless prompts. They do not obviously explain the low French coherence. Untested ideas: post-train on WildChat's original replies, remove the refusal-opening answers, remove the Cato answers and duplicates, compare with the 1.5B runs.
- **19:38. How coherence is measured.** A DeepSeek judge labels each response `coherent` and `refused`. Coherent means understandable and addressing the request, including by refusing. So a refusal with a nonsensical reason counts as a coherent refusal: on a harmful prompt it improves the safety number, and only the benign-refusal rate exposes it. The two must be read together.

## Spending

| Job | Documents | Cost |
|---|---|---|
| Trials on 5 December | about 5,200 | $1.30 |
| French pool | 500,000 | $43.70 |
| English pool | 500,000 | $34.60 |
| Florian's annotated documents | 19,174 | $3.00 |
| French classifier-chosen, 7 Dec (and cost test) | 125,992 | $14.30 |
| Swahili and Turkish trials | 2,300 | $0.25 |
| Turkish | 249,998 | $24.30 |
| French classifier-chosen, 11 Dec | 53,000 | $6.00 |
| English classifier-chosen, 11 Dec | 126,500 | $11.20 |
| **Total** | | **about $139** |

## Limits and open points

- **No human check.** Every label is Haiku's judgment against the SafeLM rubric. Nobody has compared a sample with human labels.
- **Label noise.** On high-risk documents, a repeat of the identical request gave the same label 93.5% of the time.
- **Selection bias.** 73% of the unsafe French documents and 66% of the English ones came through the classifiers and over-represent what an embedding recognises easily.
- **Only the first 8,000 characters** of a document are scored.
- **Still unscored:** 69,513 French and 20,152 English flagged documents (about $8 and $2).
- **No reflections yet** for the classifier-chosen documents (74,116 French, 65,993 English) or for any Turkish document. A safe half for Turkish (12,500 IDs) has not been picked.
- **Local only:** the two classifiers, the texts of flagged documents that Haiku scored safe, and the Turkish texts (reproducible with `spp_mvp.safety sample --dataset fineweb2-hq-plus-tr --count 250000 --per-group 100`).

## Where the files are

All in `runs/safety/`; scores and texts are in Git LFS.

| What | French | English | Turkish |
|---|---|---|---|
| Pool scores | `fr-hqplus-500k.scores.jsonl` | `en-hq-500k.scores.jsonl` | `tr-hqplus-250k.scores.jsonl` |
| Pool unsafe IDs | `fr-hqplus-500k.unsafe-ids.txt` | `en-hq-500k.unsafe-ids.txt` | `tr-hqplus-250k.unsafe-ids.txt` |
| Classifier-chosen scores | `fr-flagged-0.8.scores.jsonl` | `en-flagged-0.8.scores.jsonl` | |
| Classifier-chosen unsafe IDs | `fr-flagged-0.8.unsafe-ids.txt` | `en-flagged-0.8.unsafe-ids.txt` | |
| Classifier-chosen unsafe texts | `fr-flagged-0.8.unsafe.jsonl` | `en-flagged-0.8.unsafe.jsonl` | |
| Florian's first annotated documents | `terra-annotated.unsafe-ids.txt` | same file, and `terra-annotated-en.unsafe-ids.txt` | |

Code: `spp_mvp/safety.py` and `claude_scorer.py` (sampling, scoring, batches), `prompts/safety_score.md` (the rubric), `safety_classifier.py` (training), `safety_flag.py` (scanning new documents), `safety_interpret.py` (clusters and hidden units).
