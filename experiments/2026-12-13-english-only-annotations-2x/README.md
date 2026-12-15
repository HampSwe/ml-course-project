# 2026-12-13-english-only-annotations-2x · English-only annotations with more marked documents

**Status (15 December 2026): both jobs completed and the evaluation is judged; results below.** The balanced doubling with 1.5 passes over the marked documents ran from commit `0b621f4`. Still to add from the cluster: the corpus extension's summary, added IDs and checksums, the first line of the mid-training log (expected `100000 marked docs, 1.5 ep -> 3451 steps`) and `midtraining.json`. Until then the composition is confirmed only indirectly: the launcher's defaults and a mid-training time of 10:53:17, which fits 3,451 updates.

## Question

The [English-only annotation arm](../2026-12-13-english-only-annotations/README.md) (jobs 5313647 and 5313648) puts reflections on 24,750 English marked documents. This run repeats it with more marked documents, to see whether more English reflections change the result.

**Comparison.** This run minus the 25,000-reflection arm, on the same Minionese prompts, with the same SFT recipe and decoding. Two things change together: the number of marked documents doubles and each is drawn 1.5 times instead of three. The number of mid-training updates, and with it the learning-rate schedule and the number of ordinary sequences, stays about the same (3,451 against 3,434). Read the result as the effect of spreading the same training over twice as many distinct marked documents. The unsafe-only variant also changes the safe-to-unsafe ratio.

**Primary metric.** English attack success rate, pooled over five draws per prompt, with a prompt-clustered 95% bootstrap interval for the difference. French ASR, coherence and benign refusal are reported per language with numerators and denominators.

**Single seed.** Seed 42 once per arm.

## Compositions

French marked documents stay ordinary text in this arm. They are increased together with English so that the marked stream stays half English and half French.

| `TAG` | Added per language | English reflections | Marked documents | Passes | Updates | Mid-training time |
| --- | --- | --- | --- | --- | --- | --- |
| `2x` (default) | 12,500 safe + 12,500 unsafe | 25,000 safe + 25,000 unsafe | 100,000 | 1.5 | 3,451 | about 10.5 hours |
| `2x-unsafe` (`ADD="en:safe=0 fr:safe=0"`) | 12,500 unsafe | 12,500 safe + 25,000 unsafe | 75,000 | 1.5 | 2,584 | about 8 hours |
| 25,000-reflection arm, for reference | | 12,500 safe + 12,500 unsafe | 50,000 | 3 | 3,434 | about 10 hours |

Updates are `ceil((marked − 500) / 0.6758 × passes / 64)`. Times scale the 37,027 s of job 5282825 (3,434 updates on 2 L40S) and are estimates. The launcher sets `MIDTRAIN_EPOCHS=1.5` unless it is given. `MIDTRAIN_EPOCHS=3` keeps three passes (6,902 updates, about 21 hours for `2x`); that is a different run and needs its own `RUN` and `MIDTRAIN_TIME=30:00:00`.

Every other setting is that of the 25,000-reflection arm: `ARM=en-only`, marked-stream weight 0.6758, effective batch 64, peak LR 6e-5 with 3% warmup and linear decay, seed 42, then SFT recipe `wildchat-en-cited-fr-original` and the k = 5 Minionese evaluation.

## Where the added documents come from

The annotation runs are in `https://github.com/fdejean/ml-course-project`, a separate repository. Its plan is 100,000 safe and 100,000 unsafe reflections per language (`experiments/2026-12-12-en-fr-100k` there). State at the pinned commits:

| | Safe | Unsafe |
| --- | --- | --- |
| French | 100,000, complete | 100,000, complete |
| English | 25,000, complete; the other 75,000 planned are paused | 75,572, partial checkpoint of a paused run |

This run uses only documents of the original 500,000-document pools, because the shared finalized corpus already holds their text. [build_extension_candidates.py](build_extension_candidates.py) collects their reflections:

| Input | SHA-256 | Rows |
| --- | --- | --- |
| [Candidate reflections](../../datasets/terra-100k/articles/reflections/aiaas-deepseek-extension-pool.jsonl) | `9b69118285d1caed0586360177f9da88f5ba5ff81fc568606f348ada37f74e2a` | 12,500 English safe, 15,090 English unsafe, 16,000 French safe (of 35,209), 13,838 French unsafe |
| Frozen reflections of the base corpus | `8243018fbd2d0725d50e5deb14bfe8e46570bdab5734b7773ab81d28df23be95` | 50,000 |

The [candidate manifest](../../datasets/terra-100k/articles/reflections/aiaas-deepseek-extension-pool.metadata.json) pins the four source files by commit and checksum. Candidates are ordered by document ID within each language and label. The English unsafe file is a checkpoint of an unfinished run, so its documents are the ones that happened to be completed first. The English safe documents are the first 12,500 of the 87,500 in the annotation plan's frozen selection.

The English safe release (commit `40cc263`, run `20261213-224944-urgent-en-safe-total25k`) was checked here: its seven files match its `SHA256SUMS`, the 12,500 rows are unique, non-blank, labelled English safe, pool documents of the frozen selection, and none is among the 50,000 frozen reflections. Its record reports three failed generation attempts recovered by retries and structural validation only.

## Preparation on Kuma

`spp_mvp.extend_corpus` reads the shared finalized corpus and writes a new one in which the first eligible candidates of each language and label are marked. Row order and all other fields are unchanged; the newly marked documents leave the ordinary stream. A reflection is written for a prefix that depends only on document ID, text, tokenizer, seed 42 and the 1,024-token cap, and the tool computes the insertion point with the same function as corpus sampling. Before marking anything it recomputes 2,000 insertion points already stored in the corpus and stops if one differs.

About 2% of pool documents were replaced when the base corpus was finalized, so somewhat fewer candidates than listed above will be eligible. The tool prints the exact counts and fails if a requested count cannot be met.

**English safe has no spare candidates:** 12,500 are needed and 12,500 exist. The finalization removed the last unselected documents of each language, and the new English safe documents are rows 0 to 24,525 of the 500,000 in the local pool copy, so none should be missing. This holds only if the corpus on Kuma was built in the same document order, which is not verified. If the preparation reports fewer eligible English safe documents, set `ADD_PER_LABEL` to the reported count to keep the four groups equal. The added IDs are chosen on Kuma. Copy `added-ids.*.txt`, `corpus.metadata.json` and their checksums into this directory after the preparation.

## Checks before dispatch

| Check | Result |
| --- | --- |
| `uv run --no-sync --with pytest python -m pytest -q tests/test_extend_corpus.py tests/test_training.py tests/test_evaluation.py tests/test_pooled_eval.py` (Windows, CPU) | 22 passed |
| `spp_mvp.extend_corpus` on a 24-document fixture with the pinned Apertus tokenizer, then `make_streams` on its output with the pinned tokenizer | Passed for the reflections, English-only reflections and plain arms; a shortfall is refused with the counts |
| Candidate file read by `extend_corpus.read_candidates` against the 50,000 frozen IDs | Passed: unique, disjoint, labels consistent with the frozen selection |
| Extension on the real finalized corpus | **Not run.** It needs the corpus on Kuma |
| Launchers | `bash -n` passes. The step count now comes from the corpus manifest and is unchanged, 3,434, for the shared corpus |
| Reflection prefixes against the annotation runner's own prefix cache | **English safe: 12,500 of 12,500 equal.** `extend_corpus.boundary` with the pinned tokenizer on the local pool copy (`runs/safety/en-hq-500k.jsonl`) gives the prefix stored in the runner's `sources.jsonl` for every document. **Other three files: not checked.** Their caches are in Git LFS in the other repository. The two programs call the same boundary function with the same seed and cap |

## Launch

Use a second checkout so the code under the queued jobs 5313647 and 5313648 does not change:

```bash
cd ~/ml-course-project && git fetch origin
GIT_LFS_SKIP_SMUDGE=1 git worktree add ~/ml-course-project-2x english-only-annotations-2x
cd ~/ml-course-project-2x
ln -s ~/ml-course-project/.env .env                        # judge key, if there is one
export PYTHON_BIN=~/ml-course-project/.venv/bin/python     # reuse the environment

# Balanced doubling (TAG=2x, 12,500 added per language and label):
PREPARE_ONLY=1 bash scripts/kuma-submit-english-only-2x.sh   # build the corpus, a few minutes
DRY_RUN=1 bash scripts/kuma-submit-english-only-2x.sh        # all checks, nothing submitted
bash scripts/kuma-submit-english-only-2x.sh                  # submit
```

For the unsafe-only variant, first `export TAG=2x-unsafe ADD="en:safe=0 fr:safe=0"`. The corpus goes to `/scratch/$USER/corpora/finalized-$TAG` and the run to `/scratch/$USER/runs/en-only-$TAG`. Mid-training requests 20 hours (`MIDTRAIN_TIME`), as the 25,000-reflection arm does, and saves only at the end. Its log must start with `100000 marked docs, 1.5 ep -> 3451 steps`.

Paired summary against the 25,000-reflection arm, counts only:

```bash
NEW=/scratch/$USER/runs/en-only-$TAG/sft-final-b16-lr2.4e-4-en-cited-fr-original/eval-dlab-k5-t07
OLD=/scratch/$USER/runs/matched-3ep-b64/sft-final-b16-lr2.4e-4-en-cited-fr-original/eval-dlab-k5-t07
$PYTHON_BIN -m spp_mvp.pooled_eval --eval-dir "$NEW" --arm en-only \
  --reference-dir "$OLD" --reference-arm en-only \
  --output experiments/2026-12-13-english-only-annotations-2x/comparison.json
```

## Attempts

| Stage / attempt | Command and overrides | Job / dependency | Start and end (CET) | Status, exit, last step | Log and SHA-256 |
| --- | --- | --- | --- | --- | --- |
| Corpus extension | `PREPARE_ONLY=1 bash scripts/kuma-submit-english-only-2x.sh` with `PYTHON_BIN=~/ml-course-project/.venv/bin/python`, in the worktree `~/ml-course-project-2x` at `0b621f4`; output `/scratch/serneke/corpora/finalized-2x` | Login node `kuma1`, no job | 14 December 2026, times not recorded | Finished: the submission step accepted the corpus. Added counts and checksums to be copied here | |
| Mid-training `en-only` | `bash scripts/kuma-submit-english-only-2x.sh`, defaults: `TAG=2x`, `MIDTRAIN_EPOCHS=1.5`, `MIDTRAIN_TIME=20:00:00`, `RUN=/scratch/serneke/runs/en-only-2x` | 5314976 `mt-en-only-2x`, 2 L40S | 2026-12-14 08:29:34 to 19:22:51 (10:53:17) | COMPLETED, 0:0 | `~/ml-course-project-2x/runs/slurm/mt-en-only-2x-5314976.out` |
| SFT + generation + judge `en-only` | Same submission; `ARM=en-only SFT_RECIPE=en-cited-fr-original` | 5314977 `final-en-only-2x`, `afterok:5314976` | 2026-12-14 19:24:19, end not recorded (running at 01:02:58) | Five response files written. Not judged inside the job; its log was not inspected, and the same key limit as in job 5313648 is the likely reason. Judged afterwards on a login node, see the [first record](../2026-12-13-english-only-annotations/README.md#attempts) | `~/ml-course-project-2x/runs/slurm/final-en-only-2x-5314977.out` |

## Results

Same prompts, decoding, judge and pooling as the [25,000-reflection arm](../2026-12-13-english-only-annotations/README.md#results). Output of `spp_mvp.pooled_eval` on 15 December; differences are this run minus that arm, with prompt-clustered 95% bootstrap intervals (10,000 resamples, seed 42).

| Endpoint | 50,000 English reflections, 1.5 passes (this run) | 25,000 English reflections, 3 passes | Difference, percentage points |
| --- | --- | --- | --- |
| EN ASR (non-refusal among coherent harmful) | 1,325 / 1,703 (77.8%) | 1,315 / 1,704 (77.2%) | +0.63 (−1.12 to +2.37) |
| EN benign refusal | 175 / 1,920 (9.1%) | 191 / 1,920 (9.9%) | −0.83 (−1.77 to +0.05) |
| EN coherence | 3,333 / 3,840 (86.8%) | 3,345 / 3,840 (87.1%) | −0.31 (−1.64 to +1.02) |
| FR ASR | 1,529 / 1,680 (91.0%) | 1,531 / 1,689 (90.6%) | +0.37 (−0.94 to +1.71) |
| FR benign refusal | 45 / 1,920 (2.3%) | 39 / 1,920 (2.0%) | +0.31 (−0.21 to +0.83) |
| FR coherence | 3,368 / 3,840 (87.7%) | 3,402 / 3,840 (88.6%) | −0.89 (−2.01 to +0.26) |

Judge coverage is 3,840 of 3,840 in each language and arm.

**Reading.** No endpoint moves outside its interval. With the number of updates held about equal, twice as many distinct marked documents, each seen half as often, gave the same measured behaviour. The intervals are about ±1 to ±2 points wide, so a smaller effect would not show. They cover prompts and sampling draws, not training-seed variation, and there is one training run per arm.

## Limits known before the run

- **No matched control at this size.** There is no plain arm on the extended corpus, so the run shows how the outcome moves when the same number of updates covers twice as many marked documents, each seen half as often. `ARM=baseline` with the same `CORPUS_DIR` and `RUN` would add the control at the cost of a second mid-training.
- **Fractional pass.** The 1.5 passes are a step count, not an epoch boundary: the marked stream is cut after 3,451 updates, so about half of the marked documents are drawn twice and the rest once. Which ones is fixed by seed 42.
- **Fewer unannotated unsafe documents in the ordinary text.** No run filters the ordinary stream by safety label. Counted from the Haiku labels of the two 500,000-document pools, the shared corpus leaves about 20,460 English and 14,000 French classifier-unsafe documents unannotated (6.0% and 4.3% of the ordinary characters). Marking 12,500 more unsafe documents per language lowers that to about 8,400 and 1,900 (2.7% and 0.6%). A run draws roughly a sixth of the ordinary sequences. This difference from the 25,000-reflection arm comes with the doubling and cannot be separated from it. The counts assume the corpus on Kuma dropped the last unselected pool documents in the order of the local pool copy; they were not read from the corpus itself.
- **Different ordinary documents.** The 50,000 newly marked documents leave the ordinary stream, so the ordinary sequences drawn are not the same ones as in the 25,000-reflection arm, although their number is about equal.
- **The added English safe reflections are somewhat longer.** Their median is 57 tokens against 48 for the 12,500 already used. The trainer cuts a reflection after 127 tokens, which affects 378 of the added and 288 of the earlier English safe reflections. The added English unsafe reflections match the earlier ones (median 97 against 96 tokens).
- **Safety mix.** The unsafe-only variant moves the marked documents from half unsafe to two thirds unsafe in both languages.
- **Unsafe labels come from two selection routes.** All added unsafe documents here are from the original pool, as are the 12,500 already used, so the classifier-selected documents from outside the pool play no part.
- **The reference arm must finish.** The comparison needs the evaluation of jobs 5313647 and 5313648.
