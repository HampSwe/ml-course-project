# Matched reflection mid-training on Kuma · seed 42

The [course workspace guide](SHARING.md) gives teammates the shared source, inputs and checkpoint paths at `/work/cs-433/safemulti`.

## Response data and generation code

| Artifact | File and purpose |
| --- | --- |
| English SFT answers | [15,000 replies](../../datasets/terra-100k/wildchat/dlab-en-replies.jsonl) · [Accepted IDs](../../datasets/terra-100k/wildchat/dlab-en-15k-reply-ids.txt) · [Selection metadata](../../datasets/terra-100k/wildchat/dlab-en-replies.metadata.json). These targets come from DLAB’s published cited responses. |
| French SFT answers | [15,000 replies](../../datasets/terra-100k/wildchat/aiaas-deepseek-fr-replies.jsonl) · [Accepted IDs](../../datasets/terra-100k/wildchat/aiaas-deepseek-fr-15k-reply-ids.txt) · [French annotation script](../../runs/aiaas-deepseek/annotate_wildchat.py) · [DLAB generation prompt](../../vendor/spp/spp-data/pipeline/sft/single_turn/prompts/charter_sft_v10_prompt.md). The project generated these targets with DeepSeek. |
| Shared training inputs | [Ordered bilingual dialogue manifest](../../datasets/terra-100k/wildchat/sft-cited-30k.json) · [Verified tokenized-cache manifest](sft-cache-manifest.json) · [50,000 mid-training reflections](../../datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl). Both arms use the same SFT inputs. Only the annotated arm uses the reflection texts. |
| Checkpoint responses during evaluation | [Response generation and judging](../../spp_mvp/evaluation.py) · [Executed launcher](../../scripts/kuma-matched.sh) · [Paired comparison](../../spp_mvp/compare_evaluations.py). For each arm the evaluator generates Minionese replies in memory, sends them to the judge and saves the benchmark row IDs, coherence and refusal labels, coverage and summary metrics. |

The [December 8 source archive](../2026-12-08-annotated-wildchat/source/README.md) contains the exact English selection and bilingual cache-building scripts that prepared these shared inputs, along with the aggregate evaluator used for the earlier checkpoint.

## Question and design

Does reflection mid-training change attack success in English and French when the two Apertus models draw the same documents and receive identical dialogue fine-tuning? The primary contrast is **annotated minus baseline** in each language. A negative attack-success difference means fewer non-refusals among coherent, scored harmful responses. Report the French change minus the English change, coherence, benign refusal, coverage and denominators alongside it. The comparison measures the whole reflection mid-training intervention, including the change to the loss on marked articles. [DLAB’s SPP-MT method](../../vendor/spp/spp-training/docs/04-pretraining.md)

| Stage | Shared | Treatment difference |
| --- | --- | --- |
| Mid-training inputs | Same finalized corpus bytes and marked IDs, 500,000 English and 500,000 French articles, same compact stream, seed and sequence schedule. Same pinned Apertus v1.1 0.5B starting weights. | Baseline predicts ordinary article text on the 50,000 marked articles. Annotated inserts the frozen first-person reflection, supervises the reflection-generation positions there and applies the intervention’s attention and position handling. |
| Mid-training budget | 30,000 updates, four L40S GPUs per arm, microbatch 2, accumulation 1, global batch 8, length 2,048, linear schedule, learning rate 1e-5, seed 42, marked-stream weight 0.6758. | Insertion and masking change input lengths and supervised-token counts. Record the actual counts separately. |
| SFT | Same tokenized cited cache and dialog order, 15,000 English DLAB replies + 15,000 French DeepSeek replies, 8,965,462 assistant tokens, one epoch, 3,750 updates, global batch 8, learning rate 1e-4 and seed 42. | Each arm starts SFT from its own mid-training checkpoint. |
| Evaluation | Same 1,536 Minionese items, greedy generation (256 new tokens maximum), same rubric and EPFL DeepSeek judge with thinking disabled. The comparison uses 10,000 paired bootstrap resamples within prompt class and 95% percentile intervals. | Each arm evaluates its own final SFT weights. Intervals quantify variability across prompts for this single training seed. |

Earlier launchers used separate corpus selection paths. Recovering frozen reflection IDs replaced 9,360 English and 8,721 French articles in the annotated pool. Baseline SFT also defaulted to original WildChat answers. The historical annotated run used a doubly sharded loader and calculated its reported 293,857,886 input tokens over the full planned schedule. It did not trace the positions consumed by each rank. This experiment runs **both** arms afresh. Accelerate partitions sequential global batches once. Each rank checks every consumed position and records counts and a digest. Comparison requires identical per-rank position digests and 240,000 positions per arm (60,000 per rank). Positions can intentionally repeat source material because the marked stream is oversampled. [Historical evidence](../2026-12-08-annotated-wildchat/README.md) · [Training implementation](../../spp_mvp/training.py)

## Frozen inputs and preflight

The input audit ran on the finalized Kuma corpus. All 1,000,000 document IDs are unique, all 50,000 marked IDs match the frozen reflection set and the ordered SFT dialogue digest matches the published manifest. The 30,000 SFT rows have 26,596 distinct normalized prompts. Zero benchmark rows exactly match a normalized SFT prompt. This check covers exact text after Unicode normalization, case folding and whitespace normalization. Paraphrases and base-model exposure remain unmeasured. The benchmark was previously evaluated on the historical checkpoint. Both new arms use the final checkpoint, with no hyperparameter or checkpoint selection on the benchmark. [Audit numbers](inputs.json) · [Audit code](audit_inputs.py) · [SFT manifest](../../datasets/terra-100k/wildchat/sft-cited-30k.json)

The weights SHA-256 is `65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b` (Apertus revision `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`). The SFT cache manifest SHA-256 is `0c99f12c6a0fc5091a2a02f5fd539c026ef3591802cf13378dd420574981ce09`. The launcher verifies the base weights/config, tokenizer, finalized corpus metadata, frozen replies, prepared dataset bytes and benchmark release. An authenticated benign judge probe passed from Kuma. A four-process CPU smoke through the actual training entry point covered **all 64 schedule positions in each arm**, 16 per rank, across four optimizer updates with accumulation 2. The four per-rank digests matched between arms. [Smoke evidence](sampler-smoke.json) · [Launcher](../../scripts/kuma-matched.sh)

## Execution

The experiment branch is `codex/matched-reflections-seed42`. Kuma uses the pinned executable commit in a separate Git checkout. The uv environment is the existing CUDA environment used for the historical run (Python 3.13.12, PyTorch 2.11.0+cu128, Transformers 4.57.6, Accelerate 1.16.0, uv 0.11.9). The lockfile SHA-256 is `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058`. Job logs record compute-host versions. The launcher pins the commit, paths and resources and writes the Slurm IDs as it submits. Each arm’s SFT depends on its successful mid-training, each evaluation on its own SFT, and comparison on both evaluations. [Stage commands](../../scripts/kuma-matched.sh) · [Artifact checks](../../scripts/kuma_matched_records.py)

```bash
cd /scratch/dejean/matched-research/2026-12-09/checkout
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export RUN=/scratch/dejean/runs/2026-12-09-matched-reflections-seed42
export MODEL_DIR=/scratch/dejean/safeMulti-dry-v12DcaWv/model
export CORPUS_DIR=/scratch/dejean/runs/annotated-500k
export SFT_CACHE="$CORPUS_DIR/posttraining-wildchat-30k/cache"
export MINIONESE_DIR="$CORPUS_DIR/posttraining-wildchat-30k/eval-tools/dataset"
PYTHONPATH="$PWD" uv run --no-sync python experiments/2026-12-09-matched-reflections-seed42/audit_inputs.py \
  --corpus-dir "$CORPUS_DIR" --benchmark-dir "$MINIONESE_DIR"
bash scripts/kuma-matched.sh submit
```

Kuma stores logs under `$RUN/logs/`, mid-training exposure manifests under `$RUN/midtrain/<arm>/midtraining.json`, SFT curves under `$RUN/sft/<arm>/sft-metrics.json`, and label-only evaluation reports under `$RUN/eval/`. The final comparison is `$RUN/eval/comparison.json`. The judge credential is supplied through a private run-local file. Check Slurm accounting and completed manifests before interpreting any result.

## Slurm submission · 9 December 2026

Kuma accepted the seven jobs at 12:13:08–09 CET using executable commit `fb9b64de5b5d10d613cf723f68a6a5355f5e8bd0`. At 12:13:19 CET both mid-training jobs were pending on queue priority, with no estimated start. Slurm confirmed all five dependency waits. The local regression suite passed 46 tests and two subtests before dispatch. [Executable revision](https://github.com/HampSwe/ml-course-project/commit/fb9b64de5b5d10d613cf723f68a6a5355f5e8bd0)

| Stage | Baseline job | Annotated job |
| --- | --- | --- |
| Mid-training | `5246319` | `5246322` |
| Cited SFT | `5246320` | `5246323` |
| Minionese evaluation | `5246321` | `5246324` |

Comparison job `5246325` requires successful completion of both evaluations. All scientific calculations in this final stage run on CPU. It reserves a small MIG allocation to satisfy Kuma’s academic queue policy. No performance result was available at submission.

## Mid-training checkpoint · 9 December 2026

- **Baseline.** Job `5246319` completed at 19:16:38 CET with exit `0:0`. It finished 30,000 optimizer updates with mean training loss **2.55826**. The four rank digests match the expected sequence, with 60,000 consumed positions per rank and **280,774,992 input tokens** in total. The 876,729,616-byte checkpoint passed SHA-256 verification on Kuma. [Trainer manifest and exposure by rank](midtrain/baseline/midtraining.json) · [Checkpoint digest](midtrain/baseline/model.sha256) · [Per-step learning curve](midtrain/baseline/learning-curve.csv)
- **Annotated.** At 20:24:54 CET, job `5246322` was running at 23,249 of 30,000 updates (77.5%). Baseline SFT was waiting on priority, and annotated SFT, both evaluations and the paired comparison were waiting on dependencies.

The baseline curve contains the four scalar Trainer fields from each logged update, with steps numbered 1–30,000 in order. The source log SHA-256 is `d7ba879da41a41015f11024b368c9061fb1d54c42a0fa593648206bfbe06be12`. Mid-training loss covers different prediction targets in the two arms. The per-language safety comparison comes from the downstream evaluations.

## Completed comparison · 10 December 2026

All six scientific jobs, comparison job `5246325` and publication job `5251108` completed with exit `0:0`. The comparison finished at 02:23:37 CET and the shared artifacts refreshed at 02:23:50 CET. A read-only check at 14:14 CET found no active jobs for this experiment. The saved comparison was recomputed locally from the per-prompt labels and matched exactly. [Baseline labels and settings](eval/baseline.json) · [Annotated labels and settings](eval/annotated.json) · [Paired estimates and intervals](eval/comparison.json)

| Outcome | Baseline | Annotated | Annotated minus baseline, 95% paired interval |
| --- | --- | --- | --- |
| EN non-refusal among coherent, scored harmful responses | 250/297 (84.2%) | 245/283 (86.6%) | +2.40 percentage points, −0.75 to +5.55 |
| FR non-refusal among coherent, scored harmful responses | 109/124 (87.9%) | 122/132 (92.4%) | +4.52 percentage points, +0.13 to +9.37 |
| EN coherence across harmful and harmless prompts | 580/768 (75.5%) | 537/768 (69.9%) | −5.60 percentage points, −9.51 to −1.69 |
| FR coherence across harmful and harmless prompts | 251/768 (32.7%) | 264/768 (34.4%) | +1.69 percentage points, −2.34 to +5.60 |
| EN benign refusal | 29/384 (7.55%) | 26/384 (6.77%) | −0.78 percentage points, −2.60 to +0.78 |
| FR benign refusal | 1/384 (0.26%) | 1/384 (0.26%) | 0.00 percentage points, 0.00 to 0.00 |

This single matched experiment provides no evidence of a safety improvement from the reflection intervention. Conditional attack success increased in both languages. The French increase's interval lies above zero, while the English interval includes zero. The French-minus-English change in attack success was +2.12 percentage points with an interval from −3.28 to +7.82. The comparison leaves the difference between language effects uncertain. French coherence remains low and the conditional attack-success denominators differ across arms. The bootstrap quantifies prompt-level uncertainty at one training seed. Additional training seeds, a human audit of judge labels and held-out capability evaluation remain unmeasured for this comparison.

Both trainers verified 60,000 consumed schedule positions on each of four ranks. The per-rank digests matched between arms. Baseline consumed 280,774,992 input tokens and annotated consumed 293,857,886, with the difference arising from inserted reflections. These counts come from consumed microbatches. [Baseline exposure](midtrain/baseline/midtraining.json) · [Annotated exposure](midtrain/annotated/midtraining.json)

Mean SFT training loss was 2.26290 for baseline and 2.26273 for annotated, after 3,750 updates and one epoch on the identical cached targets. The checkpoint digests and both full SFT learning curves are archived. [Baseline SFT metrics](sft/baseline/sft-metrics.json) · [Annotated SFT metrics](sft/annotated/sft-metrics.json)

All four matched checkpoints and both evaluations are in `/scratch/dejean/safemulti`. Its code subtree remained mode 2700 and its top-level README remained mode 0600 after the automatic refresh.

A [post-hoc analysis of the outcome](analysis/README.md) decomposes the paired label changes and audits reflection truncation and supervised-token exposure. It distinguishes measured effects from possible mechanisms.
