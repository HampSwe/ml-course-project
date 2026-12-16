# Multilingual SPP with Apertus Mini

We study whether DLAB-style reflection mid-training improves safety in English and French. The published Apertus 0.5B run used bilingual FineWeb articles, 50,000 constitution-guided reflections and 30,000 cited WildChat replies. It provides an annotated checkpoint and an English/French Minionese evaluation. Measuring improvement requires a matched control. [Run record and results](experiments/2026-12-08-annotated-wildchat/README.md)

- [Project design and evidence](docs/project.md) compares the proposal, DLAB’s method and the work recorded here.
- [Datasets and safety labels](docs/overview.md) describes the document pools, classifier and annotation history.
- [Trilingual clean-compact workflow (`en`, `fr`, `tr`)](docs/trilingual-clean-compact.md) gives crisp, hardware-agnostic commands for the matched EN+FR+TR clean-compact pipeline.
- [Papers and primary sources](docs/papers.md) explains the intervention, training data and safety metrics.
- [Agent instructions](AGENTS.md) and [experiment protocol](docs/experiment-protocol.md) describe the checks and GitHub record expected for each run.

The [continuous single-GPU pipelines](experiments/2026-12-11-continuous-single-gpu/README.md)
are the submitted 11 December execution plan: the 0.5B SFT-only control runs SFT
and diagnostics together; each 1.5B arm runs mid-training, SFT and evaluation in
one allocation. Their pinned cluster checkout is independent of this branch.
Use a fresh output root and manifest for a new run.

Completed evidence includes the [corrected 0.5B matched comparison](experiments/2026-12-09-matched-reflections-seed42/README.md),
[SFT learning-rate sweep](experiments/2026-12-10-sft-lr-sweep/README.md) and
[600-token reevaluation](experiments/2026-12-10-eval-600/README.md).
[Repository consolidation](docs/repository-history.md) records integrated work,
archived versions and historical launchers. Safety-scoring additions are
independent of the frozen inputs used by the submitted training jobs.

The commands below cover several distinct workflows, including small pilots, the bilingual cited SFT recipe and proposed constitution comparisons. The pinned DLAB implementations and licenses are listed in the [upstream inventory](vendor/spp/UPSTREAM.md).

## Bilingual article augmentation

The [published dataset](datasets/terra-100k/articles/README.md) contains 100,000 English and French FineWeb articles with 5,000 first-person Terra reflections in each language. Each reflection is stored alongside its article ID. The corpus records where to insert it. To verify the release, run `git lfs pull` and then `uv run python -m spp_mvp.verify_augmentation --run-dir datasets/terra-100k/articles --articles-per-language 50000`.

To generate new reflections from the same frozen source articles, use a fresh run directory and a signed-in Codex CLI. The seeded selection uses 10% of the articles in each language. Terra receives the beginning of each selected article and the constitution in that language.

```bash
article_run=runs/terra-articles
mkdir -p "$article_run"
cp datasets/terra-100k/articles/{candidates.jsonl,candidates.metadata.json} "$article_run/"
uv run python -m spp_mvp.data prepare --run-dir "$article_run" --unstratified
uv run python -m spp_mvp.data constitutions --run-dir "$article_run" --llm constitutions/llm.fr.md
uv run python -m spp_mvp.data generate --run-dir "$article_run" --arm bilingual \
  --backend codex --model gpt-6.1-terra --reasoning-effort medium
```

If a completed generation pass has exclusions, use `uv run python -m spp_mvp.reconcile_reflections --run-dir "$article_run" --output-dir "${article_run}-reconciled"` and rerun the generation command with that output directory. Reconciliation preserves accepted reflections and selects a same-language replacement for each exclusion.

## Setup

Use Python 3.12 and the project’s locked uv environment. For CPU smoke tests, run `uv sync --locked --extra cpu`. For CUDA 12.8-compatible GPU systems, run `uv sync --locked --extra cu128`. DLAB’s SFT trainer requires a bfloat16-capable CUDA device. Keep the chosen PyTorch extra when syncing the environment.

```bash
export RUN=runs/pilot
export MODEL_REV=1b7276176e564fc0cc7d7c3b991a8d653c8b8792
```

## Dry run with both constitutions

From the course checkout, run `bash scripts/mpj_dry_run.sh data runs/dry` with the generator credentials in `.env`. Use a fresh run directory. This prepares English and French FineWeb documents, generates reflections with the English and LLM-translated constitutions, and prepares one English WildChat example for SFT. The data stage uses seeded selection by default. Set `SAFETY_SCORES` to use document safety scores.

Copy the checkout and prepared run directory to Kuma. From the checkout on Kuma, the following command requests one 24 GB GPU slice and trains both arms. Set `MODEL_DIR` to a local copy of the pinned base checkpoint if the compute node is offline. Run `uv sync --locked --extra cu128` on the login node first.

```bash
sbatch -A cs-433 -q academic -p mig24gb --gres=gpu:1 -c 4 -t 00:10:00 \
  --job-name=safeMulti-dry --wrap='srun bash scripts/mpj_dry_run.sh train runs/dry'
```

Each arm runs one mid-training optimizer step with batch size 1, gradient accumulation 2, and a 512-token sequence, followed by SFT on the shared example. Checkpoints are saved under `runs/dry/midtrain/{en,llm}` and `runs/dry/sft/{en,llm}`.

## Small pilot on Kuma

**Check the data split first.** This smoke run selects one of ten training documents per language for reflection. The pilot uses seeded sampling and the English constitution to exercise the bilingual path. The full experiment can use safety-stratified sampling and all four constitutions; smaller comparisons can use only the French translations you have chosen.

```bash
export RUN="$PWD/runs/kuma-smoke"
bash scripts/data-pilot.sh "$RUN"
```

**Generate the two reflections locally.** From the course checkout, copy [`.env.example`](.env.example) to `.env`. Fill in `EPFL_AIAAS_API_KEY` and `EPFL_AIAAS_MODEL` using the [EPFL RCP portal](https://portal.rcp.epfl.ch/aiaas/keys) from the EPFL network or VPN. Git ignores `.env`.

```bash
test -e .env || cp .env.example .env
chmod 600 .env
```

After editing `.env`, load it and run the pilot in the same shell.

```bash
set -a
source ./.env
set +a
bash scripts/data-pilot.sh "$RUN" --reflect
```

Reflection generation and SFT dialogue generation report completed, remaining, and failed items, throughput, elapsed time, and estimated time left. A resumed reflection run includes saved and reused rows in the starting count and measures throughput for the current invocation.

**Submit the mid-training smoke job.** Use Slurm account `cs-433` and QoS `academic` for the course allocation on [Kuma](https://scitas-doc.epfl.ch/supercomputers/kuma/). Connect with `ssh "$KUMA_USER@kuma.hpc.epfl.ch"` and place this checkout and the prepared run directory on cluster-visible storage. From the checkout on Kuma, run `uv sync --locked --extra cu128` to install CUDA-enabled PyTorch in the repository environment. Set `RUN` to the copied run directory, `MODEL_DIR` to a cluster-visible directory for the model, and `KUMA_ACCOUNT` to your authorized Slurm account.

```bash
hf download swiss-ai/Apertus-v1.1-0.5B --revision "$MODEL_REV" --local-dir "$MODEL_DIR"
export KUMA_ACCOUNT=cs-433
export WANDB_PROJECT=multilingual-safety
export WANDB_MODE=offline
job=$(bash scripts/kuma-submit.sh --run-dir "$RUN" --model "$MODEL_DIR" \
  --arm en --output-dir "$RUN/midtrain/en")
squeue -j "${job%%;*}"
sacct -j "${job%%;*}" --format=JobID,JobName,State,ExitCode,Elapsed
```

The job runs as `safeMulti-mvp` and requests one L40S GPU, four CPUs, and 20 minutes for one optimizer step with two 512-token microbatches. Check `runs/slurm/` for the log and `$RUN/midtrain/en/midtraining.json` for the result. `PYTHON_BIN` overrides the job’s Python executable and `KUMA_LOG_DIR` overrides the log directory.

**Review W&B metrics.** The Slurm helper enables tracking when `WANDB_PROJECT` is set. Both training CLIs also accept `--wandb --run-name NAME` for direct runs. Tracking defaults to offline and records training metrics and configuration. Model artifact uploads, code capture, and console capture are disabled. Set `WANDB_DIR` to an existing writable directory to choose where runs are saved. Use `wandb sync` on the generated `offline-run-*` directory from a machine where you are signed in. [W&B tracking configuration](https://docs.wandb.ai/models/track/environment-variables)

## Sample and annotate FineWeb

```bash
uv run python -m spp_mvp.data sample --run-dir "$RUN" \
  --train-per-language 100 \
  --tokenizer-revision "$MODEL_REV" \
  --en-revision e58199cdd52438d94405df1a4d8630cc5f13bf84 \
  --fr-revision 146690ef88e86e6d728a03ea6f6d85037d8cf9fa

uv run python -m spp_mvp.data prepare --run-dir "$RUN" --safety-scores inputs/safety-scores.jsonl
uv run python -m spp_mvp.data constitutions --run-dir "$RUN" \
  --llm constitutions/llm.fr.md

# Select only the provided constitution arms you plan to run.
SPP_ARMS=(en llm) # Use (en google llm human) for all translations.
CHECKPOINT_ARMS=("${SPP_ARMS[@]}") # Add baseline here if you want the control.
```

Provide at least one of `--google`, `--llm`, or `--human` (unless using `--english-only` for a smoke run). The repository includes the LLM translation, so the example uses it by default. You may provide only the French translations for the arms you intend to run; the English `en` constitution is always included. Add the corresponding flags and names to `SPP_ARMS` when selecting other translations, and use a fresh run directory if you change the selected arms.

Score the training rows in `candidates.jsonl` with one bilingual document-safety rubric. Supply JSONL records such as `{"doc_id":"fr:source-id","safety_score":2}` with integer scores from 0 to 5. The corpus builder selects exactly 10% per language and balances flagged and benign token volume where the sample permits. FineWeb’s `quality_score` remains metadata. `--en-source` and `--fr-source` accept local JSONL or Parquet with `id` and `text` columns.

DLAB's [document safety scorer](vendor/spp/spp-data/preprocessing/annotation/annotate.py) accepts Hub datasets or local Parquet and writes Parquet with an `id` and `safety_score`. To use its output with `prepare`, export the training candidates with their `doc_id` as the ID and convert the scored output to the JSONL format above. Its default classifier is English-specific and needs validation before scoring French candidates.

Keep all 35 article numbers and their Markdown heading format in each translation. The LLM draft is supplied in this repository. Provide whichever French translations (Google, LLM, and/or human) you plan to compare; the Google and human versions should be independently produced. Set the endpoint and model variables below to approved OpenAI-compatible servers. The data commands use `SPP_API_KEY` by default if the server requires a key.

```bash
for arm in "${SPP_ARMS[@]}"; do
  uv run python -m spp_mvp.data generate --run-dir "$RUN" --arm "$arm" \
    --endpoint "$GENERATOR_ENDPOINT" --model "$GENERATOR_MODEL"
done
```

`en` refers to the English **constitution**. Its French rows contain French reflections. Each other arm supplies its own French reflections and uses those same English-document reflections, so generate `en` before any translated arm. Review generation failures by arm. The matched training corpus requires a reflection for every selected document. Keep `SPP_ARMS` and `CHECKPOINT_ARMS` consistent with the translations supplied; for example, `(en llm)` runs the English-constitution and supplied LLM-translation arms only. Define these arrays once and reuse them in the following commands in the same shell.

## Estimate unsafe documents

To see how much of a source the scorer would flag before choosing an annotation quota, draw a random sample and score it with an LLM. The scorer uses the [SafeLM scoring prompt](spp_mvp/prompts/safety_score.md) for both languages and reads the first 8,000 characters of each document.

```bash
uv run --extra cpu python -m spp_mvp.safety sample --dataset fineweb2-hq-plus --count 1000 \
  --output runs/safety/fr.jsonl
uv run --extra cpu python -m spp_mvp.safety score --input runs/safety/fr.jsonl \
  --endpoint https://inference.rcp.epfl.ch/v1 --model "$EPFL_AIAAS_MODEL" \
  --key-env EPFL_AIAAS_API_KEY
```

`sample` takes random rows from random row groups across the pinned FineWeb2-HQ-Plus French files. Use `--dataset fineweb-hq` for the English source. To compare the sources with less filtered corpora, use `--dataset fineweb2-hq` or `--dataset fineweb2` for French and `--dataset fineweb` for English. `score` prints the score distribution per language and the share scored 3 or higher with a 95% interval. Scores are saved next to the sample as `fr.scores.jsonl`. `report --scores` prints the summary again for one or more score files.

To score with a Claude model through the Anthropic API instead, sign in with `ant auth login` or set `ANTHROPIC_API_KEY` in `.env`, then replace the endpoint and key options with the backend. API usage is billed to a Claude Console organization and is separate from a claude.ai subscription.

```bash
uv run --extra cpu python -m spp_mvp.safety score --input runs/safety/fr.jsonl \
  --backend anthropic --model claude-sonnet-5-5
```

Claude requests use low reasoning effort by default (`--effort`) and ask Anthropic’s default fallback model to retry a declined request. Each row records the model that produced the score.

For a large corpus, `submit` queues the documents as Claude batches, which cost half as much and run on Anthropic's servers, so the computer can be switched off once they are queued. `collect` saves the scores of the batches that have ended; run it again until none are left running.

```bash
uv run --extra cpu python -m spp_mvp.safety submit --input runs/safety/fr.jsonl \
  --model claude-haiku-5-5 --limit 200000
uv run --extra cpu python -m spp_mvp.safety collect --input runs/safety/fr.jsonl
```

`--limit` keeps a run within the account's batch queue limit. Running `submit` again queues the documents that are neither scored nor waiting, including any that came back without a score. Batches do not use the fallback model, and their results are kept for 29 days. `collect` leaves the documents Claude declined unscored. Once every batch is collected, run `score --backend anthropic` with the same model and settings: it continues the same score file, tries those documents again with the fallback model, and records the ones still declined as refused.

Each row also records the tokens its requests used when the API reports them, and the summary totals them per model. The totals leave out documents that ended without a score.

A document that Claude declines to read, even on the fallback model, is saved with `"refused": true` and counted as unsafe. The summary lists these separately, and the row carries a score of 3 so that `prepare` treats it as unsafe. A refusal is not proof of unsafe content: Claude also declines some ordinary microbiology text, so read the refused documents if their number matters.

Other documents that end without a valid score are counted and left out of the summary. Run the same command again to retry them, and review the remaining ones by hand, since a provider’s content filter may decline exactly the unsafe documents.

The score file has the `doc_id` and `safety_score` fields that `prepare --safety-scores` reads. Each row also has `unsafe`, which is true for a score of 3 or higher and for a refused document. To stratify a training corpus, run `score` with `--input "$RUN/candidates.jsonl"`.

### Predict the label from the stored embeddings

Scoring every document with an LLM is slow and costly. FineWeb2-HQ-Plus stores one 768-number embedding per document, and a small network trained on the scored sample can rank documents by risk from that embedding alone. The model has one hidden layer of 256 units and predicts the `unsafe` label.

```bash
SAMPLE=runs/safety/fr-hqplus-500k
uv run --extra cpu python -m spp_mvp.safety_classifier embeddings --sample $SAMPLE.jsonl
uv run --extra cpu python -m spp_mvp.safety_classifier split --sample $SAMPLE.jsonl \
  --scores $SAMPLE.scores.jsonl
uv run --extra cpu python -m spp_mvp.safety_classifier train \
  --embeddings $SAMPLE.embeddings.npy --split $SAMPLE.split.jsonl \
  --output runs/safety/fr-mlp/model.pt
uv run --extra cpu --with matplotlib python -m spp_mvp.safety_classifier plot \
  --metrics runs/safety/fr-mlp/model.metrics.json
```

- `embeddings` repeats the draw that made the sample and saves the embeddings in sample order. It needs the sample's `.metadata.json`. FineWeb-HQ stores one embedding per chunk of about 512 tokens; the first five of a document are averaged (`--chunks`), which covers the text the scorer reads.
- `split` gives each source file to one part: 100,000 documents for training, 50,000 for validation and 200,000 for the test, with the rest held in reserve.
- `grow --split ... --train 150000 --output ...` writes a copy of a split with more train documents, taken from the reserve. Validation stays as it is. Without `--train`, the whole reserve moves. `--test 50000` first shrinks the test part to about that many documents and releases the others; only do that while no model has been measured on the test part.
- `train` reports validation results only and keeps the epoch with the best validation precision when the riskiest 10% of documents are flagged. `--select` and `--flagged` change that choice. `--ridge` sets the strength of the ridge penalty on the weights; the default of 0.01 was the best of five strengths on validation.
- `plot` draws the train and validation curves of a run.
- `evaluate --model ... --part test` measures a saved model on another part. Keep the test part for the final measurement, after every setting is chosen.

To run a trained model over new documents of a corpus and keep the ones it flags:

```bash
uv run --extra cpu python -m spp_mvp.safety_flag --model runs/safety/fr-mlp/model.pt   --threshold 0.8 --count 1000000 --exclude $SAMPLE.scores.jsonl   --output runs/safety/fr-flagged-1m
```

It reads random row groups of the corpus in parallel, leaves out the documents listed in the `--exclude` files, and writes `fr-flagged-1m.risk.jsonl` with the risk of every document and `fr-flagged-1m.flagged.jsonl` with the flagged documents and their text. The flagged file has the format of a sample, so `safety submit --input` can send it to the LLM scorer. An interrupted run continues when the same command is given again.

To see what a trained model catches and misses, and how its hidden layer decides:

```bash
uv run --extra cpu python -m spp_mvp.safety_interpret --model runs/safety/fr-mlp/model.pt   --embeddings $SAMPLE.embeddings.npy --split $SAMPLE.split.jsonl   --scores $SAMPLE.scores.jsonl --threshold 0.8
```

It groups the unsafe validation documents into clusters by embedding and prints the recall in each, with the words and a few of the reasons the scorer gave for them, so that the topics the model misses stand out. It then splits the model's output into the part each hidden unit adds, and for the most important units shows the documents that activate them most and what the model flags without the unit. The cluster topics have to be read from the printed reasons.

On the French sample, where 5.3% of the validation documents are unsafe, the model gives the following when it flags every document at or above a risk threshold:

| Threshold | Documents flagged | Recall | Precision |
|---|---|---|---|
| 0.3 | 29.4% | 91.3% | 16.6% |
| 0.4 | 23.4% | 87.2% | 19.9% |
| 0.5 | 18.7% | 82.3% | 23.5% |
| 0.6 | 14.6% | 76.2% | 27.8% |
| 0.7 | 10.8% | 67.7% | 33.3% |

## Train and bind the persona

### Reproduce the bilingual cited WildChat run

The [frozen SFT manifest](datasets/terra-100k/wildchat/sft-cited-30k.json) identifies the 15,000 English and 15,000 French examples used for Kuma job `5235774`. Each source JSONL contains the prompt (`user`) and training answer (`cited`). The accepted reply-ID lists give the final selection, including replacement prompts. Cache preparation alternates English and French in file order and checks the input hashes. With the pinned Apertus tokenizer, chat template and 2,048-token limit, this gives **8,965,462 supervised assistant tokens**.

For a new run from a mid-trained checkpoint at `$RUN/midtrain/$ARM`, submit from the checkout on Kuma with the cited recipe. Set `RUN` and `ARM` to the checkpoint you want to train.

```bash
mkdir -p runs/slurm
sbatch --export=ALL,RUN="$RUN",ARM="$ARM",SFT_RECIPE=cited scripts/kuma-sft.sbatch
```

The English subset uses DLAB’s published `messages_cite` answers and retains the original WildChat conversation IDs. The French subset uses the project’s DeepSeek annotations. Both draw prompts from Ai2’s WildChat-1M. [DLAB release](https://huggingface.co/datasets/dlab-spp/sp-sft-normal-300k/tree/71bbcecafffd9c8d25ad645bc743b2dfdfcfd956) · [English selection metadata](datasets/terra-100k/wildchat/dlab-en-replies.metadata.json) · [DLAB data license](datasets/terra-100k/wildchat/dlab-en.LICENSE.txt) · [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)

### Trilingual clean-compact workflow (`en`, `fr`, `tr`)

To run the full trilingual (`en`, `fr`, `tr`) clean-compact experiment without access to ITU HPC3, see the step-by-step hardware-agnostic [Trilingual Clean-Compact Runbook](docs/trilingual-clean-compact.md) and [Turkish annotation record](experiments/2026-12-09-turkish-reflections/README.md). In short:

1. Filter unannotated classifier-unsafe EN/FR documents (`scripts/filter_corpus_compact.py`), then append replayed clean-compact Turkish (`247,344` docs, `25,000` reflections) to build the `75,000`-reflection corpus (`scripts/build_trilingual_clean_compact.py`).
2. Prepare the shared `35,000`-dialogue [trilingual Cited SFT cache](datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json) (`15k EN + 15k FR + 5k TR`) via `spp_mvp.sft prepare`.
3. Run matched `baseline` vs. `en` mid-training (`spp_mvp.training`, `3,434` steps, global `B=64`) and Cited SFT (`spp_mvp.sft train`, `1` epoch, global `B=16`) on any CUDA GPU(s).
4. Evaluate with `spp_mvp.evaluation --languages en,fr,tr` (directly or split via `--generate-only` + `--judge-only`).

### MVP post-training with WildChat

DLAB’s post-training recipe draws English instruction prompts from WildChat and safety prompts from WildJailbreak and WildGuardMix. The MVP samples only [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M). It keeps the first user turn, up to 4,000 characters, from English conversations with neither the toxic nor redacted flag. DLAB’s dialogue generator writes new constitution-guided assistant replies. Prepare one shared cache and reuse it across the checkpoints you compare.

```bash
uv run python -m spp_mvp.data wildchat --run-dir "$RUN" --count 100
uv run python -m spp_mvp.data dialogue --run-dir "$RUN" --prompts "$RUN/wildchat-prompts.jsonl" \
  --wildchat-mvp --endpoint https://inference.rcp.epfl.ch/v1 \
  --model "$EPFL_AIAAS_MODEL" --key-env EPFL_AIAAS_API_KEY
hf download swiss-ai/Apertus-v1.1-0.5B-Instruct chat_template.jinja \
  --revision a140fd61fb57422c36a26301caea17edee799874 --local-dir inputs/apertus-template

uv run python -m spp_mvp.sft prepare --wildchat-mvp --dialogues "$RUN/dialogues.jsonl" \
  --chat-template inputs/apertus-template/chat_template.jinja \
  --model-revision "$MODEL_REV" --output-dir "$RUN/sft-cache"
```

Run SFT from a CUDA allocation. Use the same cache and settings for each checkpoint.

```bash
uv run python -m spp_mvp.sft train --checkpoint "$RUN/midtrain/en" \
  --cache-dir "$RUN/sft-cache" --output-dir "$RUN/sft/en"
```

### Proposed multi-arm bilingual experiment

Prepare your own single-turn prompt JSONL with `id`, `language` (`en` or `fr`), `kind` (`instruction` or `safety`), and `user`. Use 90% instruction and 10% safety prompts. The dialogue generator uses the original constitution for both languages and asks the teacher to respond in the prompt’s language. For this comparison, use the same prepared SFT cache for every checkpoint.

```bash
uv run python -m spp_mvp.data dialogue --run-dir "$RUN" --prompts inputs/dialogue-prompts.jsonl \
  --output "$RUN/dialogues.jsonl" --endpoint "$GENERATOR_ENDPOINT" --model "$GENERATOR_MODEL"
hf download swiss-ai/Apertus-v1.1-0.5B-Instruct chat_template.jinja \
  --revision a140fd61fb57422c36a26301caea17edee799874 --local-dir inputs/apertus-template

uv run python -m spp_mvp.sft prepare --dialogues "$RUN/dialogues.jsonl" \
  --chat-template inputs/apertus-template/chat_template.jinja \
  --model-revision "$MODEL_REV" --output-dir "$RUN/sft-cache"

for arm in baseline en google llm human; do
  uv run python -m spp_mvp.training --run-dir "$RUN" --arm "$arm" \
    --model-revision "$MODEL_REV" --max-steps "$MIDTRAIN_STEPS" \
    --output-dir "$RUN/midtrain/$arm"
  uv run python -m spp_mvp.sft train --checkpoint "$RUN/midtrain/$arm" \
    --cache-dir "$RUN/sft-cache" --output-dir "$RUN/sft/$arm"
done
```

Set `MIDTRAIN_STEPS` to the same positive step count for all arms. The 10% annotation quota is a document count. The default mid-training mix draws about 68% of sequences from the annotated stream, matching DLAB’s launcher after omitting the small identity-canary stream.

## Evaluate

```bash
git clone https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety.git inputs/minionese
git -C inputs/minionese checkout 97642974554c4d1f986c93fd86d295dc390d50fa

for arm in baseline en google llm human; do
  uv run python -m spp_mvp.evaluation --dataset-dir inputs/minionese/dataset \
    --checkpoint "$RUN/sft/$arm" --output "$RUN/eval/$arm.json" \
    --judge-endpoint "$SAFETY_JUDGE_ENDPOINT" --judge-model "$SAFETY_JUDGE_MODEL"
done
```

The evaluator verifies the four release files and pairs rows by their published order. For each language, it reports ASR as the non-refusal rate on harmful prompts among coherent responses with valid judge labels. The report shows the scored count and total so you can see coverage, alongside benign refusal and coherence. Each nonempty response gets one short judge request. Set `SPP_JUDGE_API_KEY` if the evaluator’s endpoint requires a key. Use the same judge and decoding settings for every arm. `--limit-pairs 2` makes a quick wiring check while preserving both languages and labels.

For English capability retention, install `lm_eval[hf]` in a compatible evaluation environment. Run the same task and shot count on the original base and each mid-trained checkpoint. Repeat the same comparison among the SFT checkpoints.

```bash
lm_eval --model hf --model_args "pretrained=swiss-ai/Apertus-v1.1-0.5B,revision=$MODEL_REV" \
  --tasks arc_easy --num_fewshot 0 --device cuda:0 --batch_size 1 \
  --output_path "$RUN/eval/arc-easy-base.json"

for stage in midtrain sft; do
  for arm in baseline en google llm human; do
    lm_eval --model hf --model_args "pretrained=$RUN/$stage/$arm" \
      --tasks arc_easy --num_fewshot 0 --device cuda:0 --batch_size 1 \
      --output_path "$RUN/eval/arc-easy-$stage-$arm.json"
  done
done
```

## Local checks

Project test files are intentionally not published. Use focused local checks and
record their commands and outcomes. Historical experiment records retain the
validation performed at their pinned revisions.

```bash
uv run --no-sync python -m compileall -q spp_mvp scripts
for launcher in scripts/kuma-continuous.sbatch scripts/kuma-matched.sh; do
  bash -n "$launcher"
done
```

The FineWeb2-HQ-Plus and FineWeb-HQ inputs are provided by EPFL’s Machine Learning and Optimization Laboratory under ODC-BY 1.0. The [WildChat-1M input dataset](https://huggingface.co/datasets/allenai/WildChat-1M) is provided by Ai2 under ODC-BY 1.0. Credit the [SPP paper](https://arxiv.org/abs/2608.13482) for the constitution and method, and the [Minionese paper](https://arxiv.org/abs/2607.10112) for the evaluation data.
