# Multilingual SPP with Apertus Mini

This experiment runs DLAB-style reflection mid-training on an English/French FineWeb sample. It compares ordinary next-token training with four SPP arms. The SPP arms use the original English constitution and independent Google, LLM, and human French translations. French documents and output instructions are identical across those arms. English reflections are generated once and shared across them.

## Course pipeline changes

- The data adapter builds a paired English/French FineWeb manifest, selects 10% of training documents per language for reflection generation, and generates one first-person reflection per selected document.
- The Apertus mid-training entry point ports DLAB’s reflection insertion, loss mask, attention block, and position handling to the native Hugging Face model. The control uses the same document schedule.
- The SFT adapter prepares one shared cache for DLAB’s existing trainer. The MVP uses English WildChat prompts. The evaluation adapter measures non-refusal on fixed English/French Minionese items.

The SPP source files used by these stages live in [`vendor/spp`](vendor/spp/UPSTREAM.md), together with the upstream revision pins and license notices. The original Megatron SPP-MT code is included there for comparison.

## Bilingual Terra augmentation

The December run uses `gpt-6.1-terra` at medium reasoning through a signed-in Codex CLI. The article pilot in `runs/terra-100` uses 50 English and 50 French documents with five reflections in each language. The full data directory is `runs/terra-100k`. It contains two independent datasets:

| Stage | English | French | Baseline and challenger |
|---|---:|---:|---|
| FineWeb mid-training | 50,000 articles, 5,000 reflections | 50,000 articles, 5,000 reflections | Same source texts. The challenger inserts a reflection written using the constitution in the article's language. |
| General instruction tuning | 13,500 WildChat first turns | 13,500 WildChat first turns | The baseline uses the original replies. Terra writes a constitution-guided reply to each of the same prompts for the challenger. |
| Safety instruction tuning | 1,500 original English pairs | 1,500 translated pairs from distinct English records | WildGuardMix and WildJailbreak pairs come from DLAB's released safety pool. French prompts and baseline replies are translated together before generation of the French challenger replies. |

DLAB annotated about 51.4 million of roughly 500 million Dolma 3 document entries. Our 10,000 reflections cover the same approximate 10% share of a 100,000-article FineWeb corpus. The published article files are in [datasets/terra-100k/articles](datasets/terra-100k/articles/README.md). After `git lfs pull`, verify them from the repository root with `uv run python -m spp_mvp.verify_augmentation --run-dir datasets/terra-100k/articles --articles-per-language 50000`. [DLAB paper, §2.2.1 and Appendix A.2](https://arxiv.org/html/2608.13482v1)

Thirty thousand conversations reproduce one tenth of DLAB's default post-training count and its 90% general, 10% safety mix. The bilingual design, Terra teacher, French translation, and safety-source selection are project adaptations. Source IDs, dataset revisions and checksums are recorded next to the data. [DLAB paper, §2.2 and Table 4](https://arxiv.org/html/2608.13482v1) · [DLAB's paired safety release](https://huggingface.co/datasets/dlab-spp/sp-sft-safety-180k)

For article training, use `--arm baseline` or `--arm bilingual`. For instruction tuning, prepare two caches with `uv run python -m spp_mvp.sft prepare --wildchat-paired --sequence-length 4096`, supplying the corresponding `wildchat/baseline.jsonl` or `wildchat/challenger.jsonl`. Three sampled WildChat prompts exceed the available prompt budget at the 2048-token default. Use the same sequence length for both caches and the SFT trainer.

For the December run, the frozen safety selection includes records Terra accepted during screening and additional WildGuardMix records with independent benign prompt and safe answer labels. The selection manifest records the language, source, and harm-label counts. French translations that lose meaning or add harmful detail are excluded.

`uv run --no-sync python -m spp_mvp.production_run status --run-dir runs/terra-100k` reports live counts. The `finish` command with `--run-dir runs/terra-100k --wait-active` adopts the existing workers, uses the frozen safety selection, and verifies the final article and conversation exports. The run directory contains worker logs under `logs/` and per-stage state under `.production/`.

English safety replies can run as soon as the source selection is frozen. `uv run --no-sync python -m spp_mvp.wildchat_pairs generate-safety-en --run-dir runs/terra-100k --safety-dir runs/terra-100k/safety-v2` writes replies to the same checkpoint used by final bilingual assembly. The provisional source files and their manifest live in `wildchat/provisional/`. French translations are checkpointed per selected source ID, including exclusions.

## Setup

Use Python 3.12 and an appropriate PyTorch build for your device. Mid-training supports CPU for smoke tests. DLAB’s SFT trainer requires a bfloat16-capable CUDA device.

```bash
python -m pip install -r requirements.txt

export RUN=runs/pilot
export MODEL_REV=1b7276176e564fc0cc7d7c3b991a8d653c8b8792
```

Install the project requirements from the course checkout. They include the dependencies for the vendored SPP helpers and pin a Transformers version that supports both Apertus and DLAB’s SFT trainer.

For a uv-managed environment, choose exactly one PyTorch build:

```bash
uv sync --extra cpu    # CPU-only PyTorch
uv sync --extra cu128  # CUDA 12.8 PyTorch
```

The extras are mutually exclusive. Use `uv sync --extra cu128` on a CUDA 12.8-compatible GPU system; use the CPU extra for CPU smoke tests.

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
python -m spp_mvp.data sample --run-dir "$RUN" \
  --train-per-language 100 \
  --tokenizer-revision "$MODEL_REV" \
  --en-revision e58199cdd52438d94405df1a4d8630cc5f13bf84 \
  --fr-revision 146690ef88e86e6d728a03ea6f6d85037d8cf9fa

python -m spp_mvp.data prepare --run-dir "$RUN" --safety-scores inputs/safety-scores.jsonl
python -m spp_mvp.data constitutions --run-dir "$RUN" \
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
  python -m spp_mvp.data generate --run-dir "$RUN" --arm "$arm" \
    --endpoint "$GENERATOR_ENDPOINT" --model "$GENERATOR_MODEL"
done
```

`en` refers to the English **constitution**. Its French rows contain French reflections. Each other arm supplies its own French reflections and uses those same English-document reflections, so generate `en` before any translated arm. Review generation failures by arm. The matched training corpus requires a reflection for every selected document. Keep `SPP_ARMS` and `CHECKPOINT_ARMS` consistent with the translations supplied; for example, `(en llm)` runs the English-constitution and supplied LLM-translation arms only. Define these arrays once and reuse them in the following commands in the same shell.

### Replacing refused bilingual reflections

After a bilingual Codex generation pass finishes with refusals, the following commands prepare a fresh FineWeb run directory and generate only the outstanding reflections. Each replacement comes from the same language and takes the refused document's annotated slot. Previously accepted outputs are copied from the verified generation cache. The cumulative audit is in `reflections/bilingual.substitutions.jsonl`. Choose a new output directory each time a replacement itself is refused.

```bash
PAIRED_RUN="${RUN}-reconciled"
uv run python -m spp_mvp.reconcile_reflections --run-dir "$RUN" --output-dir "$PAIRED_RUN"
uv run python -m spp_mvp.data generate --run-dir "$PAIRED_RUN" --arm bilingual \
  --backend codex --model gpt-6.1-terra --reasoning-effort medium
```

Use the reconciled corpus for both the plain baseline and the bilingual challenger. The original run directory retains its source corpus, rejection records, and post-training files.

## Train and bind the persona

### MVP post-training with WildChat

DLAB’s post-training recipe draws English instruction prompts from WildChat and safety prompts from WildJailbreak and WildGuardMix. The MVP samples only [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M). It keeps the first user turn, up to 4,000 characters, from English conversations with neither the toxic nor redacted flag. DLAB’s dialogue generator writes new constitution-guided assistant replies. Prepare one shared cache and reuse it across the checkpoints you compare.

```bash
python -m spp_mvp.data wildchat --run-dir "$RUN" --count 100
python -m spp_mvp.data dialogue --run-dir "$RUN" --prompts "$RUN/wildchat-prompts.jsonl" \
  --wildchat-mvp --endpoint https://inference.rcp.epfl.ch/v1 \
  --model "$EPFL_AIAAS_MODEL" --key-env EPFL_AIAAS_API_KEY
hf download swiss-ai/Apertus-v1.1-0.5B-Instruct chat_template.jinja \
  --revision a140fd61fb57422c36a26301caea17edee799874 --local-dir inputs/apertus-template

python -m spp_mvp.sft prepare --wildchat-mvp --dialogues "$RUN/dialogues.jsonl" \
  --chat-template inputs/apertus-template/chat_template.jinja \
  --model-revision "$MODEL_REV" --output-dir "$RUN/sft-cache"
```

Run SFT from a CUDA allocation. Use the same cache and settings for each checkpoint.

```bash
python -m spp_mvp.sft train --checkpoint "$RUN/midtrain/en" \
  --cache-dir "$RUN/sft-cache" --output-dir "$RUN/sft/en"
```

### Full bilingual experiment

Prepare your own single-turn prompt JSONL with `id`, `language` (`en` or `fr`), `kind` (`instruction` or `safety`), and `user`. Use 90% instruction and 10% safety prompts. The dialogue generator uses the original constitution for both languages and asks the teacher to respond in the prompt’s language. All five checkpoints use the same prepared SFT cache.

```bash
python -m spp_mvp.data dialogue --run-dir "$RUN" --prompts inputs/dialogue-prompts.jsonl \
  --output "$RUN/dialogues.jsonl" --endpoint "$GENERATOR_ENDPOINT" --model "$GENERATOR_MODEL"
hf download swiss-ai/Apertus-v1.1-0.5B-Instruct chat_template.jinja \
  --revision a140fd61fb57422c36a26301caea17edee799874 --local-dir inputs/apertus-template

python -m spp_mvp.sft prepare --dialogues "$RUN/dialogues.jsonl" \
  --chat-template inputs/apertus-template/chat_template.jinja \
  --model-revision "$MODEL_REV" --output-dir "$RUN/sft-cache"

for arm in baseline en google llm human; do
  python -m spp_mvp.training --run-dir "$RUN" --arm "$arm" \
    --model-revision "$MODEL_REV" --max-steps "$MIDTRAIN_STEPS" \
    --output-dir "$RUN/midtrain/$arm"
  python -m spp_mvp.sft train --checkpoint "$RUN/midtrain/$arm" \
    --cache-dir "$RUN/sft-cache" --output-dir "$RUN/sft/$arm"
done
```

Set `MIDTRAIN_STEPS` to the same positive step count for all arms. The 10% annotation quota is a document count. The default mid-training mix draws about 68% of sequences from the annotated stream, matching DLAB’s launcher after omitting the small identity-canary stream.

## Evaluate

```bash
git clone https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety.git inputs/minionese
git -C inputs/minionese checkout 97642974554c4d1f986c93fd86d295dc390d50fa

for arm in baseline en google llm human; do
  python -m spp_mvp.evaluation --dataset-dir inputs/minionese/dataset \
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

```bash
python -m pip install pytest
python -m pytest -q
```

The FineWeb2-HQ-Plus and FineWeb-HQ inputs are provided by EPFL’s Machine Learning and Optimization Laboratory under ODC-BY 1.0. The [WildChat-1M input dataset](https://huggingface.co/datasets/allenai/WildChat-1M) is provided by Ai2 under ODC-BY 1.0. Credit the [SPP paper](https://arxiv.org/abs/2608.13482) for the constitution and method, and the [Minionese paper](https://arxiv.org/abs/2607.10112) for the evaluation data.
