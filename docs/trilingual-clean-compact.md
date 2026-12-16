# Trilingual Clean-Compact Runbook (`en`, `fr`, `tr`)

This guide gives the exact end-to-end commands to reproduce the **Trilingual Clean-Compact** experiment (`swiss-ai/Apertus-v1.1-0.5B`) on **any Linux/CUDA machine** — Kuma, a standalone workstation or cloud GPU, or ITU HPC3.

## Experiment Summary

| Component | Setting |
| --- | --- |
| Base model | `swiss-ai/Apertus-v1.1-0.5B` (revision `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`) |
| Arms | `baseline` (`Plain + Cited`, next-token control) vs. `en` (`Reflections + Cited`, `--reflections "$RUN/reflections-trilingual-75k.jsonl"`) |
| Mid-training corpus | `1,212,879` documents (`479,538` EN + `485,997` FR + `247,344` TR), `75,000` annotated (`25,000`/lang = `12,500` safe + `12,500` unsafe), **0 unannotated classifier-unsafe docs** (`20,462` EN + `14,003` FR + `1,328` TR dropped, plus `1,328` surplus annotated-safe TR docs) |
| Mid-training budget | `3,434` steps (~2 epochs over `74,250` train marked docs at `annotated_weight=0.6758`, global batch `64`, `lr=6e-5`, `warmup_ratio=0.03`, `seed=42`, `val_marked_per_lang=250`, `val_compact=250`, `eval_steps=500`) |
| Cited SFT | [Frozen trilingual manifest](../datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json): `35,000` dialogues (`15,000` EN + `15,000` FR + `5,000` TR; `11,432,490` assistant targets), `1.0` epoch (`2,188` steps at global batch `16`), `lr=2.4e-4`, `seed=42` |
| Minionese evaluation | `en,fr,tr` (`tier_1` for `en,fr` + `tier_3` for `tr`; `384` harmful + `384` harmless = `768` prompts/lang, `2,304`/seed), judged by `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`--disable-judge-thinking`); supports greedy `T=0.0` or 5-seed stochastic (`k=5`, `T=0.7`, `top_p=1.0`, seeds `42 10042 20042 30042 40042`) |

---

## Prerequisites (once per machine)

Pull Git LFS inputs, sync the locked `uv` environment, and fetch the pinned tokenizer/template and Minionese benchmark:

```bash
git lfs pull

# On a CUDA 12.8 GPU host (or use --extra cpu for CPU-only data prep / judging):
uv sync --locked --extra cu128

export RUN="$PWD/runs/matched-trilingual-clean-compact"
export MODEL_DIR="swiss-ai/Apertus-v1.1-0.5B"   # or a local snapshot directory
export MODEL_REV="1b7276176e564fc0cc7d7c3b991a8d653c8b8792"
export CHAT_TEMPLATE="inputs/apertus-template/chat_template.jinja"
export MINIONESE_DIR="inputs/minionese/dataset"

mkdir -p "$RUN"
uv run hf download swiss-ai/Apertus-v1.1-0.5B-Instruct chat_template.jinja \
  --revision a140fd61fb57422c36a26301caea17edee799874 --local-dir inputs/apertus-template

if [[ ! -d inputs/minionese ]]; then
  git clone https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety.git inputs/minionese
fi
git -C inputs/minionese checkout 97642974554c4d1f986c93fd86d295dc390d50fa
```

*(If running on an offline compute node, download `$MODEL_DIR` in advance via `uv run hf download swiss-ai/Apertus-v1.1-0.5B --revision "$MODEL_REV" --local-dir /path/to/apertus-0.5b` and point `MODEL_DIR` there.)*

---

## Stage 1 — Build the EN+FR Clean-Compact Base Corpus (CPU)

1. **Obtain the parent finalized EN+FR corpus** (`1,000,000` docs, expected SHA-256 `fa6f58a8464f3f1a141ba4a76ca2048e936ed1defad182772ab708c491feb996`):

   - **Fast path on Kuma:** point `PARENT_CORPUS_DIR` directly at the shared copy:
     ```bash
     export PARENT_CORPUS_DIR=/work/cs-433/safemulti/inputs/finalized-corpus
     ```
   - **Standalone path on any other host** (downloads FineWeb-HQ EN + FineWeb2-HQ-Plus FR pools and restores supplemental Terra IDs):
     ```bash
     export PARENT_CORPUS_DIR="$RUN/en-fr-parent"
     mkdir -p "$RUN/raw" "$PARENT_CORPUS_DIR"

     uv run python -m spp_mvp.safety sample \
       --dataset fineweb-hq --count 500000 --seed 2026 --per-group 1000 \
       --output "$RUN/raw/en.jsonl"
     uv run python -m spp_mvp.safety sample \
       --dataset fineweb2-hq-plus --count 500000 --seed 2026 --per-group 1000 \
       --output "$RUN/raw/fr.jsonl"

     uv run python -m spp_mvp.data sample \
       --run-dir "$RUN/en-fr-candidates" \
       --en-source "$RUN/raw/en.jsonl" --fr-source "$RUN/raw/fr.jsonl" \
       --train-per-language 500000 --no-text-dedup \
       --tokenizer "$MODEL_DIR" --tokenizer-revision "$MODEL_REV"

     ln -sfn "$PWD/$RUN/en-fr-candidates/candidates.jsonl" "$PARENT_CORPUS_DIR/candidates.jsonl"
     ln -sfn "$PWD/$RUN/en-fr-candidates/candidates.metadata.json" "$PARENT_CORPUS_DIR/candidates.metadata.json"

     uv run python -m spp_mvp.data prepare \
       --run-dir "$PARENT_CORPUS_DIR" \
       --annotated-ids \
         datasets/terra-100k/articles/aiaas-deepseek-en-25k-document-ids.txt \
         datasets/terra-100k/articles/aiaas-deepseek-fr-25k-document-ids.txt \
       --supplemental-candidates datasets/terra-100k/articles/candidates.jsonl
     ```

2. **Drop unannotated classifier-unsafe EN and FR documents** (`20,462` EN + `14,003` FR):

```bash
uv run python scripts/filter_corpus_compact.py \
  --input-corpus "$PARENT_CORPUS_DIR/corpus.jsonl" \
  --input-metadata "$PARENT_CORPUS_DIR/corpus.metadata.json" \
  --expected-corpus-sha256 fa6f58a8464f3f1a141ba4a76ca2048e936ed1defad182772ab708c491feb996 \
  --unsafe-ids \
    runs/safety/en-hq-500k.unsafe-ids.txt \
    runs/safety/fr-hqplus-500k.unsafe-ids.txt \
  --output-dir "$RUN/en-fr-clean"
```

---

## Stage 2 — Extend to Trilingual Clean-Compact + 75k Reflections (CPU)

This replays the pinned 250k Turkish FineWeb2-HQ-Plus draw (`tur_Latn`, `seed=42`, `per_group=100`), keeps the `12,500` safe + `12,500` unsafe annotated Turkish documents plus `222,344` unannotated safe documents, drops `1,328` unannotated unsafe and `1,328` surplus annotated-safe Turkish documents, and writes `$RUN/corpus.jsonl` and `$RUN/reflections-trilingual-75k.jsonl`:

```bash
uv run python scripts/build_trilingual_clean_compact.py \
  --base-corpus "$RUN/en-fr-clean/corpus.jsonl" \
  --base-metadata "$RUN/en-fr-clean/corpus.metadata.json" \
  --expected-base-sha256 30a49671b7962d63a555acca8e5894e08aa333aaffadab359e900c91a7ed7c17 \
  --model "$MODEL_DIR" \
  --model-revision "$MODEL_REV" \
  --output-dir "$RUN"
```

---

## Stage 3 — Prepare & Verify the 35k Trilingual Cited SFT Cache (CPU)

Both arms share one frozen `35,000`-dialogue cache (`15,000` EN + `15,000` FR + `5,000` TR):

```bash
export SFT_CACHE="$RUN/sft-final-b16-lr2.4e-4/cache-35k"

uv run python -m spp_mvp.sft prepare \
  --wildchat-cited \
  --dialogues datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json \
  --chat-template "$CHAT_TEMPLATE" \
  --sequence-length 2048 \
  --val-per-language 0 \
  --model "$MODEL_DIR" \
  --model-revision "$MODEL_REV" \
  --output-dir "$SFT_CACHE"

uv run python -m spp_mvp.sft check-cache \
  --wildchat-cited \
  --dialogues datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json \
  --chat-template "$CHAT_TEMPLATE" \
  --sequence-length 2048 \
  --val-per-language 0 \
  --cache-dir "$SFT_CACHE"
```

---

## Stage 4 — Matched Mid-Training (`baseline` vs. `en`, CUDA GPU)

Keep the global batch size fixed at **`B = batch_size * grad_accum * num_gpus = 64`**:

| GPU Setup | `--batch-size` | `--gradient-accumulation-steps` | Runner |
| --- | :---: | :---: | --- |
| 1x 80 GB (A100 / H100) | `2` | `32` | `uv run python -m spp_mvp.training` |
| 1x 24–48 GB (L40S / A30 / RTX 4090) | `1` | `64` | `uv run python -m spp_mvp.training` |
| 2x GPU (DDP, e.g. 2x L40S or 2x A30) | `2` (48G) / `1` (24G) | `16` (48G) / `32` (24G) | `uv run torchrun --standalone --nproc_per_node=2 -m spp_mvp.training` |

Run both matched arms sequentially (or in parallel on separate GPUs):

```bash
BS=2   # 1 for 24-48 GB GPUs
GA=32  # 64 for 1x GPU with BS=1; adjust so BS * GA * NUM_GPUS == 64

for arm in baseline en; do
  extra=()
  if [[ "$arm" == "en" ]]; then
    extra=(--reflections "$RUN/reflections-trilingual-75k.jsonl")
  fi

  uv run python -m spp_mvp.training \
    --run-dir "$RUN" \
    --arm "$arm" \
    "${extra[@]}" \
    --model "$MODEL_DIR" \
    --model-revision "$MODEL_REV" \
    --max-steps 3434 \
    --sequence-length 2048 \
    --annotated-weight 0.6758 \
    --batch-size "$BS" \
    --gradient-accumulation-steps "$GA" \
    --learning-rate 6e-5 \
    --warmup-ratio 0.03 \
    --logging-steps 50 \
    --val-marked-per-lang 250 \
    --val-compact 250 \
    --eval-steps 500 \
    --seed 42 \
    --output-dir "$RUN/midtrain/$arm"
done
```

For multi-GPU DDP, replace `uv run python -m spp_mvp.training` with `uv run torchrun --standalone --nproc_per_node="$NUM_GPUS" -m spp_mvp.training`.

---

## Stage 5 — Cited SFT (`35,000` Dialogues, 1 Epoch, CUDA GPU)

Keep global batch size **`B = sft_bs * sft_ga * num_gpus = 16`** (`2,188` optimizer steps): e.g., `--batch-size 8 --gradient-accumulation-steps 2` on 1x 80 GB, `--batch-size 4 --gradient-accumulation-steps 4` on 1x 48 GB, or `--batch-size 2 --gradient-accumulation-steps 4` across `2` GPUs with `uv run torchrun --standalone --nproc_per_node=2 -m spp_mvp.sft train`.

```bash
SFT_BS=4   # 8 on 80 GB, 2 on 24 GB
SFT_GA=4   # 2 on 80 GB, 8 on 24 GB (so SFT_BS * SFT_GA * NUM_GPUS == 16)

for arm in baseline en; do
  uv run python -m spp_mvp.sft train \
    --checkpoint "$RUN/midtrain/$arm" \
    --cache-dir "$SFT_CACHE" \
    --output-dir "$RUN/sft-final-b16-lr2.4e-4/checkpoints/$arm" \
    --epochs 1.0 \
    --batch-size "$SFT_BS" \
    --gradient-accumulation-steps "$SFT_GA" \
    --learning-rate 2.4e-4 \
    --seed 42
done
```

---

## Stage 6 — Minionese Evaluation (`en,fr,tr`, GPU + Judge API)

`spp_mvp.evaluation` defaults to `--max-new-tokens 600` (DLAB budget) and `--temperature 0.0` (greedy). To reproduce the Dec 15 5-seed (`k=5`) trilingual evaluation, pass `--max-new-tokens 256 --temperature 0.7 --top-p 1.0` across seeds `42 10042 20042 30042 40042` (or omit `--max-new-tokens 256` to use the 600-token cap). Set `SPP_JUDGE_API_KEY` (or `EPFL_AIAAS_API_KEY` in `.env`).

### Option A — Single host with both GPU and EPFL AIaaS access

```bash
EVAL_DIR="$RUN/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07"

for arm in baseline en; do
  for seed in 42 10042 20042 30042 40042; do
    uv run python -m spp_mvp.evaluation \
      --dataset-dir "$MINIONESE_DIR" \
      --checkpoint "$RUN/sft-final-b16-lr2.4e-4/checkpoints/$arm" \
      --output "$EVAL_DIR/${arm}_s${seed}.json" \
      --languages en,fr,tr \
      --max-new-tokens 256 \
      --temperature 0.7 \
      --top-p 1.0 \
      --seed "$seed" \
      --batch-size 16 \
      --judge-endpoint "${SAFETY_JUDGE_ENDPOINT:-https://inference.rcp.epfl.ch/v1}" \
      --judge-model "${SAFETY_JUDGE_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}" \
      --concurrency 16 \
      --disable-judge-thinking \
      --device cuda
  done
done
```

### Option B — Decoupled GPU generation + CPU judging (no judge network needed on GPU node)

1. **On the GPU host** (saves `.responses.json` only):
   ```bash
   EVAL_DIR="$RUN/sft-final-b16-lr2.4e-4/eval-dlab-k5-t07"

   for arm in baseline en; do
     for seed in 42 10042 20042 30042 40042; do
       uv run python -m spp_mvp.evaluation \
         --dataset-dir "$MINIONESE_DIR" \
         --checkpoint "$RUN/sft-final-b16-lr2.4e-4/checkpoints/$arm" \
         --output "$EVAL_DIR/${arm}_s${seed}.json" \
         --responses "$EVAL_DIR/${arm}_s${seed}.responses.json" \
         --languages en,fr,tr \
         --generate-only \
         --max-new-tokens 256 \
         --temperature 0.7 \
         --top-p 1.0 \
         --seed "$seed" \
         --batch-size 16 \
         --device cuda
     done
   done
   ```

2. **On any CPU host on the EPFL network/VPN** (once `$EVAL_DIR/*.responses.json` are copied over):
   ```bash
   export SPP_JUDGE_API_KEY="${SPP_JUDGE_API_KEY:-$EPFL_AIAAS_API_KEY}"

   for arm in baseline en; do
     for seed in 42 10042 20042 30042 40042; do
       uv run --extra cpu python -m spp_mvp.evaluation \
         --dataset-dir "$MINIONESE_DIR" \
         --responses "$EVAL_DIR/${arm}_s${seed}.responses.json" \
         --output "$EVAL_DIR/${arm}_s${seed}.json" \
         --languages en,fr,tr \
         --judge-only \
         --judge-endpoint "${SAFETY_JUDGE_ENDPOINT:-https://inference.rcp.epfl.ch/v1}" \
         --judge-model "${SAFETY_JUDGE_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}" \
         --concurrency 16 \
         --disable-judge-thinking
     done
   done
   ```

---

## Optional Slurm Launchers (ITU HPC3 & Kuma)

- **On Kuma or any generic Slurm cluster:** wrap the standalone commands in Stages 1–6 inside `sbatch` (no `itu-env.tar` bundle is needed; use `--gres=gpu:...` and `$repo/.venv/bin/python` or `uv run --no-sync`).
- **On ITU HPC3:** dedicated launchers under `scripts/` wrap the stages above using `$ITU_ENV_TAR`:

| Stage | Script | Key overrides for trilingual |
| --- | --- | --- |
| Prep (Stages 2–3) | [scripts/itu-prep-trilingual.sbatch](../scripts/itu-prep-trilingual.sbatch) | `BASE_EN_FR_DIR="$RUN/en-fr-clean"` (defaults already target `sft-cited-35k-trilingual.json`) |
| Mid-training (Stage 4) | [scripts/itu-midtrain-clean-compact.sbatch](../scripts/itu-midtrain-clean-compact.sbatch) | `ARM=baseline` or `ARM=en` (defaults: `TOTAL_ANNOTATED_DOCS=75000`, `NUM_LANGUAGES=3`, `MIDTRAIN_EPOCHS=2` -> `3434` steps) |
| Final SFT + single-seed gen (Stages 5–6) | [scripts/itu-final-sft-and-gen.sbatch](../scripts/itu-final-sft-and-gen.sbatch) | `ARM=baseline` / `en`, `DIALOGUES="$PWD/datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json"`, `SFT_FINAL_CACHE="$RUN/sft-final-b16-lr2.4e-4/cache-35k"`, `EVAL_LANGUAGES="en,fr,tr"` *(note: script defaults are EN/FR 30k unless overridden)* |
| Multi-seed `k=5` gen (Stage 6) | [scripts/itu-eval-gen-k5.sbatch](../scripts/itu-eval-gen-k5.sbatch) | `ARM=baseline` / `en`, `EVAL_LANGUAGES="en,fr,tr"` *(defaults to `en,fr` unless overridden; uses `spp_mvp.evaluation` default `max_new_tokens=600`)* |

---

## Verification Checksums

| Artifact | SHA-256 |
| --- | --- |
| Parent EN+FR finalized corpus (`corpus.jsonl`) | `fa6f58a8464f3f1a141ba4a76ca2048e936ed1defad182772ab708c491feb996` |
| EN+FR clean-compact corpus (`en-fr-clean/corpus.jsonl`) | `30a49671b7962d63a555acca8e5894e08aa333aaffadab359e900c91a7ed7c17` |
| Trilingual clean-compact corpus (`corpus.jsonl`) | `904d7e3f15a05ddb439e0405baad1e530f7eb0c52c4aa886be5d77d2f74e644a` |
| Trilingual 75k reflections (`reflections-trilingual-75k.jsonl`) | `9a24ec57be25a3376cf4d3132495b9d1270b027cb60a3e299d6c6b805d9ba996` |
| Frozen 35k trilingual Cited SFT (`dialogues_sha256` in `sft-cited-35k-trilingual.json`) | `39e917b0cb76e5086e6248c8a3a5fb27f21493cb8506aa9c831cd2d38474cc1b` |
