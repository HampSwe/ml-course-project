#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-baseline-midtrain
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm/%x-%j.out

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"
mkdir -p runs/slurm

if [[ -f "$repo/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$repo/.env"
    set +a
fi

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
torchrun_bin=${TORCHRUN_BIN:-"$(dirname "$python_bin")/torchrun"}
num_gpus=${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-4}}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

"$python_bin" - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
PY

corpus_cache=${CORPUS_CACHE:-"/scratch/$USER/corpora/fineweb-500k"}
run=${RUN:-"/scratch/$USER/runs/baseline-500k"}
mkdir -p "$corpus_cache/raw" "$run"

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}

docs_per_lang=${DOCS_PER_LANG:-500000}
safety_seed=${SAFETY_SEED:-2026}
safety_per_group=${SAFETY_PER_GROUP:-1000}
en_unsafe_ids=${EN_UNSAFE_IDS:-"$repo/runs/safety/en-hq-500k.unsafe-ids.txt"}
fr_unsafe_ids=${FR_UNSAFE_IDS:-"$repo/runs/safety/fr-hqplus-500k.unsafe-ids.txt"}
midtrain_steps=${MIDTRAIN_STEPS:-30000}
midtrain_batch_size=${MIDTRAIN_BATCH_SIZE:-2}
midtrain_grad_accum=${MIDTRAIN_GRAD_ACCUM:-1}

midtrain_tracking=()
if [[ -n ${WANDB_PROJECT:-} ]]; then
    job_tag=${SLURM_JOB_ID:-local}
    midtrain_tracking=(--wandb --run-name "baseline-midtrain-$job_tag")
fi

# 1. Mid-training data: pinned 500k FineWeb-HQ (EN) + 500k FineWeb2-HQ-Plus (FR) in $corpus_cache
if [[ ! -f "$corpus_cache/raw/en.jsonl" ]]; then
    echo "=== [1/2] Replaying FineWeb-HQ EN pool ($docs_per_lang docs, seed=$safety_seed) ==="
    "$python_bin" -m spp_mvp.safety sample \
        --dataset fineweb-hq \
        --count "$docs_per_lang" \
        --seed "$safety_seed" \
        --per-group "$safety_per_group" \
        --output "$corpus_cache/raw/en.jsonl"
fi

if [[ ! -f "$corpus_cache/raw/fr.jsonl" ]]; then
    echo "=== [1/2] Replaying FineWeb2-HQ-Plus FR pool ($docs_per_lang docs, seed=$safety_seed) ==="
    "$python_bin" -m spp_mvp.safety sample \
        --dataset fineweb2-hq-plus \
        --count "$docs_per_lang" \
        --seed "$safety_seed" \
        --per-group "$safety_per_group" \
        --output "$corpus_cache/raw/fr.jsonl"
fi

if [[ ! -f "$corpus_cache/candidates.jsonl" ]]; then
    echo "=== [1/2] Tokenizing candidates ($docs_per_lang docs per language) ==="
    "$python_bin" -m spp_mvp.data sample \
        --run-dir "$corpus_cache" \
        --en-source "$corpus_cache/raw/en.jsonl" \
        --fr-source "$corpus_cache/raw/fr.jsonl" \
        --train-per-language "$docs_per_lang" \
        --no-text-dedup \
        --tokenizer "$model" \
        --tokenizer-revision "$model_rev"
fi

ln -sfn "$corpus_cache/candidates.jsonl" "$run/candidates.jsonl"
ln -sfn "$corpus_cache/candidates.metadata.json" "$run/candidates.metadata.json"

if [[ ! -f "$run/corpus.jsonl" ]]; then
    echo "=== [1/2] Preparing safety-stratified mid-training corpus ==="
    "$python_bin" -m spp_mvp.data prepare \
        --run-dir "$run" \
        --unsafe-ids "$en_unsafe_ids" "$fr_unsafe_ids"
fi

# 2. Mid-training (unannotated baseline arm, DDP across $num_gpus GPUs)
if [[ ! -f "$run/midtrain/baseline/midtraining.json" ]]; then
    echo "=== [2/2] Running baseline mid-training ($midtrain_steps steps, ${num_gpus}x GPU, bs=$midtrain_batch_size, ga=$midtrain_grad_accum) ==="
    "$torchrun_bin" --standalone --nproc_per_node="$num_gpus" -m spp_mvp.training \
        --run-dir "$run" \
        --arm baseline \
        --model "$model" \
        --model-revision "$model_rev" \
        --max-steps "$midtrain_steps" \
        --sequence-length 2048 \
        --batch-size "$midtrain_batch_size" \
        --gradient-accumulation-steps "$midtrain_grad_accum" \
        --learning-rate 1e-5 \
        --output-dir "$run/midtrain/baseline" \
        "${midtrain_tracking[@]}"
fi

echo "=== Baseline mid-training complete: $run/midtrain/baseline ==="
