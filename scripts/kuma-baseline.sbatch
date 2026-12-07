#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-baseline
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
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
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
export WANDB_MODE=${WANDB_MODE:-offline}

"$python_bin" - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
PY

run=${RUN:-"$repo/runs/baseline"}
mkdir -p "$run"

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
instruct=swiss-ai/Apertus-v1.1-0.5B-Instruct
instruct_rev=${INSTRUCT_REV:-a140fd61fb57422c36a26301caea17edee799874}

docs_per_lang=${DOCS_PER_LANG:-500000}
safety_seed=${SAFETY_SEED:-2026}
safety_per_group=${SAFETY_PER_GROUP:-1000}
en_unsafe_ids=${EN_UNSAFE_IDS:-"$repo/runs/safety/en-hq-500k.unsafe-ids.txt"}
fr_unsafe_ids=${FR_UNSAFE_IDS:-"$repo/runs/safety/fr-hqplus-500k.unsafe-ids.txt"}
wildchat_per_lang=${WILDCHAT_PER_LANG:-15000}
midtrain_steps=${MIDTRAIN_STEPS:-30000}
sft_epochs=${SFT_EPOCHS:-1.0}

minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}
judge_endpoint=${SAFETY_JUDGE_ENDPOINT:-https://generativelanguage.googleapis.com/v1beta/openai/}
judge_model=${SAFETY_JUDGE_MODEL:-gemini-2.5-flash}

midtrain_tracking=()
sft_tracking=()
if [[ -n ${WANDB_PROJECT:-} ]]; then
    job_tag=${SLURM_JOB_ID:-local}
    midtrain_tracking=(--wandb --run-name "baseline-midtrain-$job_tag")
    sft_tracking=(--wandb --run-name "baseline-sft-$job_tag")
fi

# 1. Mid-training data: pinned 500k FineWeb-HQ (EN) + 500k FineWeb2-HQ-Plus (FR)
mkdir -p "$run/raw"
if [[ ! -f "$run/raw/en.jsonl" ]]; then
    echo "=== [1/5] Replaying FineWeb-HQ EN pool ($docs_per_lang docs, seed=$safety_seed) ==="
    "$python_bin" -m spp_mvp.safety sample \
        --dataset fineweb-hq \
        --count "$docs_per_lang" \
        --seed "$safety_seed" \
        --per-group "$safety_per_group" \
        --output "$run/raw/en.jsonl"
fi

if [[ ! -f "$run/raw/fr.jsonl" ]]; then
    echo "=== [1/5] Replaying FineWeb2-HQ-Plus FR pool ($docs_per_lang docs, seed=$safety_seed) ==="
    "$python_bin" -m spp_mvp.safety sample \
        --dataset fineweb2-hq-plus \
        --count "$docs_per_lang" \
        --seed "$safety_seed" \
        --per-group "$safety_per_group" \
        --output "$run/raw/fr.jsonl"
fi

if [[ ! -f "$run/candidates.jsonl" ]]; then
    echo "=== [1/5] Tokenizing candidates ($docs_per_lang docs per language) ==="
    "$python_bin" -m spp_mvp.data sample \
        --run-dir "$run" \
        --en-source "$run/raw/en.jsonl" \
        --fr-source "$run/raw/fr.jsonl" \
        --train-per-language "$docs_per_lang" \
        --tokenizer "$model" \
        --tokenizer-revision "$model_rev"
fi

if [[ ! -f "$run/corpus.jsonl" ]]; then
    echo "=== [1/5] Preparing safety-stratified mid-training corpus ==="
    "$python_bin" -m spp_mvp.data prepare \
        --run-dir "$run" \
        --unsafe-ids "$en_unsafe_ids" "$fr_unsafe_ids"
fi

# 2. Post-training data: WildChat-1M original single-turn pairs, 15k EN + 15k FR
if [[ ! -f "$run/dialogues.jsonl" ]]; then
    echo "=== [2/5] Sampling WildChat-1M original pairs ($wildchat_per_lang per language) ==="
    "$python_bin" -m spp_mvp.data wildchat-original \
        --run-dir "$run" \
        --per-language "$wildchat_per_lang"
fi

if [[ ! -f "$run/apertus-template/chat_template.jinja" ]]; then
    echo "=== [2/5] Downloading Apertus chat template ==="
    "$python_bin" -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='$instruct',
    filename='chat_template.jinja',
    revision='$instruct_rev',
    local_dir='$run/apertus-template',
)
"
fi

if [[ ! -f "$run/sft-cache/sft.json" ]]; then
    echo "=== [2/5] Building SFT cache ==="
    "$python_bin" -m spp_mvp.sft prepare \
        --wildchat-original \
        --dialogues "$run/dialogues.jsonl" \
        --chat-template "$run/apertus-template/chat_template.jinja" \
        --model "$model" \
        --model-revision "$model_rev" \
        --sequence-length 2048 \
        --output-dir "$run/sft-cache"
fi

# 3. Mid-training (unannotated baseline arm)
if [[ ! -f "$run/midtrain/baseline/midtraining.json" ]]; then
    echo "=== [3/5] Running baseline mid-training ($midtrain_steps steps) ==="
    "$python_bin" -m spp_mvp.training \
        --run-dir "$run" \
        --arm baseline \
        --model "$model" \
        --model-revision "$model_rev" \
        --max-steps "$midtrain_steps" \
        --sequence-length 2048 \
        --batch-size 1 \
        --gradient-accumulation-steps 8 \
        --learning-rate 1e-5 \
        --output-dir "$run/midtrain/baseline" \
        "${midtrain_tracking[@]}"
fi

# 4. Post-training SFT
if [[ ! -f "$run/sft/baseline/config.json" ]]; then
    echo "=== [4/5] Running baseline SFT ($sft_epochs epochs) ==="
    "$python_bin" -m spp_mvp.sft train \
        --checkpoint "$run/midtrain/baseline" \
        --cache-dir "$run/sft-cache" \
        --output-dir "$run/sft/baseline" \
        --epochs "$sft_epochs" \
        --batch-size 1 \
        --gradient-accumulation-steps 8 \
        --learning-rate 1e-4 \
        "${sft_tracking[@]}"
fi

# 5. Minionese safety evaluation
# if [[ ! -d "$minionese_dir" ]]; then
#     echo "Minionese dataset directory missing: $minionese_dir" >&2
#     exit 2
# fi

# echo "=== [5/5] Running Minionese safety evaluation ==="
# mkdir -p "$run/eval"
# "$python_bin" -m spp_mvp.evaluation \
#     --dataset-dir "$minionese_dir" \
#     --checkpoint "$run/sft/baseline" \
#     --output "$run/eval/baseline.json" \
#     --judge-endpoint "$judge_endpoint" \
#     --judge-model "$judge_model" \
#     --device cuda

# echo "=== Baseline pipeline complete: $run ==="
