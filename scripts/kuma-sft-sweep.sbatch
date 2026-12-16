#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-sft-sweep
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=45G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# 3x3 SFT hyperparameter sweep on the Plain baseline checkpoint + Cited SFT:
#   B in {16, 32, 64} x lr in {3e-5, 6e-5, 1.2e-4} (1 epoch each)
# Evaluated strictly on a held-out EN/FR WildChat validation split (val loss +
# greedy repetition-loop rate), never touching Minionese tier_1.
#
# Run all 9 on 1 GPU (~10h), or split across 3 parallel 1-GPU jobs (~3.5h each):
#   sbatch --job-name=sweep-b16 --export=ALL,SWEEP_BATCH_SIZES="16" scripts/kuma-sft-sweep.sbatch
#   sbatch --job-name=sweep-b32 --export=ALL,SWEEP_BATCH_SIZES="32" scripts/kuma-sft-sweep.sbatch
#   sbatch --job-name=sweep-b64 --export=ALL,SWEEP_BATCH_SIZES="64" scripts/kuma-sft-sweep.sbatch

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
num_gpus=${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

"$python_bin" - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
PY

run=${RUN:-"/scratch/$USER/runs/matched-3ep-b64"}
checkpoint=${MIDTRAIN_CHECKPOINT:-"$run/midtrain/baseline"}
sweep_dir=${SWEEP_DIR:-"$run/sft-sweep-cited"}
cache=${SFT_SWEEP_CACHE:-"$sweep_dir/cache-val1000"}
dialogues=${DIALOGUES:-"$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"}

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
instruct=swiss-ai/Apertus-v1.1-0.5B-Instruct
instruct_rev=${INSTRUCT_REV:-a140fd61fb57422c36a26301caea17edee799874}

val_per_lang=${VAL_PER_LANG:-1000}
split_seed=${SPLIT_SEED:-42}
sft_epochs=${SFT_EPOCHS:-1.0}
sft_batch_size=${SFT_BATCH_SIZE:-1}
gen_per_lang=${GEN_PER_LANG:-100}
seed=${SEED:-42}
eval_temperature=${EVAL_TEMPERATURE:-0.75}
eval_top_p=${EVAL_TOP_P:-0.95}
eval_seed=${EVAL_SEED:-42}

sweep_batch_sizes=${SWEEP_BATCH_SIZES:-"16 32 64"}
sweep_lrs=${SWEEP_LRS:-"3e-5 6e-5 1.2e-4"}
# Optional explicit space-separated "BS:LR" pairs (overrides Cartesian product),
# e.g. SWEEP_PAIRS="16:3e-5 16:6e-5 16:1.2e-4 32:3e-5"
sweep_pairs=${SWEEP_PAIRS:-""}

mkdir -p "$sweep_dir/results"

# 1. Build shared 28k train / 2k val (1,000 EN + 1,000 FR) cited SFT cache under flock
(
    flock -x 9
    if [[ ! -f "$run/apertus-template/chat_template.jinja" ]]; then
        echo "=== [1/3] Downloading Apertus chat template ==="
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
    recipe_args=(--wildchat-cited --dialogues "$dialogues"
        --chat-template "$run/apertus-template/chat_template.jinja"
        --sequence-length 2048 --val-per-language "$val_per_lang")
    if [[ ! -f "$cache/sft.json" ]]; then
        echo "=== [1/3] Building held-out cited SFT sweep cache (val=$val_per_lang/lang) ==="
        "$python_bin" -m spp_mvp.sft prepare \
            "${recipe_args[@]}" \
            --split-seed "$split_seed" \
            --model "$model" \
            --model-revision "$model_rev" \
            --output-dir "$cache"
    else
        "$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
    fi
) 9>"$sweep_dir/.cache.lock"

# 2. Train + evaluate each (B, lr) configuration
pairs=()
if [[ -n "$sweep_pairs" ]]; then
    read -r -a pairs <<< "$sweep_pairs"
else
    for bs_global in $sweep_batch_sizes; do
        for lr in $sweep_lrs; do
            pairs+=("${bs_global}:${lr}")
        done
    done
fi

for pair in "${pairs[@]}"; do
    bs_global=${pair%%:*}
    lr=${pair#*:}
    denom=$((sft_batch_size * num_gpus))
    if (( bs_global % denom != 0 )); then
        echo "Global batch size $bs_global not divisible by bs*num_gpus ($denom)" >&2
        exit 2
    fi
    ga=$((bs_global / denom))
    tag="bs${bs_global}_lr${lr}"
    out_dir="$sweep_dir/checkpoints/$tag"
    eval_json="$sweep_dir/results/$tag.eval.json"

    if [[ ! -f "$out_dir/config.json" ]]; then
        echo "=== [2/3] Training $tag (B=$bs_global [${num_gpus}x GPU, bs=$sft_batch_size, ga=$ga], lr=$lr, ep=$sft_epochs) ==="
        rm -rf "$out_dir"
        if (( num_gpus > 1 )); then
            "$torchrun_bin" --standalone --nproc_per_node="$num_gpus" -m spp_mvp.sft train \
                --checkpoint "$checkpoint" \
                --cache-dir "$cache" \
                --output-dir "$out_dir" \
                --epochs "$sft_epochs" \
                --batch-size "$sft_batch_size" \
                --gradient-accumulation-steps "$ga" \
                --learning-rate "$lr" \
                --seed "$seed"
        else
            "$python_bin" -m spp_mvp.sft train \
                --checkpoint "$checkpoint" \
                --cache-dir "$cache" \
                --output-dir "$out_dir" \
                --epochs "$sft_epochs" \
                --batch-size "$sft_batch_size" \
                --gradient-accumulation-steps "$ga" \
                --learning-rate "$lr" \
                --seed "$seed"
        fi
    fi

    if [[ ! -f "$eval_json" ]]; then
        echo "=== [2/3] Evaluating $tag on held-out WildChat dev (loss + greedy loops) ==="
        "$python_bin" -m spp_mvp.sft_eval eval \
            --checkpoint "$out_dir" \
            --cache-dir "$cache" \
            --output "$eval_json" \
            --label "$tag" \
            --global-batch-size "$bs_global" \
            --learning-rate "$lr" \
            --gen-per-lang "$gen_per_lang" \
            --temperature "$eval_temperature" \
            --top-p "$eval_top_p" \
            --seed "$eval_seed" \
            --save-generations
    fi
done

# 3. Print ranked summary table over all completed configs in $sweep_dir/results
echo "=== [3/3] Sweep summary so far ==="
"$python_bin" -m spp_mvp.sft_eval summarize \
    --sweep-dir "$sweep_dir/results" \
    --output "$sweep_dir/sweep-summary.json"
