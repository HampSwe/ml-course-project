#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-sft
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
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

arm=${ARM:-baseline}
if [[ "$arm" == baseline ]]; then
    recipe=${SFT_RECIPE:-original}
else
    recipe=${SFT_RECIPE:-cited}
fi
run=${RUN:-"/scratch/$USER/runs/baseline-500k"}
if [[ "$arm" != baseline && "$recipe" == cited ]]; then
    run=${RUN:-"/scratch/$USER/runs/annotated-500k"}
fi
mkdir -p "$run"
cache=${SFT_CACHE:-"$run/sft-cache"}
case "$recipe" in
    original) dialogues="$run/dialogues.jsonl" ;;
    cited) dialogues="$repo/datasets/terra-100k/wildchat/sft-cited-30k.json" ;;
    *) echo "SFT_RECIPE must be original or cited" >&2; exit 2 ;;
esac

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
instruct=swiss-ai/Apertus-v1.1-0.5B-Instruct
instruct_rev=${INSTRUCT_REV:-a140fd61fb57422c36a26301caea17edee799874}

wildchat_per_lang=${WILDCHAT_PER_LANG:-15000}
sft_epochs=${SFT_EPOCHS:-1.0}
sft_batch_size=${SFT_BATCH_SIZE:-1}
sft_grad_accum=${SFT_GRAD_ACCUM:-2}
sft_lr=${SFT_LR:-1e-4}

sft_tracking=()
if [[ -n ${WANDB_PROJECT:-} ]]; then
    job_tag=${SLURM_JOB_ID:-local}
    sft_tracking=(--wandb --run-name "${arm}-sft-$job_tag")
fi

if [[ "$recipe" == original && ! -f "$dialogues" ]]; then
    echo "=== [1/2] Sampling WildChat-1M original pairs ($wildchat_per_lang per language) ==="
    "$python_bin" -m spp_mvp.data wildchat-original \
        --run-dir "$run" \
        --per-language "$wildchat_per_lang"
fi

if [[ ! -f "$run/apertus-template/chat_template.jinja" ]]; then
    echo "=== [1/2] Downloading Apertus chat template ==="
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

recipe_args=("--wildchat-$recipe" --dialogues "$dialogues"
    --chat-template "$run/apertus-template/chat_template.jinja" --sequence-length 2048)
if [[ ! -f "$cache/sft.json" ]]; then
    echo "=== [1/2] Building SFT cache ==="
    "$python_bin" -m spp_mvp.sft prepare \
        "${recipe_args[@]}" \
        --model "$model" \
        --model-revision "$model_rev" \
        --output-dir "$cache"
else
    "$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
fi

checkpoint=${MIDTRAIN_CHECKPOINT:-"$run/midtrain/$arm"}

# 2. Post-training SFT (DDP across $num_gpus GPUs)
if [[ ! -f "$run/sft/$arm/config.json" ]]; then
    echo "=== [2/2] Running $arm SFT ($sft_epochs epochs, ${num_gpus}x GPU, bs=$sft_batch_size, ga=$sft_grad_accum, lr=$sft_lr) ==="
    "$torchrun_bin" --standalone --nproc_per_node="$num_gpus" -m spp_mvp.sft train \
        --checkpoint "$checkpoint" \
        --cache-dir "$cache" \
        --output-dir "$run/sft/$arm" \
        --epochs "$sft_epochs" \
        --batch-size "$sft_batch_size" \
        --gradient-accumulation-steps "$sft_grad_accum" \
        --learning-rate "$sft_lr" \
        "${sft_tracking[@]}"
fi

echo "=== $arm SFT complete: $run/sft/$arm ==="
