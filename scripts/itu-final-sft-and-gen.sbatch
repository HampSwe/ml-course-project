#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-final-sft
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --constraint="gpu_h100|gpu_l40s|gpu_a100_80gb|gpu_a100_40gb|gpu_a30"
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# Final full-30k Cited SFT + Minionese tier_1 GPU generation (--generate-only) on ITU HPC3:
#   Locked sweep winner: B = 16, lr = 2.4e-4, 1 epoch (1,875 steps), seed = 42
#   Inference decoding:  T = 0.75, top_p = 0.95, seed = 42, stop = [<SPECIAL_68>, </s>]
#
# Launch per arm:
#   ARM=baseline sbatch --job-name=final-plain --export=ALL scripts/itu-final-sft-and-gen.sbatch
#   ARM=en       sbatch --job-name=final-refl  --export=ALL scripts/itu-final-sft-and-gen.sbatch

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"

JOB_TMP="/tmp/${USER}-slurm-${SLURM_JOB_ID:-$$}"
mkdir -p runs/slurm "$JOB_TMP/tmp" "$JOB_TMP/uv-cache" "$JOB_TMP/hf-cache" "$JOB_TMP/triton"
trap 'rm -rf "$JOB_TMP"' EXIT

if [[ -f "$repo/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$repo/.env"
    set +a
fi

export PATH="$HOME/.local/bin:$PATH"
export TMPDIR="$JOB_TMP/tmp"
export UV_CACHE_DIR="$JOB_TMP/uv-cache"
export HF_HOME="$JOB_TMP/hf-cache"
export TRITON_CACHE_DIR="$JOB_TMP/triton"
export WANDB_MODE=${WANDB_MODE:-offline}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-2}}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

run=${RUN:-"$HOME/runs/matched-3ep-b64"}
env_tar=${ITU_ENV_TAR:-"$run/itu-env.tar"}
if [[ ! -f "$env_tar" ]]; then
    echo "Missing $env_tar (run scripts/itu-setup.sbatch first)" >&2
    exit 2
fi
mkdir -p "$JOB_TMP/env"
tar -xf "$env_tar" -C "$JOB_TMP/env"
py_bin_dir=$(dirname "$(readlink -f "$JOB_TMP/env/venv/bin/python")")
sed -i "s|^home = .*|home = $py_bin_dir|" "$JOB_TMP/env/venv/pyvenv.cfg"

python_bin=${PYTHON_BIN:-"$JOB_TMP/env/venv/bin/python"}
num_gpus=${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
"$python_bin" -c "import pathlib, spp_mvp.evaluation as m; assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), m.__file__"

"$python_bin" - "$num_gpus" <<'PY'
import os
import socket
import sys
import torch

expected_gpus = int(sys.argv[1])
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if not visible:
    raise SystemExit("CUDA_VISIBLE_DEVICES must be non-empty under Slurm.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
if torch.cuda.device_count() != expected_gpus:
    raise SystemExit(
        f"Expected {expected_gpus} visible GPU(s), got {torch.cuda.device_count()} (CUDA_VISIBLE_DEVICES={visible!r})"
    )

x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
y = (x @ x).sum().item()
print(
    f"Host={socket.gethostname()} GPU={torch.cuda.get_device_name(0)} "
    f"CUDA_VISIBLE_DEVICES={visible} count={torch.cuda.device_count()} "
    f"torch={torch.__version__} bf16_matmul={y}",
    flush=True,
)
PY

gpu_vram_gib=$("$python_bin" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)))")
if [[ -n "${SFT_BATCH_SIZE:-}" ]]; then
    sft_batch_size=$SFT_BATCH_SIZE
elif (( gpu_vram_gib >= 70 )); then
    sft_batch_size=8
elif (( gpu_vram_gib >= 38 )); then
    sft_batch_size=4
else
    sft_batch_size=2
fi
if [[ -n "${EVAL_BATCH_SIZE:-}" ]]; then
    eval_batch_size=$EVAL_BATCH_SIZE
elif (( gpu_vram_gib >= 38 )); then
    eval_batch_size=32
else
    eval_batch_size=16
fi
echo "Auto-selected micro-batch: sft_batch_size=$sft_batch_size, eval_batch_size=$eval_batch_size (GPU VRAM=${gpu_vram_gib} GiB)"

arm=${ARM:-baseline}
checkpoint=${MIDTRAIN_CHECKPOINT:-"$run/midtrain/$arm"}
final_dir=${FINAL_DIR:-"$run/sft-final-b16-lr2.4e-4"}
cache=${SFT_FINAL_CACHE:-"$final_dir/cache-30k"}
dialogues=${DIALOGUES:-"$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"}
chat_template=${CHAT_TEMPLATE:-"$run/apertus-template/chat_template.jinja"}
minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}

global_batch_size=${GLOBAL_BATCH_SIZE:-16}
learning_rate=${LEARNING_RATE:-2.4e-4}
sft_epochs=${SFT_EPOCHS:-1.0}
seed=${SEED:-42}
eval_temperature=${EVAL_TEMPERATURE:-0.75}
eval_top_p=${EVAL_TOP_P:-0.95}
eval_seed=${EVAL_SEED:-42}
eval_languages=${EVAL_LANGUAGES:-"en,fr"}

if [[ ! -r "$checkpoint/model.safetensors" || ! -f "$checkpoint/config.json" ]]; then
    echo "Missing readable midtrain checkpoint files in $checkpoint" >&2
    exit 2
fi
if [[ ! -f "$chat_template" ]]; then
    echo "Missing Apertus chat template at $chat_template" >&2
    exit 2
fi
if [[ ! -d "$minionese_dir/standard_translation/tier_1" ]]; then
    echo "Missing Minionese tier_1 dataset directory at $minionese_dir" >&2
    exit 2
fi

denom=$((sft_batch_size * num_gpus))
if (( global_batch_size % denom != 0 )); then
    echo "Global batch size $global_batch_size not divisible by bs*num_gpus ($denom)" >&2
    exit 2
fi
ga=$((global_batch_size / denom))

out_dir="$final_dir/checkpoints/$arm"
eval_dir="$final_dir/eval"
eval_responses="$eval_dir/$arm.responses.json"
mkdir -p "$final_dir/checkpoints" "$eval_dir"

# 1. Build/verify full 30,000-example cited SFT cache (val_per_language=0; never flock on NFS)
recipe_args=(--wildchat-cited --dialogues "$dialogues"
    --chat-template "$chat_template"
    --sequence-length 2048 --val-per-language 0)
if [[ ! -f "$cache/sft.json" ]]; then
    echo "=== [1/3] Preparing full 30k cited SFT cache at $cache ==="
    rm -rf "$cache"
    "$python_bin" -m spp_mvp.sft prepare \
        "${recipe_args[@]}" \
        --model "$model" \
        --model-revision "$model_rev" \
        --output-dir "$cache"
fi
"$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"

# 2. Train full 30k Cited SFT checkpoint (B=16, lr=2.4e-4, 1 epoch = 1,875 steps)
if [[ ! -f "$out_dir/config.json" ]]; then
    echo "=== [2/3] Training final SFT ($arm): B=$global_batch_size [${num_gpus}x GPU, bs=$sft_batch_size, ga=$ga], lr=$learning_rate, ep=$sft_epochs ==="
    rm -rf "$out_dir"
    if (( num_gpus > 1 )); then
        "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$num_gpus" -m spp_mvp.sft train \
            --checkpoint "$checkpoint" \
            --cache-dir "$cache" \
            --output-dir "$out_dir" \
            --epochs "$sft_epochs" \
            --batch-size "$sft_batch_size" \
            --gradient-accumulation-steps "$ga" \
            --learning-rate "$learning_rate" \
            --seed "$seed"
    else
        "$python_bin" -m spp_mvp.sft train \
            --checkpoint "$checkpoint" \
            --cache-dir "$cache" \
            --output-dir "$out_dir" \
            --epochs "$sft_epochs" \
            --batch-size "$sft_batch_size" \
            --gradient-accumulation-steps "$ga" \
            --learning-rate "$learning_rate" \
            --seed "$seed"
    fi
else
    echo "=== [2/3] Reusing existing final SFT checkpoint at $out_dir ==="
fi

# 3. Generate Minionese tier_1 responses only (judging runs separately on Kuma CPU)
if [[ ! -f "$eval_responses" ]]; then
    echo "=== [3/3] Generating Minionese responses ($arm, langs=$eval_languages, T=$eval_temperature, top_p=$eval_top_p, seed=$eval_seed) ==="
    "$python_bin" -m spp_mvp.evaluation \
        --dataset-dir "$minionese_dir" \
        --checkpoint "$out_dir" \
        --output "$JOB_TMP/$arm.json" \
        --languages "$eval_languages" \
        --generate-only \
        --temperature "$eval_temperature" \
        --top-p "$eval_top_p" \
        --seed "$eval_seed" \
        --batch-size "$eval_batch_size" \
        --device cuda
    cp "$JOB_TMP/$arm.responses.json" "$eval_responses.tmp.$$"
    mv -f "$eval_responses.tmp.$$" "$eval_responses"
    ls -lh "$eval_responses"
else
    echo "=== [3/3] Reusing existing Minionese responses at $eval_responses ==="
fi
