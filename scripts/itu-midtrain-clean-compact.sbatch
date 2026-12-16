#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-midtrain-clean-compact
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# Matched Plain (ARM=baseline) vs Reflections (ARM=en) 3-epoch mid-training on ITU HPC3
# using the filtered-compact corpus (0% unannotated unsafe docs) and locked Kuma parameters:
#   B = 64, lr = 6e-5, warmup_ratio = 0.03, 3 epochs (3,434 steps), annotated_weight = 0.6758, seed = 42
#
# Launch examples:
#   ARM=en       sbatch --job-name=mt-cc-refl  --export=ALL scripts/itu-midtrain-clean-compact.sbatch
#   ARM=baseline sbatch --job-name=mt-cc-plain --gres=gpu:a30:2 --mem=40G --export=ALL scripts/itu-midtrain-clean-compact.sbatch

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
default_omp=$(( (${SLURM_CPUS_PER_TASK:-8} + ${SLURM_GPUS_ON_NODE:-1} - 1) / ${SLURM_GPUS_ON_NODE:-1} ))
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$default_omp}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

run=${RUN:-"$HOME/runs/matched-trilingual-clean-compact"}
env_tar=${ITU_ENV_TAR:-"$HOME/runs/matched-3ep-b64/itu-env.tar"}
if [[ ! -f "$env_tar" ]]; then
    echo "Missing $env_tar (run scripts/itu-setup.sbatch first)" >&2
    exit 2
fi
mkdir -p "$JOB_TMP/env" "$run"
tar -xf "$env_tar" -C "$JOB_TMP/env"
py_bin_dir=$(dirname "$(readlink -f "$JOB_TMP/env/venv/bin/python")")
sed -i "s|^home = .*|home = $py_bin_dir|" "$JOB_TMP/env/venv/pyvenv.cfg"

python_bin=${PYTHON_BIN:-"$JOB_TMP/env/venv/bin/python"}
num_gpus=${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
"$python_bin" -c "import pathlib, spp_mvp.training as m; assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), m.__file__"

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

arm=${ARM:-baseline}
case "$arm" in
    baseline|en) ;;
    *) echo "ARM must be baseline or en (got: $arm)" >&2; exit 2 ;;
esac

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
reflections=${REFLECTIONS:-"$run/reflections-trilingual-75k.jsonl"}

if [[ ! -f "$run/corpus.jsonl" || ! -f "$run/corpus.metadata.json" ]]; then
    echo "Missing $run/corpus.jsonl or $run/corpus.metadata.json" >&2
    exit 2
fi
if [[ "$arm" != baseline && ! -f "$reflections" ]]; then
    echo "Missing reflections file: $reflections" >&2
    exit 2
fi

gpu_vram_gib=$("$python_bin" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)))")
if [[ -n "${MIDTRAIN_BATCH_SIZE:-}" ]]; then
    midtrain_batch_size=$MIDTRAIN_BATCH_SIZE
elif (( gpu_vram_gib >= 70 )); then
    midtrain_batch_size=2
elif (( gpu_vram_gib < 38 )); then
    midtrain_batch_size=1
else
    midtrain_batch_size=2
fi
echo "Selected micro-batch: midtrain_batch_size=$midtrain_batch_size (GPU VRAM=${gpu_vram_gib} GiB, num_gpus=$num_gpus)"

global_batch_size=${GLOBAL_BATCH_SIZE:-64}
total_annotated_docs=${TOTAL_ANNOTATED_DOCS:-75000}
num_languages=${NUM_LANGUAGES:-3}
midtrain_epochs=${MIDTRAIN_EPOCHS:-2}
annotated_weight=${ANNOTATED_WEIGHT:-0.6758}
midtrain_lr=${MIDTRAIN_LR:-6e-5}
warmup_ratio=${WARMUP_RATIO:-0.03}
logging_steps=${LOGGING_STEPS:-50}
val_marked_per_lang=${VAL_MARKED_PER_LANG:-250}
val_compact=${VAL_COMPACT:-250}
eval_steps=${EVAL_STEPS:-500}
seed=${SEED:-42}

denom=$((midtrain_batch_size * num_gpus))
if (( global_batch_size % denom != 0 )); then
    echo "GLOBAL_BATCH_SIZE ($global_batch_size) must be divisible by bs*num_gpus ($denom)" >&2
    exit 2
fi
midtrain_grad_accum=$((global_batch_size / denom))

if [[ -n ${MIDTRAIN_STEPS:-} ]]; then
    midtrain_steps=$MIDTRAIN_STEPS
else
    # Total annotated docs minus (num_languages * val_marked_per_lang) held out for validation
    midtrain_steps=$("$python_bin" -c "
import math
train_marked = int('$total_annotated_docs') - int('$num_languages') * int('$val_marked_per_lang')
rows_per_epoch = train_marked / float('$annotated_weight')
total_rows = rows_per_epoch * float('$midtrain_epochs')
print(math.ceil(total_rows / int('$global_batch_size')))
")
fi

extra_args=()
if [[ "$arm" != baseline ]]; then
    extra_args+=(--reflections "$reflections")
fi

midtrain_tracking=()
if [[ -n ${WANDB_PROJECT:-} ]]; then
    job_tag=${SLURM_JOB_ID:-local}
    midtrain_tracking=(--wandb --run-name "matched-${arm}-clean-compact-$job_tag")
fi

out_dir="$run/midtrain/$arm"
if [[ ! -f "$out_dir/midtraining.json" ]]; then
    echo "=== Running clean-compact $arm mid-training ($midtrain_epochs ep -> $midtrain_steps steps, B=$global_batch_size [${num_gpus}x GPU, bs=$midtrain_batch_size, ga=$midtrain_grad_accum], lr=$midtrain_lr, warmup=$warmup_ratio) ==="
    if (( num_gpus > 1 )); then
        "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$num_gpus" -m spp_mvp.training \
            --run-dir "$run" \
            --arm "$arm" \
            "${extra_args[@]}" \
            --model "$model" \
            --model-revision "$model_rev" \
            --max-steps "$midtrain_steps" \
            --sequence-length 2048 \
            --annotated-weight "$annotated_weight" \
            --batch-size "$midtrain_batch_size" \
            --gradient-accumulation-steps "$midtrain_grad_accum" \
            --learning-rate "$midtrain_lr" \
            --warmup-ratio "$warmup_ratio" \
            --logging-steps "$logging_steps" \
            --val-marked-per-lang "$val_marked_per_lang" \
            --val-compact "$val_compact" \
            --eval-steps "$eval_steps" \
            --seed "$seed" \
            --output-dir "$out_dir" \
            "${midtrain_tracking[@]}"
    else
        "$python_bin" -m spp_mvp.training \
            --run-dir "$run" \
            --arm "$arm" \
            "${extra_args[@]}" \
            --model "$model" \
            --model-revision "$model_rev" \
            --max-steps "$midtrain_steps" \
            --sequence-length 2048 \
            --annotated-weight "$annotated_weight" \
            --batch-size "$midtrain_batch_size" \
            --gradient-accumulation-steps "$midtrain_grad_accum" \
            --learning-rate "$midtrain_lr" \
            --warmup-ratio "$warmup_ratio" \
            --logging-steps "$logging_steps" \
            --val-marked-per-lang "$val_marked_per_lang" \
            --val-compact "$val_compact" \
            --eval-steps "$eval_steps" \
            --seed "$seed" \
            --output-dir "$out_dir" \
            "${midtrain_tracking[@]}"
    fi
else
    echo "=== Reusing existing clean-compact $arm mid-training at $out_dir ==="
fi

echo "=== Clean-compact $arm mid-training complete: $out_dir ==="
