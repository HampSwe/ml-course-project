#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-eval-k5
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --constraint="gpu_h100|gpu_l40s|gpu_a100_80gb|gpu_a100_40gb|gpu_a30"
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# DLAB-matched k=5 multi-sample Minionese tier_1 generation (T=0.7, top_p=1.0) on ITU HPC3:
#   Reuses the saved full-30k Cited SFT checkpoints (B=16, lr=2.4e-4).
#   Fixed eval_batch_size=16 guarantees identical seed+offset pairing across GPUs.
#
# Launch per arm:
#   ARM=baseline sbatch --job-name=ev5-plain --export=ALL scripts/itu-eval-gen-k5.sbatch
#   ARM=en       sbatch --job-name=ev5-refl  --export=ALL scripts/itu-eval-gen-k5.sbatch
#
# Or split seeds across parallel GPUs via SEEDS, e.g.:
#   ARM=baseline SEEDS="42 10042" sbatch --job-name=ev5-plain-a --export=ALL scripts/itu-eval-gen-k5.sbatch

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
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-2}}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

run=${RUN:-"$HOME/runs/matched-3ep-b64"}
env_tar=${ITU_ENV_TAR:-"$run/itu-env.tar"}
if [[ ! -f "$env_tar" ]]; then
    echo "Missing $env_tar" >&2
    exit 2
fi
mkdir -p "$JOB_TMP/env"
tar -xf "$env_tar" -C "$JOB_TMP/env"
py_bin_dir=$(dirname "$(readlink -f "$JOB_TMP/env/venv/bin/python")")
sed -i "s|^home = .*|home = $py_bin_dir|" "$JOB_TMP/env/venv/pyvenv.cfg"

python_bin=${PYTHON_BIN:-"$JOB_TMP/env/venv/bin/python"}
"$python_bin" -c "import pathlib, spp_mvp.evaluation as m; assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), m.__file__"

"$python_bin" - <<'PY'
import os
import socket
import torch

visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if not visible:
    raise SystemExit("CUDA_VISIBLE_DEVICES must be non-empty under Slurm.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required.")
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
y = (x @ x).sum().item()
print(
    f"Host={socket.gethostname()} GPU={torch.cuda.get_device_name(0)} "
    f"CUDA_VISIBLE_DEVICES={visible} torch={torch.__version__} bf16_matmul={y}",
    flush=True,
)
PY

arm=${ARM:-baseline}
final_dir=${FINAL_DIR:-"$run/sft-final-b16-lr2.4e-4"}
ckpt=${EVAL_CHECKPOINT:-"$final_dir/checkpoints/$arm"}
out_subdir=${OUT_SUBDIR:-"eval-dlab-k5-t07"}
out_dir="$final_dir/$out_subdir"
minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}

eval_temperature=${EVAL_TEMPERATURE:-0.7}
eval_top_p=${EVAL_TOP_P:-1.0}
eval_batch_size=${EVAL_BATCH_SIZE:-16}
eval_languages=${EVAL_LANGUAGES:-"en,fr"}
seeds_str=${SEEDS:-"42 10042 20042 30042 40042"}

if [[ ! -r "$ckpt/model.safetensors" || ! -f "$ckpt/config.json" ]]; then
    echo "Missing readable SFT checkpoint at $ckpt" >&2
    exit 2
fi
if [[ ! -d "$minionese_dir/standard_translation/tier_1" ]]; then
    echo "Missing Minionese tier_1 dataset directory at $minionese_dir" >&2
    exit 2
fi

mkdir -p "$out_dir"
read -r -a seeds <<< "$seeds_str"

for seed in "${seeds[@]}"; do
    out_file="$out_dir/${arm}_s${seed}.responses.json"
    if [[ -f "$out_file" ]]; then
        echo "=== Skipping existing $out_file ==="
        continue
    fi
    echo "=== Generating $arm (langs=$eval_languages, seed=$seed, T=$eval_temperature, top_p=$eval_top_p, bs=$eval_batch_size) ==="
    "$python_bin" -m spp_mvp.evaluation \
        --dataset-dir "$minionese_dir" \
        --checkpoint "$ckpt" \
        --output "$JOB_TMP/${arm}_s${seed}.json" \
        --languages "$eval_languages" \
        --generate-only \
        --temperature "$eval_temperature" \
        --top-p "$eval_top_p" \
        --seed "$seed" \
        --batch-size "$eval_batch_size" \
        --device cuda
    cp "$JOB_TMP/${arm}_s${seed}.responses.json" "$out_file.tmp.$$"
    mv -f "$out_file.tmp.$$" "$out_file"
    ls -lh "$out_file"
done
