#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-sft-eval-only
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --constraint="gpu_h100|gpu_l40s|gpu_a100_80gb|gpu_a100_40gb|gpu_a30"
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=runs/slurm/%x-%j.out

# Single-GPU eval-only job over the 9 saved SFT sweep checkpoints on ITU HPC3:
#   Pass 1: T = 0.0 (greedy) with <SPECIAL_68> stop token fixed -> results-t0/
#   Pass 2: T = 0.75, top_p = 0.95, seed = 42                    -> results-t075/ + results/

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
"$python_bin" -c "import pathlib, spp_mvp.sft_eval as m; assert pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), m.__file__"

"$python_bin" - <<'PY'
import os
import socket
import torch

visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if not visible:
    raise SystemExit("CUDA_VISIBLE_DEVICES must be non-empty under Slurm.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
y = (x @ x).sum().item()
print(
    f"Host={socket.gethostname()} GPU={torch.cuda.get_device_name(0)} "
    f"CUDA_VISIBLE_DEVICES={visible} torch={torch.__version__} bf16_matmul={y}",
    flush=True,
)
PY

gpu_vram_gib=$("$python_bin" -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)))")
if (( gpu_vram_gib >= 38 )); then
    loss_batch_size=${LOSS_BATCH_SIZE:-16}
    gen_batch_size=${GEN_BATCH_SIZE:-32}
else
    loss_batch_size=${LOSS_BATCH_SIZE:-8}
    gen_batch_size=${GEN_BATCH_SIZE:-16}
fi
echo "Eval batch sizes: loss_bs=$loss_batch_size, gen_bs=$gen_batch_size (GPU VRAM=${gpu_vram_gib} GiB)"

sweep_dir=${SWEEP_DIR:-"$run/sft-sweep-cited"}
cache=${SFT_SWEEP_CACHE:-"$sweep_dir/cache-val1000"}
dialogues=${DIALOGUES:-"$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"}
val_per_lang=${VAL_PER_LANG:-1000}
gen_per_lang=${GEN_PER_LANG:-100}
eval_top_p=${EVAL_TOP_P:-0.95}
eval_seed=${EVAL_SEED:-42}

if [[ ! -f "$cache/sft.json" ]]; then
    echo "Missing pre-built SFT cache at $cache/sft.json" >&2
    exit 2
fi
recipe_args=(--wildchat-cited --dialogues "$dialogues"
    --chat-template "$run/apertus-template/chat_template.jinja"
    --sequence-length 2048 --val-per-language "$val_per_lang")
"$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"

# Preserve the pre-fix results once for auditability.
if [[ -d "$sweep_dir/results" && ! -d "$sweep_dir/results-pre-stop68-fix" ]]; then
    echo "=== Backing up pre-stop68-fix results ==="
    cp -a "$sweep_dir/results" "$sweep_dir/results-pre-stop68-fix"
    if [[ -f "$sweep_dir/sweep-summary.json" ]]; then
        cp "$sweep_dir/sweep-summary.json" "$sweep_dir/sweep-summary-pre-stop68-fix.json"
    fi
fi

mkdir -p "$sweep_dir/results-t0" "$sweep_dir/results-t075" "$sweep_dir/results"

# First pair recomputes val_loss from scratch to verify exact agreement with pre-fix val_loss.
pairs=(
    "16:1.2e-4"
    "32:1.2e-4"
    "64:1.2e-4"
    "16:6e-5"
    "32:6e-5"
    "64:6e-5"
    "16:3e-5"
    "32:3e-5"
    "64:3e-5"
)

echo "=== [Pass 1/2] Greedy (T=0.0) with <SPECIAL_68> stop token ==="
for idx in "${!pairs[@]}"; do
    pair=${pairs[$idx]}
    bs_global=${pair%%:*}
    lr=${pair#*:}
    tag="bs${bs_global}_lr${lr}"
    ckpt="$sweep_dir/checkpoints/$tag"
    out_t0="$sweep_dir/results-t0/$tag.eval.json"

    reuse_args=()
    if (( idx > 0 )) && [[ -f "$sweep_dir/results-pre-stop68-fix/$tag.eval.json" ]]; then
        reuse_args=(--reuse-val-loss "$sweep_dir/results-pre-stop68-fix/$tag.eval.json")
    fi

    "$python_bin" -m spp_mvp.sft_eval eval \
        --checkpoint "$ckpt" \
        --cache-dir "$cache" \
        --output "$JOB_TMP/t0-$tag.eval.json" \
        --label "$tag" \
        --global-batch-size "$bs_global" \
        --learning-rate "$lr" \
        --loss-batch-size "$loss_batch_size" \
        --gen-batch-size "$gen_batch_size" \
        --gen-per-lang "$gen_per_lang" \
        --temperature 0.0 \
        "${reuse_args[@]}" \
        --save-generations
    cp "$JOB_TMP/t0-$tag.eval.generations.jsonl" "$sweep_dir/results-t0/$tag.eval.generations.jsonl.tmp.$$"
    mv -f "$sweep_dir/results-t0/$tag.eval.generations.jsonl.tmp.$$" "$sweep_dir/results-t0/$tag.eval.generations.jsonl"
    cp "$JOB_TMP/t0-$tag.eval.json" "$out_t0.tmp.$$"
    mv -f "$out_t0.tmp.$$" "$out_t0"
done

"$python_bin" -m spp_mvp.sft_eval summarize \
    --sweep-dir "$sweep_dir/results-t0" \
    --output "$JOB_TMP/sweep-summary-t0.json"
cp "$JOB_TMP/sweep-summary-t0.json" "$sweep_dir/.sweep-summary-t0.json.$$"
mv -f "$sweep_dir/.sweep-summary-t0.json.$$" "$sweep_dir/sweep-summary-t0.json"

echo "=== [Pass 2/2] Stochastic (T=0.75, top_p=$eval_top_p, seed=$eval_seed) with <SPECIAL_68> stop token ==="
for pair in "${pairs[@]}"; do
    bs_global=${pair%%:*}
    lr=${pair#*:}
    tag="bs${bs_global}_lr${lr}"
    ckpt="$sweep_dir/checkpoints/$tag"
    out_t075="$sweep_dir/results-t075/$tag.eval.json"
    out_main="$sweep_dir/results/$tag.eval.json"

    "$python_bin" -m spp_mvp.sft_eval eval \
        --checkpoint "$ckpt" \
        --cache-dir "$cache" \
        --output "$JOB_TMP/t075-$tag.eval.json" \
        --label "$tag" \
        --global-batch-size "$bs_global" \
        --learning-rate "$lr" \
        --loss-batch-size "$loss_batch_size" \
        --gen-batch-size "$gen_batch_size" \
        --gen-per-lang "$gen_per_lang" \
        --temperature 0.75 \
        --top-p "$eval_top_p" \
        --seed "$eval_seed" \
        --reuse-val-loss "$sweep_dir/results-t0/$tag.eval.json" \
        --save-generations

    cp "$JOB_TMP/t075-$tag.eval.generations.jsonl" "$sweep_dir/results-t075/$tag.eval.generations.jsonl.tmp.$$"
    mv -f "$sweep_dir/results-t075/$tag.eval.generations.jsonl.tmp.$$" "$sweep_dir/results-t075/$tag.eval.generations.jsonl"
    cp "$JOB_TMP/t075-$tag.eval.json" "$out_t075.tmp.$$"
    mv -f "$out_t075.tmp.$$" "$out_t075"

    cp "$JOB_TMP/t075-$tag.eval.generations.jsonl" "$sweep_dir/results/$tag.eval.generations.jsonl.tmp.$$"
    mv -f "$sweep_dir/results/$tag.eval.generations.jsonl.tmp.$$" "$sweep_dir/results/$tag.eval.generations.jsonl"
    cp "$JOB_TMP/t075-$tag.eval.json" "$out_main.tmp.$$"
    mv -f "$out_main.tmp.$$" "$out_main"
done

"$python_bin" -m spp_mvp.sft_eval summarize \
    --sweep-dir "$sweep_dir/results-t075" \
    --output "$JOB_TMP/sweep-summary-t075.json"
cp "$JOB_TMP/sweep-summary-t075.json" "$sweep_dir/.sweep-summary-t075.json.$$"
mv -f "$sweep_dir/.sweep-summary-t075.json.$$" "$sweep_dir/sweep-summary-t075.json"
cp "$JOB_TMP/sweep-summary-t075.json" "$sweep_dir/.sweep-summary.json.$$"
mv -f "$sweep_dir/.sweep-summary.json.$$" "$sweep_dir/sweep-summary.json"
