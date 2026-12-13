#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-sft-sweep
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --constraint="gpu_h100|gpu_l40s|gpu_a100_80gb|gpu_a100_40gb|gpu_a30"
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# 3x3 SFT hyperparameter sweep on the Plain baseline checkpoint + Cited SFT (ITU HPC3):
#   B in {16, 32, 64} x lr in {3e-5, 6e-5, 1.2e-4} (1 epoch each)
# Evaluated strictly on a held-out EN/FR WildChat validation split (val loss +
# greedy repetition-loop rate), never touching Minionese tier_1.
#
# Launch all 9 configs in parallel or subsets via SWEEP_PAIRS, e.g.:
#   sbatch --job-name=sw-b16-3e5 --gres=gpu:h100:1 --export=ALL,SWEEP_PAIRS="16:3e-5" scripts/itu-sft-sweep.sbatch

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
if (( gpu_vram_gib >= 38 )); then
    loss_batch_size=${LOSS_BATCH_SIZE:-16}
    gen_batch_size=${GEN_BATCH_SIZE:-32}
else
    loss_batch_size=${LOSS_BATCH_SIZE:-8}
    gen_batch_size=${GEN_BATCH_SIZE:-16}
fi
echo "Auto-selected micro-batch: sft_batch_size=$sft_batch_size, loss_bs=$loss_batch_size, gen_bs=$gen_batch_size (GPU VRAM=${gpu_vram_gib} GiB)"

checkpoint=${MIDTRAIN_CHECKPOINT:-"$run/midtrain/baseline"}
sweep_dir=${SWEEP_DIR:-"$run/sft-sweep-cited"}
cache=${SFT_SWEEP_CACHE:-"$sweep_dir/cache-val1000"}
dialogues=${DIALOGUES:-"$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"}

if [[ ! -f "$checkpoint/model.safetensors" || ! -f "$checkpoint/config.json" ]]; then
    echo "Missing midtrain checkpoint files in $checkpoint (expected model.safetensors and config.json)" >&2
    exit 2
fi

val_per_lang=${VAL_PER_LANG:-1000}
sft_epochs=${SFT_EPOCHS:-1.0}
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

# 1. Verify pre-built 28k train / 2k val (1,000 EN + 1,000 FR) cited SFT cache (never flock on NFS)
if [[ ! -f "$cache/sft.json" ]]; then
    echo "Missing pre-built SFT cache at $cache/sft.json (run scripts/itu-setup.sbatch first)" >&2
    exit 2
fi
recipe_args=(--wildchat-cited --dialogues "$dialogues"
    --chat-template "$run/apertus-template/chat_template.jinja"
    --sequence-length 2048 --val-per-language "$val_per_lang")
"$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"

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
            "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$num_gpus" -m spp_mvp.sft train \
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
            --output "$JOB_TMP/$tag.eval.json" \
            --label "$tag" \
            --global-batch-size "$bs_global" \
            --learning-rate "$lr" \
            --loss-batch-size "$loss_batch_size" \
            --gen-batch-size "$gen_batch_size" \
            --gen-per-lang "$gen_per_lang" \
            --temperature "$eval_temperature" \
            --top-p "$eval_top_p" \
            --seed "$eval_seed" \
            --save-generations
        cp "$JOB_TMP/$tag.eval.generations.jsonl" "$sweep_dir/results/$tag.eval.generations.jsonl"
        cp "$JOB_TMP/$tag.eval.json" "$eval_json.tmp.$$"
        mv -f "$eval_json.tmp.$$" "$eval_json"
    fi
done

# 3. Print ranked summary table over all completed configs in $sweep_dir/results
echo "=== [3/3] Sweep summary so far ==="
"$python_bin" -m spp_mvp.sft_eval summarize \
    --sweep-dir "$sweep_dir/results" \
    --output "$JOB_TMP/sweep-summary.json"
cp "$JOB_TMP/sweep-summary.json" "$sweep_dir/.sweep-summary.json.$$"
mv -f "$sweep_dir/.sweep-summary.json.$$" "$sweep_dir/sweep-summary.json"
