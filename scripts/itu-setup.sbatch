#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-itu-setup
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:45:00
#SBATCH --output=runs/slurm/%x-%j.out

# Build the relocatable Python/CUDA environment in node-local /tmp (avoiding
# /home NFS small-file bottlenecks), verify bfloat16 CUDA execution after
# relocation, pre-build the shared 28k train / 2k val cited WildChat SFT cache,
# and publish a single sequential itu-env.tar tarball to $RUN.

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"

JOB_TMP="/tmp/${USER}-slurm-${SLURM_JOB_ID:-$$}"
mkdir -p runs/slurm "$JOB_TMP/tmp" "$JOB_TMP/uv-cache" "$JOB_TMP/hf-cache" "$JOB_TMP/triton" "$JOB_TMP/build-env"
trap 'rm -rf "$JOB_TMP"' EXIT

export PATH="$HOME/.local/bin:$PATH"
export TMPDIR="$JOB_TMP/tmp"
export UV_CACHE_DIR="$JOB_TMP/uv-cache"
export HF_HOME="$JOB_TMP/hf-cache"
export TRITON_CACHE_DIR="$JOB_TMP/triton"
export WANDB_MODE=offline
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-2}}

run=${RUN:-"$HOME/runs/matched-3ep-b64"}
mkdir -p "$run"

echo "=== [1/4] Building uv environment in node-local /tmp on $(hostname) ==="
export UV_PYTHON_INSTALL_DIR="$JOB_TMP/build-env/uv-python"
export UV_PROJECT_ENVIRONMENT="$JOB_TMP/build-env/venv"
uv sync --python 3.12 --no-editable --link-mode=copy --locked --extra cu128

# Convert venv/bin/python* symlinks to relative paths inside build-env for relocation.
py_rel=$(cd "$JOB_TMP/build-env/venv/bin" && /usr/bin/python3 -c 'import os; print(os.path.relpath(os.path.realpath("python"), "."))')
ln -sfn "$py_rel" "$JOB_TMP/build-env/venv/bin/python"
ln -sfn "python" "$JOB_TMP/build-env/venv/bin/python3"
ln -sfn "python" "$JOB_TMP/build-env/venv/bin/python3.12"

tar -cf "$JOB_TMP/itu-env.tar" -C "$JOB_TMP/build-env" uv-python venv
rm -rf "$JOB_TMP/build-env"

echo "=== [2/4] Verifying relocated env, imports & CUDA bfloat16 on $(hostname) ==="
mkdir -p "$JOB_TMP/test-env"
tar -xf "$JOB_TMP/itu-env.tar" -C "$JOB_TMP/test-env"
py_bin_dir=$(dirname "$(readlink -f "$JOB_TMP/test-env/venv/bin/python")")
sed -i "s|^home = .*|home = $py_bin_dir|" "$JOB_TMP/test-env/venv/pyvenv.cfg"
python_bin="$JOB_TMP/test-env/venv/bin/python"

"$python_bin" - <<'PY'
import os
import socket
import torch
import transformers
import datasets
import accelerate
import spp_mvp

visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if not visible:
    raise SystemExit("CUDA_VISIBLE_DEVICES must be non-empty under Slurm.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
if torch.cuda.device_count() != 1:
    raise SystemExit(
        f"Expected exactly 1 visible GPU, got {torch.cuda.device_count()} (CUDA_VISIBLE_DEVICES={visible!r})"
    )

x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
y = (x @ x).sum().item()
print(
    f"Host={socket.gethostname()} GPU={torch.cuda.get_device_name(0)} "
    f"CUDA_VISIBLE_DEVICES={visible} torch={torch.__version__} "
    f"transformers={transformers.__version__} bf16_matmul={y}",
    flush=True,
)
PY

sweep_dir=${SWEEP_DIR:-"$run/sft-sweep-cited"}
cache=${SFT_SWEEP_CACHE:-"$sweep_dir/cache-val1000"}
dialogues=${DIALOGUES:-"$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"}

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
instruct=swiss-ai/Apertus-v1.1-0.5B-Instruct
instruct_rev=${INSTRUCT_REV:-a140fd61fb57422c36a26301caea17edee799874}

val_per_lang=${VAL_PER_LANG:-1000}
split_seed=${SPLIT_SEED:-42}

mkdir -p "$sweep_dir/results"

echo "=== [3/4] Preparing shared 28k/2k cited SFT sweep cache ==="
if [[ ! -f "$run/apertus-template/chat_template.jinja" ]]; then
    echo "Downloading Apertus chat template..."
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
    echo "Building held-out cited SFT sweep cache (val=$val_per_lang/lang)..."
    rm -rf "$cache"
    "$python_bin" -m spp_mvp.sft prepare \
        "${recipe_args[@]}" \
        --split-seed "$split_seed" \
        --model "$model" \
        --model-revision "$model_rev" \
        --output-dir "$cache"
else
    "$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
fi

echo "=== [4/4] Publishing single-file $run/itu-env.tar ==="
cp "$JOB_TMP/itu-env.tar" "$run/.itu-env.tar.$$"
mv -f "$run/.itu-env.tar.$$" "$run/itu-env.tar"
ls -lh "$run/itu-env.tar" "$cache/sft.json"

echo "ITU setup complete."
