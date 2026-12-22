#!/usr/bin/env bash
#SBATCH --job-name=english-spp-sft
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --array=0-1%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=23:50:00

set -euo pipefail
umask 077
run=$(realpath "${1:?private run directory}")
arms=(plain reflections)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
parent="${2:-$run/midtrain}/$arm"
out="$run/sft/$arm"
exp=experiments/2026-12-22-english-spp-1p5b

mkdir -p "$run/sft"
unset WANDB_SERVICE
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 SFT_RECIPE=cited HF_XET_CACHE="$run/xet"
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe' WANDB_MODE=online
export WANDB_DIR="$out" WANDB_RUN_GROUP="${exp##*/}"

if [[ -s "$out/model/model.sha256" ]]; then
    uv run --locked --script "$exp/hub.py" fetch "$out/model"
    exec uv run --locked --script "$exp/hub.py" sft "$out/model"
fi
uv run --locked --script "$exp/hub.py" fetch "$parent"
mkdir "$out"
uv run --no-sync python "$exp/sft.py" check "$run" "$parent"
uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=4 -m spp_mvp.sft train \
    --checkpoint "$parent" --cache-dir "$run/mix/cache" --output-dir "$out/model" \
    --epochs 1 --learning-rate 1e-4 --batch-size 1 --gradient-accumulation-steps 32 \
    --seed 42 --wandb --run-name "$WANDB_RUN_GROUP-$arm-sft" > "$out/train.log" 2>&1
uv run --no-sync python - "$out/model" <<'PY'
import sys
from pathlib import Path
from scripts.kuma_matched_records import save_checkpoint_digest

save_checkpoint_digest(Path(sys.argv[1]))
PY
uv run --locked --script "$exp/hub.py" sft "$out/model"
