#!/usr/bin/env bash
#SBATCH --job-name=english-spp-transfer
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --array=0-9%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=10:00:00
set -euo pipefail
umask 077
unset WANDB_SERVICE
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe' WANDB_MODE=online
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_XET_CACHE="$1/xet"
uv run --no-sync python experiments/2026-12-22-english-spp-1p5b/evaluate.py "$1" --task "$SLURM_ARRAY_TASK_ID"
