#!/usr/bin/env bash
#SBATCH --job-name=apertus-retention
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=04:00:00

set -euo pipefail
umask 077
export WANDB_MODE=online WANDB_PROJECT=${WANDB_PROJECT:-safemulti}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
exec uv run --no-sync python -m scripts.sft_retention "$@" --gpus "${SLURM_GPUS_ON_NODE:-4}"
