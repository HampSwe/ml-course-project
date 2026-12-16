#!/usr/bin/env bash
#SBATCH --job-name=apertus-1p5b-checkpoint-curve
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00

set -euo pipefail
umask 077
run=${1:?prepared run directory}
export UV_PROJECT_ENVIRONMENT=${2:?locked CUDA environment}
uv=${3:?uv executable}
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$uv" run --no-sync python "$run/checkpoint_curve.py" work "$run" "$SLURM_ARRAY_TASK_ID"
