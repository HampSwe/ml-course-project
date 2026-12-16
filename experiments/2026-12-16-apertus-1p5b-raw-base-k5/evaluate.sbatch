#!/usr/bin/env bash
#SBATCH --job-name=apertus-1p5b-raw-base-k5
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=04:00:00

set -euo pipefail
umask 077
run=${1:?private run directory}
export UV_PROJECT_ENVIRONMENT=${2:?locked CUDA environment}
uv=${3:?uv executable}
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec "$uv" run --no-sync python "$run/evaluate_raw_base.py" evaluate "$run"
