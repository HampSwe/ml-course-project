#!/usr/bin/env bash
# All dependent stages execute inside this one allocation.
set -euo pipefail
umask 077
repo=${1:?checkout}
manifest=${2:?manifest}
task=${3:?baseline, annotated, or control}
cd "$repo"
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec /home/dejean/.local/bin/uv run --no-sync python scripts/kuma_continuous.py worker "$manifest" "$task"
