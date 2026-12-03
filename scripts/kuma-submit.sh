#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    echo 'Usage: KUMA_ACCOUNT=<account> scripts/kuma-submit.sh <training arguments>'
    echo 'Paths in the training arguments resolve from the course repository.'
    echo 'Optional environment: KUMA_LOG_DIR, PYTHON_BIN, WANDB_PROJECT.'
    exit 0
fi

: "${KUMA_ACCOUNT:?Set KUMA_ACCOUNT to your authorized Slurm account}"
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
log_dir=${KUMA_LOG_DIR:-$repo_root/runs/slurm}
mkdir -p -- "$log_dir"
log_dir=$(cd -- "$log_dir" && pwd)

unset EPFL_AIAAS_API_KEY SPP_API_KEY SPP_JUDGE_API_KEY SPP_PILOT_TEST_API_KEY
if [[ ${WANDB_MODE:-offline} != online ]]; then
    unset WANDB_API_KEY
fi

exec sbatch --parsable \
    --account="$KUMA_ACCOUNT" \
    --chdir="$repo_root" \
    --output="$log_dir/%x-%j.out" \
    "$repo_root/scripts/kuma-midtrain.sbatch" "$@"
