#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-mvp
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"

python_bin=${PYTHON_BIN:-"$PWD/.venv/bin/python"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
"$python_bin" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the selected Python environment.")
PY

tracking=()
if [[ -n ${WANDB_PROJECT:-} ]]; then
    tracking=(--wandb --run-name "${WANDB_RUN_NAME:-${SLURM_JOB_NAME:-safeMulti-mvp}-$SLURM_JOB_ID}")
fi

exec srun "$python_bin" -m spp_mvp.training \
    --max-steps 1 --sequence-length 512 --reflection-budget 128 \
    --batch-size 1 --gradient-accumulation-steps 2 \
    "${tracking[@]}" "$@"
