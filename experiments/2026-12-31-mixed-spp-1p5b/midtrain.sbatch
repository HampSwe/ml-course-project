#!/usr/bin/env bash
#SBATCH --job-name=mixed-spp-4gpu-v1
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=3-00:00:00

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
arm=${1:?plain or reflections}
segment=${2:?allocation number from 1 to 4}
RUN=${3:?private run directory}
CODE=${4:?locked uv project}
EXP="$RUN/mt-code-v5"
case "$arm" in plain|reflections) ;; *) exit 2 ;; esac
[[ "$segment" =~ ^[1-4]$ ]] || exit 2
attempt="$arm-4gpu-v1"

mkdir -p "$RUN/mt" "$RUN/wandb"
exec 9>"$RUN/mt/$attempt.lock"
flock -n 9 || { echo "Another writer holds $attempt" >&2; exit 1; }
cd "$EXP"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$EXP:$EXP/repo" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export HF_HUB_CACHE="$RUN/hf/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset WANDB_SERVICE
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT=mixed-spp-1p5b WANDB_MODE=online
export WANDB_DIR="$RUN" WANDB_RUN_GROUP="${RUN##*/}" WANDB_RESUME=allow
export WANDB_RUN_ID="${RUN##*/}-$attempt"

# The pinned uploader has its own uv environment. Fail before using GPU time if
# its dependencies, credentials or remote destinations are unavailable.
uv run --offline --locked --script "$EXP/recovery_hub.py" check
if [[ "$arm" == reflections && "$segment" == 1 ]]; then
    # Check memory and distributed execution in a disposable process group.
    echo "2465810c90644a7592a32f6d2d02b9806c50e601d7f9cc2b96d0e925868b3411  $RUN/preflight-fit-4gpu.py" | sha256sum -c -
    export RUN CODE EXP
    uv run --project "$CODE" --offline --no-sync python -Bu -m torch.distributed.run \
        --standalone --nproc-per-node=4 "$RUN/preflight-fit-4gpu.py"
fi
uv run --project "$CODE" --offline --no-sync python -Bu "$EXP/midtrain.py" \
    "$RUN" "$arm" "$segment"
