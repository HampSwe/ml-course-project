#!/usr/bin/env bash
#SBATCH --job-name=mixed-spp-mt
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=3-00:00:00

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
arm=${1:?plain or reflections}
segment=${2:?allocation number from 1 to 8}
RUN=${3:?private run directory}
CODE=${4:?locked uv project}
EXP="$RUN/mt-code-v4"
case "$arm" in plain|reflections) ;; *) exit 2 ;; esac
[[ "$segment" =~ ^[1-8]$ ]]

mkdir -p "$RUN/mt" "$RUN/wandb"
exec 9>"$RUN/mt/$arm.lock"
flock -n 9 || { echo "Another writer holds $arm" >&2; exit 1; }
cd "$EXP"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$EXP:$EXP/repo" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export HF_HUB_CACHE="$RUN/hf/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset WANDB_SERVICE
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT=mixed-spp-1p5b WANDB_MODE=online
export WANDB_DIR="$RUN" WANDB_RUN_GROUP="${RUN##*/}" WANDB_RESUME=allow
export WANDB_RUN_ID="${RUN##*/}-$arm"

# The pinned uploader has its own uv environment. Fail before using GPU time if
# its dependencies, credentials or remote destinations are unavailable.
uv run --offline --locked --script "$EXP/recovery_hub.py" check
if [[ "$segment" == 1 ]]; then
    # Only the initial allocation needs the disposable synthetic GPU exercise.
    # A clean reconstruction can perform the same check before submission.
    if [[ -f "$RUN/preflight-fit.py" ]]; then
        echo "6930bbd83930bf2443f24c3874bac8ea35958d9911b3f575c9a6a2bee0026408  $RUN/preflight-fit.py" | sha256sum -c -
        export RUN CODE EXP
        uv run --project "$CODE" --offline --no-sync python -Bu -m torch.distributed.run \
            --standalone --nproc-per-node=2 "$RUN/preflight-fit.py"
    fi
fi
uv run --project "$CODE" --offline --no-sync python -Bu "$EXP/midtrain.py" \
    "$RUN" "$arm" "$segment"
