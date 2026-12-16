#!/usr/bin/env bash
# Three fresh, single-GPU SFT attempts on identical frozen inputs.
set -euo pipefail
umask 077
stage=${1:?stage}
repo=${2:?checkout}
run=${3:?run}
cd "$repo"
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
uv_run=(/home/dejean/.local/bin/uv run --no-sync)
code_sha=$(cat "$run/CODE_SHA")
test "$(git rev-parse HEAD)" = "$code_sha"
test -z "$(git status --porcelain --untracked-files=normal)"
checkpoint=/scratch/dejean/runs/2026-12-09-matched-reflections-seed42/midtrain/baseline
cache=/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache
if [[ "$stage" == compare ]]; then
    "${uv_run[@]}" python scripts/sft_lr_records.py compare "$run"
    rm "$run/.judge-key"
    exit 0
fi
rate=${4:?rate}
case "$rate" in 1e-4|3e-5|1e-5) ;; *) exit 2;; esac
out="$run/$rate"
mkdir -p "$out"
exec 9>"$out/.attempt.lock"
flock -n 9
[[ ! -d "$out/model" ]]
echo "rate=$rate code_sha=$code_sha job=$SLURM_JOB_ID start=$(date -Is)"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
"${uv_run[@]}" python scripts/sft_lr_records.py verify "$run"
"${uv_run[@]}" torchrun --standalone --nproc_per_node=1 -m spp_mvp.sft train \
    --checkpoint "$checkpoint" --cache-dir "$cache" --output-dir "$out/model" \
    --epochs 1 --batch-size 1 --gradient-accumulation-steps 8 --learning-rate "$rate" --seed 42
"${uv_run[@]}" python scripts/kuma_matched_records.py sft-result "$out/model" "$run/logs/sft-lr-$rate-$SLURM_JOB_ID.out"
"${uv_run[@]}" python scripts/sft_lr_records.py config "$run" "$rate"
"${uv_run[@]}" python scripts/coherence_checks.py --config "$out/checks.json"
echo "rate=$rate completed=$(date -Is)"
