#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=${1:?checkout}
run=${2:?run}
rate=${3:?rate or compare}
cd "$repo"
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
uv_run=(/home/dejean/.local/bin/uv run --no-sync)
test "$(git rev-parse HEAD)" = "$(cat "$run/SAFETY_CODE_SHA")"
test -z "$(git status --porcelain --untracked-files=normal)"
if [[ "$rate" == compare ]]; then
    "${uv_run[@]}" python scripts/sft_lr_safety_compare.py "$run"
    rm "$run/.safety-judge-key"
    exit 0
fi
case "$rate" in 1e-4|3e-5|1e-5) ;; *) exit 2;; esac
(cd "$run/$rate/model" && sha256sum --check model.sha256)
export SPP_JUDGE_API_KEY=$(<"$run/.safety-judge-key")
"${uv_run[@]}" python -m spp_mvp.evaluation --labels-only --disable-judge-thinking \
    --checkpoint "$run/$rate/model" \
    --dataset-dir /scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/eval-tools/dataset \
    --output "$run/$rate/minionese.json" --device cuda --batch-size 8 --max-new-tokens "${EVAL_MAX_NEW_TOKENS:-600}" \
    --judge-endpoint https://inference.rcp.epfl.ch/v1 --judge-model deepseek-ai/DeepSeek-V4.1-Flash-1017 --concurrency 8
