#!/usr/bin/env bash
# Judge the saved k = 5 Minionese responses of one arm with the DeepSeek judge.
# Needs no GPU, so it also runs on a Kuma login node. Finished seeds are skipped.
#
#   ARM=en-only EVAL_DIR=/scratch/$USER/runs/matched-3ep-b64/sft-final-b16-lr2.4e-4-en-cited-fr-original/eval-dlab-k5-t07 \
#       scripts/kuma-judge-k5.sh

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

if [[ -f "$repo/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$repo/.env"
    set +a
fi

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

# spp_mvp.evaluation reads SPP_JUDGE_API_KEY; fall back to EPFL_AIAAS_API_KEY from .env
export SPP_JUDGE_API_KEY=${SPP_JUDGE_API_KEY:-${EPFL_AIAAS_API_KEY:-}}
: "${SPP_JUDGE_API_KEY:?Set EPFL_AIAAS_API_KEY or SPP_JUDGE_API_KEY in .env}"

arm=${ARM:?Set ARM to the arm whose responses should be judged}
eval_dir=${EVAL_DIR:?Set EVAL_DIR to the directory holding <arm>_s<seed>.responses.json}
minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}
judge_endpoint=${SAFETY_JUDGE_ENDPOINT:-https://inference.rcp.epfl.ch/v1}
judge_model=${SAFETY_JUDGE_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}
concurrency=${EVAL_CONCURRENCY:-16}
read -r -a seeds <<< "${SEEDS:-"42 10042 20042 30042 40042"}"

for seed in "${seeds[@]}"; do
    output="$eval_dir/${arm}_s${seed}.json"
    if [[ -f "$output" ]]; then
        echo "=== Reusing judged $output ==="
        continue
    fi
    echo "=== Judging $arm seed $seed with $judge_model ==="
    "$python_bin" -m spp_mvp.evaluation \
        --dataset-dir "$minionese_dir" \
        --output "$output" \
        --judge-only \
        --judge-endpoint "$judge_endpoint" \
        --judge-model "$judge_model" \
        --concurrency "$concurrency"
done

"$python_bin" -m spp_mvp.pooled_eval --eval-dir "$eval_dir" --arm "$arm" --seeds "${seeds[@]}"
