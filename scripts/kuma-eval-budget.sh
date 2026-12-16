#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=${1:?checkout}
group=${2:?group}
name=${3:?model name or compare}
cd "$repo"
config="$repo/experiments/2026-12-10-eval-600/config.json"
root=$(jq -r .root "$config")
test "$(git rev-parse HEAD)" = "$(cat "$root/CODE_SHA")"
test -z "$(git status --porcelain --untracked-files=normal)"
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
uv_run=(/home/dejean/.local/bin/uv run --no-sync)
out="$root/$group"
key="$out/.judge-key"
if [[ "$name" == compare ]]; then
    "${uv_run[@]}" python scripts/eval_budget_records.py compare "$config" "$group"
    rm "$key"
    exit 0
fi
checkpoint=$(jq -r --arg g "$group" --arg n "$name" '.groups[$g].models[$n].checkpoint' "$config")
budget=$(jq -r .max_new_tokens "$config")
batch=$(jq -r --arg g "$group" '.groups[$g].batch_size' "$config")
mkdir -p "$out/$name"
exec 9>"$out/$name/.writer.lock"
flock -n 9
test ! -e "$out/$name/diagnostics/$name.json"
if [[ -f "$checkpoint/model.sha256" ]]; then (cd "$checkpoint" && sha256sum --check model.sha256); fi
"${uv_run[@]}" python scripts/eval_budget_records.py configure "$config" "$group" "$name"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
"${uv_run[@]}" python scripts/coherence_checks.py --config "$out/$name/checks.json"
"${uv_run[@]}" python scripts/eval_budget_records.py cap-audit "$config" "$group" "$name"
if [[ $(jq -r --arg g "$group" '.groups[$g].full_minionese' "$config") == true ]]; then
    export SPP_JUDGE_API_KEY=$(<"$key")
    "${uv_run[@]}" python -m spp_mvp.evaluation --labels-only --disable-judge-thinking \
        --checkpoint "$checkpoint" --dataset-dir "$(jq -r .benchmark "$config")" \
        --output "$out/$name/minionese.json" --device cuda --batch-size "$batch" --max-new-tokens "$budget" \
        --judge-endpoint https://inference.rcp.epfl.ch/v1 --judge-model deepseek-ai/DeepSeek-V4.1-Flash-1017 --concurrency 8
fi
echo "group=$group model=$name budget=$budget completed=$(date -Is)"
