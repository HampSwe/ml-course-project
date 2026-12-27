#!/usr/bin/env bash
# Judge the saved Minionese answers of one or more models and pool the five draws.
# Needs no GPU, so it runs on a login node. Finished seeds are kept and skipped.
# Run from the repository root:
#   bash "$EXP/judge.sh" "$RUN" "$MINIONESE" plain-epoch3 reflections-epoch3
#
# The judge key is read from SPP_JUDGE_API_KEY or EPFL_AIAAS_API_KEY, either from the
# environment or from ENV_FILE (default: .env in the repository root). The key is
# shared by the team, so check that nobody else is judging before starting.

set -euo pipefail
umask 077

run=$(realpath "${1:?run directory}")
minionese=$(realpath "${2:?Minionese dataset directory}")
shift 2
(($#)) || { echo "Name at least one model, e.g. plain-epoch3" >&2; exit 1; }

exp=experiments/2026-12-27-apertus-1p5b-sft-wildchat-only
env_file=${ENV_FILE:-.env}
if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
fi
export SPP_JUDGE_API_KEY=${SPP_JUDGE_API_KEY:-${EPFL_AIAAS_API_KEY:-}}
: "${SPP_JUDGE_API_KEY:?Set EPFL_AIAAS_API_KEY or SPP_JUDGE_API_KEY in $env_file}"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
# The locked uv environment. Set PYTHON_BIN to its interpreter if uv is not on PATH.
if [[ -n "${PYTHON_BIN:-}" ]]; then py=("$PYTHON_BIN"); else py=(uv run --no-sync python); fi

seeds=(42 10042 20042 30042 40042)
for name in "$@"; do
    out="$run/eval/$name"
    for seed in "${seeds[@]}"; do
        if [[ ! -f "$out/${name}_s${seed}.responses.json" ]]; then
            echo "$out/${name}_s${seed}.responses.json is missing: generation has not finished" >&2
            exit 1
        fi
    done
    for seed in "${seeds[@]}"; do
        if [[ -f "$out/${name}_s${seed}.json" ]]; then
            echo "=== $name seed $seed already judged ==="
            continue
        fi
        echo "=== Judging $name seed $seed ==="
        # Same judge as the earlier 1.5B evaluations: DeepSeek V4.1 Flash on the EPFL
        # endpoint, temperature 0 (fixed in the evaluator), thinking disabled.
        "${py[@]}" "$exp/minionese_eval.py" \
            --dataset-dir "$minionese" \
            --output "$out/${name}_s${seed}.json" \
            --judge-only \
            --languages en,fr,tr \
            --judge-endpoint https://inference.rcp.epfl.ch/v1 \
            --judge-model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
            --disable-judge-thinking \
            --concurrency "${EVAL_CONCURRENCY:-2}"
    done
    # Counts and rates only, so summary.json is safe to copy off the cluster.
    "${py[@]}" "$exp/pooled_eval.py" \
        --eval-dir "$out" --arm "$name" --seeds "${seeds[@]}" \
        --languages en fr tr --output "$out/summary.json" > /dev/null
    echo "=== Wrote $out/summary.json ==="
done
