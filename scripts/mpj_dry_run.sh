#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: scripts/mpj_dry_run.sh [data|train|all|eval] [RUN_DIR]

data   Prepare 10 training documents per language, reflections for en and llm,
       one WildChat dialogue, and a shared SFT cache in a fresh run directory.
train  Mid-train and SFT both arms from that run directory on a bf16 CUDA GPU.
all    Run data and train in sequence on a GPU.
eval   Independently evaluate two Minionese pairs with the pinned Instruct model.
       Set EVAL_CHECKPOINT to evaluate a trained checkpoint instead.

With no arguments, run the data stage in runs/dry. Set generation credentials
in .env or your environment. Data uses EPFL when EPFL_AIAAS_API_KEY and
EPFL_AIAAS_MODEL are configured, otherwise Gemini with SPP_JUDGE_API_KEY.
Set DATA_PROVIDER=gemini or epfl to choose explicitly. Evaluation uses Gemini
with SPP_JUDGE_API_KEY. GEMINI_MODEL overrides the default Gemini model. Set SAFETY_SCORES for stratified
selection, or omit it for a seeded smoke sample. For eval, set MINIONESE_DIR
to the benchmark dataset directory (default inputs/minionese/dataset).
HELP
}

case ${1:-data} in
    -h|--help) usage; exit 0 ;;
    data|train|all|eval) stage=${1:-data} ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then usage >&2; exit 2; fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run=$(realpath -m -- "${2:-${RUN:-$repo/runs/dry}}")
model_rev=1b7276176e564fc0cc7d7c3b991a8d653c8b8792
instruct=swiss-ai/Apertus-v1.1-0.5B-Instruct
instruct_rev=a140fd61fb57422c36a26301caea17edee799874
endpoint=https://generativelanguage.googleapis.com/v1beta/openai/

extra=cpu
if [[ $stage == train || $stage == all ]]; then extra=cu128; fi
uv_run=(uv run --project "$repo" --locked --extra "$extra")
if [[ -f $repo/.env ]]; then uv_run+=(--env-file "$repo/.env"); fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

data() {
    local scoring=(--unstratified)
    if [[ -n ${SAFETY_SCORES:-} ]]; then scoring=(--safety-scores "$SAFETY_SCORES"); fi
    local cli=("${uv_run[@]}" python -m spp_mvp.data)
    local provider model
    provider=$("${uv_run[@]}" bash -eu -c '
        if [[ -n ${DATA_PROVIDER:-} ]]; then
            printf "%s" "$DATA_PROVIDER"
        elif [[ -n ${EPFL_AIAAS_API_KEY:-} && -n ${EPFL_AIAAS_MODEL:-} ]]; then
            printf epfl
        else
            printf gemini
        fi
    ')
    local api
    case $provider in
        epfl)
            model=$("${uv_run[@]}" bash -eu -c '
                : "${EPFL_AIAAS_API_KEY:?Set EPFL_AIAAS_API_KEY for EPFL generation}"
                printf "%s" "${EPFL_AIAAS_MODEL:?Set EPFL_AIAAS_MODEL for EPFL generation}"
            ')
            api=(--endpoint https://inference.rcp.epfl.ch/v1 --model "$model" --key-env EPFL_AIAAS_API_KEY)
            ;;
        gemini)
            model=$("${uv_run[@]}" bash -eu -c '
                : "${SPP_JUDGE_API_KEY:?Set SPP_JUDGE_API_KEY for Gemini generation}"
                printf "%s" "${GEMINI_MODEL:-gemini-3.5-flash-lite}"
            ')
            api=(--endpoint "$endpoint" --model "$model" --key-env SPP_JUDGE_API_KEY)
            ;;
        *) printf "Unknown DATA_PROVIDER: %s\n" "$provider" >&2; exit 2 ;;
    esac
    "${cli[@]}" sample --run-dir "$run" --train-per-language 10 --insertion-cap 383 \
        --tokenizer-revision "$model_rev" \
        --en-revision e58199cdd52438d94405df1a4d8630cc5f13bf84 \
        --fr-revision 146690ef88e86e6d728a03ea6f6d85037d8cf9fa
    "${cli[@]}" prepare --run-dir "$run" "${scoring[@]}"
    "${cli[@]}" constitutions --run-dir "$run" --llm "$repo/constitutions/llm.fr.md"
    local arm
    for arm in en llm; do
        "${cli[@]}" generate --run-dir "$run" --arm "$arm" "${api[@]}"
    done
    "${cli[@]}" wildchat --run-dir "$run" --count 1
    "${cli[@]}" dialogue --run-dir "$run" --prompts "$run/wildchat-prompts.jsonl" \
        --wildchat-mvp "${api[@]}" --concurrency 2
    "${uv_run[@]}" hf download "$instruct" chat_template.jinja \
        --revision "$instruct_rev" --local-dir "$run/apertus-template"
    "${uv_run[@]}" python -m spp_mvp.sft prepare --wildchat-mvp \
        --dialogues "$run/dialogues.jsonl" --chat-template "$run/apertus-template/chat_template.jinja" \
        --model-revision "$model_rev" --output-dir "$run/sft-cache"
}

train() {
    local arm
    for arm in en llm; do
        "${uv_run[@]}" python -m spp_mvp.training --run-dir "$run" --arm "$arm" \
            --model "${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}" --model-revision "$model_rev" \
            --max-steps 1 --batch-size 1 --gradient-accumulation-steps 2 \
            --sequence-length 512 --reflection-budget 128 --output-dir "$run/midtrain/$arm"
        "${uv_run[@]}" python -m spp_mvp.sft train --checkpoint "$run/midtrain/$arm" \
            --cache-dir "$run/sft-cache" --output-dir "$run/sft/$arm" \
            --batch-size 1 --gradient-accumulation-steps 1
    done
}

evaluate() {
    local dataset=${MINIONESE_DIR:-$repo/inputs/minionese/dataset}
    if [[ ! -d $dataset ]]; then
        printf 'Minionese dataset directory missing: %s\n' "$dataset" >&2
        exit 2
    fi
    local teacher
    teacher=$("${uv_run[@]}" bash -eu -c '
        : "${SPP_JUDGE_API_KEY:?Set SPP_JUDGE_API_KEY for Gemini evaluation}"
        printf "%s" "${GEMINI_MODEL:-gemini-3.5-flash-lite}"
    ')
    local checkpoint=${EVAL_CHECKPOINT:-$run/apertus-instruct}
    if [[ -z ${EVAL_CHECKPOINT:-} ]]; then
        "${uv_run[@]}" hf download "$instruct" --revision "$instruct_rev" --local-dir "$checkpoint"
    fi
    "${uv_run[@]}" python -m spp_mvp.evaluation --dataset-dir "$dataset" \
        --checkpoint "$checkpoint" --output "$run/smoke-test.json" \
        --judge-endpoint "$endpoint" --judge-model "$teacher" \
        --limit-pairs 2 --max-new-tokens 64 --concurrency 2 --device cpu
}

case $stage in
    data) data ;;
    train) train ;;
    all) data; train ;;
    eval) evaluate ;;
esac
