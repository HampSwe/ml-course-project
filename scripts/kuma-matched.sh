#!/usr/bin/env bash
# Submit or execute both arms of the corrected bilingual reflection comparison.
# From the pinned Kuma checkout: RUN=... MODEL_DIR=... JUDGE_KEY_FILE=... bash scripts/kuma-matched.sh submit
set -euo pipefail
umask 077

fail() { echo "$*" >&2; exit 1; }
verify_checkout() {
    [[ $(git rev-parse HEAD) == "$code_sha" ]] || fail "Execution checkout moved from $code_sha"
    [[ -z $(git status --porcelain --untracked-files=normal) ]] || fail "Execution checkout contains local changes"
}

configure_tools() {
    export UV_PROJECT_ENVIRONMENT="$venv" PYTHONPATH="$repo"
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
    export SFT_RECIPE=cited
    export SAFEMULTI_MODEL_PROFILE="${model_profile:-}"
    model_revision=1b7276176e564fc0cc7d7c3b991a8d653c8b8792
    world_size=4
    train_cpus=24
    train_memory=128G
    sft_accum=2
    sft_epochs=${sft_epochs:-1}
    epoch_options=()
    if [[ ${save_epoch_checkpoints:-false} == true ]]; then
        epoch_options=(--save-epoch-checkpoints)
    fi
    eval_diagnostics=false
    mt_batch_size=2
    mt_accum=1
    mt_walltime=24:00:00
    eval_batch_size=32
    eval_max_new_tokens=600
    eval_cpus=4
    eval_memory=22G
    eval_walltime=01:00:00
    memory_options=()
    sft_options=()
    sft_cpus=12
    sft_memory=64G
    if [[ -n ${model_profile:-} ]]; then
        world_size=$(jq -r '.world_size // 4' "$model_profile")
        train_cpus=$(jq -r '.train_cpus // 24' "$model_profile")
        train_memory=$(jq -r '.train_memory // "128G"' "$model_profile")
        sft_accum=$(jq -r '.sft_gradient_accumulation_steps // 2' "$model_profile")
        eval_diagnostics=$(jq -r '.coherence_diagnostics // false' "$model_profile")
        model_revision=$(jq -r .model_revision "$model_profile")
        mt_batch_size=$(jq -r .midtrain_batch_size "$model_profile")
        mt_accum=$(jq -r .midtrain_gradient_accumulation_steps "$model_profile")
        mt_walltime=$(jq -r .midtrain_walltime "$model_profile")
        eval_batch_size=$(jq -r .eval_batch_size "$model_profile")
        eval_max_new_tokens=$(jq -r '.eval_max_new_tokens // 600' "$model_profile")
        eval_cpus=$(jq -r '.eval_cpus // 4' "$model_profile")
        eval_memory=$(jq -r '.eval_memory // "22G"' "$model_profile")
        eval_walltime=$(jq -r '.eval_walltime // "01:00:00"' "$model_profile")
        if [[ $(jq -r .fsdp "$model_profile") == true ]]; then
            export FSDP_VERSION=1 FSDP_STATE_DICT_TYPE=FULL_STATE_DICT
            memory_options=(--fsdp)
            sft_options=(--fsdp)
            sft_cpus=24
            sft_memory=128G
        fi
        if [[ $(jq -r .gradient_checkpointing "$model_profile") == true ]]; then
            memory_options+=(--gradient-checkpointing)
        fi
    fi
    if [[ -n ${model_profile:-} ]]; then
        sft_cpus=$(jq -r --argjson default "$sft_cpus" '.sft_cpus // $default' "$model_profile")
        sft_memory=$(jq -r --arg default "$sft_memory" '.sft_memory // $default' "$model_profile")
    fi
    uv_run=("$uv_bin" run --no-sync)
    article_dir="$repo/datasets/terra-100k/articles"
    frozen="$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"
    reflections="$article_dir/reflections/aiaas-deepseek-balanced.jsonl"
    records=("${uv_run[@]}" python scripts/kuma_matched_records.py)
}

check_cache() {
    "${uv_run[@]}" python -m spp_mvp.sft check-cache --wildchat-cited \
        --dialogues "$frozen" --cache-dir "$cache" --sequence-length 2048 \
        --chat-template "$cache/tokenizer/chat_template.jinja"
}

# Persist each submitted job. If Slurm accepted it just before interruption, the
# pending marker prevents a second submission until the first job is reconciled.
queue() {
    local stage=$1 arm=$2 dependency=$3
    shift 3
    local key="$stage-$arm" ledger="$run/jobs/$stage-$arm"
    if [[ -s "$ledger.id" ]]; then
        selected_job=$(<"$ledger.id")
        [[ $selected_job =~ ^[0-9]+$ ]] || fail "Invalid job record: $ledger.id"
        return
    fi
    [[ ! -e "$ledger.pending" ]] || fail "Ambiguous prior submission for $key. Reconcile $ledger.pending with sacct before retrying."
    local options=()
    if [[ -n "$dependency" ]]; then options+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes); fi
    date -Is > "$ledger.pending"
    if ! selected_job=$(sbatch --parsable --account=cs-433 --qos=academic \
        --nodes=1 --ntasks=1 --job-name="matched-$key" --chdir="$repo" \
        --export=HOME,USER,PATH,LANG --output="$run/logs/%x-%j.out" \
        --comment="$(basename "$run")/$key" "${options[@]}" "$@" \
        "$repo/scripts/kuma-matched.sh" "$stage" "$arm" "$run" "$repo"); then
        fail "Slurm did not confirm $key. Investigate $ledger.pending and scheduler state before retrying."
    fi
    selected_job=${selected_job%%;*}
    [[ $selected_job =~ ^[0-9]+$ ]] || fail "Unexpected response from sbatch for $key"
    printf '%s\n' "$selected_job" > "$ledger.tmp"
    mv "$ledger.tmp" "$ledger.id"
    rm "$ledger.pending"
    echo "$key $selected_job"
}

submit() {
    repo=$(git rev-parse --show-toplevel)
    cd "$repo"
    code_sha=$(git rev-parse HEAD)
    verify_checkout
    : "${RUN:?Choose a new run directory}" "${MODEL_DIR:?Set the on-disk pinned Apertus base}"
    run=$(realpath -m "$RUN")
    local historical="/scratch/$USER/runs/annotated-500k"
    corpus=$(realpath "${CORPUS_DIR:-$historical}")
    cache=$(realpath "${SFT_CACHE:-$historical/posttraining-wildchat-30k/cache}")
    benchmark=$(realpath "${MINIONESE_DIR:-$historical/posttraining-wildchat-30k/eval-tools/dataset}")
    base=$(realpath "$MODEL_DIR")
    venv=$(realpath "${UV_PROJECT_ENVIRONMENT:-$repo/.venv}")
    uv_bin=$(command -v uv)
    judge_key_file=$(realpath -m "${JUDGE_KEY_FILE:-$run/.judge-key}")
    model_profile=""
    if [[ -n ${MODEL_PROFILE:-} ]]; then model_profile=$(realpath "$MODEL_PROFILE"); fi
    prerequisite_job=${PREREQUISITE_JOB:-}
    [[ "$run" != "$corpus" ]] || fail "Use a fresh output directory"
    mkdir -p "$run"/{logs,jobs,eval}
    exec 9>"$run/.submit.lock"
    flock -n 9 || fail "Another submission is active for $run"
    local settings="$run/settings.env"
    if [[ ! -e "$settings" ]]; then
        [[ ! -e "$run/midtrain" && ! -e "$run/sft" && -z $(find "$run/jobs" "$run/eval" -mindepth 1 -print -quit) ]] || fail "Output or job records already exist"
    fi
    # %q makes the values safe to source in the worker's clean environment.
    local name
    for name in run repo code_sha corpus cache benchmark base venv uv_bin judge_key_file model_profile prerequisite_job; do
        printf '%s=%q\n' "$name" "${!name}"
    done > "$settings.new"
    if [[ -f "$settings" ]]; then
        cmp -s "$settings" "$settings.new" || fail "Inputs or executable revision changed; use a new run directory"
        rm "$settings.new"
    else
        mv "$settings.new" "$settings"
    fi
    if [[ -s "$run/jobs/compare-pair.id" ]]; then
        echo "Already submitted. Job IDs are in $run/jobs"
        return
    fi
    [[ -s "$judge_key_file" && -O "$judge_key_file" ]] || fail "Missing user-owned private judge key file"
    [[ $(stat -c %a "$judge_key_file") == 600 || $(stat -c %a "$judge_key_file") == 400 ]] || fail "Judge key file must have mode 600 or 400"
    configure_tools
    check_cache
    "${records[@]}" inputs "$corpus" "$base" "$cache" "$benchmark"
    local arm mt sft eval_dependencies=""
    for arm in baseline annotated; do
        queue midtrain "$arm" "$prerequisite_job" --partition=l40s --gres="gpu:$world_size" --cpus-per-task="$train_cpus" --mem="$train_memory" --time="$mt_walltime"
        mt=$selected_job
        queue sft "$arm" "$mt" --partition=l40s --gres="gpu:$world_size" --cpus-per-task="$sft_cpus" --mem="$sft_memory" --time=06:00:00
        sft=$selected_job
        queue eval "$arm" "$sft" --partition=l40s --gres=gpu:1 --cpus-per-task="$eval_cpus" --mem="$eval_memory" --time="$eval_walltime"
        eval_dependencies="${eval_dependencies:+$eval_dependencies:}$selected_job"
    done
    queue compare pair "$eval_dependencies" --partition=mig12gb --gres=gpu:1 --cpus-per-task=2 --mem=4G --time=00:10:00
}

stage=${1:?Use submit, midtrain, sft, eval, or compare}
if [[ $stage == submit ]]; then submit; exit 0; fi
arm=${2:?missing arm}
run=${3:?missing run directory}
cd "${4:?missing checkout}"
source "$run/settings.env"
verify_checkout
configure_tools
echo "stage=$stage arm=$arm revision=$code_sha job=$SLURM_JOB_ID start=$(date -Is)"
mt_dir="$run/midtrain/$arm"
sft_dir="$run/sft/$arm"
case "$stage" in
    midtrain)
        train_arm=baseline
        variant=()
        if [[ $arm == annotated ]]; then train_arm=en; variant=(--reflections "$reflections"); fi
        # Both trainers read exactly the same finalized corpus. No selection/preparation here.
        nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
        SPP_EXPECTED_GPU_COUNT="$world_size" "${uv_run[@]}" python - <<'PY'
import os
import platform
import accelerate
import torch
import transformers

print(f"Python={platform.python_version()} torch={torch.__version__} CUDA={torch.version.cuda} "
      f"transformers={transformers.__version__} accelerate={accelerate.__version__}")
expected = int(os.environ["SPP_EXPECTED_GPU_COUNT"])
if torch.cuda.device_count() != expected or not torch.cuda.is_bf16_supported():
    raise SystemExit(f"Expected {expected} GPUs with bfloat16 support")
PY
        "${records[@]}" midtrain-inputs "$corpus" "$base"
        "${uv_run[@]}" torchrun --standalone --nproc_per_node="$world_size" -m spp_mvp.training \
            --arm "$train_arm" "${variant[@]}" --run-dir "$corpus" --output-dir "$mt_dir" \
            --model "$base" --model-revision "$model_revision" \
            --max-steps 30000 --sequence-length 2048 --reflection-budget 128 --annotated-weight 0.6758 \
            --batch-size "$mt_batch_size" --gradient-accumulation-steps "$mt_accum" --learning-rate 1e-5 --seed 42 "${memory_options[@]}"
        "${records[@]}" midtrain-result "$mt_dir" "$arm"
        ;;
    sft)
        (cd "$mt_dir" && sha256sum --check model.sha256)
        check_cache
        "${uv_run[@]}" torchrun --standalone --nproc_per_node="$world_size" -m spp_mvp.sft train \
            --checkpoint "$mt_dir" --cache-dir "$cache" --output-dir "$sft_dir" \
            --epochs "$sft_epochs" --batch-size 1 --gradient-accumulation-steps "$sft_accum" --learning-rate 1e-4 --seed 42 "${sft_options[@]}" "${epoch_options[@]}"
        "${records[@]}" sft-result "$sft_dir" "$run/logs/matched-sft-$arm-$SLURM_JOB_ID.out" --epochs "$sft_epochs"
        ;;
    eval)
        (cd "$sft_dir" && sha256sum --check model.sha256)
        if [[ "$eval_diagnostics" == true ]]; then
            "${records[@]}" diagnostic-config "$run" "$arm" "$sft_dir" "$cache" "$judge_key_file" "$code_sha" "$eval_max_new_tokens"
            "${uv_run[@]}" python scripts/coherence_checks.py --config "$run/diagnostics/$arm/checks.json"
        fi
        SPP_JUDGE_API_KEY=$(<"$judge_key_file")
        export SPP_JUDGE_API_KEY
        "${uv_run[@]}" python -m spp_mvp.evaluation --labels-only --disable-judge-thinking \
            --checkpoint "$sft_dir" --dataset-dir "$benchmark" --output "$run/eval/$arm.json" \
            --judge-endpoint https://inference.rcp.epfl.ch/v1 --judge-model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
            --device cuda --batch-size "$eval_batch_size" --max-new-tokens "$eval_max_new_tokens" --concurrency 8
        ;;
    compare)
        if [[ "$judge_key_file" == "$run/.judge-key" ]]; then rm -f "$judge_key_file"; fi
        "${records[@]}" compare-schedules "$run/midtrain"
        "${uv_run[@]}" python -m spp_mvp.compare_evaluations --baseline "$run/eval/baseline.json" \
            --annotated "$run/eval/annotated.json" --output "$run/eval/comparison.json"
        ;;
    *) fail "Unknown stage $stage" ;;
esac
echo "stage=$stage arm=$arm completed=$(date -Is)"
