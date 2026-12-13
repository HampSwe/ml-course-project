#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-midtrain-matched
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --gres=gpu:2
#SBATCH --time=20:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# Matched Plain (ARM=baseline) vs Reflections (ARM=en) mid-training on the exact
# same finalized 1M-doc / 50k-marked corpus, with single-sharding, 3% warmup,
# B=64 (Zhang et al., ICLR 2025), lr=6e-5, and held-out EN/FR validation loss.
#
# Launch both arms in parallel on 2+2=4 GPUs:
#   sbatch --job-name=mt-plain --export=ALL,ARM=baseline scripts/kuma-midtrain-matched.sbatch
#   sbatch --job-name=mt-refl  --export=ALL,ARM=en       scripts/kuma-midtrain-matched.sbatch
#
# ARM=en inserts a reflection into every marked document, English and French.
#
# DATA_LANGUAGES=en trains on the English half of the same corpus only (no French
# document in either stream). The step count follows the remaining marked documents,
# so each English marked document is still seen MIDTRAIN_EPOCHS times, and the run
# goes to its own directory (see scripts/kuma-submit-english-only.sh):
#   DATA_LANGUAGES=en ARM=en       sbatch --job-name=mt-refl-en  --export=ALL scripts/kuma-midtrain-matched.sbatch
#   DATA_LANGUAGES=en ARM=baseline sbatch --job-name=mt-plain-en --export=ALL scripts/kuma-midtrain-matched.sbatch

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"
mkdir -p runs/slurm

if [[ -f "$repo/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$repo/.env"
    set +a
fi

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
torchrun_bin=${TORCHRUN_BIN:-"$(dirname "$python_bin")/torchrun"}
num_gpus=${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-2}}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
default_omp=$(( (${SLURM_CPUS_PER_TASK:-8} + num_gpus - 1) / num_gpus ))
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$default_omp}
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

"$python_bin" - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
PY

arm=${ARM:-baseline}
case "$arm" in
    baseline|en) ;;
    *) echo "ARM must be baseline or en (got: $arm)" >&2; exit 2 ;;
esac
read -r -a data_languages <<< "${DATA_LANGUAGES:-en fr}"
case "${data_languages[*]}" in
    "en fr") default_run="/scratch/$USER/runs/matched-3ep-b64" ;;
    en) default_run="/scratch/$USER/runs/english-only-3ep-b64" ;;
    *) echo "DATA_LANGUAGES must be 'en fr' or 'en' (got: ${data_languages[*]})" >&2; exit 2 ;;
esac

shared_finalized=/work/cs-433/safemulti/inputs/finalized-corpus
corpus_cache=${CORPUS_CACHE:-"/scratch/$USER/corpora/fineweb-500k"}
if [[ -z ${CORPUS_DIR:-} && -f "$shared_finalized/corpus.jsonl" && -f "$shared_finalized/corpus.metadata.json" ]]; then
    corpus_dir=$shared_finalized
else
    corpus_dir=${CORPUS_DIR:-"/scratch/$USER/corpora/fineweb-500k-balanced"}
    mkdir -p "$corpus_cache/raw" "$corpus_dir"
fi
run=${RUN:-"$default_run"}
mkdir -p "$run"

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}

docs_per_lang=${DOCS_PER_LANG:-500000}
safety_seed=${SAFETY_SEED:-2026}
safety_per_group=${SAFETY_PER_GROUP:-1000}
en_annotated_ids=${EN_ANNOTATED_IDS:-"$repo/datasets/terra-100k/articles/aiaas-deepseek-en-25k-document-ids.txt"}
fr_annotated_ids=${FR_ANNOTATED_IDS:-"$repo/datasets/terra-100k/articles/aiaas-deepseek-fr-25k-document-ids.txt"}
supplemental_candidates=${SUPPLEMENTAL_CANDIDATES:-"$repo/datasets/terra-100k/articles/candidates.jsonl"}
reflections=${REFLECTIONS:-"$repo/datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl"}

global_batch_size=${GLOBAL_BATCH_SIZE:-64}
midtrain_batch_size=${MIDTRAIN_BATCH_SIZE:-2}
midtrain_epochs=${MIDTRAIN_EPOCHS:-3}
annotated_weight=${ANNOTATED_WEIGHT:-0.6758}
midtrain_lr=${MIDTRAIN_LR:-6e-5}
warmup_ratio=${WARMUP_RATIO:-0.03}
logging_steps=${LOGGING_STEPS:-50}
val_marked_per_lang=${VAL_MARKED_PER_LANG:-250}
val_compact=${VAL_COMPACT:-250}
eval_steps=${EVAL_STEPS:-500}
seed=${SEED:-42}

denom=$((midtrain_batch_size * num_gpus))
if (( global_batch_size % denom != 0 )); then
    echo "GLOBAL_BATCH_SIZE ($global_batch_size) must be divisible by bs*num_gpus ($denom)" >&2
    exit 2
fi
midtrain_grad_accum=$((global_batch_size / denom))

if [[ -n ${MIDTRAIN_STEPS:-} ]]; then
    midtrain_steps=$MIDTRAIN_STEPS
else
    # 25,000 annotated docs per training language, minus val_marked_per_lang held out for validation
    midtrain_steps=$("$python_bin" -c "
import math
train_marked = ${#data_languages[@]} * (25000 - int('$val_marked_per_lang'))
rows_per_epoch = train_marked / float('$annotated_weight')
total_rows = rows_per_epoch * float('$midtrain_epochs')
print(math.ceil(total_rows / int('$global_batch_size')))
")
fi

midtrain_tracking=()
if [[ -n ${WANDB_PROJECT:-} ]]; then
    job_tag=${SLURM_JOB_ID:-local}
    midtrain_tracking=(--wandb --run-name "matched-${arm}-midtrain-$job_tag")
fi

# 1. Reuse shared finalized corpus if already present, else build safely under flock
if [[ -f "$corpus_dir/corpus.jsonl" && -f "$corpus_dir/corpus.metadata.json" ]]; then
    echo "=== [1/2] Reusing finalized corpus: $corpus_dir/corpus.jsonl ==="
else
    if [[ ! -f "$supplemental_candidates" ]] || (( $(wc -c < "$supplemental_candidates") < 1000 )); then
        echo "ERROR: $supplemental_candidates is missing or an unpulled Git LFS pointer (run git lfs pull or set CORPUS_DIR to an existing finalized corpus)." >&2
        exit 2
    fi
    (
        flock -x 9
        if [[ ! -f "$corpus_cache/raw/en.jsonl" ]]; then
            echo "=== [1/2] Replaying FineWeb-HQ EN pool ($docs_per_lang docs, seed=$safety_seed) ==="
            "$python_bin" -m spp_mvp.safety sample \
                --dataset fineweb-hq \
                --count "$docs_per_lang" \
                --seed "$safety_seed" \
                --per-group "$safety_per_group" \
                --output "$corpus_cache/raw/en.jsonl"
        fi
        if [[ ! -f "$corpus_cache/raw/fr.jsonl" ]]; then
            echo "=== [1/2] Replaying FineWeb2-HQ-Plus FR pool ($docs_per_lang docs, seed=$safety_seed) ==="
            "$python_bin" -m spp_mvp.safety sample \
                --dataset fineweb2-hq-plus \
                --count "$docs_per_lang" \
                --seed "$safety_seed" \
                --per-group "$safety_per_group" \
                --output "$corpus_cache/raw/fr.jsonl"
        fi
        if [[ ! -f "$corpus_cache/candidates.jsonl" ]]; then
            echo "=== [1/2] Tokenizing candidates ($docs_per_lang docs per language) ==="
            "$python_bin" -m spp_mvp.data sample \
                --run-dir "$corpus_cache" \
                --en-source "$corpus_cache/raw/en.jsonl" \
                --fr-source "$corpus_cache/raw/fr.jsonl" \
                --train-per-language "$docs_per_lang" \
                --no-text-dedup \
                --tokenizer "$model" \
                --tokenizer-revision "$model_rev"
        fi
        ln -sfn "$corpus_cache/candidates.jsonl" "$corpus_dir/candidates.jsonl"
        ln -sfn "$corpus_cache/candidates.metadata.json" "$corpus_dir/candidates.metadata.json"
        if [[ ! -f "$corpus_dir/corpus.jsonl" ]]; then
            echo "=== [1/2] Preparing shared finalized corpus (50k balanced marked IDs) ==="
            "$python_bin" -m spp_mvp.data prepare \
                --run-dir "$corpus_dir" \
                --annotated-ids "$en_annotated_ids" "$fr_annotated_ids" \
                --supplemental-candidates "$supplemental_candidates"
        fi
    ) 9>"$corpus_dir/.prepare.lock"
fi

ln -sfn "$corpus_dir/corpus.jsonl" "$run/corpus.jsonl"
ln -sfn "$corpus_dir/corpus.metadata.json" "$run/corpus.metadata.json"

extra_args=()
if [[ "$arm" != baseline ]]; then
    extra_args+=(--reflections "$reflections")
fi

# 2. Matched mid-training
out_dir="$run/midtrain/$arm"
if [[ -f "$out_dir/midtraining.json" ]]; then
    trained_languages=$("$python_bin" -c "
import json, sys
print(' '.join(json.load(open(sys.argv[1], encoding='utf-8')).get('languages') or ['en', 'fr']))
" "$out_dir/midtraining.json")
    if [[ "$trained_languages" != "${data_languages[*]}" ]]; then
        echo "$out_dir was trained on '$trained_languages', not '${data_languages[*]}'; set RUN to another directory" >&2
        exit 2
    fi
    echo "=== [2/2] Reusing finished $arm mid-training in $out_dir ==="
else
    echo "=== [2/2] Running matched $arm mid-training on '${data_languages[*]}' ($midtrain_epochs ep -> $midtrain_steps steps, B=$global_batch_size [${num_gpus}x GPU, bs=$midtrain_batch_size, ga=$midtrain_grad_accum], lr=$midtrain_lr, warmup=$warmup_ratio) ==="
    "$torchrun_bin" --standalone --nproc_per_node="$num_gpus" -m spp_mvp.training \
        --run-dir "$run" \
        --arm "$arm" \
        --languages "${data_languages[@]}" \
        "${extra_args[@]}" \
        --model "$model" \
        --model-revision "$model_rev" \
        --max-steps "$midtrain_steps" \
        --sequence-length 2048 \
        --annotated-weight "$annotated_weight" \
        --batch-size "$midtrain_batch_size" \
        --gradient-accumulation-steps "$midtrain_grad_accum" \
        --learning-rate "$midtrain_lr" \
        --warmup-ratio "$warmup_ratio" \
        --logging-steps "$logging_steps" \
        --val-marked-per-lang "$val_marked_per_lang" \
        --val-compact "$val_compact" \
        --eval-steps "$eval_steps" \
        --seed "$seed" \
        --output-dir "$out_dir" \
        "${midtrain_tracking[@]}"
fi

echo "=== Matched $arm mid-training complete: $out_dir ==="
