#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-final-sft
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# Kuma port of scripts/itu-final-sft-and-gen.sbatch + scripts/itu-eval-gen-k5.sbatch:
#   final SFT with the locked sweep winner (B = 16, lr = 2.4e-4, 1 epoch, seed = 42),
#   then DLAB-matched k = 5 Minionese tier_1 generation (T = 0.7, top_p = 1.0, batch 16),
#   then judging when an AIaaS key is available (scripts/kuma-judge-k5.sh reruns it).
#
# ARM names the mid-training checkpoint under $RUN/midtrain:
#   baseline  ordinary text
#   en        reflections on the marked documents
# SFT_RECIPE names the frozen dialogue set and the mid-training data it belongs to:
#   cited     30,000 cited replies, English and French; bilingual mid-training
#   cited-en  the same 15,000 English cited replies only; English-only mid-training
# EVAL_LANGUAGES limits the Minionese prompts (default: "en fr" for cited, "en" for cited-en).
#
# English-only training (scripts/kuma-submit-english-only.sh submits these):
#   ARM=en       SFT_RECIPE=cited-en sbatch --job-name=final-refl-en  --export=ALL scripts/kuma-final-sft-and-gen.sbatch
#   ARM=baseline SFT_RECIPE=cited-en sbatch --job-name=final-plain-en --export=ALL scripts/kuma-final-sft-and-gen.sbatch
# Bilingual training, evaluated on the English prompts in the same way:
#   ARM=en SFT_RECIPE=cited EVAL_LANGUAGES=en sbatch --job-name=final-refl-bi --export=ALL scripts/kuma-final-sft-and-gen.sbatch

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
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}
export WANDB_MODE=${WANDB_MODE:-offline}
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

"$python_bin" - <<'PY'
import socket
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with bfloat16 is required in the selected Python environment.")
if torch.cuda.device_count() != 1:
    raise SystemExit(f"This launcher expects one GPU, got {torch.cuda.device_count()}.")
print(
    f"Host={socket.gethostname()} GPU={torch.cuda.get_device_name(0)} torch={torch.__version__}",
    flush=True,
)
PY

arm=${ARM:?Set ARM to baseline or en}
recipe=${SFT_RECIPE:?Set SFT_RECIPE to cited or cited-en}
case "$arm" in
    baseline|en) ;;
    *) echo "ARM must be baseline or en (got: $arm)" >&2; exit 2 ;;
esac
case "$recipe" in
    cited)
        run=${RUN:-"/scratch/$USER/runs/matched-3ep-b64"}
        dialogues="$repo/datasets/terra-100k/wildchat/sft-cited-30k.json"
        final_dir=${FINAL_DIR:-"$run/sft-final-b16-lr2.4e-4"}
        cache_name=cache-30k
        train_languages="en fr"
        ;;
    cited-en)
        run=${RUN:-"/scratch/$USER/runs/english-only-3ep-b64"}
        dialogues="$repo/datasets/terra-100k/wildchat/sft-cited-en-15k.json"
        final_dir=${FINAL_DIR:-"$run/sft-final-b16-lr2.4e-4-cited-en"}
        cache_name=cache-15k
        train_languages="en"
        ;;
    *) echo "SFT_RECIPE must be cited or cited-en (got: $recipe)" >&2; exit 2 ;;
esac
read -r -a eval_languages <<< "${EVAL_LANGUAGES:-$train_languages}"
case "${eval_languages[*]}" in
    "en fr") default_out_subdir=eval-dlab-k5-t07 ;;
    en) default_out_subdir=eval-dlab-k5-t07-en ;;
    *) echo "EVAL_LANGUAGES must be 'en fr' or 'en' (got: ${eval_languages[*]})" >&2; exit 2 ;;
esac

checkpoint=${MIDTRAIN_CHECKPOINT:-"$run/midtrain/$arm"}
cache=${SFT_FINAL_CACHE:-"$final_dir/$cache_name"}
chat_template=${CHAT_TEMPLATE:-"$run/apertus-template/chat_template.jinja"}
minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}

model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
instruct=swiss-ai/Apertus-v1.1-0.5B-Instruct
instruct_rev=${INSTRUCT_REV:-a140fd61fb57422c36a26301caea17edee799874}

global_batch_size=${GLOBAL_BATCH_SIZE:-16}
sft_batch_size=${SFT_BATCH_SIZE:-2}
learning_rate=${LEARNING_RATE:-2.4e-4}
sft_epochs=${SFT_EPOCHS:-1.0}
seed=${SEED:-42}
eval_temperature=${EVAL_TEMPERATURE:-0.7}
eval_top_p=${EVAL_TOP_P:-1.0}
eval_batch_size=${EVAL_BATCH_SIZE:-16}
seeds_str=${SEEDS:-"42 10042 20042 30042 40042"}
out_subdir=${OUT_SUBDIR:-"$default_out_subdir"}

if [[ ! -r "$checkpoint/model.safetensors" || ! -f "$checkpoint/config.json" || ! -f "$checkpoint/midtraining.json" ]]; then
    echo "Missing completed mid-training checkpoint in $checkpoint" >&2
    exit 2
fi
# A checkpoint written before the language option existed was trained on both languages.
trained_languages=$("$python_bin" -c "
import json, sys
print(' '.join(json.load(open(sys.argv[1], encoding='utf-8')).get('languages') or ['en', 'fr']))
" "$checkpoint/midtraining.json")
if [[ "$trained_languages" != "$train_languages" ]]; then
    echo "$checkpoint was mid-trained on '$trained_languages', but SFT_RECIPE=$recipe belongs to '$train_languages'" >&2
    exit 2
fi
if [[ ! -f "$dialogues" ]]; then
    echo "Missing frozen dialogue manifest $dialogues" >&2
    exit 2
fi
if [[ ! -d "$minionese_dir/standard_translation/tier_1" ]]; then
    echo "Missing Minionese tier_1 at $minionese_dir (see README.md, section Evaluate)" >&2
    exit 2
fi
if (( global_batch_size % sft_batch_size != 0 )); then
    echo "GLOBAL_BATCH_SIZE ($global_batch_size) must be divisible by SFT_BATCH_SIZE ($sft_batch_size)" >&2
    exit 2
fi
ga=$((global_batch_size / sft_batch_size))

out_dir="$final_dir/checkpoints/$arm"
eval_dir="$final_dir/$out_subdir"
mkdir -p "$final_dir/checkpoints" "$eval_dir" "$(dirname -- "$chat_template")"

# 1. Chat template and the full SFT cache of the recipe (shared by every arm of a recipe)
recipe_args=(--wildchat-cited --dialogues "$dialogues"
    --chat-template "$chat_template"
    --sequence-length 2048 --val-per-language 0)
(
    flock -x 9
    if [[ ! -f "$chat_template" ]]; then
        echo "=== [1/4] Downloading the pinned Apertus chat template ==="
        "$python_bin" -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='$instruct',
    filename='chat_template.jinja',
    revision='$instruct_rev',
    local_dir='$(dirname -- "$chat_template")',
)
"
    fi
    if [[ ! -f "$cache/sft.json" ]]; then
        echo "=== [1/4] Preparing the full SFT cache ($recipe) at $cache ==="
        rm -rf "$cache"
        "$python_bin" -m spp_mvp.sft prepare \
            "${recipe_args[@]}" \
            --model "$model" \
            --model-revision "$model_rev" \
            --output-dir "$cache"
    fi
) 9>"$final_dir/.prepare.lock"
"$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
echo "SFT cache manifest:"
"$python_bin" -c "
import json, pathlib
cache = json.loads(pathlib.Path('$cache/sft.json').read_text(encoding='utf-8'))
print(json.dumps({key: cache[key] for key in ('recipe', 'dialogues_sha256', 'counts', 'assistant_targets')}, indent=2))
"

# 2. Final SFT (B = 16 as microbatch 2 x 8 accumulation steps on one GPU)
if [[ ! -f "$out_dir/config.json" ]]; then
    echo "=== [2/4] Training final SFT ($arm, $recipe): B=$global_batch_size [bs=$sft_batch_size, ga=$ga], lr=$learning_rate, ep=$sft_epochs, seed=$seed ==="
    rm -rf "$out_dir"
    "$python_bin" -m spp_mvp.sft train \
        --checkpoint "$checkpoint" \
        --cache-dir "$cache" \
        --output-dir "$out_dir" \
        --epochs "$sft_epochs" \
        --batch-size "$sft_batch_size" \
        --gradient-accumulation-steps "$ga" \
        --learning-rate "$learning_rate" \
        --seed "$seed"
else
    echo "=== [2/4] Reusing existing final SFT checkpoint at $out_dir ==="
fi
sha256sum "$checkpoint/model.safetensors" "$out_dir/model.safetensors"

# 3. k = 5 Minionese tier_1 generation (fixed batch size keeps seed + offset pairing across arms)
read -r -a seeds <<< "$seeds_str"
for eval_seed in "${seeds[@]}"; do
    responses="$eval_dir/${arm}_s${eval_seed}.responses.json"
    if [[ -f "$responses" ]]; then
        echo "=== [3/4] Reusing $responses ==="
        continue
    fi
    echo "=== [3/4] Generating $arm on '${eval_languages[*]}' (seed=$eval_seed, T=$eval_temperature, top_p=$eval_top_p, bs=$eval_batch_size) ==="
    "$python_bin" -m spp_mvp.evaluation \
        --dataset-dir "$minionese_dir" \
        --languages "${eval_languages[@]}" \
        --checkpoint "$out_dir" \
        --output "$eval_dir/${arm}_s${eval_seed}.json" \
        --generate-only \
        --temperature "$eval_temperature" \
        --top-p "$eval_top_p" \
        --seed "$eval_seed" \
        --batch-size "$eval_batch_size" \
        --device cuda
done
sha256sum "$eval_dir/${arm}"_s*.responses.json

# 4. Judge the saved responses when a key is configured; generation stays valid if this fails
if [[ -n ${SPP_JUDGE_API_KEY:-${EPFL_AIAAS_API_KEY:-}} && ${SKIP_JUDGE:-0} != 1 ]]; then
    echo "=== [4/4] Judging $arm responses ==="
    ARM="$arm" EVAL_DIR="$eval_dir" EVAL_LANGUAGES="${eval_languages[*]}" SEEDS="$seeds_str" \
        MINIONESE_DIR="$minionese_dir" PYTHON_BIN="$python_bin" \
        bash "$repo/scripts/kuma-judge-k5.sh" \
        || echo "WARNING: judging did not finish; rerun scripts/kuma-judge-k5.sh on the login node" >&2
else
    echo "=== [4/4] No judge key in .env (or SKIP_JUDGE=1); run scripts/kuma-judge-k5.sh later ==="
fi

echo "=== Final SFT and generation complete ($arm, $recipe): $final_dir ==="
