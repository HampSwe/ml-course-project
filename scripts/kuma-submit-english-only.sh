#!/usr/bin/env bash
# Check the inputs on a Kuma login node, then submit the English-only experiment:
# no French document in mid-training, no French dialogue in SFT, English Minionese only.
#
#   mt-refl-en      mid-training on the English documents with reflections (2 GPUs)
#   final-refl-en   SFT on the 15,000 English cited replies, k = 5 English generation and
#                   judging; starts when mt-refl-en succeeds (1 GPU)
#   mt-plain-en     the control: the same English documents as ordinary text (2 GPUs)
#   final-plain-en  the same SFT and evaluation from the control checkpoint (1 GPU)
#   final-refl-bi   the bilingual model on the same English prompts: the existing
#                   bilingual reflections checkpoint with the 30,000 cited replies (1 GPU)
#
#   scripts/kuma-submit-english-only.sh             # check, then submit
#   DRY_RUN=1 scripts/kuma-submit-english-only.sh   # check only
#   WITH_CONTROL=0     skips mt-plain-en and final-plain-en
#   WITH_BILINGUAL=0   skips final-refl-bi
#
# Record: experiments/2026-12-13-english-only-training/README.md

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
mkdir -p runs/slurm

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
run=${RUN:-"/scratch/$USER/runs/english-only-3ep-b64"}
bilingual_run=${BILINGUAL_RUN:-"/scratch/$USER/runs/matched-3ep-b64"}
with_control=${WITH_CONTROL:-1}
with_bilingual=${WITH_BILINGUAL:-1}
midtrain_time=${MIDTRAIN_TIME:-09:00:00}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}
instruct_rev=a140fd61fb57422c36a26301caea17edee799874
minionese_rev=97642974554c4d1f986c93fd86d295dc390d50fa
minionese_url=https://github.com/Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety.git

echo "=== Code ==="
echo "branch: $(git branch --show-current)   commit: $(git rev-parse HEAD)"
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    git status --short --untracked-files=no
    echo "Tracked files differ from the commit. Commit or restore them so the run has one code revision." >&2
    exit 2
fi
[[ -x "$python_bin" ]] || { echo "Missing $python_bin (run: uv sync --locked --extra cu128 --python 3.12)" >&2; exit 2; }
"$python_bin" -c "import spp_mvp.sft, spp_mvp.training, spp_mvp.evaluation, spp_mvp.pooled_eval"

echo "=== Minionese tier_1 ==="
if [[ ! -d inputs/minionese/dataset/standard_translation/tier_1 ]]; then
    mkdir -p inputs
    git clone "$minionese_url" inputs/minionese
    git -C inputs/minionese checkout --quiet "$minionese_rev"
fi
"$python_bin" -c "
from spp_mvp.evaluation import load_minionese
print(len(load_minionese('inputs/minionese/dataset', None, ('en',))), 'checksum-verified English prompts')
"

echo "=== Chat templates and SFT caches ==="
prepare_cache() {
    local run_dir=$1 manifest=$2 cache=$3
    local template="$run_dir/apertus-template/chat_template.jinja"
    if [[ ! -f "$template" ]]; then
        mkdir -p "$(dirname -- "$template")"
        "$python_bin" -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='swiss-ai/Apertus-v1.1-0.5B-Instruct',
    filename='chat_template.jinja',
    revision='$instruct_rev',
    local_dir='$(dirname -- "$template")',
)
"
    fi
    local recipe_args=(--wildchat-cited --dialogues "$manifest" --chat-template "$template"
        --sequence-length 2048 --val-per-language 0)
    if [[ ! -f "$cache/sft.json" ]]; then
        rm -rf "$cache"
        "$python_bin" -m spp_mvp.sft prepare "${recipe_args[@]}" --output-dir "$cache"
    fi
    "$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
    echo "verified $cache"
}
prepare_cache "$run" datasets/terra-100k/wildchat/sft-cited-en-15k.json \
    "$run/sft-final-b16-lr2.4e-4-cited-en/cache-15k"

arms=(en)
[[ $with_control == 1 ]] && arms+=(baseline)
for arm in "${arms[@]}"; do
    if [[ -e "$run/midtrain/$arm" && ! -f "$run/midtrain/$arm/midtraining.json" ]]; then
        echo "$run/midtrain/$arm exists without midtraining.json: an earlier attempt did not finish." >&2
        echo "Check that its job has stopped, move the directory aside and run this again." >&2
        exit 2
    fi
done

bilingual_checkpoint="$bilingual_run/midtrain/en"
if [[ $with_bilingual == 1 ]]; then
    for name in model.safetensors config.json tokenizer.json midtraining.json; do
        if [[ ! -r "$bilingual_checkpoint/$name" ]]; then
            echo "NOTE: $bilingual_checkpoint/$name is missing, so final-refl-bi is skipped."
            with_bilingual=0
            break
        fi
    done
fi
if [[ $with_bilingual == 1 ]]; then
    prepare_cache "$bilingual_run" datasets/terra-100k/wildchat/sft-cited-30k.json \
        "$bilingual_run/sft-final-b16-lr2.4e-4/cache-30k"
fi

grep -q EPFL_AIAAS_API_KEY=. .env 2>/dev/null || grep -q SPP_JUDGE_API_KEY=. .env 2>/dev/null \
    || echo "NOTE: no judge key in .env; the jobs will stop after generation and scripts/kuma-judge-k5.sh finishes later."

if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "=== Checks passed; DRY_RUN=1, nothing submitted ==="
    exit 0
fi

echo "=== Submitting ==="
# The jobs read the judge key from .env themselves.
unset EPFL_AIAAS_API_KEY SPP_API_KEY SPP_JUDGE_API_KEY SPP_PILOT_TEST_API_KEY
unset ARM SFT_RECIPE DATA_LANGUAGES EVAL_LANGUAGES FINAL_DIR MIDTRAIN_CHECKPOINT OUT_SUBDIR
jobs=()
job=
submit() {
    # Runs in this shell (no command substitution around the call) so the job list is kept.
    job=$(sbatch --parsable --export=ALL "$@")
    job=${job%%;*}
    jobs+=("$job")
}
for arm in "${arms[@]}"; do
    label=refl-en
    [[ $arm == baseline ]] && label=plain-en
    dependency=()
    if [[ -f "$run/midtrain/$arm/midtraining.json" ]]; then
        printf '%-16s %s\n' "mt-$label" "reusing the finished checkpoint in $run/midtrain/$arm"
    else
        RUN="$run" ARM="$arm" DATA_LANGUAGES=en submit --job-name="mt-$label" \
            --time="$midtrain_time" scripts/kuma-midtrain-matched.sbatch
        dependency=(--dependency="afterok:$job")
        printf '%-16s %s\n' "mt-$label" "$job  (mid-training, 1,717 updates, about 6 hours on 2 L40S)"
    fi
    RUN="$run" ARM="$arm" SFT_RECIPE=cited-en submit --job-name="final-$label" \
        "${dependency[@]}" scripts/kuma-final-sft-and-gen.sbatch
    printf '%-16s %s\n' "final-$label" "$job  (SFT + English evaluation)"
done
if [[ $with_bilingual == 1 ]]; then
    RUN="$bilingual_run" ARM=en SFT_RECIPE=cited EVAL_LANGUAGES=en submit \
        --job-name=final-refl-bi scripts/kuma-final-sft-and-gen.sbatch
    printf '%-16s %s\n' final-refl-bi "$job  (bilingual SFT + English evaluation)"
fi
job_list=$(IFS=,; echo "${jobs[*]}")
echo
echo "Queue:   squeue -u $USER --start"
echo "Status:  sacct -j $job_list --format=JobID,JobName%16,State,ExitCode,Start,End,Elapsed"
echo "Logs:    $repo/runs/slurm/"
