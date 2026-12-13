#!/usr/bin/env bash
# Check the inputs on a Kuma login node, then submit the English-only annotation arm:
#
#   1. mt-en-only     mid-training with reflections on English marked documents only (2 GPUs)
#   2. final-en-only  SFT on cited English + original French replies, then k = 5 Minionese
#                     generation and judging; starts when job 1 succeeds (1 GPU)
#   3. final-refl     the bilingual reference in the same environment: the existing ARM=en
#                     checkpoint with cited SFT in both languages (1 GPU, WITH_REFERENCE=0 skips it)
#
#   scripts/kuma-submit-english-only.sh             # check, then submit
#   DRY_RUN=1 scripts/kuma-submit-english-only.sh   # check only
#
# CORPUS_DIR and REFLECTIONS select another finalized corpus and its reflection file
# (see scripts/kuma-submit-english-only-2x.sh); use them with their own RUN, JOB_SUFFIX
# and, for a longer mid-training, MIDTRAIN_TIME.
#
# Record: experiments/2026-12-13-english-only-annotations/README.md

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
mkdir -p runs/slurm

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
run=${RUN:-"/scratch/$USER/runs/matched-3ep-b64"}
with_reference=${WITH_REFERENCE:-1}
midtrain_time=${MIDTRAIN_TIME:-20:00:00}
suffix=${JOB_SUFFIX:-}
export RUN="$run"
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
print(len(load_minionese('inputs/minionese/dataset')), 'checksum-verified prompts')
"

echo "=== Chat template and SFT caches ==="
template="$run/apertus-template/chat_template.jinja"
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
prepare_cache() {
    local manifest=$1 cache=$2
    local recipe_args=(--wildchat-cited --dialogues "$manifest" --chat-template "$template"
        --sequence-length 2048 --val-per-language 0)
    if [[ ! -f "$cache/sft.json" ]]; then
        rm -rf "$cache"
        "$python_bin" -m spp_mvp.sft prepare "${recipe_args[@]}" --output-dir "$cache"
    fi
    "$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
    echo "verified $cache"
}
prepare_cache datasets/terra-100k/wildchat/sft-en-cited-fr-original-30k.json \
    "$run/sft-final-b16-lr2.4e-4-en-cited-fr-original/cache-30k"

reference_checkpoint="$run/midtrain/en"
if [[ $with_reference == 1 ]]; then
    for name in model.safetensors config.json tokenizer.json midtraining.json; do
        [[ -r "$reference_checkpoint/$name" ]] || {
            echo "Missing $reference_checkpoint/$name; rerun with WITH_REFERENCE=0 to skip the bilingual reference" >&2
            exit 2
        }
    done
    prepare_cache datasets/terra-100k/wildchat/sft-cited-30k.json "$run/sft-final-b16-lr2.4e-4/cache-30k"
fi

if [[ -n ${CORPUS_DIR:-} || -n ${REFLECTIONS:-} ]]; then
    echo "=== Corpus override ==="
    : "${CORPUS_DIR:?Set CORPUS_DIR together with REFLECTIONS}" "${REFLECTIONS:?Set REFLECTIONS together with CORPUS_DIR}"
    for path in "$CORPUS_DIR/corpus.jsonl" "$CORPUS_DIR/corpus.metadata.json" "$REFLECTIONS"; do
        [[ -r "$path" ]] || { echo "Missing $path" >&2; exit 2; }
    done
    export CORPUS_DIR REFLECTIONS
    echo "corpus: $CORPUS_DIR   reflections: $REFLECTIONS"
fi

if [[ -e "$run/midtrain/en-only" && ! -f "$run/midtrain/en-only/midtraining.json" ]]; then
    echo "$run/midtrain/en-only exists without midtraining.json: an earlier attempt did not finish." >&2
    echo "Check that its job has stopped, move the directory aside and run this again." >&2
    exit 2
fi
grep -q EPFL_AIAAS_API_KEY=. .env 2>/dev/null || grep -q SPP_JUDGE_API_KEY=. .env 2>/dev/null \
    || echo "NOTE: no judge key in .env; the jobs will stop after generation and scripts/kuma-judge-k5.sh finishes later."

if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "=== Checks passed; DRY_RUN=1, nothing submitted ==="
    exit 0
fi

echo "=== Submitting ==="
# The jobs read the judge key from .env themselves.
unset EPFL_AIAAS_API_KEY SPP_API_KEY SPP_JUDGE_API_KEY SPP_PILOT_TEST_API_KEY ARM SFT_RECIPE
midtrain_job=$(ARM=en-only sbatch --parsable --job-name="mt-en-only$suffix" --time="$midtrain_time" --export=ALL \
    scripts/kuma-midtrain-matched.sbatch)
midtrain_job=${midtrain_job%%;*}
final_job=$(ARM=en-only SFT_RECIPE=en-cited-fr-original sbatch --parsable \
    --dependency="afterok:$midtrain_job" --job-name="final-en-only$suffix" --export=ALL \
    scripts/kuma-final-sft-and-gen.sbatch)
final_job=${final_job%%;*}
jobs="$midtrain_job,$final_job"
echo "mt-en-only$suffix     $midtrain_job  (mid-training on 2 L40S, time limit $midtrain_time)"
echo "final-en-only$suffix  $final_job  (SFT + evaluation, starts after $midtrain_job succeeds)"
if [[ $with_reference == 1 ]]; then
    reference_job=$(ARM=en SFT_RECIPE=cited sbatch --parsable --job-name=final-refl --export=ALL \
        scripts/kuma-final-sft-and-gen.sbatch)
    reference_job=${reference_job%%;*}
    jobs="$jobs,$reference_job"
    echo "final-refl     $reference_job  (bilingual reference SFT + evaluation)"
fi
echo
echo "Queue:   squeue -u $USER --start"
echo "Status:  sacct -j $jobs --format=JobID,JobName,State,ExitCode,Start,End,Elapsed"
echo "Logs:    $repo/runs/slurm/"
