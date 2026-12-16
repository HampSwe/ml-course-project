#!/usr/bin/env bash
# Check the inputs on a Kuma login node, then submit the arm without annotations in
# either language: the plain mid-training checkpoint (ARM=baseline) with SFT on original
# WildChat replies in English and French (SFT_RECIPE=en-original-fr-original), followed
# by k = 5 Minionese generation. Judging is left to scripts/kuma-judge-k5.sh.
#
#   plain checkpoint in $RUN/midtrain/baseline  -> final-plain-original (1 GPU, about 1 h)
#   no plain checkpoint                         -> nothing, unless WITH_MIDTRAIN=1 adds
#                                                  mt-baseline (2 GPUs, about 11 h) in front
#
#   scripts/kuma-submit-no-annotations.sh             # check, then submit
#   DRY_RUN=1 scripts/kuma-submit-no-annotations.sh   # check and report only
#
# A plain checkpoint that is already there must have the settings of the bilingual
# reference in $RUN/midtrain/en, otherwise the helper stops.
#
# It runs from any checkout or worktree of this branch. Without a .venv of its own it
# uses the environment and the Minionese copy of ~/ml-course-project.
#
# Record: experiments/2026-12-16-no-annotations/README.md

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
mkdir -p runs/slurm

main_checkout=${MAIN_CHECKOUT:-"$HOME/ml-course-project"}
python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
[[ -x "$python_bin" ]] || python_bin="$main_checkout/.venv/bin/python"
minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}
[[ -d "$minionese_dir" ]] || minionese_dir="$main_checkout/inputs/minionese/dataset"
run=${RUN:-"/scratch/$USER/runs/matched-3ep-b64"}
arm=baseline
recipe=en-original-fr-original
final_dir="$run/sft-final-b16-lr2.4e-4-$recipe"
export RUN="$run" PYTHON_BIN="$python_bin" MINIONESE_DIR="$minionese_dir"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

echo "=== Code ==="
echo "branch: $(git branch --show-current)   commit: $(git rev-parse HEAD)"
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    git status --short --untracked-files=no
    echo "Tracked files differ from the commit. Commit or restore them so the run has one code revision." >&2
    exit 2
fi
[[ -x "$python_bin" ]] || { echo "Missing $python_bin (set PYTHON_BIN)" >&2; exit 2; }
echo "python: $python_bin"
"$python_bin" -c "
import pathlib, spp_mvp.sft as module
assert pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), module.__file__
assert module.FROZEN_RECIPES['wildchat-$recipe'] == {'en': 'original', 'fr': 'original'}
"

echo "=== Minionese tier_1 ==="
"$python_bin" -c "
from spp_mvp.evaluation import load_minionese
print(len(load_minionese('$minionese_dir')), 'checksum-verified prompts')
"

echo "=== Chat template and SFT cache ==="
template="$run/apertus-template/chat_template.jinja"
[[ -f "$template" ]] || { echo "Missing $template (the earlier arms downloaded it)" >&2; exit 2; }
cache="$final_dir/cache-30k"
recipe_args=(--wildchat-cited --dialogues "datasets/terra-100k/wildchat/sft-$recipe-30k.json"
    --chat-template "$template" --sequence-length 2048 --val-per-language 0)
if [[ ! -f "$cache/sft.json" ]]; then
    rm -rf "$cache"
    "$python_bin" -m spp_mvp.sft prepare "${recipe_args[@]}" --output-dir "$cache"
fi
"$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$cache"
echo "verified $cache"

echo "=== Plain mid-training checkpoint ==="
checkpoint="$run/midtrain/$arm"
if [[ -f "$checkpoint/midtraining.json" ]]; then
    state=sft
    for name in model.safetensors config.json tokenizer.json; do
        [[ -r "$checkpoint/$name" ]] || { echo "Cannot read $checkpoint/$name" >&2; exit 2; }
    done
    "$python_bin" - "$checkpoint/midtraining.json" "$run/midtrain/en/midtraining.json" <<'PY'
import json
import sys

plain, reference = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
keys = (
    "model_revision", "max_steps", "sequence_length", "reflection_budget", "annotated_weight",
    "batch_size", "gradient_accumulation_steps", "learning_rate", "warmup_ratio", "seed",
    "world_size",
)
differs = [
    f"{key}: {plain.get(key)!r} here, {reference.get(key)!r} in the bilingual reference"
    for key in keys if plain.get(key) != reference.get(key)
]
if plain.get("arm") != "baseline":
    differs.append(f"arm: {plain.get('arm')!r}, expected 'baseline'")
if plain.get("inputs_sha256", {}).get("corpus") != reference.get("inputs_sha256", {}).get("corpus"):
    differs.append("corpus checksum differs from the bilingual reference")
if differs:
    raise SystemExit("The plain checkpoint does not match the bilingual reference:\n  " + "\n  ".join(differs))
print("settings and corpus match the bilingual reference:",
      {key: plain[key] for key in ("learning_rate", "max_steps", "world_size", "seed")})
PY
    sha256sum "$checkpoint/model.safetensors"
elif [[ -e "$checkpoint" ]]; then
    echo "$checkpoint exists without midtraining.json: an earlier attempt did not finish." >&2
    echo "Check that its job has stopped and move the directory aside." >&2
    exit 2
elif [[ ${WITH_MIDTRAIN:-0} == 1 ]]; then
    state=midtrain
    echo "no plain checkpoint in $checkpoint: mid-training (about 11 h on 2 GPUs) comes first"
else
    echo "NO plain checkpoint in $checkpoint."
    echo "Copy a matching one there, or rerun with WITH_MIDTRAIN=1 to train it (about 11 h on 2 GPUs)."
    [[ ${DRY_RUN:-0} == 1 ]] && exit 0
    exit 2
fi

if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "=== Checks passed; DRY_RUN=1, nothing submitted ==="
    exit 0
fi

echo "=== Submitting ==="
unset EPFL_AIAAS_API_KEY SPP_API_KEY SPP_JUDGE_API_KEY SPP_PILOT_TEST_API_KEY ARM SFT_RECIPE
jobs=()
dependency=()
if [[ $state == midtrain ]]; then
    job=$(ARM=$arm sbatch --parsable --job-name="mt-$arm" --export=ALL scripts/kuma-midtrain-matched.sbatch)
    job=${job%%;*}
    jobs+=("$job")
    dependency=(--dependency="afterok:$job")
    echo "mt-$arm               $job  (plain mid-training)"
fi
job=$(ARM=$arm SFT_RECIPE=$recipe SKIP_JUDGE=1 sbatch --parsable "${dependency[@]}" \
    --job-name=final-plain-original --export=ALL scripts/kuma-final-sft-and-gen.sbatch)
job=${job%%;*}
jobs+=("$job")
echo "final-plain-original  $job  (SFT on original replies in both languages + Minionese generation)"
list=$(IFS=,; echo "${jobs[*]}")
echo
echo "Queue:   squeue -u $USER --start"
echo "Status:  sacct -j $list --format=JobID,JobName,State,ExitCode,Start,End,Elapsed"
echo "Logs:    $repo/runs/slurm/"
echo
echo "The job stops after generation. Judge on a login node once it has completed, from the"
echo "checkout that holds .env:"
echo "  cd $main_checkout && ARM=$arm EVAL_DIR=$final_dir/eval-dlab-k5-t07 EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-1} bash scripts/kuma-judge-k5.sh"
