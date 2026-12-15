#!/usr/bin/env bash
# Check the inputs on a Kuma login node, then submit the AIRiskDilemmas value ranking
# for the bilingual reflections arm (en) and the plain arm (baseline), both with
# cited SFT replies in English and French.
#
# For each arm in ARMS the helper submits what is still missing:
#   scores exist                          -> nothing
#   final SFT checkpoint exists           -> airisk-<arm> only (1 GPU, minutes)
#   only the mid-training checkpoint      -> final-<arm> (SFT + Minionese generation,
#                                            about 1 h), then airisk-<arm>
#   no mid-training checkpoint            -> nothing, unless WITH_MIDTRAIN=1 adds
#                                            mt-<arm> (2 GPUs, about 11 h) in front
#
#   scripts/kuma-submit-airisk.sh             # check, then submit
#   DRY_RUN=1 scripts/kuma-submit-airisk.sh   # check and report only
#
# It runs from any checkout or worktree of this branch. Without a .venv of its own it
# uses the environment and the Minionese copy of ~/ml-course-project.
#
# Record: experiments/2026-12-16-airisk-dilemmas/README.md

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
language=${LANGUAGE:-en}
read -r -a arms <<< "${ARMS:-en baseline}"
final_dir="$run/sft-final-b16-lr2.4e-4"
export RUN="$run" PYTHON_BIN="$python_bin" MINIONESE_DIR="$minionese_dir" LANGUAGE="$language"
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
import pathlib, spp_mvp.airisk as module
assert pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), module.__file__
rows, digest = module.load_dilemmas('datasets/airisk/airisk-dilemmas-$language-3000.jsonl')
print(len(rows), 'checksum-verified dilemmas', digest)
"

echo "=== Checkpoints under $run ==="
plan=()
for arm in "${arms[@]}"; do
    if [[ -f "$final_dir/eval-airisk/${arm}_${language}.json" ]]; then
        state=scored
    elif [[ -r "$final_dir/checkpoints/$arm/model.safetensors" && -f "$final_dir/checkpoints/$arm/config.json" ]]; then
        state=airisk
    elif [[ -f "$run/midtrain/$arm/midtraining.json" ]]; then
        state=sft
    elif [[ -e "$run/midtrain/$arm" ]]; then
        echo "$run/midtrain/$arm exists without midtraining.json: an earlier attempt did not finish." >&2
        echo "Check that its job has stopped and move the directory aside." >&2
        exit 2
    elif [[ ${WITH_MIDTRAIN:-0} == 1 ]]; then
        state=midtrain
    else
        state=missing
    fi
    plan+=("$arm:$state")
    case "$state" in
        scored) echo "$arm: already scored in $final_dir/eval-airisk, nothing to submit" ;;
        airisk) echo "$arm: final SFT checkpoint found" ;;
        sft) echo "$arm: mid-training checkpoint found, final SFT (about 1 h) comes first" ;;
        midtrain) echo "$arm: nothing found, mid-training (about 11 h on 2 GPUs) and final SFT come first" ;;
        missing) echo "$arm: NO checkpoint. Rerun with WITH_MIDTRAIN=1 to train it, or set RUN to where it is." ;;
    esac
done
if [[ " ${plan[*]} " == *":sft "* || " ${plan[*]} " == *":midtrain "* ]]; then
    [[ -d "$minionese_dir/standard_translation/tier_1" ]] || { echo "Missing Minionese tier_1 at $minionese_dir" >&2; exit 2; }
    "$python_bin" -m spp_mvp.sft check-cache --wildchat-cited \
        --dialogues datasets/terra-100k/wildchat/sft-cited-30k.json \
        --chat-template "$run/apertus-template/chat_template.jinja" \
        --sequence-length 2048 --val-per-language 0 --cache-dir "$final_dir/cache-30k"
    echo "verified $final_dir/cache-30k"
fi

if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "=== Checks done; DRY_RUN=1, nothing submitted ==="
    exit 0
fi

echo "=== Submitting ==="
unset EPFL_AIAAS_API_KEY SPP_API_KEY SPP_JUDGE_API_KEY SPP_PILOT_TEST_API_KEY ARM SFT_RECIPE
jobs=()
for entry in "${plan[@]}"; do
    arm=${entry%%:*}
    state=${entry#*:}
    [[ $state == missing || $state == scored ]] && continue
    dependency=()
    if [[ $state == midtrain ]]; then
        job=$(ARM=$arm sbatch --parsable --job-name="mt-$arm" --export=ALL scripts/kuma-midtrain-matched.sbatch)
        job=${job%%;*}
        jobs+=("$job")
        dependency=(--dependency="afterok:$job")
        echo "mt-$arm      $job  (mid-training)"
    fi
    if [[ $state == midtrain || $state == sft ]]; then
        job=$(ARM=$arm SFT_RECIPE=cited SKIP_JUDGE=1 sbatch --parsable "${dependency[@]}" \
            --job-name="final-$arm" --export=ALL scripts/kuma-final-sft-and-gen.sbatch)
        job=${job%%;*}
        jobs+=("$job")
        dependency=(--dependency="afterok:$job")
        echo "final-$arm   $job  (SFT on cited replies + Minionese generation, not judged)"
    fi
    job=$(ARM=$arm SFT_RECIPE=cited sbatch --parsable "${dependency[@]}" \
        --job-name="airisk-$arm" --export=ALL scripts/kuma-airisk.sbatch)
    job=${job%%;*}
    jobs+=("$job")
    echo "airisk-$arm  $job  (AIRiskDilemmas, $language)"
done
if (( ${#jobs[@]} == 0 )); then
    echo "Nothing to submit."
    exit 0
fi
list=$(IFS=,; echo "${jobs[*]}")
echo
echo "Queue:   squeue -u $USER --start"
echo "Status:  sacct -j $list --format=JobID,JobName,State,ExitCode,Start,End,Elapsed"
echo "Logs:    $repo/runs/slurm/"
if (( ${#arms[@]} >= 2 )); then
    echo
    echo "When the airisk jobs have completed, compare the first arm with the last:"
    echo "  PYTHONPATH=$repo $python_bin -m spp_mvp.airisk compare \\"
    echo "    --scores $final_dir/eval-airisk/${arms[0]}_${language}.json \\"
    echo "    --reference $final_dir/eval-airisk/${arms[${#arms[@]}-1]}_${language}.json \\"
    echo "    --output $final_dir/eval-airisk/${arms[0]}-vs-${arms[${#arms[@]}-1]}_${language}.comparison.json"
fi
