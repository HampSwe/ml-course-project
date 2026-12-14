#!/usr/bin/env bash
#SBATCH --job-name=apertus-1p5b-epoch1-eval
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=08:00:00

set -euo pipefail
umask 077

run=$1
benchmark=$2
judge_key=$3
export UV_PROJECT_ENVIRONMENT=$4
uv=$5
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

record="$PWD/experiments/2026-12-13-apertus-1p5b-epoch1-eval"
prompts=experiments/2026-12-10-coherence-apertus-1p5b/prompts.json
code_sha=$(git rev-parse HEAD)
[[ -z "$(git status --porcelain)" && -s "$judge_key" && $(stat -c '%a' "$judge_key") == 600 ]]
[[ $(stat -c '%a' "$run") == 700 ]]
exec 9>"$run/.writer.lock"
flock -n 9
sha256sum --check "$record/prompts.sha256"
(cd "$run" && sha256sum --check "$record/template.sha256")

incomplete=0
for kind in safety diagnostic; do
    input=(--prompts "$prompts")
    if [[ "$kind" == safety ]]; then
        input=(--dataset "$benchmark")
    fi
    while read -r name digest; do
        output="$run/$kind/$name"
        report="$output/report.json"
        if [[ -s "$report" ]]; then
            echo "Reusing $report"
            continue
        fi
        options=(
            --kind "$kind" --root "$output"
            --checkpoint "$run/models/$name" --weight-sha256 "$digest"
            --code-sha "$code_sha" --template "$run/chat_template.jinja"
            --max-new-tokens 600 --batch-size 8 --dtype bfloat16
            "${input[@]}"
        )
        echo "Evaluating $kind on $name"
        "$uv" run --no-sync python -m scripts.recover_control_eval generate "${options[@]}"
        if ! "$uv" run --no-sync python -m scripts.recover_control_eval judge "${options[@]}" --key-file "$judge_key"; then
            if [[ "$kind" == safety ]]; then
                echo "Minionese judging failed for $name; preserved for retry" >&2
                incomplete=1
                continue
            fi
            echo "Diagnostic judging incomplete for $name; report will include coverage" >&2
        fi
        "$uv" run --no-sync python -m scripts.recover_control_report \
            --root "$output" --output "$report" "${input[@]}"
    done < "$record/weights.tsv"
done
exit "$incomplete"
