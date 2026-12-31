#!/usr/bin/env bash
# Submit independent chains. Each job depends only on its own arm's last success.
set -euo pipefail
umask 077
mode=${1:---dry-run}
case "$mode" in --dry-run|--submit) ;; *) echo 'Use --dry-run or --submit' >&2; exit 2 ;; esac
RUN=${RUN:-/scratch/dejean/mixed-spp-20261231-sjRZfUBg}
CODE=${CODE:-/scratch/dejean/spp-benchmarks-20261222-touaB6VN/code}
EXP="$RUN/mt-code-v4"
jobs="$RUN/mt/jobs.tsv"

if [[ "$mode" == --submit ]]; then
    test -s "$EXP/midtrain.sbatch"
    test -s "$EXP/midtrain.py"
    test -s "$EXP/recovery_hub.py.lock"
    test -x "$CODE/.venv/bin/python"
    cmp "$EXP/cache-receipt.json" "$RUN/mt-cache-v3/corpus.metadata.json"
    mkdir -p "$RUN/mt" "$RUN/logs"
    exec 8>"$RUN/mt/submit.lock"
    flock -n 8
    if [[ -s "$jobs" ]]; then
        echo "Already submitted jobs recorded in $jobs. Inspect before resubmission." >&2
        exit 1
    fi
    printf 'arm\tsegment\tstop\tjob_id\tpredecessor\n' >"$jobs"
fi

declare -A previous=()
for segment in {1..8}; do
    for arm in plain reflections; do
        predecessor=${previous[$arm]:-}
        args=(--parsable --kill-on-invalid-dep=yes --job-name="mixed-$arm-$segment"
              --chdir="$RUN" --output="$RUN/logs/%x-%j.out")
        if [[ -n "$predecessor" ]]; then args+=(--dependency="afterok:$predecessor"); fi
        args+=("$EXP/midtrain.sbatch" "$arm" "$segment" "$RUN" "$CODE")
        if [[ "$mode" == --dry-run ]]; then
            printf 'sbatch'
            printf ' %q' "${args[@]}"
            printf '\n'
            id="DRY-$arm-$segment"
        else
            result=$(sbatch "${args[@]}")
            id=${result%%;*}
            [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $result" >&2; exit 1; }
            printf '%s\t%d\t%d\t%s\t%s\n' "$arm" "$segment" "$((segment * 2187 / 2))" \
                "$id" "${predecessor:--}" | tee -a "$jobs"
        fi
        previous[$arm]=$id
    done
done
