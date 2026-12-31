#!/usr/bin/env bash
# Submit one arm as four sequential half-epoch allocations.
set -euo pipefail
umask 077
mode=${1:---dry-run}
arm=${2-reflections}
if (( $# > 2 )) || [[ "$mode" != --dry-run && "$mode" != --submit ]]; then
    echo 'Usage: submit.sh [--dry-run|--submit] [plain|reflections]' >&2
    exit 2
fi
case "$arm" in
    plain)
        : "${RUN:?Set RUN to your private run directory}"
        : "${CODE:?Set CODE to your locked uv project}"
        jobs="$RUN/mt/jobs-plain-4gpu-v1.tsv"
        ;;
    reflections)
        # Keep the original submission command and receipt for this attempt.
        RUN=${RUN:-/scratch/dejean/mixed-spp-20261231-sjRZfUBg}
        CODE=${CODE:-/scratch/dejean/spp-benchmarks-20261222-touaB6VN/code}
        jobs="$RUN/mt/jobs-4gpu-v1.tsv"
        ;;
    *) echo 'Select plain or reflections' >&2; exit 2 ;;
esac
attempt="$arm-4gpu-v1"
EXP="$RUN/mt-code-v5"

if [[ "$mode" == --submit ]]; then
    test -s "$EXP/midtrain.sbatch"
    test -s "$EXP/midtrain.py"
    test -s "$EXP/recovery_hub.py.lock"
    if [[ "$arm" == reflections ]]; then test -s "$RUN/preflight-fit-4gpu.py"; fi
    test -x "$CODE/.venv/bin/python"
    cmp "$EXP/cache-receipt.json" "$RUN/mt-cache-v3/corpus.metadata.json"
    mkdir -p "$RUN/mt" "$RUN/logs"
    exec 8>"$RUN/mt/submit-$attempt.lock"
    flock -n 8
    if [[ -s "$jobs" ]]; then
        echo "Already submitted jobs recorded in $jobs. Inspect before resubmission." >&2
        exit 1
    fi
    printf 'arm\tsegment\tstop\tjob_id\tpredecessor\n' >"$jobs"
fi

predecessor=
for segment in {1..4}; do
    args=(--parsable --account=cs-433 --kill-on-invalid-dep=yes
          --job-name="mixed-$attempt-$segment"
          --chdir="$RUN" --output="$RUN/logs/%x-%j.out")
    if [[ -n "$predecessor" ]]; then args+=(--dependency="afterok:$predecessor"); fi
    args+=("$EXP/midtrain.sbatch" "$arm" "$segment" "$RUN" "$CODE")
    if [[ "$mode" == --dry-run ]]; then
        printf 'sbatch'
        printf ' %q' "${args[@]}"
        printf '\n'
        id="DRY-$attempt-$segment"
    else
        result=$(sbatch "${args[@]}")
        id=${result%%;*}
        [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch output: $result" >&2; exit 1; }
        printf '%s\t%d\t%d\t%s\t%s\n' "$arm" "$segment" "$((segment * 2187))" \
            "$id" "${predecessor:--}" | tee -a "$jobs"
    fi
    predecessor=$id
done
