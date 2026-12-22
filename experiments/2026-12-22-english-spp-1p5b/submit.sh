#!/usr/bin/env bash
# Submit from the reviewed checkout after freezing both caches.
set -euo pipefail
umask 077
run=$(realpath "${1:?private run directory}")
exp=experiments/2026-12-22-english-spp-1p5b
test -s "$run/plan.sha256"
test -s "$run/mix/sft.sha256"
test "$(git rev-parse HEAD)" = "$(cat "$run/revision")"
mkdir -p "$run/logs"
dependency=()

submit() {
    local id
    id=$(sbatch --parsable --kill-on-invalid-dep=yes --output="$run/logs/%x-%A-%a.out" \
        "${dependency[@]}" "$@")
    printf '%s %s\n' "$id" "$*" | tee -a "$run/jobs"
    dependency=("--dependency=afterok:${id%%;*}")
}

for arm in plain reflections; do
    for stop in {300..2700..300} 2917; do
        submit "$exp/midtrain.sbatch" "$run" "$arm" "$stop"
    done
done
submit "$exp/sft.sbatch" "$run"
submit "$exp/generate.sbatch" "$run"
