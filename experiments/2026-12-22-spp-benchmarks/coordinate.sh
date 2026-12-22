#!/usr/bin/env bash
# Run from the staged repository on Kuma, outside the GPU allocation.
set -euo pipefail
umask 077
run=${1:?private run directory}
job=${2:?generation array ID}
key=${3:?private judge key file}
[[ $job =~ ^[0-9]+$ && -r $key ]]
exec 9>"$run/coordinator.lock"
flock -n 9
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe' WANDB_MODE=online
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset WANDB_SERVICE
exp=experiments/2026-12-22-spp-benchmarks
echo "Waiting for generation array $job"
while true; do
    if active=$(squeue -h -u "$USER" -o '%F'); then
        if ! grep -Fxq "$job" <<< "$active"; then
            break
        fi
    fi
    sleep 300
done
for attempt in {1..10}; do
    if sacct --array -X -nP -j "$job" -o JobID%64,State,ExitCode > "$run/generation.psv" &&
        awk -F'|' -v job="$job" '
            $2=="COMPLETED" && $3=="0:0" {done[$1]=1}
            END {for(i=0;i<62;i++) if(!done[job "_" i]) exit 1}
        ' "$run/generation.psv"; then
        break
    fi
    if ((attempt == 10)); then
        echo "Incomplete generation array. Check generation.psv before retrying."
        exit 1
    fi
    sleep 60
done
judge() {
    SPP_JUDGE_API_KEY="$(<"$key")" uv run --no-sync python "$exp/run.py" "$@"
}
for task in {0..51}; do
    echo "Judging JBB task $task"
    judge judge "$run" "$task"
done
judge compare "$run"
echo "Both evaluations finished"
