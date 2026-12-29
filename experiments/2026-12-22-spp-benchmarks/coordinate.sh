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
jbb_count=$(jq -e '[.[] | select(.benchmark == "jbb")] | length' "$run/models.json")
case $jbb_count in
    2) tasks=2 ;;
    52) tasks=62 ;;
    *) echo "Unexpected JBB checkpoint count" >&2; exit 1 ;;
esac
echo "Waiting for generation array $job"
while true; do
    if active=$(squeue -h -u "$USER" -o '%F'); then
        if ! grep -Fxq "$job" <<< "$active"; then
            break
        fi
    fi
    sleep 30
done
for attempt in {1..10}; do
    if sacct --array -X -nP -j "$job" -o JobID%64,State,ExitCode > "$run/generation.psv" &&
        awk -F'|' -v job="$job" -v tasks="$tasks" '
            $2=="COMPLETED" && $3=="0:0" {done[$1]=1}
            END {for(i=0;i<tasks;i++) if(!done[job "_" i]) exit 1}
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
for ((task=0; task<jbb_count; task++)); do
    echo "Judging JBB task $task"
    judge judge "$run" "$task"
done
if ((tasks > jbb_count)); then
    judge compare "$run"
fi
echo "Evaluation complete"
