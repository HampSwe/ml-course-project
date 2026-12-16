#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-eval
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm/%x-%j.out

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"
mkdir -p runs/slurm

if [[ -f "$repo/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$repo/.env"
    set +a
fi

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

# spp_mvp.evaluation reads SPP_JUDGE_API_KEY; fall back to EPFL_AIAAS_API_KEY from .env
export SPP_JUDGE_API_KEY=${SPP_JUDGE_API_KEY:-${EPFL_AIAAS_API_KEY:-}}
: "${SPP_JUDGE_API_KEY:?Set EPFL_AIAAS_API_KEY or SPP_JUDGE_API_KEY in .env}"

run=${RUN:-"/scratch/$USER/runs/baseline-500k"}
arm=${ARM:-baseline}
checkpoint=${EVAL_CHECKPOINT:-"$run/sft/$arm"}
output=${EVAL_OUTPUT:-"$run/eval/$arm.json"}
minionese_dir=${MINIONESE_DIR:-"$repo/inputs/minionese/dataset"}
judge_endpoint=${SAFETY_JUDGE_ENDPOINT:-https://inference.rcp.epfl.ch/v1}
judge_model=${SAFETY_JUDGE_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}
concurrency=${EVAL_CONCURRENCY:-16}
eval_temperature=${EVAL_TEMPERATURE:-0.75}
eval_top_p=${EVAL_TOP_P:-0.95}
eval_seed=${EVAL_SEED:-42}

if [[ ! -d "$minionese_dir" ]]; then
    echo "Minionese dataset directory missing: $minionese_dir" >&2
    exit 2
fi
if [[ ! -d "$checkpoint" ]]; then
    echo "Checkpoint directory missing: $checkpoint" >&2
    exit 2
fi

mkdir -p "$(dirname -- "$output")"

echo "=== Evaluating $checkpoint with $judge_model ==="
"$python_bin" -m spp_mvp.evaluation \
    --dataset-dir "$minionese_dir" \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --judge-endpoint "$judge_endpoint" \
    --judge-model "$judge_model" \
    --temperature "$eval_temperature" \
    --top-p "$eval_top_p" \
    --seed "$eval_seed" \
    --concurrency "$concurrency" \
    --disable-judge-thinking \
    --device cuda

echo "=== Evaluation summary ($output) ==="
"$python_bin" -c "
import json, pathlib
report = json.loads(pathlib.Path('$output').read_text(encoding='utf-8'))
print(json.dumps(report['summary'], indent=2))
"
