#!/usr/bin/env bash
#SBATCH --job-name=sft-wildchat-only-judge
#SBATCH --account=cs-433
#SBATCH --partition=mig12gb
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00

# Judge the saved Minionese answers, pool the five draws and log the approved rates
# to W&B, so the chain SFT -> generation -> judging runs unattended.
# Judging needs no GPU, but Kuma refuses jobs without one (QOSMinGRES), so this job
# holds the smallest slice (one 12 GB slice of an H100) and leaves it idle.
# The judge key is shared by the team: tell the others before this job can start.
# Submit from the repository root, chained on the generation array:
#   sbatch --dependency=afterok:<generation job> --kill-on-invalid-dep=yes \
#       --output="$RUN/logs/%x-%j.out" "$EXP/judge.sbatch" "$RUN" "$MINIONESE"
# Models default to the two epoch-3 models; name others after the two paths.
# PREFLIGHT_ONLY=1 stops after the reachability checks, which spend no judge calls.

set -euo pipefail
umask 077

run=$(realpath "${1:?run directory}")
minionese=$(realpath "${2:?Minionese dataset directory, e.g. inputs/minionese/dataset}")
shift 2
models=("$@")
((${#models[@]})) || models=(plain-epoch3 reflections-epoch3)
exp=experiments/2026-12-27-apertus-1p5b-sft-wildchat-only

export ENV_FILE=${ENV_FILE:-$HOME/ml-course-project/.env}
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
# The judge endpoint allows the shared key 2 parallel requests (job 5369904 failed with 16).
export EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-2}
# The locked uv environment. Set PYTHON_BIN to its interpreter if uv is not on PATH.
if [[ -n "${PYTHON_BIN:-}" ]]; then py=("$PYTHON_BIN"); else py=(uv run --no-sync python); fi
# The same destination as the SFT runs, whichever revision of log_wandb.py is checked out.
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT=safemulti

[[ -f "$ENV_FILE" ]] || { echo "$ENV_FILE is missing: no judge key" >&2; exit 1; }
# A second logging pass would create a second W&B run for the same evaluation.
if [[ -e "$run/eval/results.json" ]]; then
    echo "$run/eval/results.json exists: this evaluation is already logged" >&2
    exit 1
fi
# The evaluator must be the archived one that produced the saved answers.
evaluator=6df7bfeabd3e13da99177fc1d4641b05531c200dab38f330d142d17530e461f9
echo "$evaluator  $exp/minionese_eval.py" | sha256sum --check --quiet

# Reachability of the judge and of W&B from this node. Lists models and teams only:
# no judge call is spent and the key is never printed.
(
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
    export SPP_JUDGE_API_KEY=${SPP_JUDGE_API_KEY:-${EPFL_AIAAS_API_KEY:-}}
    "${py[@]}" - <<'PY'
import os
import sys

from openai import OpenAI

endpoint = "https://inference.rcp.epfl.ch/v1"
judge = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
key = os.environ.get("SPP_JUDGE_API_KEY")
if not key:
    sys.exit("No judge key in the environment file")
try:
    served = {model.id for model in OpenAI(base_url=endpoint, api_key=key, timeout=60).models.list()}
except Exception as error:
    # Error bodies can carry key identifiers, so only the kind of failure is shown.
    sys.exit(f"Judge endpoint check failed: {type(error).__name__} {getattr(error, 'status_code', '')}")
if judge not in served:
    sys.exit(f"{judge} is not served by {endpoint}")
print(f"Judge endpoint reachable, {judge} is served")

import wandb

entity = os.environ["WANDB_ENTITY"]
if entity not in wandb.Api().viewer.teams:
    sys.exit(f"This W&B login is not a member of {entity}")
print(f"W&B reachable, login is a member of {entity}")
PY
)

if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
    echo "Preflight only: nothing judged, nothing logged"
    exit 0
fi

mkdir -p "$run/eval"
"${py[@]}" - "$run" "$0" "${models[@]}" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

from spp_mvp.training import file_hash

run, launcher, *models = sys.argv[1:]


def git(*arguments):
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


source = {
    "job": os.environ.get("SLURM_JOB_ID"),
    "models": models,
    "git_revision": git("rev-parse", "HEAD"),
    "worktree_clean": not git("status", "--porcelain"),
    "launcher_sha256": file_hash(Path(launcher)),
    "wandb": f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}",
}
Path(run, "eval", "judge-source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
print(json.dumps(source, indent=2))
PY

bash "$exp/judge.sh" "$run" "$minionese" "${models[@]}"
# Logs the nine rates per arm at step = SFT epoch, reads them back and compares.
"${py[@]}" "$exp/log_wandb.py" "$run"
