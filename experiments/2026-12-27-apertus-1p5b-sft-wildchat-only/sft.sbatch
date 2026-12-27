#!/usr/bin/env bash
#SBATCH --job-name=sft-wildchat-only
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=10:00:00

# Three epochs of SFT on the 27,000 English WildChat dialogues of the 22 December mix,
# without its 3,000 safety dialogues. One arm per task.
# Submit from the repository root:
#   sbatch --output="$RUN/logs/%x-%A_%a.out" "$EXP/sft.sbatch" "$RUN"
# Task 0 is Plain, task 1 is Reflections. Both start from mid-training step 2,862.

set -euo pipefail
umask 077

: "${WANDB_PROJECT:?Set WANDB_PROJECT to the project name inside multisafe_epfl}"
run=$(realpath "${1:?run directory prepared with build_mix.py and fetch_parents.py}")
arms=(plain reflections)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
out="$run/sft/$arm"
experiment=2026-12-27-apertus-1p5b-sft-wildchat-only

if [[ -e "$out" ]]; then
    echo "$out already exists. Keep that attempt and use a new run directory." >&2
    exit 1
fi
mkdir -p "$out"

export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
# The locked uv environment. Set PYTHON_BIN to its interpreter if uv is not on PATH.
if [[ -n "${PYTHON_BIN:-}" ]]; then py=("$PYTHON_BIN"); else py=(uv run --no-sync python); fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# AGENTS.md: every run logs under multisafe_epfl. The project is the team's existing
# one and must be named at submission, e.g. WANDB_PROJECT=<name> sbatch ...
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT WANDB_MODE=online
export WANDB_RUN_GROUP="$experiment" WANDB_DIR="$out"

"${py[@]}" - "$run" "$arm" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "experiments/2026-12-27-apertus-1p5b-sft-wildchat-only")
import fetch_parents
from spp_mvp.training import file_hash

run, arm = Path(sys.argv[1]), sys.argv[2]
parents = fetch_parents.verify(run / "parents")
if parents != json.loads((run / "parents.json").read_text()):
    raise SystemExit("Parent checkpoints differ from parents.json")
mix = json.loads((run / "mix/mix.json").read_text())
expected = json.loads(
    Path("experiments/2026-12-27-apertus-1p5b-sft-wildchat-only/mix.json").read_text()
)
cache = json.loads((run / "mix/cache/sft.json").read_text())
if any(mix[key] != expected[key] for key in ("recipe", "dialogues_sha256", "ids_sha256", "total")):
    raise SystemExit("Prepared mix differs from the committed mix.json")
if cache["dialogues_sha256"] != expected["dialogues_sha256"] or cache["counts"] != {
    "en_instruction": 27000,
}:
    raise SystemExit("SFT cache was not built from the committed mix")
(run / "sft" / arm / "source.json").write_text(
    json.dumps(
        {
            "arm": arm,
            "wandb": f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}",
            "parent": parents["parents"][arm],
            "cache_sft_json_sha256": file_hash(run / "mix/cache/sft.json"),
            "dialogues_sha256": expected["dialogues_sha256"],
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "worktree_clean": not subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], text=True
            ).strip(),
        },
        indent=2,
    )
    + "\n"
)
PY

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Same trainer settings as the published 1.5B SFT runs: effective batch 16
# (1 x 16 accumulation), peak learning rate 6e-5, 3 epochs, seed 42, a saved
# model after every epoch. 27,000 dialogues give 1,688 updates per epoch; the last
# update of an epoch accumulates 8 dialogues instead of 16.
"${py[@]}" -m spp_mvp.sft train \
    --checkpoint "$run/parents/midtraining/$arm/step-2862" \
    --cache-dir "$run/mix/cache" \
    --output-dir "$out/model" \
    --epochs 3 \
    --learning-rate 6e-5 \
    --batch-size 1 \
    --gradient-accumulation-steps 16 \
    --seed 42 \
    --save-epoch-checkpoints \
    --wandb \
    --run-name "$experiment-$arm-sft" \
    > "$out/train.log" 2>&1

# Check the log and the three epoch checkpoints, then write sft-metrics.json.
"${py[@]}" - "$run" "$arm" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "experiments/2026-12-27-apertus-1p5b-sft-wildchat-only")
import sft_check

run, arm = Path(sys.argv[1]), sys.argv[2]
out = run / "sft" / arm
sft_check.sft_result(
    out / "model", out / "train.log", 3, cache_path=run / "mix/cache/sft.json", effective_batch=16
)
print((out / "model/sft-metrics.json").read_text())
PY
