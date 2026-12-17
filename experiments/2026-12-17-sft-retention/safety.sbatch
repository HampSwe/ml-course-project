#!/usr/bin/env bash
#SBATCH --job-name=apertus-retention-safety
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=06:00:00

set -euo pipefail
umask 077
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
uv run --no-sync python - "$1" "$SLURM_ARRAY_TASK_ID" <<'PY'
import os
import subprocess
import sys
from pathlib import Path

from scripts.kuma_matched_records import read_json
from scripts.retention_archive import WEIGHTS, local_checkpoint
from scripts.retention_safety import MODELS

root, task = Path(sys.argv[1]), sys.argv[2]
entry = read_json(root / "inputs.json")["models"][tuple(MODELS)[int(task)]]
link = Path(entry["checkpoint"])
with local_checkpoint(Path(entry["source"]), entry["checkpoint_hashes"][WEIGHTS], root) as path:
    link.symlink_to(path, target_is_directory=True)
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        subprocess.run([sys.executable, root / "run_k5.py", root, task], check=True)
    finally:
        link.unlink()
PY
