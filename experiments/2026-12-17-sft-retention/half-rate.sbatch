#!/usr/bin/env bash
#SBATCH --job-name=apertus-half-rate
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=08:00:00

set -euo pipefail
umask 077
export WANDB_MODE=online WANDB_PROJECT=${WANDB_PROJECT:-safemulti} SFT_RECIPE=cited
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
uv run --no-sync python - "$1" "$2" "$SLURM_ARRAY_TASK_ID" <<'PY'
import os
import subprocess
import sys
from pathlib import Path

from scripts import kuma_matched_1p5b as matched
from scripts.retention_archive import local_checkpoint, private_repo
from scripts.retention_data import CACHE_SHA, checkpoints, half_rate_command

train, out = (Path(arg).resolve() for arg in sys.argv[1:3])
arm = matched.ARMS[int(sys.argv[3])]
manifest = matched.records.read_json(train / "manifest.json")
matched.validate_config(manifest)
matched.records.verify(train / "cache/sft.json", CACHE_SHA)
subprocess.run(matched.cache_command(manifest), check=True)
parent, sha = checkpoints(train, arm)[0]
repo = private_repo()
root = out / arm
root.mkdir(mode=0o700, parents=True)
os.environ.update(WANDB_DIR=str(root), SPP_ARCHIVE_REPO=repo)
log = root / "train.log"
command = half_rate_command(train, out, arm)
with local_checkpoint(parent, sha, root, training=True) as local, log.open("w") as handle:
    matched.continuous.save(root / "source.json", {
        "command": command, "parent_sha256": sha, "cache_sha256": CACHE_SHA,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "job": os.environ["SLURM_JOB_ID"], "archive_repo": repo, "loaded_from": str(local),
    })
    command[command.index("--checkpoint") + 1] = str(local)
    subprocess.run(command, check=True, stdout=handle, stderr=subprocess.STDOUT)
matched.records.sft_result(
    root / "model", log, 3, cache_path=train / "cache/sft.json", effective_batch=16, archived=True
)
PY
