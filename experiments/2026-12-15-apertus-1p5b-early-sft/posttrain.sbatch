#!/usr/bin/env bash
#SBATCH --job-name=apertus-1p5b-paired-early-sft
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=20:00:00

set -euo pipefail
umask 077

run=${1:?prepared run directory}
export UV_PROJECT_ENVIRONMENT=${2:?locked CUDA environment}
uv=${3:?uv executable}
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

"$uv" run --no-sync python - "$run" <<'PY'
import fcntl
from pathlib import Path
import subprocess
import sys

import torch

from scripts.kuma_matched_1p5b import (
    ARMS,
    cache_command,
    check_prepared,
    continuous,
    environment_for,
    evaluate,
    records,
    sft_stage,
    training_commands,
    validate_config,
)

run = Path(sys.argv[1])
manifest = records.read_json(run / "manifest.json")
continuous.verify(manifest)
validate_config(manifest)
if check_prepared(manifest) != run:
    raise ValueError("Manifest must refer to this run directory")
selection = records.read_json(run / "source.json")
if set(selection) != set(ARMS):
    raise ValueError("Expected a selected checkpoint for each arm")

with (run / ".writer.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Expected one BF16 GPU")
    print(f"Using {torch.cuda.get_device_name(0)} and PyTorch {torch.__version__}", flush=True)
    for arm in ARMS:
        records.verify(run / "midtrain" / arm / "model.safetensors", selection[arm]["model_sha256"])
    subprocess.run(cache_command(manifest), check=True, env=environment_for(manifest))
    for arm in ARMS:
        sft_stage(manifest, arm, training_commands(manifest, arm)["sft"])
    for arm in ARMS:
        evaluate(manifest, arm)
PY
