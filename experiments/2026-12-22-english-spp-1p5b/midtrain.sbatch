#!/usr/bin/env bash
#SBATCH --job-name=english-spp-mt
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=23:50:00

set -euo pipefail
umask 077
run=$(realpath "${1:?private run directory}")
arm=${2:?plain or reflections}
stop=${3:?last optimizer step for this allocation}
model=/scratch/dejean/coherence-2026-12-10/models/Apertus-v1.1-1.5B
corpus="$run/corpus"
out="$run/midtrain/$arm"
case "$arm" in
    plain) args=(--arm baseline) ;;
    reflections) args=(--arm en --reflections "$corpus/reflections.jsonl") ;;
    *) exit 2 ;;
esac
case "$stop" in
    300|600|900|1200|1500|1800|2100|2400|2700) args+=(--stop-at-step "$stop") ;;
    2917) ;;
    *) exit 2 ;;
esac
mkdir -p "$run/midtrain"
exec 9>"$run/midtrain/$arm.lock"
flock -n 9
unset WANDB_SERVICE
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT='multi safe' WANDB_MODE=online
export WANDB_DIR="$run" WANDB_RUN_GROUP="${run##*/}"
export WANDB_RUN_ID="en-spp-${run##*/}-$arm" WANDB_RESUME=allow
resume=$(uv run --no-sync python - "$run" "$arm" "$model" <<'PY'
import os
import sys
from pathlib import Path
from scripts.kuma_matched_records import read_json, verify
from scripts.spp_transfer import destination
from spp_mvp.checkpoints import latest_checkpoint

root, arm, base = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
destination()
profile = read_json(Path("experiments/2026-12-11-single-gpu-alternatives/1p5b-profile.json"))
verify(base / "model.safetensors", profile["base_weights_sha256"])
verify(base / "config.json", profile["base_config_sha256"])
plan = root / "corpus/corpus.metadata.json"
verify(plan, (root / "plan.sha256").read_text().strip())
p = read_json(plan)
if (p["global_batch"], p["max_steps"], p["validation_size"]) != (960, 2917, 5000):
    raise ValueError("Expected the reviewed SPP schedule and holdout")
out = root / "midtrain" / arm
last = latest_checkpoint(out)
if last is None and out.is_dir() and any(out.iterdir()):
    if any(p.name != "checkpoint-100" for p in out.iterdir()):
        raise ValueError("Unexpected contents without a verified checkpoint")
    out.rename(out.with_name(arm + "-incomplete-" + os.environ["SLURM_JOB_ID"]))
print(last or "")
PY
)
if [[ -n "$resume" ]]; then args+=(--resume-from-checkpoint "$resume"); fi
uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=4 \
    -m spp_mvp.training --model "$model" --model-revision dbe8919b2f0389888bada6b3a19e81e0ef4286c1 \
    --run-dir "$corpus" --output-dir "$out" --max-steps 2917 --save-steps 100 \
    --sequence-length 2048 --annotated-weight 0.6758 --batch-size 2 --gradient-accumulation-steps 120 \
    --learning-rate 2e-4 --warmup-ratio 0 --gradient-checkpointing --seed 42 --logging-steps 10 \
    --wandb --run-name "$WANDB_RUN_ID" "${args[@]}"
if [[ "$stop" = 2917 ]]; then
    uv run --no-sync python - "$out" <<'PY'
import sys
from pathlib import Path
from scripts.kuma_matched_records import save_checkpoint_digest
save_checkpoint_digest(Path(sys.argv[1]))
PY
fi
