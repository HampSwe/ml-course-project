#!/usr/bin/env bash
# Historical 8B memory check; the associated four-GPU jobs were cancelled before allocation.
set -euo pipefail
umask 077
repo=${1:?checkout}
root=${2:?smoke directory}
model=${3:?verified model}
cd "$repo"
[[ $(git rev-parse HEAD) == "$(cat "$(dirname "$root")/CODE_SHA")" ]]
[[ -z $(git status --porcelain) ]]
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FSDP_VERSION=1 FSDP_STATE_DICT_TYPE=FULL_STATE_DICT
uv_run=(/home/dejean/.local/bin/uv run --no-sync)
revision=3162c99675aa588097cecd4a24b9aa1f712af477
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
"${uv_run[@]}" python scripts/apertus_memory_smoke.py prepare --root "$root" --model "$model" --revision "$revision"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?}" --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > "$root/all-device-memory.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for arm in baseline en; do
    "${uv_run[@]}" torchrun --standalone --nproc_per_node=4 -m spp_mvp.training \
        --run-dir "$root" --arm "$arm" --reflections "$root/reflections.jsonl" \
        --model "$model" --model-revision "$revision" --fsdp \
        --max-steps 8 --batch-size 1 --gradient-accumulation-steps 2 --sequence-length 2048 \
        --reflection-budget 128 --learning-rate 1e-5 --seed 42 --output-dir "$root/$arm"
done
"${uv_run[@]}" torchrun --standalone --nproc_per_node=4 -m spp_mvp.sft train --fsdp \
    --checkpoint "$root/baseline" --cache-dir /scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache \
    --output-dir "$root/sft" --epochs 0.0032 --batch-size 1 --gradient-accumulation-steps 2 --learning-rate 1e-4 --seed 42
kill "$monitor"
wait "$monitor" || true
trap - EXIT
"${uv_run[@]}" python scripts/apertus_memory_smoke.py validate --root "$root" --memory-csv "$root/all-device-memory.csv"
"${uv_run[@]}" python - "$root" <<'PY'
import json
import sys
from pathlib import Path
from scripts.kuma_matched_records import save_checkpoint_digest

root = Path(sys.argv[1])
for name in ("baseline", "en", "sft"):
    save_checkpoint_digest(root / name)
report = json.loads((root / "smoke-report.json").read_text())
report["full_smoke_peak_device_memory_mib"] = report.pop("sft_peak_device_memory_mib")
report["device_memory_scope"] = "All MT and SFT training plus checkpoint exports, sampled every 200 ms"
hours = {name: data["training_metrics"]["train_runtime"] / 8 * 30000 / 3600
         for name, data in report["midtraining"].items()}
report["conservative_30k_runtime_hours"] = hours
report["runtime_gate_hours"] = 68
(root / "smoke-report.json").write_text(json.dumps(report, indent=2) + "\n")
if max(hours.values()) > 68:
    raise SystemExit("Projected training exceeds the 72h Slurm limit with a 4h margin; full runs blocked")
print(json.dumps({"status": "passed", "conservative_30k_runtime_hours": hours}))
PY
