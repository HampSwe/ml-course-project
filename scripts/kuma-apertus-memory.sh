#!/usr/bin/env bash
# Historical gated memory check; superseded jobs and exact revisions remain in experiments/.
set -euo pipefail
umask 077
repo=${1:?checkout}
root=${2:?smoke directory}
cd "$repo"
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
uv_run=(/home/dejean/.local/bin/uv run --no-sync)
model=/scratch/dejean/coherence-2026-12-10/models/Apertus-v1.1-1.5B
"${uv_run[@]}" python scripts/apertus_memory_smoke.py prepare --root "$root" --model "$model"
for arm in baseline en; do
    "${uv_run[@]}" torchrun --standalone --nproc_per_node=4 -m spp_mvp.training \
        --run-dir "$root" --arm "$arm" --reflections "$root/reflections.jsonl" \
        --model "$model" --model-revision dbe8919b2f0389888bada6b3a19e81e0ef4286c1 \
        --max-steps 8 --batch-size 1 --gradient-accumulation-steps 2 --sequence-length 2048 \
        --reflection-budget 128 --learning-rate 1e-5 --gradient-checkpointing --seed 42 \
        --output-dir "$root/$arm"
done
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?}" --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > "$root/sft-memory.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"${uv_run[@]}" torchrun --standalone --nproc_per_node=4 -m spp_mvp.sft train \
    --checkpoint "$model" --cache-dir /scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache \
    --output-dir "$root/sft" --epochs 0.0032 --batch-size 1 --gradient-accumulation-steps 2 \
    --learning-rate 1e-4 --seed 42
kill "$monitor"
wait "$monitor" || true
trap - EXIT
"${uv_run[@]}" python scripts/apertus_memory_smoke.py validate --root "$root" --memory-csv "$root/sft-memory.csv"
