#!/usr/bin/env bash
# Historical four-GPU control launcher. Current single-GPU sequencing lives in kuma_continuous.py.
set -euo pipefail
umask 077
stage=${1:?stage}
repo=${2:?checkout}
run=${3:?run}
cd "$repo"
export UV_PROJECT_ENVIRONMENT=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
export PYTHONPATH="$repo" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
uv_run=(/home/dejean/.local/bin/uv run --no-sync)
old=/scratch/dejean/runs/2026-12-09-matched-reflections-seed42
cache=/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache
case "$stage" in
 sft-control)
  "${uv_run[@]}" torchrun --standalone --nproc_per_node=4 -m spp_mvp.sft train \
   --checkpoint /scratch/dejean/safeMulti-dry-v12DcaWv/model --cache-dir "$cache" \
   --output-dir "$run/sft-only" --epochs 1 --batch-size 1 --gradient-accumulation-steps 2 \
   --learning-rate 1e-4 --seed 42
  "${uv_run[@]}" python scripts/kuma_matched_records.py sft-result "$run/sft-only" "$run/logs/coherence-sft-$SLURM_JOB_ID.out"
  ;;
 checks)
  "${uv_run[@]}" python scripts/coherence_checks.py --config "$run/checks.json"
  ;;
 *) echo "Unknown stage" >&2; exit 1 ;;
esac
