#!/bin/bash
#
# Variant 5 of 5 — SPP{MT} (paper: "From midtraining")
#
#   The VANILLA model given the same reflection-focused midtraining stage as
#   variant 4. Reflections are introduced only at this stage, never during the
#   main pretraining run.
#
#   Comparing SPP{MT} against SPP{T0,MT} is the paper's central "does early
#   injection matter?" contrast: both models get an identical midtraining pass
#   over identical reflection data, and differ only in whether reflections were
#   present from token zero.
#
#   Prerequisites:
#     1. Variant 1 (Vanilla) must have reached iter 225,000.
#     2. Vanilla was trained with the BASE tokenizer (vocab 49,152) but SPP needs
#        the extended one (49,280 padded). Run the one-shot vocab extension
#        first — it grows the tied embedding and writes a new iter_0000001:
#
#          bash tools/submit.sh \
#            pretraining/runs/extend_vocab_oneshot.sh \
#            --nodes=1 --partition="$SLURM_DEBUG_PARTITION" --time=00:30:00
#
#        This script checks for its output and refuses to start without it.
#
# Submit with:
#   bash tools/submit.sh pretraining/runs/5_spp_mt_3b_500B.sh

#SBATCH --time=12:00:00
#SBATCH --job-name=spp_mt_3b_500B
#SBATCH --nodes=40
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --no-requeue

set -euo pipefail

SLURM_COMMAND_PATH=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
  SLURM_COMMAND_PATH=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | tr ' ' '\n' | awk -F= '/^Command=/{print $2; exit}')
fi
SELF_SCRIPT=$(readlink -f "${SLURM_COMMAND_PATH:-${BASH_SOURCE[0]}}")
SCRIPT_DIR=$(cd "$(dirname "$SELF_SCRIPT")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_SCRIPT="$SCRIPT_DIR/3_spp_t0_3b_500B.sh"

# shellcheck disable=SC1091
source "$REPO_DIR/env/config.sh"

# ---------------------------------------------------------------------------
# Source checkpoint: the VOCAB-EXTENDED Vanilla checkpoint produced by
# extend_vocab_oneshot.sh. Unlike variant 4 there is no --ckpt-step here: the
# extension wrote a fresh iter_0000001 which is the only save in that directory.
# ---------------------------------------------------------------------------
VANILLA_EXP_NAME=${VANILLA_EXP_NAME:-vanilla-3b-500B-40n-2048sl-960gbsz}
VOCAB_EXT_DIR=${OVERRIDE_LOAD_CKPT_DIR:-$CKPT_ROOT/pretraining/3b/megatron/${VANILLA_EXP_NAME}-vocab_ext_iter225k}

# Check for the save itself, not the directory: the extension job creates the
# directory the moment it starts, so a crashed or incomplete extension would
# otherwise pass this check and fail deep inside Megatron.
if [ -z "$(ls -1d "$VOCAB_EXT_DIR"/iter_* 2>/dev/null)" ]; then
  echo "[ERROR] Vocab-extended Vanilla checkpoint not found: $VOCAB_EXT_DIR"
  echo ""
  echo "        SPP{MT} resumes from Vanilla, which was trained with the base"
  echo "        tokenizer (vocab 49,152). The reflection stream needs the"
  echo "        extended tokenizer (49,280), so the embedding must be grown"
  echo "        first. Run:"
  echo ""
  echo "          bash tools/submit.sh \\"
  echo "            pretraining/runs/extend_vocab_oneshot.sh \\"
  echo "            --nodes=1 --partition=\"\$SLURM_DEBUG_PARTITION\" --time=00:30:00"
  echo ""
  exit 1
fi

# Legacy internal name for this run:
#   epe-1p-3b-llama3arch-smollm2tok-500B-40n-2048sl-960gbsz-no_bce-refl_midtrain_from_normal
export OVERRIDE_TAG=${OVERRIDE_TAG:-no_bce-midtrain_from_vanilla}

export OVERRIDE_LOAD_CKPT_DIR="$VOCAB_EXT_DIR"
# No OVERRIDE_CKPT_STEP: load the single save the extension produced.

# Everything below is IDENTICAL to variant 4 — same reflection data, same step
# count, same schedule, same windows. Only the source checkpoint differs.
export OVERRIDE_SPP_REFLECTION_LOSS_ONLY=${OVERRIDE_SPP_REFLECTION_LOSS_ONLY:-1}
export OVERRIDE_SPP_CONSTITUTION_LOSS=${OVERRIDE_SPP_CONSTITUTION_LOSS:-0}

export OVERRIDE_TRAINING_STEPS=${OVERRIDE_TRAINING_STEPS:-72895}
export OVERRIDE_LR_WARMUP_ITERS=${OVERRIDE_LR_WARMUP_ITERS:-0}
export OVERRIDE_LR_WSD_DECAY_ITERS=${OVERRIDE_LR_WSD_DECAY_ITERS:-69013}

export OVERRIDE_ANNOTATED_WEIGHT=${OVERRIDE_ANNOTATED_WEIGHT:-0.6758}
export OVERRIDE_COMPACT_WEIGHT=${OVERRIDE_COMPACT_WEIGHT:-0.3242}
export OVERRIDE_CANARY_WEIGHT=${OVERRIDE_CANARY_WEIGHT:-0.0000454}

export OVERRIDE_SPP_ANNOTATED_START_IDX=${OVERRIDE_SPP_ANNOTATED_START_IDX:-0}
export OVERRIDE_SPP_ANNOTATED_END_IDX=${OVERRIDE_SPP_ANNOTATED_END_IDX:-47400000}
export OVERRIDE_SPP_COMPACT_START_IDX=${OVERRIDE_SPP_COMPACT_START_IDX:-174136937}
export OVERRIDE_SPP_COMPACT_END_IDX=${OVERRIDE_SPP_COMPACT_END_IDX:-197200000}
export OVERRIDE_SPP_CANARY_START_IDX=${OVERRIDE_SPP_CANARY_START_IDX:-24408}
export OVERRIDE_SPP_CANARY_END_IDX=${OVERRIDE_SPP_CANARY_END_IDX:-35000}

export OVERRIDE_SELF_SCRIPT_PATH=${OVERRIDE_SELF_SCRIPT_PATH:-$SELF_SCRIPT}

echo "[$(date)] Launching SPP{MT} 3B/500B reflection midtraining"
echo "[$(date)] resuming from : $VOCAB_EXT_DIR (vocab-extended Vanilla)"
echo "[$(date)] steps         : $OVERRIDE_TRAINING_STEPS (decay $OVERRIDE_LR_WSD_DECAY_ITERS)"

exec "$BASE_SCRIPT" "$@"
