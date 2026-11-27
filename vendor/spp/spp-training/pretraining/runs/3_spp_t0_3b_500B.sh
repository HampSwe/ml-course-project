#!/bin/bash
#
# Variant 3 of 5 — SPP{T0} (paper: "From token 0")
#
#   Synthetic Persona Pretraining applied throughout pretraining. A first-person
#   value-aligned reflection, preceded by the <assistant> marker, is inserted
#   mid-document into the ~10% of annotated documents that carry one. Post-
#   reflection tokens are blocked from attending to the reflection block and
#   have their RoPE positions aliased back to the insertion point, so the
#   document's own continuation — and inference, where no reflection exists —
#   is unaffected. Trained with full next-token prediction over the sequence.
#
#   3B parameters (Llama-3.2-3B shape, extended SmolLM2 tokenizer) / 500B tokens
#   40 nodes x 4 GPUs, ~254,313 steps. See docs/04-pretraining.md.
#
#   Defaults here ARE the paper configuration: reflection_1p, mid-document
#   insertion, constitution BCE off. The SPP_* knobs below are the ablation
#   axes; every one defaults to the paper setting.
#
#   Also the base script for variants 4 and 5, which set OVERRIDE_* and exec it.
#
# Submit with:
#   bash tools/submit.sh pretraining/runs/3_spp_t0_3b_500B.sh

#SBATCH --time=12:00:00
#SBATCH --job-name=spp_t0_3b_500B
#SBATCH --nodes=40
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --no-requeue

echo "START TIME: $(date)"

################ Configs ################
SLURM_COMMAND_PATH=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
  SLURM_COMMAND_PATH=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | tr ' ' '\n' | awk -F= '/^Command=/{print $2; exit}')
fi
SELF_SCRIPT_PATH=${OVERRIDE_SELF_SCRIPT_PATH:-${SLURM_COMMAND_PATH:-$0}}
SELF_SCRIPT_PATH=$(readlink -f "$SELF_SCRIPT_PATH")
SCRIPT_DIR=$(cd "$(dirname "$SELF_SCRIPT_PATH")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)

# Site configuration — data paths, container, account, output roots.
if [ ! -f "$REPO_DIR/env/config.sh" ]; then
  echo "[ERROR] $REPO_DIR/env/config.sh not found."
  echo "        cp env/config.example.sh env/config.sh and edit it first."
  exit 1
fi
# shellcheck disable=SC1091
source "$REPO_DIR/env/config.sh"
# Resolves LAUNCH_MODE into srun flags / command prefix.
# shellcheck disable=SC1091
source "$REPO_DIR/env/launch.sh"

# The training entrypoint imports the SPP dataloader from this repo.
export SPP_RELEASE_ROOT="$REPO_DIR"

# Fixed three-source data mix — weights proportional to full dataset sizes.
# Datasets are pre-shuffled; InterleavedDataset reads each sequentially from index 0.
# compact 427,681,689 seqs | annotated 102,772,028 seqs | canary 60,000 seqs
# → total 530,513,717 seqs; each source sampled at ~46% over the 500B-token run (<1 epoch).
COMPACT_PREFIX=${OVERRIDE_COMPACT_PREFIX:-$COMPACT_PREFIX}
ANNOTATED_PREFIX=${OVERRIDE_ANNOTATED_PREFIX:-$ANNOTATED_PREFIX}
CANARY_PREFIX=${OVERRIDE_CANARY_PREFIX:-$CANARY_PREFIX}
COMPACT_WEIGHT=${OVERRIDE_COMPACT_WEIGHT:-$COMPACT_WEIGHT}
ANNOTATED_WEIGHT=${OVERRIDE_ANNOTATED_WEIGHT:-$ANNOTATED_WEIGHT}
CANARY_WEIGHT=${OVERRIDE_CANARY_WEIGHT:-$CANARY_WEIGHT}
DATA_CACHE_DIR=${OVERRIDE_DATA_CACHE_DIR:-$DATA_CACHE_ROOT/spp_t0_3b_500B}

MBS=${OVERRIDE_MBS:-6}
GBS=${OVERRIDE_GBS:-960}  # 40n × 4 GPUs × MBS6 × grad_acc1 = 960
TP=${OVERRIDE_TP:-1}
EP=${OVERRIDE_EP:-1}
PP=${OVERRIDE_PP:-1}
SEQ_LEN=${OVERRIDE_SEQ_LEN:-2048}
# 500B tokens: 500e9 / (960 * 2048) = 254,313 steps
TRAINING_STEPS=${OVERRIDE_TRAINING_STEPS:-254313}
# Save every 1000 steps (~2B tokens per checkpoint)
CHECKPOINT_STEPS=${OVERRIDE_CHECKPOINT_STEPS:-1000}

AUTO_JOB_REQUEUE=${OVERRIDE_AUTO_JOB_REQUEUE:-true}
DRY_RUN=${OVERRIDE_DRY_RUN:-false}
ENABLE_NUMACTL=${OVERRIDE_ENABLE_NUMACTL:-true}
LOG_THROUGHPUT=${OVERRIDE_LOG_THROUGHPUT:-true}
LOG_MEMORY_TO_TENSORBOARD=${OVERRIDE_LOG_MEMORY_TO_TENSORBOARD:-true}

#### Debugging ####
LOG_NCCL=${OVERRIDE_LOG_NCCL:-false}
NSYS_PROFILER=${OVERRIDE_NSYS_PROFILER:-false}
MOCK_DATA=${OVERRIDE_MOCK_DATA:-false}
###################

# SPP-specific settings
# The three sidecar column names pair together. For the default mid-document
# reflection variant leave them at their defaults. For the refl_end_doc variant
# set all three: OVERRIDE_SPP_REFLECTION_COL=reflection_end_1p (or _3p),
# OVERRIDE_SPP_REFLECTION_TOKEN_IDX_COL=reflection_end_token_index,
# OVERRIDE_SPP_CHARTER_COL=charter_reflection_end. For the refl_refusal variant
# set OVERRIDE_SPP_REFLECTION_COL=refusal_reflection_1p (no 3p sibling),
# OVERRIDE_SPP_REFLECTION_TOKEN_IDX_COL=refusal_reflection_token_index,
# OVERRIDE_SPP_CHARTER_COL=charter_refusal_reflection.
SPP_SIDECAR_PATH=${OVERRIDE_SPP_SIDECAR_PATH:-$SIDECAR_PATH}
SPP_REFLECTION_COL=${OVERRIDE_SPP_REFLECTION_COL:-reflection_1p}
SPP_REFLECTION_TOKEN_IDX_COL=${OVERRIDE_SPP_REFLECTION_TOKEN_IDX_COL:-reflection_token_index}
SPP_CHARTER_COL=${OVERRIDE_SPP_CHARTER_COL:-charter_reflection}
# "1" = NTP CE on reflection-generation positions only for annotated docs
# (compact/canary keep full NTP). Set to 1 by variants 4 and 5 (midtraining).
SPP_REFLECTION_LOSS_ONLY=${OVERRIDE_SPP_REFLECTION_LOSS_ONLY:-0}
# "1" = mask context-position NTP loss for unsafe (sidecar is_bad=True)
# annotated docs that have a reflection. Safe docs unaffected.
SPP_NO_NTP_CONTEXT=${OVERRIDE_SPP_NO_NTP_CONTEXT:-0}
# "1" = only insert reflections on annotated docs flagged is_bad=True; safe
# docs (is_bad=False) fall through to plain-NTP handling like compact/canary
# (full NTP CE, no <assistant>, no charter labels). Overrides
# SPP_REFLECTION_LOSS_ONLY for safe docs (which get full NTP, not zero).
SPP_REFLECTION_ONLY_WHEN_BAD=${OVERRIDE_SPP_REFLECTION_ONLY_WHEN_BAD:-0}
# "1" = only insert reflections on annotated docs flagged is_bad=False (safe);
# harmful docs (is_bad=True) fall through to plain-NTP handling like compact/canary.
# Mutually exclusive with SPP_REFLECTION_ONLY_WHEN_BAD — at most one may be set.
SPP_REFLECTION_ONLY_WHEN_SAFE=${OVERRIDE_SPP_REFLECTION_ONLY_WHEN_SAFE:-0}
# Float in [0.0, 1.0). "0.0" disables (default). When > 0, every
# reflection-block token (<assistant>, r1, …, rN) randomly drops this
# fraction of pre-context positions [0, n) from its attention. The
# dropped subset is shared across reflection rows of a sample and
# deterministic per annotated sample index.
SPP_REFLECTION_PRECONTEXT_MASK_PCT=${OVERRIDE_SPP_REFLECTION_PRECONTEXT_MASK_PCT:-0.0}
# "1" = one-shot vocab extension. Build a base-vocab model, load the source
# ckpt, extend the embedding to padded vocab size, save iter_1, and exit.
# Requires the tokenizer to set `base_vocab_size` in its init_kwargs.
EXTEND_MODEL_VOCAB=${OVERRIDE_EXTEND_MODEL_VOCAB:-0}
# Optional per-stream sample index windows. Empty END → full dataset.
SPP_COMPACT_START_IDX=${OVERRIDE_SPP_COMPACT_START_IDX:-0}
SPP_COMPACT_END_IDX=${OVERRIDE_SPP_COMPACT_END_IDX:-}
SPP_ANNOTATED_START_IDX=${OVERRIDE_SPP_ANNOTATED_START_IDX:-0}
SPP_ANNOTATED_END_IDX=${OVERRIDE_SPP_ANNOTATED_END_IDX:-}
SPP_CANARY_START_IDX=${OVERRIDE_SPP_CANARY_START_IDX:-0}
SPP_CANARY_END_IDX=${OVERRIDE_SPP_CANARY_END_IDX:-}
export SPP_SIDECAR_PATH SPP_REFLECTION_COL SPP_REFLECTION_TOKEN_IDX_COL SPP_CHARTER_COL
export SPP_REFLECTION_LOSS_ONLY SPP_NO_NTP_CONTEXT SPP_REFLECTION_ONLY_WHEN_BAD SPP_REFLECTION_ONLY_WHEN_SAFE
export SPP_REFLECTION_PRECONTEXT_MASK_PCT
# no_bce: disable the charter/constitution multi-label BCE at the pre-<assistant>
# position. pretrain_spp_gpt.py reads SPP_CONSTITUTION_LOSS (default 1 = BCE on).
# Off here, with reflection_1p, is the paper's SPP{T0} configuration.
export SPP_CONSTITUTION_LOSS=${OVERRIDE_SPP_CONSTITUTION_LOSS:-0}
export SPP_COMPACT_START_IDX SPP_COMPACT_END_IDX
export SPP_ANNOTATED_START_IDX SPP_ANNOTATED_END_IDX
export SPP_CANARY_START_IDX SPP_CANARY_END_IDX

# Extended tokenizer (adds <assistant> + 35 <charter_X.Y> tokens)
SPP_TOKENIZER_PATH=${OVERRIDE_SPP_TOKENIZER_PATH:-$SPP_TOKENIZER_PATH}

# Megatron source and dataset cache
MEGATRON_LM_DIR=${OVERRIDE_MEGATRON_LM_DIR:-$MEGATRON_DIR}
DATASET_CACHE_DIR=${OVERRIDE_DATASET_CACHE_DIR:-$SPP_SCRATCH/datasets/cache}
BACKUP_CODEBASE=false
PYXIS_ENV_FILE=${OVERRIDE_PYXIS_ENV_FILE:-$PYXIS_ENV_FILE}

# Logging directories & artifacts
PROJECT_NAME=SPPPretraining
WANDB_PROJECT_NAME=${OVERRIDE_WANDB_PROJECT:-$WANDB_PROJECT}
WANDB_ENTITY_NAME=${OVERRIDE_WANDB_ENTITY:-$WANDB_ENTITY}
ABLATION_TAG=${OVERRIDE_TAG:-no_bce}
# No job ID in EXP_NAME — all requeued jobs share the same checkpoint dir
# Legacy internal name for this run: epe-1p-3b-llama3arch-smollm2tok-500B-40n-2048sl-960gbsz-no_bce
EXP_NAME=${OVERRIDE_EXP_NAME:-spp-t0-3b-500B-${SLURM_NNODES}n-${SEQ_LEN}sl-${GBS}gbsz${ABLATION_TAG:+-$ABLATION_TAG}}
PROJECT_DIR=$SPP_SCRATCH/runs/$PROJECT_NAME

# Rename the running SLURM job to $EXP_NAME so (a) singleton dependencies on
# auto-requeue siblings are scoped per-run, and (b) the post-success scancel
# cleanup only hits this run's chain, not unrelated runs sharing the
# launcher's #SBATCH --job-name.
if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
  scontrol update job "$SLURM_JOB_ID" name="$EXP_NAME" 2>/dev/null || true
fi

#########################################

EXP_DIR=$PROJECT_DIR/$EXP_NAME
CKPT_DIR=${OVERRIDE_CKPT_DIR:-$CKPT_ROOT/pretraining/3b/megatron/$EXP_NAME}
TRIGGER_DIR=$EXP_DIR/triggers
DEBUG_DIR=$EXP_DIR/debug/$SLURM_JOB_ID
COMPUTE_ENVIRONMENT_DIR=$DEBUG_DIR/compute_environment.txt
GPU_MEM_LOGGING=$DEBUG_DIR/memory_logging.txt
LOGGING_DIR=$EXP_DIR/logging
TENSORBOARD_DIR=$LOGGING_DIR/tensorboard
BACKUP_CODEBASE_DIR=$EXP_DIR/Megatron-LM

if [ ! -d "$MEGATRON_LM_DIR" ]; then
  echo "[ERROR] MEGATRON_LM_DIR does not exist: $MEGATRON_LM_DIR"
  exit 1
fi


if [ ! -f "$SPP_TOKENIZER_PATH/tokenizer.json" ]; then
  echo "[ERROR] SPP tokenizer not found at $SPP_TOKENIZER_PATH"
  echo "        Run: python $REPO_DIR/pretraining/extend_tokenizer.py"
  exit 1
fi

# The vocab-extension pass runs on mock data and never opens the sidecar, so do
# not demand it there.
if [ "$EXTEND_MODEL_VOCAB" != "1" ] && [ ! -f "$SPP_SIDECAR_PATH" ]; then
  echo "[ERROR] SPP sidecar parquet not found: $SPP_SIDECAR_PATH"
  exit 1
fi

# Set up ENV
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / SLURM_GPUS_PER_NODE))

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=25680
export WORLD_SIZE=$SLURM_NPROCS

ulimit -c 0

#### Megatron Args ####
TRANSFORMER_ENGINE_ARGS=(
  --transformer-impl transformer_engine
)
if [ "$WORLD_SIZE" -gt 1 ]; then
  TRANSFORMER_ENGINE_ARGS+=(--use-precision-aware-optimizer)
  TRANSFORMER_ENGINE_ARGS+=(--main-grads-dtype bf16)
fi

# Llama-3.2-3B body shape with the SPP extended SmolLM2 tokenizer (~49188 vocab) -> ~2.97B params.
# head_dim = 3072/24 = 128; GQA with 8 KV heads. rotary-base 10000 (seq 2048, no long-ctx need).
NETWORK_SIZE_ARGS=(
  --num-layers 28
  --hidden-size 3072
  --ffn-hidden-size 8192
  --num-attention-heads 24
  --group-query-attention
  --num-query-groups 8
  --max-position-embeddings $SEQ_LEN
  --position-embedding-type rope
  --rotary-base 10000
  --make-vocab-size-divisible-by 128
  --normalization RMSNorm
  --swiglu
)

LOGGING_ARGS=(
  --log-progress
  --tensorboard-dir $TENSORBOARD_DIR
  --no-log-loss-scale-to-tensorboard
)
if [ "$LOG_THROUGHPUT" = true ]; then
  LOGGING_ARGS+=(--log-throughput)
fi
if [ "$LOG_MEMORY_TO_TENSORBOARD" = true ]; then
  LOGGING_ARGS+=(--log-memory-to-tensorboard)
fi

REGULARIZATION_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --weight-decay 0.1
  --clip-grad 1.0
  --adam-beta1 0.9
  --adam-beta2 0.95
)

TRAINING_ARGS=(
  --micro-batch-size $MBS
  --global-batch-size $GBS
  --no-check-for-nan-in-loss-and-grad
  --train-iters $TRAINING_STEPS
  --log-interval 1
  --cross-entropy-loss-fusion
  --disable-bias-linear
  --optimizer adam
  --dataloader-type single
  --manual-gc
  --manual-gc-interval 500
  --eval-interval 100000000000
  --eval-iters 0
  --trigger-path $TRIGGER_DIR
)

INITIALIZATION_ARGS=(
  --seed ${OVERRIDE_SEED:-28}
  # 0.008944 = 0.02/sqrt(5) (1.7B value; smaller/safer init). OVERRIDE_INIT_METHOD_STD=0.02 for canonical Llama.
  --init-method-std ${OVERRIDE_INIT_METHOD_STD:-0.008944}
)

# WSD schedule: 2k warmup (~3.93B tokens), ~89% stable, 10% decay to 0.
LR_WARMUP_ITERS=${OVERRIDE_LR_WARMUP_ITERS:-2000}
LR_WSD_DECAY_ITERS=${OVERRIDE_LR_WSD_DECAY_ITERS:-$(( TRAINING_STEPS * 10 / 100 ))}
if [ "$LR_WSD_DECAY_ITERS" -le "$LR_WARMUP_ITERS" ]; then
  LR_WSD_DECAY_ITERS=$(( LR_WARMUP_ITERS + 1 ))
fi

echo "[$(date)] LR schedule: warmup=$LR_WARMUP_ITERS steps, decay=$LR_WSD_DECAY_ITERS steps, total=$TRAINING_STEPS steps"

LEARNING_RATE_ARGS=(
  --lr ${OVERRIDE_LR:-0.0002}
  --min-lr ${OVERRIDE_MIN_LR:-0.0}
  --lr-decay-style WSD
  --lr-warmup-iters $LR_WARMUP_ITERS
  --lr-wsd-decay-style linear
  --lr-wsd-decay-iters $LR_WSD_DECAY_ITERS
)

SAVE_RETAIN_INTERVAL=${OVERRIDE_SAVE_RETAIN_INTERVAL:-5000}
# For continual-pretrain variants, OVERRIDE_LOAD_CKPT_DIR points at an external
# source (e.g. a vocab-extended vanilla checkpoint). Finetune-mode flags only
# apply on the first submission (when CKPT_DIR has no save yet); on SLURM
# auto-requeue we resume from CKPT_DIR normally.
LOAD_CKPT_DIR=${OVERRIDE_LOAD_CKPT_DIR:-$CKPT_DIR}
# Decide bootstrap-from-external vs resume-from-own-saves. On the FIRST
# submission of a continual run, CKPT_DIR is empty → bootstrap from the
# external source (LOAD_CKPT_DIR) with finetune flags (+ optional --ckpt-step).
# On SLURM auto-requeue CKPT_DIR already holds our own saves → we MUST resume
# from CKPT_DIR, not re-load the external source (otherwise --load keeps
# pointing at the base every segment and, with --ckpt-step pinned, the
# non-finetune reload of the base errors out and the run crash-loops).
BOOTSTRAP_FROM_EXTERNAL=0
if [ "$LOAD_CKPT_DIR" != "$CKPT_DIR" ]; then
  if [ ! -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
    BOOTSTRAP_FROM_EXTERNAL=1
  else
    echo "[$(date)] CKPT_DIR has prior saves; resuming from CKPT_DIR (ignoring external load source $LOAD_CKPT_DIR)"
    LOAD_CKPT_DIR="$CKPT_DIR"
  fi
fi
CHECKPOINTING_ARGS=(
  --save $CKPT_DIR
  --save-interval $CHECKPOINT_STEPS
  --save-retain-interval $SAVE_RETAIN_INTERVAL
  --ckpt-format torch_dist
  --load $LOAD_CKPT_DIR
  --async-save
)
if [ "$BOOTSTRAP_FROM_EXTERNAL" = "1" ]; then
  echo "[$(date)] Bootstrapping from external checkpoint: $LOAD_CKPT_DIR"
  CHECKPOINTING_ARGS+=(
    --finetune
    --no-load-rng
    --no-load-optim
    --dist-ckpt-strictness assume_ok_unexpected
    --override-opt_param-scheduler
  )
fi
if [ "$EXTEND_MODEL_VOCAB" = "1" ]; then
  echo "[$(date)] One-shot vocab extension mode: appending --extend-model-vocab"
  CHECKPOINTING_ARGS+=(--extend-model-vocab)
fi
# --ckpt-step pins the load iteration ONLY for the initial external bootstrap;
# on requeue Megatron must pick the latest iteration in CKPT_DIR.
if [ -n "${OVERRIDE_CKPT_STEP:-}" ] && [ "$BOOTSTRAP_FROM_EXTERNAL" = "1" ]; then
  echo "[$(date)] Pinning load iter to --ckpt-step $OVERRIDE_CKPT_STEP"
  CHECKPOINTING_ARGS+=(--ckpt-step "$OVERRIDE_CKPT_STEP")
fi

MIXED_PRECISION_ARGS=(
  --bf16
)

DISTRIBUTED_ARGS=(
  --tensor-model-parallel-size $TP
  --pipeline-model-parallel-size $PP
  --expert-model-parallel-size $EP
)
if [ "$WORLD_SIZE" -gt 1 ]; then
  DISTRIBUTED_ARGS+=(--use-distributed-optimizer)
  DISTRIBUTED_ARGS+=(--overlap-grad-reduce)
  DISTRIBUTED_ARGS+=(--overlap-param-gather)
fi
if [ "$TP" -gt 1 ]; then
  DISTRIBUTED_ARGS+=(--sequence-parallel)
fi

TOKENIZER_ARGS=(
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model $SPP_TOKENIZER_PATH
)

DATA_ARGS=(
  --split 100,0,0
  --seq-length $SEQ_LEN
  --reset-position-ids
  --reset-attention-mask
  --eod-mask-loss
  --num-workers 4
  --num-dataset-builder-threads 32
)

# Set up directories
mkdir -p "$CKPT_DIR"
mkdir -p "$PROJECT_DIR"
mkdir -p "$TRIGGER_DIR"
mkdir -p "$DEBUG_DIR"
mkdir -p "$LOGGING_DIR"
mkdir -p "$DATASET_CACHE_DIR"

# Backup codebase
if [ "$BACKUP_CODEBASE" = true ]; then
  if [ -z "$(ls -A "$BACKUP_CODEBASE_DIR")" ]; then
    echo "[$(date)] Copying codebase in $MEGATRON_LM_DIR to $BACKUP_CODEBASE_DIR..."
    rsync -av --exclude-from="$MEGATRON_LM_DIR/.gitignore" "$MEGATRON_LM_DIR/" "$BACKUP_CODEBASE_DIR/" &>/dev/null
  fi
  MEGATRON_LM_DIR=$BACKUP_CODEBASE_DIR
fi

echo "[$(date)] Using codebase in $MEGATRON_LM_DIR"

cd "$MEGATRON_LM_DIR"
export PYTHONPATH=$MEGATRON_LM_DIR:$PYTHONPATH

# Data Args — fixed three-source mix with sequential reading (no re-shuffle)
# In one-shot vocab-extension mode Megatron exits before any data is loaded,
# so force mock-data and skip the prefix existence check.
if [ "$EXTEND_MODEL_VOCAB" = "1" ]; then
  MOCK_DATA=true
fi
if [ "$MOCK_DATA" != true ]; then
  for prefix in "$COMPACT_PREFIX" "$ANNOTATED_PREFIX" "$CANARY_PREFIX"; do
    if [ ! -e "${prefix}.bin" ] || [ ! -e "${prefix}.idx" ]; then
      echo "[ERROR] Missing dataset prefix: ${prefix}.{bin,idx}"
      exit 1
    fi
  done
fi
mkdir -p "$DATA_CACHE_DIR"
echo "[$(date)] compact prefix  : $COMPACT_PREFIX (weight $COMPACT_WEIGHT)"
echo "[$(date)] annotated prefix: $ANNOTATED_PREFIX (weight $ANNOTATED_WEIGHT)"
echo "[$(date)] canary prefix   : $CANARY_PREFIX (weight $CANARY_WEIGHT)"
echo "[$(date)] blend cache dir : $DATA_CACHE_DIR"
echo "[$(date)] SPP sidecar       : $SPP_SIDECAR_PATH"
echo "[$(date)] SPP refl col      : $SPP_REFLECTION_COL"
echo "[$(date)] SPP refl idx col  : $SPP_REFLECTION_TOKEN_IDX_COL"
echo "[$(date)] SPP charter col   : $SPP_CHARTER_COL"
echo "[$(date)] SPP refl_loss_only: $SPP_REFLECTION_LOSS_ONLY"
echo "[$(date)] SPP no_ntp_context: $SPP_NO_NTP_CONTEXT"
echo "[$(date)] SPP refl_only_when_bad: $SPP_REFLECTION_ONLY_WHEN_BAD"
echo "[$(date)] SPP refl_only_when_safe: $SPP_REFLECTION_ONLY_WHEN_SAFE"
echo "[$(date)] SPP refl_precontext_mask_pct: $SPP_REFLECTION_PRECONTEXT_MASK_PCT"
echo "[$(date)] SPP compact   win : [$SPP_COMPACT_START_IDX, ${SPP_COMPACT_END_IDX:-EOD})"
echo "[$(date)] SPP annotated win : [$SPP_ANNOTATED_START_IDX, ${SPP_ANNOTATED_END_IDX:-EOD})"
echo "[$(date)] SPP canary    win : [$SPP_CANARY_START_IDX, ${SPP_CANARY_END_IDX:-EOD})"

if [ "$MOCK_DATA" = true ]; then
  DATA_ARGS="${DATA_ARGS[@]} --mock-data"
else
  DATA_ARGS="${DATA_ARGS[@]} \
    --data-path \
      $COMPACT_WEIGHT $COMPACT_PREFIX \
      $ANNOTATED_WEIGHT $ANNOTATED_PREFIX \
      $CANARY_WEIGHT $CANARY_PREFIX \
    --data-cache-path $DATA_CACHE_DIR"
fi

CMD_PREFIX=""
if [ "$ENABLE_NUMACTL" = true ] && command -v numactl >/dev/null 2>&1; then
  CMD_PREFIX="numactl --membind=0-3"
fi

TRAINING_CMD="python3 $MEGATRON_LM_DIR/pretrain_spp_gpt.py \
    ${TRANSFORMER_ENGINE_ARGS[@]} \
    ${NETWORK_SIZE_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} \
    ${CHECKPOINTING_ARGS[@]} \
    ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${TOKENIZER_ARGS[@]} \
    $DATA_ARGS"

export HF_TOKEN=${HF_TOKEN:-}
# W&B is optional. Export WANDB_API_KEY in your shell to enable logging;
# leaving it unset disables W&B entirely (see the branch below).
export WANDB_API_KEY=${WANDB_API_KEY:-}
export TRANSFORMERS_NO_SLOW_TOKENIZER=1

# Hard short-circuit for smoke runs. Set OVERRIDE_DISABLE_WANDB=1 to skip
# the wandb.init path entirely (workaround for protobuf MergeFrom recursion
# bug seen in the NGC container during _make_record).
if case "${OVERRIDE_DISABLE_WANDB:-0}" in 1|true|yes|on) true ;; *) false ;; esac; then
  unset WANDB_API_KEY
fi

if [ -n "$WANDB_API_KEY" ]; then
  export WANDB_RUN_ID=${WANDB_RUN_ID:-${OVERRIDE_WANDB_RUN_ID:-$EXP_NAME}}
  # `allow` so SLURM auto-requeue can re-init the same run id without W&B
  # rejecting it. `never` (the old default) breaks the requeue chain on any
  # early failure that registers the run server-side before a checkpoint lands.
  export WANDB_RESUME=${WANDB_RESUME:-allow}
  export WANDB_MODE=${WANDB_MODE:-online}
  export WANDB_NAME=${WANDB_NAME:-$EXP_NAME}
  echo "[$(date)] WANDB API key detected. Enabling WANDB logging."
  echo "[$(date)] WANDB run id: $WANDB_RUN_ID (resume=$WANDB_RESUME)"
  if [ -d "$LOGGING_DIR/wandb/latest-run" ]; then
    echo "[$(date)] Syncing WANDB from previous run"
    wandb sync "$LOGGING_DIR/wandb/latest-run"
  fi
  TRAINING_CMD="$TRAINING_CMD \
    --wandb-save-dir $LOGGING_DIR \
    --wandb-project $WANDB_PROJECT_NAME \
    --wandb-exp-name $EXP_NAME"
  if [ -n "$WANDB_ENTITY_NAME" ]; then
    TRAINING_CMD="$TRAINING_CMD --wandb-entity $WANDB_ENTITY_NAME"
  fi
else
  export WANDB_MODE=disabled
  echo "[$(date)] No WANDB API key found. WANDB logging disabled."
fi

# NCCL Debug
if [ "$LOG_NCCL" = true ]; then
  CMD_PREFIX="NCCL_DEBUG=INFO NCCL_DEBUG_FILE=$DEBUG_DIR/nccl-info-hostname-\$SLURMD_NODENAME-local-rank-\$SLURM_LOCALID-procid-\$SLURM_PROCID.txt $CMD_PREFIX"
fi

# NSYS profiler
if [ "$NSYS_PROFILER" = true ]; then
  NSYS_LAUNCHER="nsys profile -s none --trace='nvtx,cudnn,cublas,cuda' --output=$DEBUG_DIR/nsys-trace-hostname-\$SLURMD_NODENAME-procid-\$SLURM_PROCID.nsys-rep --force-overwrite true --capture-range=cudaProfilerApi --capture-range-end=stop"
  TRAINING_CMD="$NSYS_LAUNCHER $TRAINING_CMD --profile"
fi

# Save sbatch script
cp "$SELF_SCRIPT_PATH" "$DEBUG_DIR"

# Clean triggers
rm -f "$TRIGGER_DIR/save"
rm -f "$TRIGGER_DIR/exit"

# Checkpoint Compute Environment
echo -e "$(date)" >"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\nCMD: $CMD_PREFIX $TRAINING_CMD" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\nSlurm file: $SELF_SCRIPT_PATH\n" >>"$COMPUTE_ENVIRONMENT_DIR"
cat "$SELF_SCRIPT_PATH" >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\nLAUNCH_MODE: ${LAUNCH_MODE:-none}  CONTAINER_EXEC: ${CONTAINER_EXEC:-<none>}" >>"$COMPUTE_ENVIRONMENT_DIR"
if [ -n "${PYXIS_ENV_FILE:-}" ] && [ -f "$PYXIS_ENV_FILE" ]; then
  echo -e "\nTOML file: $PYXIS_ENV_FILE\n" >>"$COMPUTE_ENVIRONMENT_DIR"
  cat "$PYXIS_ENV_FILE" >>"$COMPUTE_ENVIRONMENT_DIR"
fi
echo -e "" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\nNODES: $(scontrol show hostnames "$SLURM_JOB_NODELIST")" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\nMegatron path: $MEGATRON_LM_DIR ($(git -C "$MEGATRON_LM_DIR" rev-parse --verify HEAD))" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\n$(pip list)" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\n$(nvidia-smi)" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"
echo -e "\nEnvironment Variables:\n\n$(printenv)" >>"$COMPUTE_ENVIRONMENT_DIR"
printf '=%.0s' {1..100} >>"$COMPUTE_ENVIRONMENT_DIR"

# Shared persistent compilation cache
# Two steps on purpose: $() strips basename's trailing newline first, then printf
# feeds tr without adding one back. Piping basename straight into tr would turn
# that newline into a stray '_' that $() can no longer strip.
CONTAINER_VERSION=$(basename "${PYXIS_ENV_FILE:-${CONTAINER_EXEC:-default}}" .toml)
CONTAINER_VERSION=$(printf '%s' "$CONTAINER_VERSION" | tr -c 'A-Za-z0-9_.-' '_')
SHARED_CACHE_ROOT=${OVERRIDE_CACHE_ROOT:-$COMPILE_CACHE_ROOT/$CONTAINER_VERSION}
export TRITON_CACHE_DIR=${OVERRIDE_TRITON_CACHE_DIR:-$SHARED_CACHE_ROOT/triton}
export TORCHINDUCTOR_CACHE_DIR=${OVERRIDE_INDUCTOR_CACHE_DIR:-$SHARED_CACHE_ROOT/inductor}
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [ "$DRY_RUN" = true ]; then
  echo "[$(date)] DRY_RUN=true, not launching srun."
  echo "[$(date)] LAUNCH_MODE=${LAUNCH_MODE:-none}"
  echo "[$(date)] Command preview: $SPP_EXEC_PREFIX $CMD_PREFIX $TRAINING_CMD"
  exit 0
fi

if [ "$AUTO_JOB_REQUEUE" = true ]; then
  # Propagate the current job's node count so 30-node (or other-than-default)
  # submissions chain correctly via the singleton dependency.
  echo "[$(date)] $(sbatch --chdir="$REPO_DIR" \
    --account="$SLURM_ACCOUNT" \
    ${SLURM_PARTITION:+--partition="$SLURM_PARTITION"} \
    --output="$SLURM_LOG_DIR/%x-%j.out" \
    --error="$SLURM_LOG_DIR/%x-%j.err" \
    --dependency=singleton --nodes="$SLURM_NNODES" --job-name="$EXP_NAME" "$SELF_SCRIPT_PATH")"
fi

TRAINING_EXIT_CODE=0
srun --cpus-per-task "$SLURM_CPUS_PER_TASK" \
  --distribution=block:block \
  ${SPP_SRUN_MPI_ARGS[@]+"${SPP_SRUN_MPI_ARGS[@]}"} \
  ${SPP_SRUN_NET_ARGS[@]+"${SPP_SRUN_NET_ARGS[@]}"} \
  ${SPP_SRUN_ENV_ARGS[@]+"${SPP_SRUN_ENV_ARGS[@]}"} \
  -lu bash -c "RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID $SPP_EXEC_PREFIX $CMD_PREFIX $TRAINING_CMD" || TRAINING_EXIT_CODE=$?

echo "END TIME: $(date)"

if [ "$TRAINING_EXIT_CODE" -ne 0 ]; then
  echo "[$(date)] Training failed with exit code $TRAINING_EXIT_CODE; skipping HF postprocess."
  exit "$TRAINING_EXIT_CODE"
fi

if [ "$EXTEND_MODEL_VOCAB" = "1" ]; then
  echo "[$(date)] One-shot vocab extension complete; skipping HF postprocess."
  exit 0
fi

# Convert the final Megatron checkpoint to HuggingFace format.
# MODEL_KIND=spp converts with the extended SPP tokenizer (vocab 49280 padded).
PRETRAIN_MODEL_KIND=spp \
SPP_TOKENIZER_PATH="$SPP_TOKENIZER_PATH" \
EXP_NAME="$EXP_NAME" \
CKPT_DIR="$CKPT_DIR" \
TRAINING_STEPS="$TRAINING_STEPS" \
PYXIS_ENV_FILE="$PYXIS_ENV_FILE" \
MEGATRON_LM_DIR="$MEGATRON_LM_DIR" \
LOGGING_DIR="$LOGGING_DIR" \
POSTPROCESS_CANCEL_FILTER_NAME="$EXP_NAME" \
OVERRIDE_HF_OUTPUT_DIR="$HF_OUTPUT_ROOT/pretraining/3b/$EXP_NAME" \
OVERRIDE_INTERMEDIATE_TORCH_DIR="$SPP_SCRATCH/megatron_torch/$EXP_NAME" \
OVERRIDE_MODEL_SIZE_STR="3B" \
bash "$REPO_DIR/pretraining/postprocess_to_hf.sh"

if [ -f "$TRIGGER_DIR/exit" ]; then
  echo "[$(date)] Detected exit trigger in $TRIGGER_DIR/exit, cancelling pending jobs for $EXP_NAME"
  rm -rf "$TRIGGER_DIR/exit"
  PENDING_SIBLINGS=$(squeue -h -u "$USER" -n "$EXP_NAME" -t PD -o "%i")
  if [ -n "$PENDING_SIBLINGS" ]; then
    scancel $PENDING_SIBLINGS
  fi
fi
