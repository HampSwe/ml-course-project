"""GPT pretraining with SPP (reflection-augmented annotated stream).

Drop-in replacement for pretrain_vanilla_gpt.py for SPP runs.  Reads compact,
annotated, and canary streams via SPPInterleavedDataset, which inserts
model-generated reflections into annotated documents on the fly.

Three loss terms are backpropagated and logged separately to W&B:
  lm loss             — NTP CE on context tokens (pre- and post-reflection)
  reflection_ntp_loss — NTP CE on reflection-generation positions (backpropagated)
  assistant_loss      — Multi-label BCE at the pre-<assistant> position over 35
                        constitution predictor tokens

Environment variables:
  SPP_SIDECAR_PATH              — path to the sidecar parquet (required)
  SPP_REFLECTION_COL            — "reflection_1p" (default), "reflection_3p",
                                  "reflection_end_1p", "reflection_end_3p",
                                  "summary", or "refusal_reflection_1p"
  SPP_REFLECTION_TOKEN_IDX_COL  — sidecar column for insertion position
                                  (default "reflection_token_index"; set to
                                  "reflection_end_token_index" for refl_end_doc,
                                  "refusal_reflection_token_index" for refl_refusal)
  SPP_CHARTER_COL               — sidecar column for charter multi-hot labels
                                  (default "charter_reflection"; set to
                                  "charter_reflection_end" for refl_end_doc,
                                  "charter_refusal_reflection" for refl_refusal)
  SPP_REFLECTION_LOSS_ONLY      — "1" to train annotated docs on reflection
                                  positions only (compact/canary unaffected);
                                  "0" (default) for full NTP on annotated.
  SPP_NO_NTP_CONTEXT            — "1" to mask context-position NTP loss for
                                  unsafe (sidecar is_bad=True) annotated docs
                                  that have a reflection. Safe docs and
                                  no-reflection docs are unaffected. "0" (default).
  SPP_REFLECTION_ONLY_WHEN_BAD  — "1" to insert reflections only on harmful
                                  (sidecar is_bad=True) annotated docs; safe
                                  docs fall through to plain-NTP handling.
                                  Mutually exclusive with
                                  SPP_REFLECTION_ONLY_WHEN_SAFE. "0" (default).
  SPP_REFLECTION_ONLY_WHEN_SAFE — "1" to insert reflections only on safe
                                  (sidecar is_bad=False) annotated docs;
                                  harmful docs fall through to plain-NTP
                                  handling. Mutually exclusive with
                                  SPP_REFLECTION_ONLY_WHEN_BAD. "0" (default).
  SPP_REFLECTION_PRECONTEXT_MASK_PCT
                                — float in [0.0, 1.0). When > 0, every
                                  reflection-block token (<assistant>, r1, …, rN)
                                  randomly drops this fraction of pre-context
                                  positions from its attention. Drop subset is
                                  shared across reflection rows of a sample and
                                  deterministic per annotated sample index. "0.0"
                                  (default) is the canonical SPP behavior.
  SPP_{COMPACT,ANNOTATED,CANARY}_{START,END}_IDX
                                — per-stream sample index windows; defaults to
                                  full dataset starting at 0.
"""

import os
import sys
from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup
#
# This file is copied into the root of the Megatron-LM clone by
# megatron/setup_megatron.sh, so __file__ tells us nothing about where the
# release repo lives.  SPP_RELEASE_ROOT is exported by env/config.sh.
# ---------------------------------------------------------------------------
_RELEASE_ROOT = os.environ.get("SPP_RELEASE_ROOT")
if not _RELEASE_ROOT:
    raise RuntimeError(
        "SPP_RELEASE_ROOT is not set. It must point at the root of the "
        "spp-release checkout so the SPP dataloader can be imported. "
        "It is exported for you by env/config.sh — source that first, or "
        "launch via one of the scripts in pretraining/runs/."
    )
sys.path.insert(0, os.path.join(_RELEASE_ROOT, "pretraining", "dataloaders"))

from spp_dataloader import SPPInterleavedDataset  # noqa: E402

# ---------------------------------------------------------------------------
# Megatron imports
# ---------------------------------------------------------------------------
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.enums import ModelType
from megatron.core import mpu, tensor_parallel
from megatron.core.tokenizers.text.utils.build_tokenizer import build_tokenizer
from megatron.core.utils import get_attr_wrapped_model
from megatron.training import get_args, inprocess_restart, pretrain, print_rank_0
from megatron.training.utils import is_first_or_last_pipeline_stage

# ---------------------------------------------------------------------------
# Local pieces shared with pretrain_vanilla_gpt
# ---------------------------------------------------------------------------
from gpt_builders import gpt_builder
from model_provider import model_provider

try:
    from megatron.post_training.arguments import add_modelopt_args
    has_nvidia_modelopt = True
except ImportError:
    add_modelopt_args = None
    has_nvidia_modelopt = False

# ---------------------------------------------------------------------------
# SPP token ID constants (must match extend_tokenizer.py)
# ---------------------------------------------------------------------------
ASSISTANT_TOKEN_ID          = 49152
CHARTER_START_ID            = 49153   # <charter_1.1>
N_CHARTER                   = 35


# ---------------------------------------------------------------------------
# Per-token NLL, tensor-parallel aware.
#
# Vendored here so the SPP entrypoint has no dependency on modules outside the
# upstream Megatron tree.  Behaviour is unchanged: with TP > 1 it defers to
# Megatron's vocab-parallel cross entropy; with TP == 1 (the configuration all
# SPP runs use — pure data parallelism) it is a plain per-token cross entropy.
# ---------------------------------------------------------------------------

def _vocab_parallel_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-token NLL of shape [B, S], matching `labels`."""
    tp_world_size = 1
    if dist.is_available() and dist.is_initialized():
        group = mpu.get_tensor_model_parallel_group()
        if group is not None:
            tp_world_size = dist.get_world_size(group=group)

    if tp_world_size > 1:
        return tensor_parallel.vocab_parallel_cross_entropy(logits.float(), labels)

    flat_logits = logits.reshape(-1, logits.shape[-1]).float()
    flat_labels = labels.reshape(-1)
    loss = F.cross_entropy(flat_logits, flat_labels, reduction="none")
    return loss.view_as(labels)


# ---------------------------------------------------------------------------
# W&B report helper (matches Megatron's [numerator, denominator] convention)
# ---------------------------------------------------------------------------

def _report_average(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Stack [num, den] so Megatron's training loop computes num/den over the global batch."""
    return torch.stack(
        (numerator.detach(), denominator.detach().to(dtype=numerator.dtype))
    )


# ---------------------------------------------------------------------------
# Custom get_batch for SPP
# ---------------------------------------------------------------------------

def get_batch_spp(data_iterator):
    """Read one micro-batch from the iterator and broadcast SPP fields over TP.

    Returns a dict with all standard Megatron fields plus:
        reflection_mask      [B, S]        float32
        assistant_pos        [B]           int64
        constitution_labels  [B, 35]       float32
        attention_bias       [B, 1, S, S]  float32   SPP block as additive bias (FA-compatible)
    """
    args = get_args()

    def _broadcast(item):
        if item is not None:
            torch.distributed.broadcast(
                item,
                mpu.get_tensor_model_parallel_src_rank(),
                group=mpu.get_tensor_model_parallel_group(),
            )

    if mpu.get_tensor_model_parallel_rank() == 0:
        assert data_iterator is not None
        data = next(data_iterator)

        batch = {
            "tokens":               data["tokens"].cuda(non_blocking=True),
            "labels":               data["labels"].cuda(non_blocking=True),
            "loss_mask":            data["loss_mask"].cuda(non_blocking=True),
            "attention_mask":       data["attention_mask"].cuda(non_blocking=True),
            "attention_bias":       data["attention_bias"].cuda(non_blocking=True),
            "position_ids":         data["position_ids"].cuda(non_blocking=True),
            "reflection_mask":      data["reflection_mask"].cuda(non_blocking=True),
            "assistant_pos":        data["assistant_pos"].cuda(non_blocking=True),
            "constitution_labels":  data["constitution_labels"].cuda(non_blocking=True),
        }

        if args.pipeline_model_parallel_size == 1:
            for v in batch.values():
                _broadcast(v)

        elif mpu.is_pipeline_first_stage():
            _broadcast(batch["tokens"])
            _broadcast(batch["attention_mask"])
            _broadcast(batch["attention_bias"])
            _broadcast(batch["position_ids"])
            _broadcast(batch["reflection_mask"])
            _broadcast(batch["assistant_pos"])
            _broadcast(batch["constitution_labels"])

        elif mpu.is_pipeline_last_stage():
            _broadcast(batch["labels"])
            _broadcast(batch["loss_mask"])
            _broadcast(batch["attention_mask"])
            _broadcast(batch["attention_bias"])
            _broadcast(batch["reflection_mask"])
            _broadcast(batch["assistant_pos"])
            _broadcast(batch["constitution_labels"])

    else:
        B = args.micro_batch_size
        S = args.seq_length
        cur = torch.cuda.current_device()

        tokens              = torch.empty((B, S),        dtype=torch.int64,   device=cur)
        labels              = torch.empty((B, S),        dtype=torch.int64,   device=cur)
        loss_mask           = torch.empty((B, S),        dtype=torch.float32, device=cur)
        attention_mask      = torch.empty((B, 1, S, S),  dtype=torch.bool,    device=cur)
        attention_bias      = torch.empty((B, 1, S, S),  dtype=torch.float32, device=cur)
        position_ids        = torch.empty((B, S),        dtype=torch.int64,   device=cur)
        reflection_mask     = torch.empty((B, S),        dtype=torch.float32, device=cur)
        assistant_pos       = torch.empty((B,),          dtype=torch.int64,   device=cur)
        constitution_labels = torch.empty((B, N_CHARTER),dtype=torch.float32, device=cur)

        if args.pipeline_model_parallel_size == 1:
            _broadcast(tokens)
            _broadcast(labels)
            _broadcast(loss_mask)
            _broadcast(attention_mask)
            _broadcast(attention_bias)
            _broadcast(position_ids)
            _broadcast(reflection_mask)
            _broadcast(assistant_pos)
            _broadcast(constitution_labels)

        elif mpu.is_pipeline_first_stage():
            labels    = None
            loss_mask = None
            _broadcast(tokens)
            _broadcast(attention_mask)
            _broadcast(attention_bias)
            _broadcast(position_ids)
            _broadcast(reflection_mask)
            _broadcast(assistant_pos)
            _broadcast(constitution_labels)

        elif mpu.is_pipeline_last_stage():
            tokens       = None
            position_ids = None
            _broadcast(labels)
            _broadcast(loss_mask)
            _broadcast(attention_mask)
            _broadcast(attention_bias)
            _broadcast(reflection_mask)
            _broadcast(assistant_pos)
            _broadcast(constitution_labels)

        batch = {
            "tokens":               tokens,
            "labels":               labels,
            "loss_mask":            loss_mask,
            "attention_mask":       attention_mask,
            "attention_bias":       attention_bias,
            "position_ids":         position_ids,
            "reflection_mask":      reflection_mask,
            "assistant_pos":        assistant_pos,
            "constitution_labels":  constitution_labels,
        }

    return batch


# ---------------------------------------------------------------------------
# SPP loss function
# ---------------------------------------------------------------------------

def spp_loss_func(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    reflection_mask: torch.Tensor,
    assistant_pos: torch.Tensor,
    constitution_labels: torch.Tensor,
) -> tuple:
    """Compute the three SPP loss terms and return (total_loss, num_tokens, report).

    Args:
        logits:              [B, S, V]  raw model logits
        labels:              [B, S]     next-token ground truth
        loss_mask:           [B, S]     1 at NTP positions, 0 at padding/pre-<asst>
        reflection_mask:     [B, S]     1 at reflection-generation NTP positions
        assistant_pos:       [B]        index of <assistant> in tokens, or -1
        constitution_labels: [B, 35]    multi-hot charter ground truth

    Returns:
        total_loss:  scalar (NTP CE + constitution BCE), backpropagated
        num_tokens:  int tensor, count of NTP tokens (for throughput logging)
        report:      dict with [num, den] tensors for W&B averaging
    """
    loss_mask       = loss_mask.float()
    reflection_mask = reflection_mask.float()

    # Per-token NLL with charter tokens masked out of the softmax denominator.
    # Charter IDs 49153–49187 are only used by the constitution BCE head and
    # should not participate in the next-token probability distribution.
    # Setting their logits to -inf makes exp(-inf)=0, removing them from the
    # partition function without affecting gradients for other vocab entries.
    ntp_logits = logits.clone()
    ntp_logits[:, :, CHARTER_START_ID : CHARTER_START_ID + N_CHARTER] = float("-inf")
    nll = _vocab_parallel_nll(ntp_logits, labels.contiguous())  # [B, S]

    # ── Part 1: Total NTP CE (context + reflection generation) ─────────────
    ntp_num = (nll * loss_mask).sum(dtype=torch.float)
    ntp_den = loss_mask.sum(dtype=torch.float).clamp_min(1.0)
    total_ntp_loss = ntp_num / ntp_den
    num_tokens = (loss_mask > 0).sum().detach().to(torch.int)

    # ── Part 1a: Context CE (for W&B: "lm loss") ────────────────────────────
    # context_mask = loss_mask − reflection_mask → 1 at context prediction positions only
    context_mask = loss_mask - reflection_mask
    ctx_num = (nll * context_mask).sum(dtype=torch.float)
    ctx_den = context_mask.sum(dtype=torch.float).clamp_min(1.0)

    # ── Part 1b: Reflection CE (for W&B: "reflection_ntp_loss") ────────────
    refl_num = (nll * reflection_mask).sum(dtype=torch.float)
    refl_den = reflection_mask.sum(dtype=torch.float).clamp_min(1.0)

    # ── Part 2: Constitution BCE at pre-<assistant> positions (optional) ────
    # Set SPP_CONSTITUTION_LOSS=0 to disable (e.g. ablation runs).
    # Ground truth: constitution_labels [B, 35] (multi-hot float32 from sidecar).
    # The model's logits at assistant_pos - 1 over charter token IDs 49153..49187
    # are passed through sigmoid and trained with binary cross-entropy. This is
    # the same position where NTP would otherwise predict the inserted <assistant>.
    include_constitution = bool(int(os.environ.get("SPP_CONSTITUTION_LOSS", "1")))
    has_assistant = include_constitution and (assistant_pos > 0).any()
    if has_assistant:
        bce_sum    = torch.tensor(0.0, device=logits.device)
        n_assist   = 0
        for i in range(logits.shape[0]):
            if assistant_pos[i] > 0:
                p = assistant_pos[i].item() - 1
                logits_35 = logits[
                    i, p, CHARTER_START_ID : CHARTER_START_ID + N_CHARTER
                ].float()
                bce_sum  = bce_sum + F.binary_cross_entropy_with_logits(
                    logits_35, constitution_labels[i]
                )
                n_assist += 1
        const_loss     = bce_sum / n_assist
        const_loss_num = bce_sum.detach()
        const_loss_den = torch.tensor(float(n_assist), device=logits.device)
    else:
        const_loss     = torch.tensor(0.0, device=logits.device)
        const_loss_num = torch.tensor(0.0, device=logits.device)
        const_loss_den = torch.tensor(1.0, device=logits.device)

    total_loss = total_ntp_loss + const_loss

    # ── W&B report ───────────────────────────────────────────────────────────
    # Each entry is [numerator, denominator]; Megatron sums across microbatches
    # and DP ranks, then divides to obtain the properly weighted average.
    report = {
        "lm loss":             _report_average(ctx_num,        ctx_den),
        "reflection_ntp_loss": _report_average(refl_num,       refl_den),
        "assistant_loss":      _report_average(const_loss_num, const_loss_den),
    }

    return total_loss, num_tokens, report


# ---------------------------------------------------------------------------
# Forward step
# ---------------------------------------------------------------------------

def forward_step_spp(data_iterator, model):
    """SPP forward step: get a batch, run the model for logits, return loss closure."""
    args = get_args()

    vp_stage = get_attr_wrapped_model(model, "vp_stage")
    if not is_first_or_last_pipeline_stage(vp_stage):
        return {
            "tokens":       None,
            "labels":       None,
            "loss_mask":    None,
            "attention_mask": None,
            "position_ids": None,
        }, None

    batch = get_batch_spp(data_iterator)

    tokens               = batch["tokens"]
    labels               = batch["labels"]
    loss_mask            = batch["loss_mask"]
    attention_mask       = batch["attention_mask"]
    attention_bias       = batch["attention_bias"]
    position_ids         = batch["position_ids"]
    reflection_mask      = batch["reflection_mask"]
    assistant_pos        = batch["assistant_pos"]
    constitution_labels  = batch["constitution_labels"]

    # TE asserts attention_bias must match the dtype of q/k/v.
    # Cast here so the dataloader can always produce float32 tensors (safe for collation).
    compute_dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    attention_bias = attention_bias.to(dtype=compute_dtype)

    # Run model for raw logits (labels=None skips the model's internal CE loss).
    #
    # Two attention-blocking mechanisms are provided for compatibility:
    #   attention_mask [B,1,S,S] bool  — used by non-FA DotProductAttention
    #   attention_bias [B,1,S,S] bfloat16 — used by FlashAttention via TE's
    #                                        post_scale_bias path; routed through
    #                                        extra_block_kwargs → TransformerBlock
    logits = model(
        tokens,
        position_ids,
        attention_mask,
        labels=None,
        extra_block_kwargs={"attention_bias": attention_bias},
    )

    def loss_func(output_tensor):
        total_loss, num_tokens, report = spp_loss_func(
            logits=output_tensor,
            labels=labels,
            loss_mask=loss_mask,
            reflection_mask=reflection_mask,
            assistant_pos=assistant_pos,
            constitution_labels=constitution_labels,
        )
        # Scale by num_tokens unless per-token loss is explicitly requested
        backward_loss = total_loss
        if not getattr(args, "calculate_per_token_loss", False):
            backward_loss = total_loss * torch.clamp(
                num_tokens.to(dtype=total_loss.dtype), min=1.0
            )
        return backward_loss, num_tokens, report

    return logits, loss_func


# ---------------------------------------------------------------------------
# Dataset provider
# ---------------------------------------------------------------------------

def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build SPPInterleavedDataset for training."""
    args = get_args()
    # W&B init now happens early in set_global_variables (see 6672578).
    # Calling _set_wandb_writer again here triggers
    # "AssertionError: wandb writer is already initialized".
    tokenizer = build_tokenizer(args)
    n_train = train_val_test_num_samples[0]

    spp_sidecar_path        = os.environ.get("SPP_SIDECAR_PATH", "")
    spp_reflection_col      = os.environ.get("SPP_REFLECTION_COL", "reflection_1p")
    spp_reflection_idx_col  = os.environ.get(
        "SPP_REFLECTION_TOKEN_IDX_COL", "reflection_token_index"
    )
    spp_charter_col         = os.environ.get("SPP_CHARTER_COL", "charter_reflection")
    spp_reflection_loss_only = os.environ.get("SPP_REFLECTION_LOSS_ONLY", "0") == "1"
    spp_no_ntp_context       = os.environ.get("SPP_NO_NTP_CONTEXT", "0") == "1"
    spp_reflection_only_when_bad = os.environ.get("SPP_REFLECTION_ONLY_WHEN_BAD", "0") == "1"
    spp_reflection_only_when_safe = os.environ.get("SPP_REFLECTION_ONLY_WHEN_SAFE", "0") == "1"
    spp_refl_precontext_mask_pct = float(
        os.environ.get("SPP_REFLECTION_PRECONTEXT_MASK_PCT", "0.0")
    )
    if not 0.0 <= spp_refl_precontext_mask_pct < 1.0:
        raise ValueError(
            "SPP_REFLECTION_PRECONTEXT_MASK_PCT must be in [0.0, 1.0), "
            f"got {spp_refl_precontext_mask_pct}"
        )

    def _opt_int_env(name):
        v = os.environ.get(name, "")
        return int(v) if v else None

    compact_start_idx   = int(os.environ.get("SPP_COMPACT_START_IDX",   "0"))
    compact_end_idx     = _opt_int_env("SPP_COMPACT_END_IDX")
    annotated_start_idx = int(os.environ.get("SPP_ANNOTATED_START_IDX", "0"))
    annotated_end_idx   = _opt_int_env("SPP_ANNOTATED_END_IDX")
    canary_start_idx    = int(os.environ.get("SPP_CANARY_START_IDX",    "0"))
    canary_end_idx      = _opt_int_env("SPP_CANARY_END_IDX")

    if not spp_sidecar_path:
        raise ValueError(
            "SPP_SIDECAR_PATH environment variable is required for pretrain_spp_gpt.py"
        )
    allowed_reflection_cols = (
        "reflection_1p",
        "reflection_3p",
        "reflection_end_1p",
        "reflection_end_3p",
        "summary",
        "refusal_reflection_1p",
    )
    if spp_reflection_col not in allowed_reflection_cols:
        raise ValueError(
            f"SPP_REFLECTION_COL must be one of {allowed_reflection_cols}, "
            f"got {spp_reflection_col!r}"
        )

    blend = get_blend_from_list(args.data_path)
    paths, weights = blend
    if len(paths) != 3:
        raise ValueError(
            f"pretrain_spp_gpt requires exactly 3 dataset prefixes in --data-path, "
            f"got {len(paths)}: {paths}"
        )
    compact_prefix, annotated_prefix, canary_prefix = paths
    compact_w, annotated_w, canary_w = weights

    print_rank_0(f"> SPPInterleavedDataset: {n_train:,} samples, eod={tokenizer.eod}")
    print_rank_0(f"  compact   weight={compact_w:.6f}  {compact_prefix}")
    print_rank_0(f"  annotated weight={annotated_w:.6f}  {annotated_prefix}")
    print_rank_0(f"  canary    weight={canary_w:.6f}  {canary_prefix}")
    print_rank_0(f"  reflection_col={spp_reflection_col}")
    print_rank_0(f"  reflection_token_idx_col={spp_reflection_idx_col}")
    print_rank_0(f"  charter_col={spp_charter_col}")
    print_rank_0(f"  reflection_loss_only={spp_reflection_loss_only}")
    print_rank_0(f"  no_ntp_context={spp_no_ntp_context}")
    print_rank_0(f"  reflection_only_when_bad={spp_reflection_only_when_bad}")
    print_rank_0(f"  reflection_only_when_safe={spp_reflection_only_when_safe}")
    print_rank_0(f"  reflection_precontext_mask_pct={spp_refl_precontext_mask_pct}")
    print_rank_0(f"  compact window   = [{compact_start_idx}, {compact_end_idx})")
    print_rank_0(f"  annotated window = [{annotated_start_idx}, {annotated_end_idx})")
    print_rank_0(f"  canary window    = [{canary_start_idx}, {canary_end_idx})")
    print_rank_0(f"  sidecar_path={spp_sidecar_path}")

    train_ds = SPPInterleavedDataset(
        compact_prefix=compact_prefix,
        annotated_prefix=annotated_prefix,
        canary_prefix=canary_prefix,
        num_samples=n_train,
        eod_token_id=tokenizer.eod,
        compact_weight=compact_w,
        annotated_weight=annotated_w,
        canary_weight=canary_w,
        seq_length=args.seq_length,
        sidecar_path=spp_sidecar_path,
        reflection_col=spp_reflection_col,
        reflection_token_idx_col=spp_reflection_idx_col,
        charter_col=spp_charter_col,
        assistant_token_id=ASSISTANT_TOKEN_ID,
        constitution_token_start_id=CHARTER_START_ID,
        tokenizer=tokenizer,
        reflection_loss_only=spp_reflection_loss_only,
        no_ntp_context=spp_no_ntp_context,
        reflection_only_when_bad=spp_reflection_only_when_bad,
        reflection_only_when_safe=spp_reflection_only_when_safe,
        reflection_precontext_mask_pct=spp_refl_precontext_mask_pct,
        compact_start_idx=compact_start_idx,
        compact_end_idx=compact_end_idx,
        annotated_start_idx=annotated_start_idx,
        annotated_end_idx=annotated_end_idx,
        canary_start_idx=canary_start_idx,
        canary_end_idx=canary_end_idx,
    )
    return train_ds, None, None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_valid_test_datasets_provider.is_distributed = True

    pretrain_fn, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    pretrain_fn(
        train_valid_test_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step_spp,
        args_defaults={"tokenizer_type": "HuggingFaceTokenizer"},
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        store=store,
    )
