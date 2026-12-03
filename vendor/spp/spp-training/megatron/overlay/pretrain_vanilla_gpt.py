"""GPT pretraining with sequential 3-stream interleaved dataset.

Drop-in replacement for pretrain_gpt.py for the SPP setup.
Reads compact, annotated, and canary streams sequentially from the start of each
pre-shuffled dataset (no Megatron re-shuffle on top).

Dataset paths and weights come from --data-path in the same format:
    --data-path <w1> <prefix1> <w2> <prefix2> <w3> <prefix3>

All other flags (model size, optimizer, checkpointing, W&B, …) are unchanged.
"""

import os
import sys
from functools import partial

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
        "spp-release checkout so the interleaved dataloader can be imported. "
        "It is exported for you by env/config.sh — source that first, or "
        "launch via one of the scripts in pretraining/runs/."
    )
sys.path.insert(0, os.path.join(_RELEASE_ROOT, "pretraining", "dataloaders"))

from interleaved_dataloader import InterleavedDataset  # noqa: E402

# ---------------------------------------------------------------------------
# Megatron imports
# ---------------------------------------------------------------------------
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.enums import ModelType
from megatron.core.tokenizers.text.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, inprocess_restart, pretrain, print_rank_0

# ---------------------------------------------------------------------------
# Local pretrain_gpt pieces (forward_step, model / gpt builder, W&B, …)
# ---------------------------------------------------------------------------
from gpt_builders import gpt_builder      # Megatron-LM/gpt_builders.py
from model_provider import model_provider  # Megatron-LM/model_provider.py
import pretrain_gpt                        # for forward_step

try:
    from megatron.post_training.arguments import add_modelopt_args
    has_nvidia_modelopt = True
except ImportError:
    add_modelopt_args = None
    has_nvidia_modelopt = False


# ---------------------------------------------------------------------------
# Dataset provider
# ---------------------------------------------------------------------------

def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build InterleavedDataset for training.  No validation/test datasets."""
    args = get_args()
    tokenizer = build_tokenizer(args)
    n_train = train_val_test_num_samples[0]
    mask_bad_annotated = os.environ.get("MASK_BAD_ANNOTATED", "false").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    annotated_sidecar_path = os.environ.get("ANNOTATED_SIDECAR_PATH")

    blend = get_blend_from_list(args.data_path)
    paths, weights = blend
    if len(paths) != 3:
        raise ValueError(
            f"pretrain_vanilla_gpt requires exactly 3 dataset prefixes in --data-path, "
            f"got {len(paths)}: {paths}"
        )
    compact_prefix, annotated_prefix, canary_prefix = paths
    compact_w, annotated_w, canary_w = weights

    print_rank_0(f"> InterleavedDataset: {n_train:,} samples, eod_token_id={tokenizer.eod}")
    print_rank_0(f"  compact   weight={compact_w:.6f}  {compact_prefix}")
    print_rank_0(f"  annotated weight={annotated_w:.6f}  {annotated_prefix}")
    print_rank_0(f"  canary    weight={canary_w:.6f}  {canary_prefix}")
    if mask_bad_annotated:
        print_rank_0(
            f"  annotated is_bad masking enabled  {annotated_sidecar_path}"
        )

    train_ds = InterleavedDataset(
        compact_prefix=compact_prefix,
        annotated_prefix=annotated_prefix,
        canary_prefix=canary_prefix,
        num_samples=n_train,
        eod_token_id=tokenizer.eod,
        compact_weight=compact_w,
        annotated_weight=annotated_w,
        canary_weight=canary_w,
        seq_length=args.seq_length,
        annotated_sidecar_path=annotated_sidecar_path,
        mask_bad_annotated=mask_bad_annotated,
    )
    # eval-iters is 0 in our setup, so valid/test datasets are not needed.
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
        pretrain_gpt.forward_step,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        store=store,
    )
