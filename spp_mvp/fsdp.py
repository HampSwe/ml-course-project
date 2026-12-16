"""Pinned Trainer settings for the full-parameter Apertus 8B feasibility run."""

from contextlib import nullcontext


def fsdp_options():
    return {
        "fsdp": "full_shard auto_wrap",
        "fsdp_config": {
            "transformer_layer_cls_to_wrap": ["ApertusDecoderLayer"],
            "use_orig_params": True,
            "activation_checkpointing": True,
            "limit_all_gathers": True,
            "sync_module_states": True,
        },
    }


def synchronize_each_microbatch(trainer):
    """Keep FSDP gradients sharded while accumulating the effective batch.

    Transformers 4.57 calls accelerator.no_sync directly, bypassing Accelerate's
    sync_each_batch accumulation plugin. Its default no_sync retains full model
    gradients. This instance-level adapter avoids that extra memory while keeping
    the same optimizer-step count and loss normalization. CPU offload is not used.
    """
    if not trainer.is_fsdp_enabled:
        raise ValueError("The gradient-sync adapter requires an FSDP trainer")
    trainer.accelerator.no_sync = lambda model=None: nullcontext()
    trainer.spp_sync_each_microbatch = True


def synchronized_trainer_class(base):
    class SynchronizedFSDPTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            synchronize_each_microbatch(self)

    return SynchronizedFSDPTrainer
