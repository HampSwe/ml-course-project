"""Pinned Trainer settings for the full-parameter Apertus 8B feasibility run."""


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
