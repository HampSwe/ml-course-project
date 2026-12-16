"""Apply project FSDP settings to the intact upstream SFT implementation."""

import importlib.util
import sys

from spp_mvp.fsdp import fsdp_options, synchronized_trainer_class


def main():
    upstream = sys.argv.pop(1)
    spec = importlib.util.spec_from_file_location("spp_upstream_sft", upstream)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    original = module.TrainingArguments

    def sharded_arguments(*args, **kwargs):
        kwargs.update(fsdp_options())
        kwargs["gradient_checkpointing"] = False
        return original(*args, **kwargs)

    module.TrainingArguments = sharded_arguments
    module.Trainer = synchronized_trainer_class(module.Trainer)
    module.SPPAwareTrainer = synchronized_trainer_class(module.SPPAwareTrainer)
    module.main()


if __name__ == "__main__":
    main()
