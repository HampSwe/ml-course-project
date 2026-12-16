"""Save epoch weights with the unchanged upstream SFT objective and optimizer."""

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from transformers import TrainerCallback


class EpochCheckpoints(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        from scripts.kuma_matched_records import save_checkpoint_digest

        epoch = round(state.epoch)
        if abs(state.epoch - epoch) > 1e-6:
            raise ValueError("Expected an epoch-boundary checkpoint")
        root = Path(args.output_dir)
        checkpoint = root / f"checkpoint-{state.global_step}"
        save_checkpoint_digest(checkpoint)
        path = root / "epoch-checkpoints.json"
        record = (
            json.loads(path.read_text())
            if path.exists()
            else {
                "epochs_planned": args.num_train_epochs,
                "save_only_model": True,
                "checkpoints": [],
            }
        )
        if any(row["epoch"] == epoch for row in record["checkpoints"]):
            raise ValueError("An epoch checkpoint was already recorded")
        record["checkpoints"].append(
            {
                "epoch": epoch,
                "global_step": state.global_step,
                "directory": str(checkpoint),
                "weights_sha256": (checkpoint / "model.sha256").read_text(),
                "saved_utc": datetime.now(UTC).isoformat(),
            }
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(path)
        print(
            f"Saved epoch={epoch} step={state.global_step} checkpoint={checkpoint}",
            flush=True,
        )
        return control


def configure(module):
    original_arguments = module.TrainingArguments
    original_trainer = module.Trainer
    original_spp_trainer = module.SPPAwareTrainer

    def epoch_arguments(*args, **kwargs):
        kwargs.update(
            save_strategy="epoch", save_only_model=True, save_total_limit=None
        )
        return original_arguments(*args, **kwargs)

    def with_callback(base):
        class EpochTrainer(base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(EpochCheckpoints())

        return EpochTrainer

    module.TrainingArguments = epoch_arguments
    module.Trainer = with_callback(original_trainer)
    module.SPPAwareTrainer = with_callback(original_spp_trainer)


def main():
    upstream = sys.argv.pop(1)
    spec = importlib.util.spec_from_file_location("spp_upstream_epoch_sft", upstream)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    configure(module)
    module.main()


if __name__ == "__main__":
    main()
