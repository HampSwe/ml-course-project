"""Save epoch weights with the unchanged upstream SFT objective and optimizer."""

import importlib.util
import json
import os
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
        weights = (checkpoint / "model.sha256").read_text()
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
                "weights_sha256": weights,
                "saved_utc": datetime.now(UTC).isoformat(),
            }
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(path)
        if repo := os.getenv("SPP_ARCHIVE_REPO"):
            from scripts.retention_archive import archive

            archive(checkpoint, weights.split()[0], repo)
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

            def save_model(self, output_dir=None, _internal_call=False):
                if not os.getenv("SPP_ARCHIVE_REPO"):
                    return super().save_model(output_dir, _internal_call=_internal_call)
                from scripts.retention_archive import receipt_path, save_epoch

                if _internal_call:
                    save_epoch(Path(output_dir), super().save_model)
                else:
                    # DLAB exports the same weights again after the final epoch.
                    last = (
                        Path(self.args.output_dir)
                        / f"checkpoint-{self.state.global_step}"
                    )
                    sha = (last / "model.sha256").read_text().split()[0]
                    if not receipt_path(last, sha).is_file():
                        raise RuntimeError(f"Missing final archive receipt at {last}")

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
