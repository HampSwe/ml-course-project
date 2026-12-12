"""Seal complete Trainer checkpoints and retain a rolling resume window."""

import hashlib
import json
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from transformers import TrainerCallback

RECEIPT = "checkpoint.json"
STATE_FILES = {"optimizer.pt", "scheduler.pt", "rng_state.pth"}


def _file_record(path):
    with path.open("rb") as handle:
        return {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
        }


def _write_receipt(path, receipt):
    with tempfile.NamedTemporaryFile(
        dir=path, mode="w", encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(receipt, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path / RECEIPT)
        finally:
            temporary.unlink(missing_ok=True)


def read_checkpoint(path, identity=None):
    """Verify a full optimizer-boundary checkpoint before resuming it."""
    path = Path(path)
    receipt = json.loads((path / RECEIPT).read_text())
    if (
        receipt.get("version") != 1
        or receipt.get("resume") is not True
        or path.name != f"checkpoint-{receipt.get('step')}"
    ):
        raise ValueError(f"Expected a sealed full checkpoint: {path}")
    if identity is not None and receipt["identity"] != identity:
        raise ValueError(f"Checkpoint inputs or training settings changed: {path}")
    files = receipt["files"]
    required = STATE_FILES | {"trainer_state.json", "config.json"}
    if not required.issubset(files) or not any(
        name.endswith(".safetensors") for name in files
    ):
        raise ValueError(f"Incomplete state in checkpoint receipt: {path}")
    for name, expected in files.items():
        if (
            not name
            or Path(name).name != name
            or not (path / name).is_file()
            or (path / name).is_symlink()
            or _file_record(path / name) != expected
        ):
            raise ValueError(f"Checkpoint checksum or file mismatch: {path / name}")
    if (
        json.loads((path / "trainer_state.json").read_text())["global_step"]
        != receipt["step"]
    ):
        raise ValueError(f"Trainer step does not match checkpoint receipt: {path}")
    return receipt


def _snapshots(directory):
    return sorted(
        (
            path
            for path in Path(directory).glob("checkpoint-*")
            if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
        ),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
        reverse=True,
    )


def latest_checkpoint(directory):
    """Find the last verified full state, ignoring partial saves and weight exports."""
    for path in _snapshots(directory):
        try:
            metadata = json.loads((path / RECEIPT).read_text())
        except FileNotFoundError:
            # Trainer writes into its checkpoint directory before on_save seals it.
            continue
        if metadata.get("resume") is True:
            # Fail visibly on a corrupt published save. Reusing an earlier one
            # in-place could overwrite weights that already have dev results.
            read_checkpoint(path)
            return path
    return None


def evaluate_checkpoint(evaluate, path, step, model=None):
    """Isolate dev evaluation RNG draws from the training/resume trajectory."""
    import numpy as np
    import torch

    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    training = model.training if model is not None else None
    try:
        return evaluate(path, step)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        if model is not None:
            model.train(training)


class Checkpoints(TrainerCallback):
    """Save full state first and run milestone evaluation against saved weights."""

    def __init__(
        self,
        identity: dict,
        milestones: Sequence[int],
        save_steps: int = 0,
        state: Callable | None = None,
        evaluate: Callable | None = None,
    ):
        self.identity = identity
        self.milestones = set(milestones)
        self.save_steps = save_steps
        self.state = state
        self.evaluate = evaluate
        self.save_started = None

    def on_train_begin(self, args, state, control, **kwargs):
        if args.world_size != 1 or args.save_only_model or args.save_total_limit:
            raise ValueError(
                "Full checkpoint callback requires one rank and no Trainer retention"
            )
        if self.save_steps < 0 or any(
            step < 1 or step > state.max_steps for step in self.milestones
        ):
            raise ValueError("Checkpoint steps must be within the training schedule")
        return control

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step in self.milestones or (self.save_steps and step % self.save_steps == 0):
            if (Path(args.output_dir) / f"checkpoint-{step}" / RECEIPT).exists():
                raise ValueError(
                    f"Refusing to overwrite a sealed checkpoint at update {step}"
                )
            self.save_started = time.monotonic()
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        directory = Path(args.output_dir)
        path = directory / f"checkpoint-{step}"
        if (path / RECEIPT).exists():
            raise ValueError(f"A checkpoint receipt already exists: {path}")
        receipt = {
            "version": 1,
            "step": step,
            "resume": True,
            "identity": self.identity,
            "state": self.state() if self.state is not None else None,
            "files": {
                p.name: _file_record(p)
                for p in sorted(path.iterdir())
                if p.is_file() and not p.is_symlink()
            },
        }
        required = STATE_FILES | {"trainer_state.json", "config.json"}
        if not required.issubset(receipt["files"]) or not any(
            name.endswith(".safetensors") for name in receipt["files"]
        ):
            raise ValueError(f"Trainer did not save the required full state: {path}")
        _write_receipt(path, receipt)
        self._prune(directory)
        elapsed = time.monotonic() - self.save_started if self.save_started else 0.0
        print(
            f"Saved full checkpoint at update {step} in {elapsed:.1f}s: {path}",
            flush=True,
        )
        if "wandb" in args.report_to:
            import wandb

            if wandb.run is not None:
                wandb.run.log(
                    {
                        "train/global_step": step,
                        "checkpoint/saved": step,
                        "checkpoint/save_seconds": elapsed,
                    }
                )
        if self.evaluate is not None and step in self.milestones:
            evaluate_checkpoint(self.evaluate, path, step, kwargs.get("model"))
        return control

    def _prune(self, directory):
        retained = 0
        for path in _snapshots(directory):
            if not (path / RECEIPT).is_file():
                continue
            receipt = json.loads((path / RECEIPT).read_text())
            if (
                receipt.get("resume") is not True
                or receipt["identity"] != self.identity
            ):
                continue
            retained += 1
            if retained <= 2:
                continue
            if receipt["step"] not in self.milestones:
                shutil.rmtree(path)
                continue
            # Retain weights and provenance. A reader will never select a partly
            # pruned directory as resumable, even if pruning is interrupted.
            receipt["resume"] = False
            for name in STATE_FILES:
                receipt["files"].pop(name, None)
            _write_receipt(path, receipt)
            for name in STATE_FILES:
                (path / name).unlink(missing_ok=True)
