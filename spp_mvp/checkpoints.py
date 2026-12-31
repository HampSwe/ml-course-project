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


def _state_files(identity):
    world = identity.get("world_size", 1)
    if type(world) is not int or world < 1:
        raise ValueError("Invalid checkpoint world size")
    rng = (
        {"rng_state.pth"}
        if world == 1
        else {f"rng_state_{r}.pth" for r in range(world)}
    )
    return {"optimizer.pt", "scheduler.pt"} | rng


def _check_state(path, receipt):
    identity, files = receipt["identity"], receipt["files"]
    required = _state_files(identity) | {"trainer_state.json", "config.json"}
    if not required.issubset(files) or not any(
        name.endswith(".safetensors") for name in files
    ):
        raise ValueError(f"Incomplete state in checkpoint receipt: {path}")
    world = identity.get("world_size", 1)
    if world > 1:
        ranks = (receipt.get("state") or {}).get("ranks", [])
        if len(ranks) != world or any(
            not isinstance(row, dict) or row.get("rank") != rank
            for rank, row in enumerate(ranks)
        ):
            raise ValueError(f"Missing or misordered rank exposure: {path}")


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
    _check_state(path, receipt)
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
        archive: Callable | None = None,
        transactional: bool = False,
    ):
        self.identity = identity
        self.milestones = set(milestones)
        self.save_steps = save_steps
        self.state = state
        self.evaluate = evaluate
        self.archive = archive
        self.transactional = transactional
        self.save_started = None
        self.recovery_interval = identity.get("recovery_interval_seconds")
        self.recovery_deadline = None
        if self.recovery_interval is not None:
            import torch.distributed as dist

            # Arm before baseline or resumed validation, which can take a
            # substantial part of an allocation. Only rank zero keeps time.
            if not dist.is_initialized() or dist.get_rank() == 0:
                self.recovery_deadline = time.monotonic() + self.recovery_interval

    def _recovery_due(self, args):
        if self.recovery_interval is None:
            return False

        import torch

        due = False
        if args.process_index == 0:
            now = time.monotonic()
            if now >= self.recovery_deadline:
                due = True
                # Keep the original cadence even during long uploads. A single
                # save covers every elapsed deadline at this optimizer boundary.
                elapsed = now - self.recovery_deadline
                self.recovery_deadline += (
                    1 + int(elapsed // self.recovery_interval)
                ) * self.recovery_interval
        if args.world_size > 1:
            flag = torch.tensor(int(due), dtype=torch.int32, device=args.device)
            torch.distributed.broadcast(flag, src=0)
            due = bool(flag.item())
        return due

    def on_train_begin(self, args, state, control, **kwargs):
        if args.save_only_model or args.save_total_limit:
            raise ValueError(
                "Full checkpoints require optimizer state and no Trainer retention"
            )
        if args.world_size != self.identity.get("world_size", 1):
            raise ValueError(
                "Checkpoint identity does not match the training world size"
            )
        if args.world_size > 1 and (
            self.state is None
            or self.evaluate is not None
            or args.fsdp
            or args.deepspeed
        ):
            raise ValueError(
                "Distributed checkpoints require plain DDP and per-rank exposure"
            )
        if self.save_steps < 0 or any(
            step < 1 or step > state.max_steps for step in self.milestones
        ):
            raise ValueError("Checkpoint steps must be within the training schedule")
        return control

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        # Consume the deadline even if the same step is also a permanent save.
        if (
            self._recovery_due(args)
            or step in self.milestones
            or (self.save_steps and step % self.save_steps == 0)
        ):
            # The mixed writer checks for collisions on rank zero and shares
            # any filesystem error with every rank before entering Trainer.
            if (
                not self.transactional
                and (Path(args.output_dir) / f"checkpoint-{step}" / RECEIPT).exists()
            ):
                raise ValueError(
                    f"Refusing to overwrite a sealed checkpoint at update {step}"
                )
            self.save_started = time.monotonic()
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        if self.transactional:
            # The mixed writer has already sealed and published the full save.
            if state.is_world_process_zero:
                self._log_saved(args, state.global_step)
            return control
        if args.world_size == 1:
            report = self.state() if self.state is not None else None
            self._seal(args, state.global_step, report, kwargs.get("model"))
            return control

        import torch.distributed as dist

        # Trainer writes one RNG file per rank and shared state only on rank zero.
        dist.barrier()
        error = [None]
        try:
            report = self.state()
            if dist.get_rank() == 0:
                self._seal(args, state.global_step, report, kwargs.get("model"))
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # Do not leave peers hanging or let them continue after a failed save.
            dist.broadcast_object_list(error, src=0)
            dist.barrier()
        if error[0]:
            raise RuntimeError(f"Checkpoint sealing failed: {error[0]}")
        return control

    def seal_files(self, path, step, report):
        """Bind all rank files and exposure to a single complete checkpoint."""
        if (path / RECEIPT).exists():
            raise ValueError(f"A checkpoint receipt already exists: {path}")
        receipt = {
            "version": 1,
            "step": step,
            "resume": True,
            "identity": self.identity,
            "state": report,
            "files": {
                p.name: _file_record(p)
                for p in sorted(path.iterdir())
                if p.is_file() and not p.is_symlink()
            },
        }
        _check_state(path, receipt)
        _write_receipt(path, receipt)

    def _seal(self, args, step, report, model):
        directory = Path(args.output_dir)
        path = directory / f"checkpoint-{step}"
        self.seal_files(path, step, report)
        if self.archive:
            self.archive(path)
        else:
            self._prune(directory)
        self._log_saved(args, step)
        if self.evaluate is not None and step in self.milestones:
            evaluate_checkpoint(self.evaluate, path, step, model)

    def _log_saved(self, args, step):
        path = Path(args.output_dir) / f"checkpoint-{step}"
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
            # Protected saves retain all optimizer, scheduler and per-rank RNG files
            # in addition to the rolling restart window. They require no evaluation.
            if receipt["step"] in self.identity.get("keep_full_steps", ()):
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
            state_files = _state_files(self.identity)
            for name in state_files:
                receipt["files"].pop(name, None)
            _write_receipt(path, receipt)
            for name in state_files:
                (path / name).unlink(missing_ok=True)
