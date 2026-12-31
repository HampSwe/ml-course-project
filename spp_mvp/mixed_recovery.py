"""Save a complete mixed-run DDP checkpoint before publishing or evaluating it."""

import errno
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch.distributed as dist

HUB_PLAN_SHA256 = "51b510c3c5684b9f07dead9bc2748c627b490cbb5c1f4e1facc1731397a4a281"
TIMED_ATTEMPTS = {"baseline": "plain-4gpu-v1", "en": "reflections-4gpu-v1"}
RECOVERY_INTERVAL_SECONDS = 4 * 60 * 60


class RecoverySaved(RuntimeError):
    """An emergency save succeeded. Restore it before resuming training."""


class _StorageFailure(RuntimeError):
    """All failed ranks reported a filesystem error during staging."""


def publish_enabled(identity):
    # The approval applies to this frozen plan only. Other runs stay offline.
    return identity["inputs_sha256"]["plan"] == HUB_PLAN_SHA256


def mixed_restart_steps(half_epoch):
    """Allocation boundaries for the original two-rank schedule."""
    live = {(i * half_epoch + 1) // 2 for i in range(1, 8, 2)}
    return {i * half_epoch // 2 for i in range(1, 9)} - live - {0}


def timed_recovery(identity):
    attempt = TIMED_ATTEMPTS.get(identity.get("arm"))
    return (
        attempt is not None
        and identity.get("attempt") == attempt
        and identity.get("recovery_interval_seconds") == RECOVERY_INTERVAL_SECONDS
        and identity["world_size"] == 4
    )


def upload_checkpoint(path):
    from validation_callback import HERE

    # The training process stays offline. The isolated helper uses its locked,
    # prewarmed environment and keeps its temporary files off scratch and HOME.
    env = os.environ.copy()
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    env["TMPDIR"] = env.get("SLURM_TMPDIR") or "/tmp"
    subprocess.run(
        [
            "uv",
            "run",
            "--offline",
            "--locked",
            "--script",
            str(HERE / "recovery_hub.py"),
            "save",
            str(path),
        ],
        env=env,
        check=True,
        # Leave ten minutes for error propagation before mixed DDP's 2h limit.
        timeout=6600,
    )


def _storage_error(exc):
    # A torch zip finalizer can mask the original error. Native safetensors
    # writers may expose only a Rust error string, with no Python errno.
    numbers = (
        errno.ENOSPC,
        errno.EDQUOT,
        errno.EFBIG,
        errno.EIO,
        errno.EROFS,
        errno.ESTALE,
    )
    messages = (
        "no space left",
        "disk quota exceeded",
        "file too large",
        "read-only file system",
        "pytorchstreamwriter failed writing file",
        "unexpected pos ",
        *(f"os error {number})" for number in numbers),
    )
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "errno", None) in numbers or any(
            phrase in str(exc).lower() for phrase in messages
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _coordinated(args, operation, *values, leader=False):
    """Reach the same retry/abort decision before starting another collective."""
    result = error = None
    if not leader or args.process_index == 0:
        try:
            result = operation(*values)
        except Exception as exc:  # noqa: BLE001 - peers must hear every writer failure
            error = (_storage_error(exc), f"{type(exc).__name__}: {exc}")
    # Only leader-only operations broadcast a result (e.g. the staging path).
    status = (error, result if leader else None)
    statuses = [status]
    if args.world_size > 1:
        statuses = [None] * args.world_size
        dist.all_gather_object(statuses, status)
    errors = [(rank, e) for rank, (e, _) in enumerate(statuses) if e is not None]
    if errors:
        kind = _StorageFailure if all(e[0] for _, e in errors) else RuntimeError
        raise kind(", ".join(f"rank {rank}: {e[1]}" for rank, e in errors))
    return statuses[0][1] if leader else result


def _destinations(output, publish):
    yield "scratch", Path(output)
    yield "home", Path.home() / "runs" / "mixed-recovery"
    if publish:
        for root in dict.fromkeys((os.getenv("SLURM_TMPDIR"), "/tmp", "/dev/shm")):
            if root:
                yield "node", Path(root)


def _stage(root, kind, name, trainer):
    if kind == "home":
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if kind == "scratch" and ((root / name).exists() or (root / name).is_symlink()):
        raise FileExistsError(f"Refusing to replace existing checkpoint: {root / name}")
    if kind == "node":
        # The BF16 model and three FP32 optimizer tensors need 14 bytes per
        # parameter. Allow space for tokenizer, serialization and upload metadata.
        required = 14 * sum(p.numel() for p in trainer.model.parameters()) + 256 * 2**20
        if not root.is_dir() or shutil.disk_usage(root).free < required:
            raise OSError(errno.ENOSPC, f"No staging space under {root}")
    return Path(tempfile.mkdtemp(prefix=".mixed-save-", dir=root))


def _check_shared(stage):
    if not stage.is_dir():
        raise OSError(
            errno.EIO, f"Staging directory is not shared by all ranks: {stage}"
        )


def _commit(callback, stage, kind, name, step, report):
    path = stage / name
    callback.seal_files(path, step, report)
    # Surface delayed quota/writeback failures before publishing the receipt.
    for file in path.iterdir():
        if file.is_file() and not file.is_symlink():
            with file.open("rb") as handle:
                os.fsync(handle.fileno())
    if kind == "scratch":
        return path.rename(stage.parent / name)
    if kind == "home":
        unique = stage.name.removeprefix(".mixed-save-")
        return (
            stage.rename(stage.parent / f"{callback.identity['arm']}-{unique}") / name
        )
    return path


def _mirror(args, path):
    try:
        _coordinated(args, upload_checkpoint, path, leader=True)
    except Exception as exc:
        raise RuntimeError(
            f"Hub upload failed. Sealed checkpoint retained at {path}: {exc}"
        ) from exc


def resume_mixed_checkpoint(args, path, identity):
    """Repair a failed or interrupted mirror before the next training step."""
    from spp_mvp.checkpoints import read_checkpoint

    receipt = _coordinated(args, read_checkpoint, path, identity)
    step = receipt["step"]
    if "attempt" in identity or "recovery_interval_seconds" in identity:
        allowed = timed_recovery(identity)
    else:
        allowed = step in mixed_restart_steps(identity["save_steps"])
    if type(step) is not int or not 0 < step <= identity["max_steps"] or not allowed:
        raise ValueError(f"Unexpected mixed checkpoint step: {path}")
    if publish_enabled(identity):
        _mirror(args, path)
    return receipt


def save_mixed_checkpoint(trainer, callback, save):
    """Retry only incomplete disk writes, never a failed upload or validation."""
    args = trainer.args
    output = args.output_dir
    step = trainer.state.global_step
    name = f"checkpoint-{step}"
    publish = publish_enabled(callback.identity)
    # This gathers rank exposure exactly once, independent of storage retries.
    report = _coordinated(args, callback.state)
    destinations = _coordinated(args, list, _destinations(output, publish), leader=True)
    for kind, root in destinations:
        stage = None
        try:
            stage = _coordinated(args, _stage, root, kind, name, trainer, leader=True)
            # Trainer calls distributed store_flos() before any rank writes.
            # Make sure every rank can enter it before running the save.
            _coordinated(args, _check_shared, stage)
            args.output_dir = str(stage)
            try:
                _coordinated(args, save)
            finally:
                args.output_dir = output
            path = _coordinated(
                args,
                _commit,
                callback,
                stage,
                kind,
                name,
                step,
                report,
                leader=True,
            )
        except Exception as exc:
            if args.process_index == 0:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
                print(f"Checkpoint staging failed under {root}: {exc}", flush=True)
            if not isinstance(exc, _StorageFailure):
                raise
            continue

        if kind == "scratch" and args.process_index == 0:
            shutil.rmtree(stage, ignore_errors=True)
        if publish:
            _mirror(args, path)
            # Preserve every permanent save. Rotate only the timed snapshots
            # of this attempt, after verifying the replacement on the Hub.
            if kind == "scratch" and timed_recovery(callback.identity):
                _coordinated(args, callback._prune, Path(output), leader=True)
        if kind == "scratch":
            return
        if kind == "node" and args.process_index == 0:
            shutil.rmtree(stage, ignore_errors=True)
        location = f"HOME at {path}" if kind == "home" else "Hugging Face"
        raise RecoverySaved(
            f"Stopped after saving {name} to {location}. "
            "Restore the sealed checkpoint to writable storage before resuming."
        )
    raise RuntimeError(f"No writable checkpoint storage for {name}. Training stopped.")
