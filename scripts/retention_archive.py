"""Private, content-addressed storage for the single-file Apertus 1.5B snapshots."""

import argparse
import errno
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from scripts.kuma_matched_records import read_json, verify
from spp_mvp.evaluation import save_json

WEIGHTS = "model.safetensors"
CONFIG = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)
HOME = Path.home() / "runs"
RAM = Path("/dev/shm")


def private_repo():
    api = HfApi(token=True)
    name = os.getenv("HF_CHECKPOINT_REPO") or "multisafe-sft-retention-1p5b"
    repo = api.create_repo(name, private=True, exist_ok=True).repo_id
    if api.model_info(repo).private is not True:
        raise ValueError(f"Refusing to upload to a public repository: {repo}")
    return repo


def receipt_path(path, sha):
    marker = path / "hub.json"
    return marker if marker.exists() else HOME / "retention-receipts" / f"{sha}.json"


def check_remote(receipt, sha):
    info = HfApi(token=True).model_info(
        receipt["repo"], revision=receipt["revision"], files_metadata=True
    )
    files = {f.rfilename: f for f in info.siblings}
    weight = files.get(f"{sha}/{WEIGHTS}")
    if (
        info.private is not True
        or info.sha != receipt["revision"]
        or receipt["sha256"] != sha
        or not weight
        or not weight.lfs
        or weight.lfs.sha256 != sha
        or weight.size != receipt["bytes"]
    ):
        raise ValueError(f"Unverified private checkpoint: {receipt}")


def archive(path, sha, repo):
    weight = path / WEIGHTS
    marker = receipt_path(path, sha)
    if weight.is_symlink():
        raise ValueError(f"Refusing to remove a symlink: {weight}")
    existing = marker.exists()
    if existing:
        receipt = read_json(marker)
        if receipt["repo"] != repo:
            raise ValueError(f"Already archived elsewhere: {path}")
    else:
        verify(weight, sha)
        api = HfApi(token=True)
        if api.model_info(repo).private is not True:
            raise ValueError(f"Refusing to upload to a public repository: {repo}")
        commit = api.create_commit(
            repo_id=repo,
            commit_message=f"Archive {path.parent.name}/{path.name}",
            operations=[
                CommitOperationAdd(path_in_repo=f"{sha}/{name}", path_or_fileobj=path / name)
                for name in (WEIGHTS, *CONFIG)
                if (path / name).is_file()
            ],
        )
        receipt = {
            "repo": repo,
            "revision": commit.oid,
            "sha256": sha,
            "bytes": weight.stat().st_size,
        }
    check_remote(receipt, sha)
    if not existing:
        try:
            save_json(path / "hub.json", receipt)
        except OSError as exc:
            if not storage_error(exc):
                raise
            save_json(marker, receipt)
            print(f"Saved checkpoint receipt in {marker}", flush=True)
    if weight.exists():
        verify(weight, sha)
        weight.unlink()
        print(f"Archived {path} to {repo}@{receipt['revision']}", flush=True)


def check_checkpoint(path, sha):
    if (path / WEIGHTS).is_file():
        verify(path / WEIGHTS, sha)
    else:
        check_remote(read_json(receipt_path(path, sha)), sha)


def storage_error(exc):
    # Native safetensors and PyTorch writers can wrap the original I/O error.
    while exc is not None:
        if getattr(exc, "errno", None) in (errno.EDQUOT, errno.ENOSPC) or any(
            msg in str(exc).lower()
            for msg in (
                "os error 28)",
                "os error 122)",
                "disk quota exceeded",
                "no space left",
                "pytorchstreamwriter failed writing file",
            )
        ):
            return True
        exc = exc.__context__
    return False


def stage(roots, write):
    """Retry only incomplete writes. Never retry an upload or an evaluation here."""
    for root in dict.fromkeys(roots):
        directory = None
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            directory = Path(tempfile.mkdtemp(prefix="retention-", dir=root))
            write(directory)
            return directory
        except Exception as exc:
            if directory:
                shutil.rmtree(directory)
            if not storage_error(exc):
                raise
            print(f"Insufficient space under {root}", file=sys.stderr, flush=True)
    raise OSError(errno.ENOSPC, f"No room for a checkpoint in {roots}")


def save_epoch(path, save):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)

    def write(tmp):
        # Leave room for trainer state, hashes and the receipt after the large write.
        with tempfile.TemporaryFile(dir=tmp) as spare:
            spare.write(bytes(1024**2))
            save(str(tmp), _internal_call=True)

    directory = stage([path.parent, HOME], write)
    if directory.parent == path.parent:
        directory.rename(path)
    else:
        path.symlink_to(directory, target_is_directory=True)


@contextmanager
def local_checkpoint(path, sha, scratch, *, training=False):
    if (path / WEIGHTS).is_file():
        yield path
        return
    receipt = read_json(receipt_path(path, sha))
    check_remote(receipt, sha)

    def download(tmp):
        weight = Path(
            HfApi(token=True).hf_hub_download(
                receipt["repo"], f"{sha}/{WEIGHTS}", revision=receipt["revision"], local_dir=tmp
            )
        )
        verify(weight, sha)
        for name in CONFIG:
            if (path / name).is_file():
                (weight.parent / name).symlink_to((path / name).resolve())

    roots = [scratch, HOME]
    if RAM.is_dir():
        # Training keeps the parent open while saving the next epoch.
        roots.insert(0 if training else len(roots), RAM)
    directory = stage(roots, download)
    try:
        yield directory / sha
    finally:
        shutil.rmtree(directory)


def run_directory(primary):
    # df does not see per-user or course quotas. Probe an actual allocation.
    for root in (primary, HOME / primary.name):
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            size = 3200 * 1024**2
            with tempfile.TemporaryFile(dir=root) as handle:
                try:
                    os.posix_fallocate(handle.fileno(), 0, size)
                except OSError as exc:
                    if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
                        raise
                    if shutil.disk_usage(root).free < size:
                        raise OSError(errno.ENOSPC, "No space left") from exc
            return root
        except OSError as exc:
            if not storage_error(exc) and not isinstance(exc, PermissionError):
                raise
            print(f"Cannot allocate a checkpoint in {root}", file=sys.stderr)
    raise SystemExit("Free space in the course workspace or $HOME before submitting.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("storage", "migrate"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "storage":
        print(run_directory(args.directory))
        return

    from scripts.kuma_matched_1p5b import ARMS
    from scripts.retention_data import checkpoints

    panel = [model for arm in ARMS for model in checkpoints(args.directory.resolve(), arm)]
    repo = private_repo()
    for path, sha in panel:
        archive(path, sha, repo)


if __name__ == "__main__":
    main()
