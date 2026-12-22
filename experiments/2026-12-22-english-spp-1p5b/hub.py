# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==1.33.0", "hf-xet==1.8.0"]
# ///
"""Public English SPP exports and rolling four-rank restart snapshots."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

# Only this isolated process goes online. The parent Trainer stays offline.
os.environ["HF_HUB_OFFLINE"] = os.environ["HF_HUB_DISABLE_XET"] = "0"

import hf_xet
from huggingface_hub import CommitOperationAdd, HfApi

REPO = "multisafe/apertus-1.5b-english-spp"
BUCKET = "multisafe/apertus-1.5b-checkpoints"
WEIGHTS = "model.safetensors"
MODEL = {WEIGHTS, "config.json", "tokenizer.json", "tokenizer_config.json"}
OPTIONAL = {"generation_config.json", "special_tokens_map.json", "chat_template.jinja"}
STATE = {"optimizer.pt", "scheduler.pt", "trainer_state.json"} | {
    f"rng_state_{i}.pth" for i in range(4)
}
ARMS = {"plain": "baseline", "reflections": "en"}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    return path


def model_files(directory):
    files = {
        name: directory / name
        for name in MODEL | OPTIONAL
        if (directory / name).is_file()
    }
    if not MODEL <= files.keys() or any(p.is_symlink() for p in files.values()):
        raise ValueError("Incomplete or linked model export")
    for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
        if name in files and re.search(
            r'"/|hf_[A-Za-z0-9]{20,}', files[name].read_text()
        ):
            raise ValueError(f"Private path or credential in {name}")
    return files


def publish(api, revision, files, message):
    commit = api.create_commit(
        repo_id=REPO,
        parent_commit=revision,
        commit_message=message,
        operations=[
            CommitOperationAdd(path_in_repo=k, path_or_fileobj=p)
            for k, p in files.items()
        ],
    )
    check_model(api, commit.oid, files)
    return commit.oid


def check_model(api, revision, files):
    remote = {
        f.path: f for f in api.get_paths_info(REPO, list(files), revision=revision)
    }
    for key, path in files.items():
        item = remote[key]
        size = path.stat().st_size
        if item.lfs:
            valid = item.lfs.sha256 == sha(path)
        else:
            valid = (
                item.blob_id
                == hashlib.sha1(
                    f"blob {size}\0".encode() + path.read_bytes()
                ).hexdigest()
            )
        if item.size != size or not valid:
            raise ValueError(f"Unverified model file at {revision}: {key}")


def check_bucket(api, prefix, receipt):
    files = receipt["files"]
    if not (MODEL | STATE) <= files.keys() <= (MODEL | OPTIONAL | STATE):
        raise ValueError("Unexpected restart payload")
    expected = {
        f"{prefix}/{k}": (v["bytes"], receipt["xet"][k]) for k, v in files.items()
    }
    actual = {
        f.path: (f.size, f.xet_hash)
        for f in api.get_bucket_paths_info(BUCKET, list(expected))
    }
    if actual != expected:
        raise ValueError(f"Unverified bucket snapshot: {prefix}")


def snapshot(path, tmp):
    local = read(path / "checkpoint.json")
    receipt = {
        key: local[key]
        for key in ("version", "resume", "step", "identity", "state", "files")
    }
    files = model_files(path) | {k: path / k for k in STATE}
    for name, p in files.items():
        if p.is_symlink() or receipt["files"][name] != {
            "bytes": p.stat().st_size,
            "sha256": sha(p),
        }:
            raise ValueError(f"Changed sealed checkpoint file: {p}")
    # Trainer needs the completed validation steps when it writes the final manifest.
    state = read(files["trainer_state.json"])
    if state["global_step"] != receipt["step"]:
        raise ValueError("Trainer step differs from receipt")
    state = {k: v for k, v in state.items() if isinstance(v, (int, float))} | {
        "stateful_callbacks": {
            "TrainerControl": state["stateful_callbacks"]["TrainerControl"]
        },
        "log_history": [
            {
                "step": row["step"],
                "eval_annotated_5k_loss": row["eval_annotated_5k_loss"],
            }
            for row in state["log_history"]
            if "eval_annotated_5k_loss" in row
        ],
    }
    if re.search(r'"/|hf_[A-Za-z0-9]{20,}', json.dumps([receipt, state])):
        raise ValueError("Private data in restart metadata")
    files["trainer_state.json"] = write(tmp / "trainer_state.json", state)
    receipt["files"] = {k: receipt["files"][k] for k in files}
    receipt["files"]["trainer_state.json"] = {
        "bytes": files["trainer_state.json"].stat().st_size,
        "sha256": sha(files["trainer_state.json"]),
    }
    hashes = hf_xet.hash_files([str(p) for p in files.values()])
    receipt["xet"] = {name: h.hash for name, h in zip(files, hashes, strict=True)}
    return receipt, files


def validate(receipt, plan, arm):
    identity = receipt["identity"]
    if (
        receipt["version"] != 1
        or [r["rank"] for r in receipt["state"]["ranks"]] != list(range(4))
        or identity["recipe"] != "english-spp-1p5b"
        or identity["arm"] != ARMS[arm]
        or identity["plan_sha256"] != plan
        or identity["world_size"] != 4
        or identity["model"] != "swiss-ai/Apertus-v1.1-1.5B"
        or receipt["resume"] is not True
        or type(receipt["step"]) is not int
        or not 0 < receipt["step"] <= identity["max_steps"]
    ):
        raise ValueError("Unexpected checkpoint identity")


def remove_local(path, receipt):
    if not (path / "checkpoint.json").is_file():
        return
    if path.is_symlink():
        raise ValueError("Refusing to prune a linked checkpoint")
    local = read(path / "checkpoint.json")
    if (
        local["identity"] != receipt["identity"]
        or local["step"] != receipt["step"]
        or any(
            local["files"][k] != v
            for k, v in receipt["files"].items()
            if k != "trainer_state.json"
        )
    ):
        raise ValueError("Refusing to remove a different checkpoint")
    for name in [*receipt["files"], "training_args.bin", "checkpoint.json"]:
        (path / name).unlink(missing_ok=True)
    if not any(path.iterdir()):
        path.rmdir()


def restore(api, prefix, receipt, dest, tmp):
    stage = tmp / dest.name
    stage.mkdir()
    files = {k: stage / k for k in receipt["files"]}
    api.download_bucket_files(
        BUCKET,
        [(f"{prefix}/{k}", p) for k, p in files.items()],
        raise_on_missing_files=True,
    )
    if any(sha(p) != receipt["files"][k]["sha256"] for k, p in files.items()):
        raise ValueError("Corrupt downloaded checkpoint")
    write(stage / "checkpoint.json", receipt)
    if dest.exists():
        dest.rename(dest.with_name(f".incomplete-{dest.name}-{tmp.name}"))
    stage.rename(dest)


def offload(api, path, prefix, revision):
    weights = path / WEIGHTS
    digest = sha(weights)
    if (path / "model.sha256").read_text().split() != [digest, WEIGHTS]:
        raise ValueError("Final model digest mismatch")
    key = f"{prefix}/{WEIGHTS}"
    check_model(api, revision, {key: weights})
    write(path / "hub.json", {"revision": revision, "file": key, "sha256": digest})
    weights.unlink()


def fetch(api, path):
    # Generation tasks can share one arm. Only the first reader downloads it.
    with (path / "model.sha256").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (path / WEIGHTS).exists():
            return
        source = read(path / "hub.json")
        with TemporaryDirectory(dir=path) as tmp:
            p = Path(
                api.hf_hub_download(
                    REPO, source["file"], revision=source["revision"], local_dir=tmp
                )
            )
            if sha(p) != source["sha256"] or lock.read().split() != [
                source["sha256"],
                WEIGHTS,
            ]:
                raise ValueError("Corrupt model download")
            p.replace(path / WEIGHTS)


def rotate(api, root, out, previous):
    name = f"checkpoint-{previous['step']}"
    try:
        check_bucket(api, f"{root}/{name}", previous)
    except ValueError as error:
        warnings.warn(f"{error}. Keeping local and remote backups.", stacklevel=2)
        return
    remove_local(out / name, previous)
    # A prior job may have stopped after committing the index but before rotation.
    stale = []
    for item in api.list_bucket_tree(BUCKET, prefix=root + "/", recursive=True):
        match = re.fullmatch(rf"{root}/checkpoint-([0-9]+)/([^/]+)", item.path)
        if (
            match
            and int(match[1]) < previous["step"]
            and match[2] in MODEL | OPTIONAL | STATE
        ):
            stale.append(item.path)
    if stale:
        api.batch_bucket_files(BUCKET, delete=stale)


def midtrain(api, action, directory, tmp):
    out = directory.parent if action == "save" else directory
    arm = out.name
    plan = (out.parents[1] / "plan.sha256").read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}", plan) or arm not in ARMS:
        raise ValueError("Invalid run or arm")
    root = f"{plan}/{arm}"
    index = f"{root}/resume.json"
    head = api.model_info(REPO)
    history = []
    if any(f.rfilename == index for f in head.siblings):
        history = read(
            Path(api.hf_hub_download(REPO, index, revision=head.sha, local_dir=tmp))
        )
        for receipt in history:
            validate(receipt, plan, arm)
    last = history[0]["step"] if history else 0
    latest = out / f"checkpoint-{last}"
    if action == "finish":
        current = history[0]
        prefix = f"{root}/{latest.name}"
        check_bucket(api, prefix, current)
        if (
            last != current["identity"]["max_steps"]
            or sha(out / WEIGHTS) != current["files"][WEIGHTS]["sha256"]
        ):
            raise ValueError("Final export does not match the last checkpoint")
        offload(api, out, prefix, head.sha)
        remove_local(latest, current)
        return

    path = directory
    if action == "resume":
        local = [
            int(p.parent.name.split("-")[1])
            for p in out.glob("checkpoint-*/checkpoint.json")
        ]
        step = max([last, *local])
        if not step:
            return
        path = out / f"checkpoint-{step}"

    prefix = f"{root}/{path.name}"
    try:
        current, files = snapshot(path, tmp)
    except (FileNotFoundError, ValueError):
        if action != "resume" or path != latest:
            raise
        check_bucket(api, prefix, history[0])
        restore(api, prefix, history[0], path, tmp)
        current, files = snapshot(path, tmp)

    validate(current, plan, arm)
    step = current["step"]
    if (
        path.name != f"checkpoint-{step}"
        or step < last
        or (history and current["identity"] != history[0]["identity"])
    ):
        raise ValueError("Conflicting local and remote checkpoint")
    if step > last:
        api.batch_bucket_files(
            BUCKET, add=[(p, f"{prefix}/{k}") for k, p in files.items()]
        )
        history = [current, *history[:1]]
    elif current != history[0]:
        raise ValueError("Refusing to overwrite a published checkpoint")

    # Bucket writes can be partial. Publish the index only after checking every file.
    check_bucket(api, prefix, current)
    exports = {index: write(tmp / "resume.json", history)}
    if step % 500 == 0 or step == current["identity"]["max_steps"]:
        exports.update({f"{prefix}/{k}": p for k, p in files.items() if k not in STATE})
    if step > last:
        publish(api, head.sha, exports, f"Save {arm} at update {step}")
    else:
        check_model(api, head.sha, exports)
    if len(history) > 1:
        rotate(api, root, out, history[1])


def sft(api, path):
    run = path.parents[2]
    arm = path.parent.name
    plan = (run / "plan.sha256").read_text().strip()
    source = read(path.parent / "source.json")
    if (
        arm not in ARMS
        or source["arm"] != arm
        or source["cache_sha256"] != (run / "mix/sft.sha256").read_text().strip()
        or not re.fullmatch("[0-9a-f]{64}", plan)
    ):
        raise ValueError("Invalid SFT export")
    files = model_files(path)
    if (
        "chat_template.jinja" not in files
        or (path / "model.sha256").is_symlink()
        or (path / "model.sha256").read_text() != f"{sha(files[WEIGHTS])}  {WEIGHTS}\n"
    ):
        raise ValueError("Invalid SFT model digest or template")
    files["model.sha256"] = path / "model.sha256"
    prefix = f"{plan}/{arm}/sft"
    revision = publish(
        api,
        api.model_info(REPO).sha,
        {f"{prefix}/{k}": p for k, p in files.items()},
        f"Save {arm} SFT",
    )
    offload(api, path, prefix, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("save", "resume", "finish", "sft", "fetch"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    api = HfApi(token=True)
    if args.action == "fetch":
        fetch(api, args.path)
        raise SystemExit
    if (
        api.model_info(REPO).private is not False
        or api.bucket_info(BUCKET).private is not False
    ):
        raise ValueError("Expected both public multisafe destinations")
    if args.action == "sft":
        sft(api, args.path)
    else:
        args.path.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.path.parent) as tmp:
            midtrain(api, args.action, args.path, Path(tmp))
