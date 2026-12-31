# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==1.33.0", "hf-xet==1.8.0"]
# ///
"""Mirror full timed and milestone checkpoints and restore from a pinned commit."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "multisafe/apertus-1.5b-mixed-spp"
BUCKET = REPO + "-checkpoints"
PLAN = "51b510c3c5684b9f07dead9bc2748c627b490cbb5c1f4e1facc1731397a4a281"
ARMS = {"baseline": "plain", "en": "reflections"}
MODEL = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
OPTIONAL = {"generation_config.json", "special_tokens_map.json", "chat_template.jinja"}
STATE = {"optimizer.pt", "scheduler.pt", "trainer_state.json"}
DIGEST = re.compile("[0-9a-f]{64}")
STOPS = {i * 2187 // 2 for i in range(1, 9)}
FOUR_GPU = {arm: f"{arm}-4gpu-v1" for arm in ARMS.values()}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest_bytes(receipt):
    return (json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n").encode()


def plan():
    path = Path(__file__).with_name("cache-receipt.json")
    if sha(path) != PLAN:
        raise ValueError("Unexpected mixed cache receipt")
    return json.loads(path.read_bytes())


def validate(receipt, arm, step):
    spec = plan()
    identity, state, files = (receipt[k] for k in ("identity", "state", "files"))
    world = identity["world_size"]
    attempt = identity.get("attempt")
    if attempt is not None:
        if (
            attempt != FOUR_GPU.get(arm)
            or world != 4
            or identity["batch_size"] != 2
            or identity["gradient_accumulation_steps"] != 40
            or identity["gradient_checkpointing"] is not True
            or identity["recovery_interval_seconds"] != 14400
            or type(step) is not int
            or not 1 <= step <= spec["max_steps"]
        ):
            raise ValueError("Unexpected four-GPU attempt or recovery settings")
    elif step not in STOPS or "recovery_interval_seconds" in identity:
        raise ValueError("Unexpected legacy checkpoint step or timer")
    if (
        type(world) is not int
        or world < 1
        or spec["global_batch"] % world
        or receipt["version"] != 1
        or receipt["resume"] is not True
        or identity["stage"] != "midtrain"
        or ARMS[identity["arm"]] != arm
        or identity["inputs_sha256"] != {"plan": PLAN, "files": spec["files"]}
        or any(
            identity[k] != spec[k]
            for k in (
                "model",
                "model_revision",
                "recipe",
                "precision_policy",
                "seed",
                "max_steps",
                "keep_full_steps",
                "save_steps",
                "sequence_length",
            )
        )
        or identity["bf16"] is not True
        or receipt["step"] != step
        or set(state) != {"ranks", "validation_history"}
        or any(
            set(r) != {"identity", "groups", "ordinary_groups"}
            for r in state["validation_history"]
        )
        or [r["rank"] for r in state["ranks"]] != list(range(world))
        or [r["identity"]["step"] for r in state["validation_history"]]
        != [s for s in spec["annotation_loss_steps"] if s < step]
    ):
        raise ValueError("Unexpected mixed checkpoint, arm, schedule or rank history")
    rng = (
        {"rng_state.pth"}
        if world == 1
        else {f"rng_state_{i}.pth" for i in range(world)}
    )
    required = MODEL | STATE | rng
    if not required <= files.keys() <= required | OPTIONAL or any(
        set(v) != {"bytes", "sha256"}
        or type(v["bytes"]) is not int
        or v["bytes"] < 1
        or not DIGEST.fullmatch(v["sha256"])
        for v in files.values()
    ):
        raise ValueError("Invalid restart file list")
    if set(receipt["xet"]) != set(files) or any(
        not DIGEST.fullmatch(h) for h in receipt["xet"].values()
    ):
        raise ValueError("Invalid Xet hashes")


def verify_local(path, receipt):
    for name, record in receipt["files"].items():
        file = path / name
        if (
            file.is_symlink()
            or not file.is_file()
            or file.stat().st_size != record["bytes"]
            or sha(file) != record["sha256"]
        ):
            raise ValueError(f"Changed or missing restart file: {name}")
    trainer = json.loads((path / "trainer_state.json").read_bytes())
    if (
        trainer["global_step"] != receipt["step"]
        or trainer["log_history"]
        or set(trainer["stateful_callbacks"]) != {"TrainerControl"}
        or trainer.get("trial_params") is not None
    ):
        raise ValueError("Wrong Trainer step or unexpected callbacks/logs")
    metadata = [manifest_bytes(receipt), json.dumps(trainer).encode()]
    metadata.extend(
        (path / k).read_bytes()
        for k in receipt["files"]
        if k in (MODEL | OPTIONAL) - {"model.safetensors", "tokenizer.json"}
    )
    if any(
        re.search(rb'"/|hf_[a-zA-Z0-9]{20,}|Bearer [^ ]{10,}', blob)
        for blob in metadata
    ):
        raise ValueError("Private path or credential in public metadata")


def snapshot(path):
    import hf_xet

    source = path / "checkpoint.json"
    if path.is_symlink() or source.is_symlink():
        raise ValueError("Refusing linked checkpoint")
    local = json.loads(source.read_bytes())
    receipt = {
        k: local[k] for k in ("version", "resume", "step", "identity", "state", "files")
    }
    receipt["files"].pop("training_args.bin", None)
    names = sorted(receipt["files"])
    step, arm = receipt["step"], ARMS[receipt["identity"]["arm"]]
    if path.name != f"checkpoint-{step}":
        raise ValueError("Checkpoint directory and step differ")
    # Check the allowlist before opening any paths named by the receipt.
    receipt["xet"] = dict.fromkeys(names, "0" * 64)
    validate(receipt, arm, step)
    verify_local(path, receipt)
    hashes = hf_xet.hash_files([str(path / name) for name in names])
    receipt["xet"] = {name: h.hash for name, h in zip(names, hashes, strict=True)}
    validate(receipt, arm, step)
    return arm, step, receipt


def bucket_prefix(prefix, receipt):
    # Aborted or conflicting writes cannot replace an earlier published state.
    return f"{prefix}/{hashlib.sha256(manifest_bytes(receipt)).hexdigest()}"


def verify_bucket(api, prefix, receipt):
    root = bucket_prefix(prefix, receipt)
    expected = {
        f"{root}/{k}": (v["bytes"], receipt["xet"][k])
        for k, v in receipt["files"].items()
    }
    actual = {
        f.path: (f.size, f.xet_hash)
        for f in api.get_bucket_paths_info(BUCKET, list(expected))
    }
    if actual != expected:
        raise ValueError("Incomplete bucket upload or Xet hash mismatch")


def verify_commit(api, revision, exports):
    remote = {
        f.path: f for f in api.get_paths_info(REPO, list(exports), revision=revision)
    }
    for key, path in exports.items():
        size = path.stat().st_size
        item = remote[key]
        if item.lfs:
            matches = item.lfs.sha256 == sha(path)
        else:
            matches = (
                hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
                == item.blob_id
            )
        if item.size != size or not matches:
            raise ValueError(f"Unverified model file: {key}")


def save(api, path, tmp):
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import HfHubHTTPError

    arm, step, receipt = snapshot(path)
    folder = receipt["identity"].get("attempt") or arm
    prefix = f"{PLAN}/{folder}/{path.name}"
    index = f"{prefix}/restart.json"
    metadata = tmp / "restart.json"
    metadata.write_bytes(manifest_bytes(receipt))
    exports = {index: metadata} | {
        f"{prefix}/{k}": path / k for k in receipt["files"] if k in MODEL | OPTIONAL
    }
    head = api.model_info(REPO)
    published = any(item.rfilename == index for item in head.siblings)
    if published:
        # Only repair bytes described by the already committed manifest.
        verify_commit(api, head.sha, exports)
        try:
            verify_bucket(api, prefix, receipt)
        except ValueError:
            published = False
    if not published:
        root = bucket_prefix(prefix, receipt)
        api.batch_bucket_files(
            BUCKET, add=[(path / k, f"{root}/{k}") for k in receipt["files"]]
        )
    verify_bucket(api, prefix, receipt)
    # A concurrent arm can advance main. Never replace an existing milestone.
    for attempt in range(3):
        head = api.model_info(REPO)
        if any(item.rfilename.startswith(prefix + "/") for item in head.siblings):
            revision = head.sha
            break
        try:
            commit = api.create_commit(
                repo_id=REPO,
                parent_commit=head.sha,
                commit_message=f"Save {arm} at update {step}",
                operations=[
                    CommitOperationAdd(path_in_repo=k, path_or_fileobj=p)
                    for k, p in exports.items()
                ],
            )
            revision = commit.oid
            break
        except HfHubHTTPError as exc:
            if exc.response.status_code not in (409, 412) or attempt == 2:
                raise
    verify_commit(api, revision, exports)
    print(
        f"Verified full checkpoint https://huggingface.co/{REPO}/tree/{revision}/{prefix}",
        flush=True,
    )


def restore(api, out, arm, step, revision, tmp, attempt=None):
    if (
        not re.fullmatch("[a-f0-9]{40}", revision)
        or (attempt is None and step not in STOPS)
        or (
            attempt is not None
            and (attempt != FOUR_GPU.get(arm) or not 1 <= step <= plan()["max_steps"])
        )
    ):
        raise ValueError(
            "Supply a trusted full commit SHA, attempt and checkpoint step"
        )
    dest = out / f"checkpoint-{step}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Refusing to replace {dest}")
    prefix = f"{PLAN}/{attempt or arm}/{dest.name}"
    index = f"{prefix}/restart.json"
    metadata = Path(api.hf_hub_download(REPO, index, revision=revision, local_dir=tmp))
    receipt = json.loads(metadata.read_bytes())
    validate(receipt, arm, step)
    if receipt["identity"].get("attempt") != attempt:
        raise ValueError("Checkpoint belongs to a different attempt")
    verify_commit(api, revision, {index: metadata})
    verify_bucket(api, prefix, receipt)
    root = bucket_prefix(prefix, receipt)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as directory:
        stage = Path(directory) / dest.name
        stage.mkdir()
        api.download_bucket_files(
            BUCKET,
            [(f"{root}/{k}", stage / k) for k in receipt["files"]],
            raise_on_missing_files=True,
        )
        verify_local(stage, receipt)
        (stage / "checkpoint.json").write_bytes(manifest_bytes(receipt))
        stage.rename(dest)
    print(f"Verified restore for --resume-from-checkpoint {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("save").add_argument("path", type=Path)
    resume = sub.add_parser("restore")
    resume.add_argument("path", type=Path)
    resume.add_argument("--arm", required=True, choices=ARMS.values())
    resume.add_argument(
        "--attempt",
        choices=FOUR_GPU.values(),
        help="Select the four-GPU attempt. Omit for the earlier two-GPU run.",
    )
    resume.add_argument("--step", required=True, type=int)
    resume.add_argument("--revision", required=True)
    args = parser.parse_args()
    # Keep the trainer offline. Avoid writing Xet/HF caches into full home or scratch.
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        os.environ.update(
            HF_HUB_OFFLINE="0",
            HF_HUB_DISABLE_XET="0",
            HF_HUB_CACHE=str(tmp / "hub"),
            HF_XET_CACHE=str(tmp / "xet"),
            HF_HUB_DISABLE_PROGRESS_BARS="1",
        )
        from huggingface_hub import HfApi

        api = HfApi(token=True)
        if args.action != "restore":
            api.auth_check(REPO, write=True)
        if (
            api.model_info(REPO).private is not False
            or api.bucket_info(BUCKET).private is not False
        ):
            raise ValueError("Unexpected destination visibility")
        if args.action == "save":
            save(api, args.path, tmp)
        elif args.action == "restore":
            restore(
                api, args.path, args.arm, args.step, args.revision, tmp, args.attempt
            )
        else:
            # Public bucket visibility alone does not imply permission to save.
            # Check the same Xet write grant used by the pinned upload client.
            from huggingface_hub.utils import get_session
            from huggingface_hub.utils._xet import (
                XetTokenType,
                xet_connection_info_refresh_url,
            )

            url = xet_connection_info_refresh_url(
                token_type=XetTokenType.WRITE,
                repo_id=BUCKET,
                repo_type="bucket",
                endpoint=api.endpoint,
            )
            grant = get_session().get(url, headers=api._build_hf_headers(), timeout=30)
            if grant.status_code != 200:
                raise RuntimeError(
                    f"Cannot write to {BUCKET} (HTTP {grant.status_code})"
                )
            plan()
            print(
                f"Verified public destinations for {api.whoami()['name']}: {REPO}, {BUCKET}"
            )


if __name__ == "__main__":
    main()
