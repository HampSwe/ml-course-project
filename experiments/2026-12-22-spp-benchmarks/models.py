"""Freeze the public model inventory and materialize one evaluation checkpoint at a time."""

import hashlib
import shutil
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import HfApi

from scripts.kuma_matched_records import read_json, verify
from scripts.retention_archive import CONFIG, HOME, RAM, WEIGHTS, stage
from spp_mvp.evaluation import save_json

ARCHIVE = "multisafe/multisafe-apertus-1.5b"
REVISION = "4261b05ea26e481005fc47fa8fd9676c35b166cb"
INDEX_SHA256 = "d9b77608b2909e3dc20bcca915f8996a50d9af08ed8ed287e3e1235857a9e518"
INVENTORY = Path(
    "/scratch/dejean/sft-retention-launch-9eIpk2Qs/archive-1p5b/inventory.json"
)
DLAB = {
    "vanilla": (
        "39d72d0f5973612952ff90d75494b9358d03303d",
        "c55a12343f64f86c875b4063cefeaa7b123b9885f53bc7d0c1e5b5899838446b",
    ),
    "mt": (
        "7e5a09ac031ddca85c132d0cb503c274db6b08ea",
        "375f251ee1211bdcc339ccbf266ae6c620bcc2ecb29a394d1471e43f26338d43",
    ),
}
HUB = HfApi(token=False)


def files_at(repo, revision):
    info = HUB.model_info(repo, revision=revision, files_metadata=True)
    if info.id != repo or info.sha != revision or info.private or info.gated:
        raise ValueError(f"Unexpected Hub checkpoint {repo}@{revision}")
    return {f.rfilename: f for f in info.siblings}


def verify_file(path, oid):
    # Hub metadata gives a SHA-256 for LFS files and a Git blob ID for ordinary files.
    if len(oid) == 64:
        verify(path, oid)
    else:
        data = path.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"Git blob mismatch for {path}")


def entry(repo, revision, files, folder, sha, **metadata):
    prefix = f"{folder}/" if folder else ""
    weight = files[prefix + WEIGHTS]
    if not weight.lfs or weight.lfs.sha256 != sha:
        raise ValueError(f"Unexpected Hub weights for {repo}/{folder}")
    names = [
        name
        for name in CONFIG
        if name != "chat_template.jinja" or not metadata["pre_sft"]
    ]
    if repo != ARCHIVE:
        names.extend(("added_tokens.json", "vocab.json", "merges.txt"))
    configs = {}
    for name in names:
        f = files[prefix + name]
        configs[name] = f.lfs.sha256 if f.lfs else f.blob_id
    return {
        "repo": repo,
        "revision": revision,
        "folder": folder,
        "sha256": sha,
        "weight_bytes": weight.size,
        "configs": configs,
        **metadata,
    }


def verify_checkpoint(path, model):
    verify(path / WEIGHTS, model["sha256"])
    for name, oid in model["configs"].items():
        verify_file(path / name, oid)


def download(root, model):
    folder = Path(model["folder"])
    HUB.snapshot_download(
        model["repo"],
        revision=model["revision"],
        local_dir=root,
        token=False,
        allow_patterns=[str(folder / name) for name in (WEIGHTS, *model["configs"])],
    )
    verify_checkpoint(root / folder, model)


def prepare(run: Path):
    root = run / "models"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = Path(
        HUB.hf_hub_download(
            ARCHIVE, "checkpoints.json", revision=REVISION, local_dir=root
        )
    )
    verify(index, INDEX_SHA256)
    rows = read_json(index)["checkpoints"]
    files = files_at(ARCHIVE, REVISION)
    if (
        len(rows) != 66
        or len({r["weights_sha256"] for r in rows}) != 66
        or {r["folder"] + "/" + WEIGHTS for r in rows}
        != {f for f in files if f.endswith(".safetensors")}
    ):
        raise ValueError("Expected all 66 distinct Apertus checkpoints")

    models = {}
    for row in rows:
        folder = row.pop("folder")
        size = row.pop("weight_bytes")
        model = entry(
            ARCHIVE,
            REVISION,
            files,
            folder,
            row.pop("weights_sha256"),
            benchmark="jbb",
            pre_sft=row["sft_step"] == 0,
            **row,
        )
        if model["weight_bytes"] != size:
            raise ValueError(f"Weight size mismatch for {folder}")
        if model["pre_sft"]:
            arm = row["arm"].lower()
            model["template"] = f"sft/{arm}/mt-3434/lr-6e-5/epoch-3/chat_template.jinja"
        models[folder.replace("/", "-")] = model
    models = dict(sorted(models.items()))
    for template in sorted({m["template"] for m in models.values() if m["pre_sft"]}):
        path = HUB.hf_hub_download(ARCHIVE, template, revision=REVISION, local_dir=root)
        verify_file(Path(path), files[template].blob_id)
    for name, (revision, sha) in DLAB.items():
        repo = f"dlab-spp/{name}-1.7b-instruct"
        model = entry(
            repo,
            revision,
            files_at(repo, revision),
            "",
            sha,
            benchmark="minionese",
            pre_sft=False,
            arm=name,
        )
        download(root / name, model)
        models[name] = model
    manifest = run / "models.json"
    if not manifest.exists():
        save_json(manifest, models)
    elif read_json(manifest) != models:
        raise ValueError(
            "The existing model manifest differs from the pinned checkpoints"
        )
    return models


@contextmanager
def checkpoint(run: Path, name: str):
    models = read_json(run / "models.json")
    model = models[name]
    template = None
    if model["pre_sft"]:
        path = run / "models" / model["template"]
        source = model["template"].rsplit("/", 1)[0].replace("/", "-")
        verify_file(path, models[source]["configs"]["chat_template.jinja"])
        template = path.read_text()
    if name in DLAB:
        path = run / "models" / name
    elif INVENTORY.is_file():
        sources = {r["weights_sha256"]: Path(r["source"]) for r in read_json(INVENTORY)}
        path = sources.get(model["sha256"])
    else:
        path = None

    if path and (path / WEIGHTS).is_file():
        verify_checkpoint(path, model)
        yield path, template
        return
    scratch = stage([RAM, run, HOME], lambda tmp: download(tmp, model))
    try:
        yield scratch / model["folder"], template
    finally:
        shutil.rmtree(scratch)
