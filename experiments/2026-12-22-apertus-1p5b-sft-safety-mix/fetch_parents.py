"""Download and verify the two 2.5-epoch mid-training checkpoints from the Hub.

Run on a login node. The SFT jobs then read `RUN/parents` offline.
"""

import argparse
import json
from pathlib import Path

from spp_mvp.training import file_hash

REPO = "multisafe/multisafe-apertus-1.5b"
REVISION = "4261b05ea26e481005fc47fa8fd9676c35b166cb"
TOKENIZER_SHA256 = "be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638"
# Weight hashes from checkpoints.json at REVISION (mid-training step 2,862, before SFT).
PARENTS = {
    "plain": {
        "folder": "midtraining/plain/step-2862",
        "weights_sha256": "20b8779c5ac96879b96333f5449db7f40fc53411e4fbb45570a395d7f8a3269e",
    },
    "reflections": {
        "folder": "midtraining/reflections/step-2862",
        "weights_sha256": "8ab6f8cc7da844057e1f5dcc0db157f15a02bef0c6a52339fba0a00c26da17a9",
    },
}
FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def verify(root):
    """Return the receipt for parents that are complete and match the pinned hashes."""
    receipt = {"repo": REPO, "revision": REVISION, "parents": {}}
    for arm, parent in PARENTS.items():
        directory = root / parent["folder"]
        missing = [name for name in FILES if not (directory / name).is_file()]
        if missing:
            raise ValueError(f"{directory}: missing {missing}")
        hashes = {name: file_hash(directory / name) for name in FILES}
        if hashes["model.safetensors"] != parent["weights_sha256"]:
            raise ValueError(f"{arm}: weights differ from the pinned checkpoint")
        if hashes["tokenizer.json"] != TOKENIZER_SHA256:
            raise ValueError(f"{arm}: tokenizer differs from the pinned tokenizer")
        receipt["parents"][arm] = {"directory": str(directory), "sha256": hashes}
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory; parents go to RUN/parents")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.run.resolve() / "parents"
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPO,
            revision=REVISION,
            local_dir=root,
            allow_patterns=[f"{parent['folder']}/*" for parent in PARENTS.values()],
        )
    receipt = verify(root)
    path = args.run.resolve() / "parents.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != receipt:
        raise SystemExit(f"{path} records different parent files")
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    for arm, parent in receipt["parents"].items():
        print(arm, parent["sha256"]["model.safetensors"], flush=True)


if __name__ == "__main__":
    main()
