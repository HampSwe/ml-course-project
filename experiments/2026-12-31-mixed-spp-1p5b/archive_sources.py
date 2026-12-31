"""Restore the two frozen pre-replay article streams, preserving source order."""

import argparse
import hashlib
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path

from inputs import download
from recover import (
    CHUNKS,
    CHUNKS_SHA,
    COMMIT,
    FLAGGED,
    ROOT,
    TERRA,
    TERRA_SHA,
    digest,
    rows,
)

PENDING = "runs/aiaas-deepseek/arabic-total50k/pending.jsonl"
PENDING_SHA = "42996f4cd64c6cf5dc9d20ffe894a792bcc453e974dfce8f44ef70d0f33f96e7"
EXPECTED = {
    "ef-work": "545818c39042badc55c4cebe126864eb184d4481f9156a41cb93490f7ae68792",
    "ar-work": "6a4e3da01cd5c5bf3de0bcfe266022529b417ed0d01a814d2a35b6bf5f7af609",
}


def local_lfs(path, sha):
    """Only smudge pinned JSONL pointers whose objects are already present."""
    if not path.is_file() or path.stat().st_size > 512:
        return None
    if f"oid sha256:{sha}" not in path.read_text().splitlines():
        return None
    try:
        env = subprocess.check_output(["git", "lfs", "env"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in env.splitlines():
        if line.startswith("LocalMediaDir="):
            obj = Path(line.partition("=")[2]) / sha[:2] / sha[2:4] / sha
            if obj.is_file() and digest(obj) == sha:
                return obj
    return None


def smudged_rows(path, sha):
    checksum = hashlib.sha256()
    with (
        path.open("rb") as pointer,
        subprocess.Popen(
            ["git", "lfs", "smudge"],
            cwd=ROOT,
            stdin=pointer,
            stdout=subprocess.PIPE,
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "0"},
        ) as proc,
    ):
        for line in proc.stdout:
            checksum.update(line)
            yield json.loads(line)
        if proc.wait() or checksum.hexdigest() != sha:
            raise ValueError(f"Git LFS stream mismatch for {path.name}")


def resolve(path, sha, cache, offline):
    for candidate in (ROOT / path, cache / Path(path).name):
        if candidate.is_file() and digest(candidate) == sha:
            return candidate
    if offline:
        raise FileNotFoundError(f"No local copy matching the pinned hash for {path}")
    return download(COMMIT, path, cache / Path(path).name, sha256=sha)


def sources(group, cache, offline):
    if group == "ef-work":
        yield TERRA, TERRA_SHA, False
        for lang in ("en", "fr"):
            yield f"runs/safety/{lang}-flagged-0.8.unsafe.jsonl", FLAGGED[lang], False
    else:
        manifest = resolve(CHUNKS, CHUNKS_SHA, cache, offline)
        for chunk in json.loads(manifest.read_text()):
            yield (
                "runs/safety/" + chunk["source_filename"],
                chunk["source_sha256"],
                False,
            )
        # The last classification batch was exported in inventory order.
        yield PENDING, PENDING_SHA, True


def restore(group, directory, selected, verify):
    partial = directory / "articles.partial.jsonl"
    if not verify:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache = directory / "cache"
    checksum = hashlib.sha256()
    records = []
    with nullcontext() if verify else partial.open("xb") as sink:
        for path, sha, reorder in sources(group, cache, verify):
            local = ROOT / path
            if group == "ef-work" and local_lfs(local, sha):
                stream = smudged_rows(local, sha)
            else:
                stream = rows(resolve(path, sha, cache, verify))
            if reorder:
                pending = {doc["doc_id"]: doc for doc in stream}
                stream = (pending[key] for key in selected if key in pending)
                # Materialize only the small batch before deleting matched keys.
                stream = list(stream)
            matched = 0
            for doc in stream:
                key = doc["doc_id"]
                if key not in selected:
                    continue
                text = doc["text"]
                offset, expected = selected.pop(key)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Missing full text for {key}")
                if expected and (
                    not 0 < offset < len(text)
                    or hashlib.sha256(text[:offset].encode()).hexdigest() != expected
                ):
                    raise ValueError(f"Prefix mismatch for {key}")
                line = json.dumps({"doc_id": key, "text": text}, ensure_ascii=False)
                data = (line + "\n").encode()
                checksum.update(data)
                if sink is not None:
                    sink.write(data)
                matched += 1
            records.append({"path": path, "sha256": sha, "matched": matched})
    if checksum.hexdigest() != EXPECTED[group]:
        raise ValueError(
            f"Recovered stream differs for {group}: {checksum.hexdigest()}"
        )
    if not verify:
        receipt = {
            "annotations_sha256": inventory_sha(),
            "articles_sha256": checksum.hexdigest(),
            "commit": COMMIT,
            "sources": records,
            "remaining": len(selected),
        }
        if group == "ar-work":
            receipt["chunks_sha256"] = CHUNKS_SHA
        (directory / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
        partial.rename(directory / "articles.jsonl")
    print(group, checksum.hexdigest(), flush=True)


def inventory_sha():
    return json.loads(Path(__file__).with_name("inventory.json").read_text())[
        "annotations_sha256"
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check streams offline without writing any files.",
    )
    args = parser.parse_args()
    os.umask(0o077)
    inventory = args.run_dir / "inventory/annotations.jsonl"
    if digest(inventory) != inventory_sha():
        raise ValueError("Expected the frozen mixed SPP annotation inventory")
    selections = {group: {} for group in EXPECTED}
    for row in rows(inventory):
        if row["language"] == "tr":
            continue
        group = "ar-work" if row["language"] == "ar" else "ef-work"
        selections[group][row["doc_id"]] = (
            row.get("reflection_position"),
            row.get("prefix_sha256"),
        )
    for group, selected in selections.items():
        restore(group, args.run_dir / group, selected, args.verify_only)


if __name__ == "__main__":
    main()
