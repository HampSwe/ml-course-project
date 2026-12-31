"""Assemble the exact FineWeb annotation inventory from immutable GitHub releases."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spp_mvp.training import file_hash, read_jsonl

MANIFEST = Path(__file__).with_name("sources.json")
SOURCES = json.loads(MANIFEST.read_text())
QUOTAS = {"en": 100000, "fr": 100000, "tr": 25000, "ar": 50000}


def download(commit, path, destination, sha256=None, owner="fdejean"):
    """Resolve a Git LFS pointer if present. Install complete files atomically."""
    out = Path(destination)
    if out.exists() and sha256 and file_hash(out) == sha256:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"

        def fetch(host):
            url = f"https://{host}/{owner}/ml-course-project/{commit}/{path}"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "30",
                    "-o",
                    str(stage),
                    url,
                ],
                check=True,
            )

        fetch("raw.githubusercontent.com")
        with stage.open("rb") as f:
            pointer = f.read(512)
        if pointer.startswith(b"version https://git-lfs.github.com/spec/v1"):
            _, oid, size = pointer.decode().splitlines()
            expected = oid.removeprefix("oid sha256:")
            if sha256 and expected != sha256:
                raise ValueError(f"Unexpected LFS pointer for {path}")
            sha256 = expected
            if out.exists() and file_hash(out) == sha256:
                return out
            fetch("media.githubusercontent.com/media")
            if stage.stat().st_size != int(size.removeprefix("size ")):
                raise ValueError(f"Truncated LFS download for {path}")
        if sha256 and file_hash(stage) != sha256:
            raise ValueError(f"Checksum mismatch for {path}")
        stage.replace(out)
    return out


def fetch_inputs(cache):
    base = SOURCES["french_baseline"]
    files = {(base["commit"], base["path"]): base["sha256"]}
    for part in SOURCES["partitions"]:
        files[part["commit"], part["annotations"]] = part["sha256"]
        files[part["commit"], part["selection"]] = part["selection_sha256"]
    for rev, path, sha in SOURCES["prefixes"]:
        files[rev, path] = sha

    def resolve(item):
        rev, path = item
        return download(rev, path, cache / rev / path, files[item])

    with ThreadPoolExecutor(4) as pool:
        return dict(zip(files, pool.map(resolve, files), strict=True))


def assemble(paths, output):
    base = SOURCES["french_baseline"]
    baseline = paths[base["commit"], base["path"]]
    prefixes = {}
    for rev, path, sha in SOURCES["prefixes"]:
        for row in read_jsonl(paths[rev, path]):
            key, prefix = row["doc_id"], row["prefix"]
            if not prefix:
                raise ValueError(f"Empty prefix for {key}")
            pair = len(prefix), hashlib.sha256(prefix.encode()).hexdigest()
            if prefixes.setdefault(key, pair) != pair:
                raise ValueError(f"Conflicting prefixes for {key}")
    seen = set()
    partitions = {}
    with output.open("x", encoding="utf-8") as sink:
        for part in SOURCES["partitions"]:
            rev, lang, bad = part["commit"], part["language"], part["unsafe"]
            selection = paths[rev, part["selection"]]
            if selection.suffix == ".jsonl":
                ids = [r["doc_id"] for r in read_jsonl(selection) if r["unsafe"] is bad]
            else:
                ids = selection.read_text().splitlines()
            if (
                len(set(ids)) != len(ids)
                or len(ids) != part["count"]
                or len(ids) != QUOTAS[lang]
            ):
                raise ValueError(f"Invalid ID manifest for {lang}/{bad}")
            replies = {}
            inputs = [paths[rev, part["annotations"]]]
            if lang == "fr":
                inputs.append(baseline)
            for path in inputs:
                for r in read_jsonl(path):
                    if path == baseline and (
                        r["language"] != lang or r["unsafe"] is not bad
                    ):
                        continue
                    k = r["doc_id"]
                    if (
                        not k.startswith(lang + ":")
                        or r.get("language", lang) != lang
                        or r["unsafe"] is not bad
                        or not r["reflection_1p"].strip()
                        or k in replies
                        or k in seen
                    ):
                        raise ValueError(f"Invalid or repeated annotation {k}")
                    replies[k] = r["reflection_1p"]
            if set(ids) != replies.keys():
                raise ValueError(f"Selection mismatch for {lang}/{bad}")
            seen.update(ids)
            ordered = hashlib.sha256()
            for key in ids:
                ordered.update((key + "\n").encode())
                row = {
                    "doc_id": key,
                    "language": lang,
                    "unsafe": bad,
                    "reflection_1p": replies[key],
                }
                if key in prefixes:
                    row["reflection_position"], row["prefix_sha256"] = prefixes[key]
                print(json.dumps(row, ensure_ascii=False), file=sink)
            partitions[lang + ("-unsafe" if bad else "-safe")] = {
                "count": len(ids),
                "ids_sha256": ordered.hexdigest(),
            }
    if len(seen) != 2 * sum(QUOTAS.values()) or len(partitions) != 2 * len(QUOTAS):
        raise ValueError("Incomplete FineWeb inventory")
    return partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    dest = args.output_dir
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    paths = fetch_inputs(args.cache_dir)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "inventory"
        stage.mkdir()
        out = stage / "annotations.jsonl"
        parts = assemble(paths, out)
        receipt = {
            "sources_sha256": file_hash(MANIFEST),
            "partitions": parts,
            "annotations_sha256": file_hash(out),
            "inputs": {
                f"{rev}/{name}": file_hash(p) for (rev, name), p in paths.items()
            },
        }
        (stage / "inventory.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(dest)


if __name__ == "__main__":
    main()
