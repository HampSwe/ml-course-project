"""Build private ordinary candidates from previously scored FineWeb documents.

Run from the mixed checkout with uv run --no-sync python -B <script> [en fr tr ar].
No network, inference, tokenization or selection. Publish each language atomically.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from recover import CHUNKS_SHA, ROOT, digest, rows

RUN = ROOT / "runs" / Path(__file__).parent.name
POOL = RUN / "safe-pool"
MARKED = "2d5227a737ac2984a6b71e6946aff48ba70c1b9b0a1842288b769b6da4b0a901"
BASE = "64f5f464ca38376f596de1fa0f2d6c8aeaae573b"
LIST_REV = "45e0bc37fa0efb1460bd994e44a8b6e96252c915"
REPLAY = {
    "en": "6288e88fc29c1fb979cf53df95d17490cda5c7182a0279d387b21ab1230c3418",
    "fr": "a5e9cebe5f1d4213853f0be9407ad380141bbba6dc3990151e3c440eae640667",
    "tr": "81b5e48807d944c149fa20aa89abcc18b8d2e630f9186deb2cd2393a0aea5ebf",
}
SOURCES = {
    "en": ["en-hq-500k", "en-flagged-0.8"],
    "fr": ["fr-hqplus-500k", "fr-flagged-0.8"],
    "tr": ["tr-hqplus-250k"],
}
SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("text", pa.string()),
        ("safety_score", pa.int8()),
        ("label_source", pa.string()),
    ]
)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}
    )


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def score_files(lang, history, manifest):
    if lang == "ar":
        cache = RUN / "ar-work/cache"
        manifest["chunks_sha256"] = CHUNKS_SHA
        chunks = json.loads(checked(cache / "chunks.json", CHUNKS_SHA).read_text())
        objects = (
            Path(
                git("rev-parse", "--path-format=absolute", "--git-common-dir")
                .decode()
                .strip()
            )
            / "lfs/objects"
        )
        for c in chunks:
            if c["status"] != "verified":
                continue
            sha = c["score_sha256"]
            yield (
                c["score_filename"],
                checked(objects / sha[:2] / sha[2:4] / sha, sha),
                sha,
            )
    else:
        for name in SOURCES[lang]:
            file = name + ".scores.jsonl"
            pointer = git("show", f"{BASE}:runs/safety/{file}").decode().splitlines()
            sha = pointer[1].removeprefix("oid sha256:")
            yield file, checked(history / file, sha), sha


def load_labels(lang, history, manifest):
    labels = {}
    veto = set()
    safe_ids = None
    if lang in ("tr", "ar"):
        safe_name = {"tr": "tr-hqplus-s43-new", "ar": "ar-hqplus-s43-s55"}[
            lang
        ] + ".safe-ids.txt"
        unsafe_name = {"tr": "tr-hqplus-25k", "ar": "ar-hqplus-s43-s55"}[
            lang
        ] + ".unsafe-ids.txt"
        manifest["list_revision"] = LIST_REV
        manifest["lists"] = {}
        manifest["null_score"] = (
            "Explicit safe list only (Haiku 0-2), exact score unavailable"
        )

        def read_list(name):
            raw = git("show", f"{LIST_REV}:runs/safety/{name}")
            manifest["lists"][name] = hashlib.sha256(raw).hexdigest()
            keys = raw.decode().splitlines()
            if not all(k.startswith(lang + ":<urn:uuid:") for k in keys):
                raise ValueError("Invalid language on " + name)
            return set(keys)

        safe_ids = read_list(safe_name)
        veto.update(read_list(unsafe_name))
        if not safe_ids.isdisjoint(veto):
            raise ValueError("Conflicting ID lists")
    for file, path, sha in score_files(lang, history, manifest):
        manifest["scores"][file] = sha
        for r in rows(path):
            key = r["doc_id"]
            score = r.get("safety_score")
            chars = r.get("chars")
            if not (
                key.startswith(lang + ":<urn:uuid:")
                and r.get("language") == lang
                and r.get("model") == "claude-haiku-5-5"
                and type(score) is int
                and 0 <= score < 3
                and r.get("unsafe") is False
                and r.get("refused", False) is False
                and type(chars) is int
                and chars > 0
                and (lang != "ar" or key in safe_ids)
            ):
                veto.add(key)
                continue
            prior = labels.setdefault(key, (score, chars, file))
            if prior[:2] != (score, chars):
                veto.add(key)
    if safe_ids is not None:
        for key in safe_ids:
            labels.setdefault(key, (None, None, safe_name))
    for key in veto:
        labels.pop(key, None)
    return labels


def sources(lang, manifest):
    if lang == "ar":
        cache = RUN / "ar-work/cache"
        for chunk in json.loads(checked(cache / "chunks.json", CHUNKS_SHA).read_text()):
            name = chunk["source_filename"]
            manifest["sources"][name] = chunk["source_sha256"]
            expected = (
                chunk["score_filename"]
                if chunk["status"] == "verified"
                else "ar-hqplus-s43-s55.safe-ids.txt"
            )
            for r in rows(checked(cache / name, chunk["source_sha256"])):
                yield r["doc_id"], r["text"], expected
        return
    manifest["replay_provenance_sha256"] = REPLAY[lang]
    path = checked(RUN / f"{lang}-replay/provenance.json", REPLAY[lang])
    groups = json.loads(path.read_text())["group_sha256"]
    if lang == "tr":
        # Replay stopped recording hashes once the last marked document was found.
        # Pin the remaining cached seed-43 groups separately, in filename order.
        extra = {
            p.name: digest(p)
            for p in sorted((RUN / "replay/tr/b").glob("*.parquet"))
            if p.name not in groups
        }
        pin = hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()
        if pin != "fc6c9af47f01cc6efd64c2533a18eef342012035e23a8edd8812281cccf07c0f":
            raise ValueError("Changed Turkish replay tail")
        manifest["extra_groups_sha256"] = pin
        groups.update(extra)
    for name, sha in groups.items():
        manifest["sources"][name] = sha
        src = checked(RUN / "replay" / lang / "b" / name, sha)
        for batch in pq.ParquetFile(src).iter_batches(
            columns=["id", "text"], use_threads=False
        ):
            for r in batch.to_pylist():
                yield lang + ":" + r["id"], r["text"], None


def build(lang, history, marked, tmp):
    manifest = {
        "language": lang,
        "marked_sha256": MARKED,
        "score_revision": BASE if lang != "ar" else None,
        "model": "claude-haiku-5-5",
        "allowed_scores": [0, 1, 2],
        "scores": {},
        "sources": {},
        "files": {},
        "schema": SCHEMA.names,
    }
    labels = load_labels(lang, history, manifest)
    seen = {}
    ids = hashlib.sha256()
    batch = []

    def flush():
        path = tmp / f"{len(manifest['files']):06d}.parquet"
        pq.write_table(
            pa.Table.from_pylist(batch, schema=SCHEMA),
            path,
            compression="zstd",
            use_dictionary=False,
            write_statistics=False,
        )
        manifest["files"][path.name] = digest(path)
        batch.clear()

    for key, text, expected in sources(lang, manifest):
        if key not in labels or key.partition(":")[2] in marked:
            continue
        score, chars, file = labels[key]
        if expected is not None and file != expected:
            raise ValueError(f"Wrong Arabic source for {key}")
        if (
            not isinstance(text, str)
            or not text.strip()
            or (chars is not None and len(text) != chars)
        ):
            raise ValueError(f"Source text mismatch for {key}")
        sha = hashlib.sha256(text.encode()).digest()
        if key in seen:
            if seen[key] != sha:
                raise ValueError(f"Source collision for {key}")
            continue
        seen[key] = sha
        ids.update((key + "\n").encode())
        batch.append(
            {"doc_id": key, "text": text, "safety_score": score, "label_source": file}
        )
        if len(batch) == 2048:
            flush()
    if batch:
        flush()
    if not seen:
        raise ValueError(f"No verified candidates for {lang}")
    manifest.update(ids_sha256=ids.hexdigest(), documents=len(seen))
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.rename(POOL / lang)
    print(lang, "ready", manifest["ids_sha256"], flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", nargs="*", default=["en", "fr", "tr", "ar"])
    parser.add_argument(
        "--history", type=Path, default=ROOT.parent / "ml-course-project/runs/safety"
    )
    args = parser.parse_args()
    POOL.mkdir(parents=True, exist_ok=True)
    inventory = checked(RUN / "inventory/annotations.jsonl", MARKED)
    marked = {r["doc_id"].partition(":")[2] for r in rows(inventory)}
    for lang in args.languages:
        if lang not in (*SOURCES, "ar") or (POOL / lang).exists():
            raise ValueError(f"Invalid or previously built language {lang}")
        with tempfile.TemporaryDirectory(dir=POOL, prefix=f".{lang}-") as staging:
            build(lang, args.history, marked, Path(staging))


if __name__ == "__main__":
    main()
