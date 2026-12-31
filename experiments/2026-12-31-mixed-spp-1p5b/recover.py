"""Recover complete articles by annotation ID. Only --replay permits network reads."""

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "176fa06c89fc9d8a2d8ae8944cdfe036952ef472"
TERRA = "datasets/terra-100k/articles/corpus.jsonl"
TERRA_SHA = "3934e3125630b6e13eb1ef1575d222f51ee7749e1e948c9b20ead4d8d0763a43"
FLAGGED = {
    "en": "74d5586dc7e83cda2673dbaa1d56a58a3e5fe6dcb950420553f8ea4e7fbe4b39",
    "fr": "d09784e27554e25a3a39d560348c60c06fa966861e371c4e9fdcb02fd35c8312",
}
CHUNKS = "experiments/2026-12-27-arabic-haiku-transfer/chunks.json"
CHUNKS_SHA = "3a4276339388b04deca1f6524ea087e59e7221c822cf3b22044d40719df4b6c2"
HQ_PLUS = "146690ef88e86e6d728a03ea6f6d85037d8cf9fa"
# Keep the original draw size even if only a handful of IDs are missing.
DRAWS = [
    ("en", "data/*/*.parquet", 2026, 500_000, 1000),
    ("fr", "fra_Latn/*.parquet", 2026, 500_000, 1000),
    ("tr", "tur_Latn/*.parquet", 42, 250_000, 100),
    ("tr", "tur_Latn/*.parquet", 43, 220_000, 100),
    ("ar", "arb_Arab/*.parquet", 20261228, 3_000_000, 1000),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sample(language, pattern, seed, count, per_group, dataset, revision):
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    sys.path.insert(0, str(ROOT))
    from spp_mvp.safety import parquet_files, sample_documents

    fs = HfFileSystem()

    class Reader:
        # Retry the exact row group, never reroll the seeded draw.
        def __init__(self, path):
            self.path = path
            self.stream = None
            self.load()

        def close(self):
            if self.stream is not None:
                self.stream.close()
                self.stream = None

        def load(self, group=None, columns=None):
            for attempt in range(4):
                try:
                    if self.stream is None:
                        self.stream = fs.open(self.path, "rb")
                        self.parquet = ParquetFile(self.stream, pre_buffer=False)
                        self.metadata = self.parquet.metadata
                        self.schema_arrow = self.parquet.schema_arrow
                    if group is None:
                        return
                    return self.parquet.read_row_group(group, columns=columns)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.close()
                    if attempt == 3:
                        raise OSError(
                            f"Parquet read failed for group {group} ({type(exc).__name__})"
                        ) from None
                    time.sleep(2**attempt)

        def read_row_group(self, group, columns):
            return self.load(group, columns)

    @contextmanager
    def opened(path):
        reader = Reader(path)
        try:
            yield reader
        finally:
            reader.close()

    class Progress:
        def advance(self):
            pass

    files = parquet_files(fs, dataset, pattern, revision)
    yield from sample_documents(
        opened, files, language, count, per_group, random.Random(seed), Progress()
    )


def replay(cache, missing, consume):
    from inputs import download

    def fetch(path, sha):
        dest = cache / COMMIT / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        return download(COMMIT, path, dest, sha256=sha)

    def archive(path, sha, languages):
        source = ROOT / path
        if not source.exists() or digest(source) != sha:
            source = fetch(path, sha)
        consume(
            rows(source), languages, {"commit": COMMIT, "path": path, "sha256": sha}
        )

    if missing["en"] or missing["fr"]:
        archive(TERRA, TERRA_SHA, ("en", "fr"))
    for lang, sha in FLAGGED.items():
        if missing[lang]:
            archive(f"runs/safety/{lang}-flagged-0.8.unsafe.jsonl", sha, (lang,))
    if missing["ar"]:
        for chunk in json.loads(fetch(CHUNKS, CHUNKS_SHA).read_text()):
            if not missing["ar"]:
                break
            archive(
                "runs/safety/" + chunk["source_filename"],
                chunk["source_sha256"],
                ("ar",),
            )
    for lang, pattern, seed, count, per_group in DRAWS:
        if not missing[lang]:
            continue
        spec = {
            "language": lang,
            "pattern": pattern,
            "seed": seed,
            "count": count,
            "per_group": per_group,
        }
        if lang == "en":
            spec.update(
                dataset="epfml/FineWeb-HQ",
                revision="e58199cdd52438d94405df1a4d8630cc5f13bf84",
            )
        else:
            spec.update(dataset="epfml/FineWeb2-HQ-Plus", revision=HQ_PLUS)
        consume(sample(**spec), (lang,), spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source", action="append", type=Path, default=[])
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    prefixes = {}
    missing = {lang: set() for lang in ("en", "fr", "ar", "tr")}
    for row in rows(args.annotations):
        key, lang = row["doc_id"], row["language"]
        if (
            lang not in missing
            or not key.startswith(lang + ":")
            or key in missing[lang]
        ):
            raise ValueError(f"Invalid or duplicate annotation ID {key}")
        missing[lang].add(key)
        if "prefix_sha256" in row:
            prefixes[key] = row["reflection_position"], row["prefix_sha256"]
    if not any(missing.values()):
        raise ValueError("Empty annotation selection")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    partial = out / "articles.partial.jsonl"
    records = []
    with partial.open("x", encoding="utf-8") as output:

        def consume(source, languages, info):
            matched = 0
            for row in source:
                key = row["doc_id"]
                lang = key.partition(":")[0]
                if lang not in languages or key not in missing[lang]:
                    continue
                text = row["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Invalid text for {key}")
                if key in prefixes:
                    offset, expected = prefixes[key]
                    if (
                        not 0 < offset < len(text)
                        or hashlib.sha256(text[:offset].encode()).hexdigest()
                        != expected
                    ):
                        raise ValueError(
                            f"Full text does not match annotation prefix for {key}"
                        )
                output.write(
                    json.dumps({"doc_id": key, "text": text}, ensure_ascii=False) + "\n"
                )
                missing[lang].remove(key)
                matched += 1
                if not missing[lang] and not any(missing[k] for k in languages):
                    break
            records.append(dict(**info, matched=matched))

        for path in args.source:
            if not any(missing.values()):
                break
            consume(rows(path), missing, {"path": path.name, "sha256": digest(path)})
        if args.replay and any(missing.values()):
            replay(args.cache_dir or out / "cache", missing, consume)
    gaps = {lang: len(ids) for lang, ids in missing.items() if ids}
    if gaps:
        raise ValueError(
            f"Missing full article texts {gaps}. Supply --source or use --replay."
        )
    provenance = {
        "annotations_sha256": digest(args.annotations),
        "articles_sha256": digest(partial),
        "sources": records,
        "sampler_sha256": digest(ROOT / "spp_mvp/safety.py"),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    partial.rename(out / "articles.jsonl")


if __name__ == "__main__":
    main()
