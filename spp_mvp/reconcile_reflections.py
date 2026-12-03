"""Reconcile refused bilingual reflections into a separate matched training run."""

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from spp_mvp.data import digest, id_index, read_rows, text_digest, write_rows


def checked_metadata(path, key):
    metadata = json.loads(
        path.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )
    if metadata.get(key) != digest(path):
        raise ValueError(f"Checksum mismatch for {path.name}")
    return metadata


def source_identity(row):
    """Content and immutable source attributes shared by candidates and corpus rows."""
    return (
        row["language"],
        row["split"],
        row["token_length"],
        row["quality_score"],
        text_digest(row["text"]),
    )


def verified_cache(db, corpus_hash, selected):
    stored = db.execute("SELECT payload FROM settings").fetchall()
    if len(stored) != 1:
        raise ValueError("Expected one generator configuration in the source cache")
    settings = json.loads(stored[0][0])
    if (
        settings.get("backend") != "codex"
        or settings.get("corpus_sha256") != corpus_hash
        or set(settings.get("constitution_sha256_by_language", {})) != {"en", "fr"}
    ):
        raise ValueError("Expected a Codex bilingual cache for this corpus")
    accepted = set()
    for key, payload in db.execute("SELECT doc_id, payload FROM reflections"):
        row = json.loads(payload)
        if (
            row.get("doc_id") != key
            or not isinstance(row.get("reflection_1p"), str)
            or not row["reflection_1p"].strip()
        ):
            raise ValueError(f"Invalid cached reflection for {key}")
        accepted.add(key)
    refused = {key for (key,) in db.execute("SELECT doc_id FROM refusals")}
    if not refused:
        raise ValueError("The bilingual run has no refusals to replace")
    if accepted & refused or accepted | refused != selected:
        raise ValueError(
            "Finish the source generation pass before reconciling refusals"
        )
    return settings, refused


def substitutions(candidates, descriptors, refused, excluded, seed):
    """Use disjoint reserve IDs, preferring the closest available safety score."""
    reserves = defaultdict(list)
    positions = {}
    prefix_hashes = {}
    for row in read_rows(candidates):
        key = row["doc_id"]
        if key in positions or key not in descriptors:
            raise ValueError(f"Duplicate or unexpected candidate {key}")
        boundary = row["boundary"]
        positions[key] = boundary
        if boundary:
            prefix_hashes[key] = text_digest(row["text"][: boundary[0]])
        old = descriptors[key]
        if old["identity"] != source_identity(row):
            raise ValueError(f"Candidate and corpus differ for {key}")
        if old["annotated"] and old["insertion"] != boundary:
            raise ValueError(f"Candidate and corpus insertion points differ for {key}")
        if (
            not old["annotated"]
            and old["split"] == "train"
            and key not in excluded
            and boundary
        ):
            reserves[(old["language"], old["safety_score"])].append(key)
    if positions.keys() != descriptors.keys():
        raise ValueError("Candidate and corpus IDs differ")
    for group in reserves.values():
        group.sort(
            key=lambda key: text_digest(f"replacement-v1:{seed}:{key}"), reverse=True
        )
    # Replacements must never submit a passage already accepted or declined,
    # even when it appears at the beginning of a different source document.
    blocked_prefixes = {
        prefix_hashes[key]
        for key, row in descriptors.items()
        if key in excluded or row["annotated"]
    }
    mapping = {}
    for key in sorted(refused):
        doc = descriptors[key]
        language, score = doc["language"], doc["safety_score"]
        if score is None:
            scores = [None]
        else:
            scores = sorted(
                range(6),
                key=lambda other: (
                    (score >= 3) != (other >= 3),
                    abs(score - other),
                    other,
                ),
            )
        for other in scores:
            group = reserves[(language, other)]
            while group and prefix_hashes[group[-1]] in blocked_prefixes:
                group.pop()
            if group:
                mapping[key] = group.pop()
                blocked_prefixes.add(prefix_hashes[mapping[key]])
                break
        else:
            raise ValueError(
                f"Insufficient distinct {language} candidates with valid insertion points"
            )
    return mapping, positions


def write_corpus(source, destination, mapping, positions, summary):
    swap = {**mapping, **{replacement: key for key, replacement in mapping.items()}}
    affected = id_index(row for row in read_rows(source) if row["doc_id"] in swap)

    def rows():
        for row in read_rows(source):
            key = row["doc_id"]
            if key not in swap:
                yield row
                continue
            replacement = dict(affected[swap[key]])
            annotated = row["annotated"]
            replacement["annotated"] = annotated
            (
                replacement["reflection_position"],
                replacement["reflection_token_index"],
            ) = positions[swap[key]] if annotated else (None, None)
            if annotated:
                counts = summary[row["language"]]
                counts["annotated_source_tokens"] += (
                    replacement["token_length"] - row["token_length"]
                )
                if row["safety_score"] is not None:
                    old_flag, new_flag = (
                        row["safety_score"] >= 3,
                        replacement["safety_score"] >= 3,
                    )
                    counts["annotated_flagged_docs"] += new_flag - old_flag
                    counts["annotated_flagged_source_tokens"] += (
                        new_flag * replacement["token_length"]
                        - old_flag * row["token_length"]
                    )
            yield replacement

    write_rows(destination, rows())


def reconcile(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        raise ValueError(f"Use a fresh output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    corpus = source / "corpus.jsonl"
    candidates = source / "candidates.jsonl"
    metadata = checked_metadata(corpus, "corpus_sha256")
    pins = checked_metadata(candidates, "candidates_sha256")
    if metadata.get("candidates_sha256") != pins["candidates_sha256"]:
        raise ValueError(
            "The frozen corpus and candidates have different source checksums"
        )
    descriptors = id_index(
        {
            **{
                field: row[field]
                for field in (
                    "doc_id",
                    "annotated",
                    "language",
                    "split",
                    "safety_score",
                )
            },
            "identity": source_identity(row),
            "insertion": [row["reflection_position"], row["reflection_token_index"]],
        }
        for row in read_rows(corpus)
    )
    selected = {key for key, doc in descriptors.items() if doc["annotated"]}
    audit_path = Path("reflections/bilingual.substitutions.jsonl")
    history = []
    if metadata.get("substitutions_sha256"):
        if digest(source / audit_path) != metadata["substitutions_sha256"]:
            raise ValueError("Previous substitutions audit has changed")
        history = list(read_rows(source / audit_path))
    excluded = {row["refused_id"] for row in history}
    cache_path = Path("reflections/.bilingual.sqlite3")
    with (
        (source / "reflections/.bilingual.lock").open("a") as lock,
        tempfile.TemporaryDirectory(dir=target.parent) as temporary,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        staging = Path(temporary) / "paired"
        (staging / "reflections").mkdir(parents=True)
        with (
            closing(
                sqlite3.connect(
                    (source / cache_path).resolve().as_uri() + "?mode=ro", uri=True
                )
            ) as original,
            closing(sqlite3.connect(staging / cache_path)) as dest,
        ):
            original.backup(dest)
            settings, refused = verified_cache(
                dest, metadata["corpus_sha256"], selected
            )
            if selected & excluded:
                raise ValueError("Corpus attempts to reselect an earlier refusal")
            mapping, positions = substitutions(
                candidates, descriptors, refused, excluded, metadata["seed"]
            )
            write_corpus(
                corpus,
                staging / "corpus.jsonl",
                mapping,
                positions,
                metadata["annotation_summary"],
            )
            for key, replacement in mapping.items():
                history.append(
                    {
                        "refused_id": key,
                        "replacement_id": replacement,
                        "language": descriptors[key]["language"],
                        "source_corpus_sha256": metadata["corpus_sha256"],
                        "original_safety_score": descriptors[key]["safety_score"],
                        "replacement_safety_score": descriptors[replacement][
                            "safety_score"
                        ],
                    }
                )
            write_rows(staging / audit_path, history)
            metadata.update(
                corpus_sha256=digest(staging / "corpus.jsonl"),
                substitutions_sha256=digest(staging / audit_path),
                substitutions_count=len(history),
            )
            write_rows(staging / "corpus.metadata.json", [metadata])
            settings["corpus_sha256"] = metadata["corpus_sha256"]
            dest.execute("DELETE FROM refusals")
            dest.execute(
                "UPDATE settings SET payload = ?",
                (json.dumps(settings, sort_keys=True),),
            )
            dest.commit()
        for name in ("candidates.jsonl", "candidates.metadata.json"):
            try:
                os.link(source / name, staging / name)
            except OSError:
                shutil.copyfile(source / name, staging / name)
        shutil.copytree(source / "constitutions", staging / "constitutions")
        for language, arm in [("en", "en"), ("fr", "llm")]:
            if (
                digest(staging / "constitutions" / f"{arm}.md")
                != settings["constitution_sha256_by_language"][language]
            ):
                raise ValueError(
                    f"The {language} constitution differs from the cached generator settings"
                )
        staging.rename(target)
    return len(mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    count = reconcile(args.run_dir, args.output_dir)
    print(
        f"Prepared {count} replacement documents in {args.output_dir}. Resume bilingual generation there."
    )


if __name__ == "__main__":
    main()
