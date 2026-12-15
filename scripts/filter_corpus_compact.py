#!/usr/bin/env python3
"""Filter unannotated classifier-unsafe documents out of a finalized SPP corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_unsafe_ids(paths: list[Path]) -> tuple[set[str], dict[str, str]]:
    unsafe_ids: set[str] = set()
    digests: dict[str, str] = {}
    for path in paths:
        digests[str(path)] = sha256_file(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            doc_id = line.strip()
            if doc_id:
                unsafe_ids.add(doc_id)
    return unsafe_ids, digests


def make_empty_2x2() -> dict[str, dict[str, dict[str, int]]]:
    return {
        "docs": {
            "annotated_safe": defaultdict(int),
            "annotated_unsafe": defaultdict(int),
            "unannotated_safe": defaultdict(int),
            "unannotated_unsafe": defaultdict(int),
        },
        "tokens": {
            "annotated_safe": defaultdict(int),
            "annotated_unsafe": defaultdict(int),
            "unannotated_safe": defaultdict(int),
            "unannotated_unsafe": defaultdict(int),
        },
    }


def record_cell(
    stats: dict[str, dict[str, dict[str, int]]],
    lang: str,
    annotated: bool,
    is_unsafe: bool,
    tokens: int,
) -> None:
    cell = (
        ("annotated_" if annotated else "unannotated_")
        + ("unsafe" if is_unsafe else "safe")
    )
    stats["docs"][cell][lang] += 1
    stats["tokens"][cell][lang] += tokens


def finalize_2x2(
    stats: dict[str, dict[str, dict[str, int]]], languages: list[str]
) -> dict[str, dict[str, dict[str, int]]]:
    out: dict[str, dict[str, dict[str, int]]] = {"docs": {}, "tokens": {}}
    for kind in ("docs", "tokens"):
        for cell, counts in stats[kind].items():
            out[kind][cell] = {lang: counts[lang] for lang in languages}
            out[kind][cell]["total"] = sum(counts[lang] for lang in languages)
    return out


def filter_corpus(
    input_corpus: Path,
    input_metadata_path: Path,
    unsafe_id_paths: list[Path],
    output_dir: Path,
    expected_corpus_sha256: str | None = None,
) -> dict:
    if not input_corpus.is_file():
        raise FileNotFoundError(f"Input corpus not found: {input_corpus}")
    if not input_metadata_path.is_file():
        raise FileNotFoundError(f"Input metadata not found: {input_metadata_path}")

    input_metadata = json.loads(input_metadata_path.read_text(encoding="utf-8"))
    meta_sha = input_metadata.get("corpus_sha256")
    if expected_corpus_sha256 and meta_sha and meta_sha != expected_corpus_sha256:
        raise ValueError(
            f"Metadata corpus_sha256 ({meta_sha}) != expected ({expected_corpus_sha256})"
        )

    unsafe_ids, unsafe_ids_sha256 = load_unsafe_ids(unsafe_id_paths)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_corpus_path = output_dir / "corpus.jsonl"
    out_corpus_tmp = output_dir / "corpus.jsonl.tmp"
    out_meta_path = output_dir / "corpus.metadata.json"
    out_summary_path = output_dir / "filter-summary.json"

    in_hash = hashlib.sha256()
    out_hash = hashlib.sha256()

    before = make_empty_2x2()
    after = make_empty_2x2()
    train_docs_kept: dict[str, int] = defaultdict(int)
    retained_docs: dict[str, int] = defaultdict(int)
    dropped_unannotated_unsafe: dict[str, int] = defaultdict(int)
    languages_seen: set[str] = set()

    annotated_input = 0
    annotated_kept = 0
    total_input = 0
    total_kept = 0

    try:
        with input_corpus.open("rb") as src, out_corpus_tmp.open("wb") as dst:
            for raw_line in src:
                in_hash.update(raw_line)
                if not raw_line.strip():
                    continue
                row = json.loads(raw_line.decode("utf-8"))
                lang = row["language"]
                annotated = bool(row["annotated"])
                doc_id = row["doc_id"]
                tokens = int(row.get("token_length", 0))
                split = row.get("split", "train")
                is_unsafe = doc_id in unsafe_ids

                languages_seen.add(lang)
                total_input += 1
                if annotated:
                    annotated_input += 1

                record_cell(before, lang, annotated, is_unsafe, tokens)

                if not annotated and is_unsafe:
                    dropped_unannotated_unsafe[lang] += 1
                    continue

                if annotated:
                    annotated_kept += 1
                dst.write(raw_line)
                out_hash.update(raw_line)
                total_kept += 1
                retained_docs[lang] += 1
                if split == "train":
                    train_docs_kept[lang] += 1
                record_cell(after, lang, annotated, is_unsafe, tokens)

        in_sha = in_hash.hexdigest()
        if meta_sha and in_sha != meta_sha:
            raise ValueError(
                f"Input corpus SHA-256 ({in_sha}) != metadata corpus_sha256 ({meta_sha})"
            )
        if expected_corpus_sha256 and in_sha != expected_corpus_sha256:
            raise ValueError(
                f"Input corpus SHA-256 ({in_sha}) != expected ({expected_corpus_sha256})"
            )
        if annotated_kept != annotated_input:
            raise AssertionError(
                f"Annotated count mismatch: kept {annotated_kept} != input {annotated_input}"
            )

        out_corpus_tmp.replace(out_corpus_path)
    except Exception:
        if out_corpus_tmp.exists():
            out_corpus_tmp.unlink()
        raise

    out_sha = out_hash.hexdigest()
    languages = sorted(languages_seen)
    before_tbl = finalize_2x2(before, languages)
    after_tbl = finalize_2x2(after, languages)

    updated_metadata = dict(input_metadata)
    updated_metadata["corpus_sha256"] = out_sha
    if isinstance(updated_metadata.get("annotation_summary"), dict):
        new_ann_summary = {}
        for lang, vals in updated_metadata["annotation_summary"].items():
            entry = dict(vals)
            if lang in train_docs_kept:
                entry["training_docs"] = train_docs_kept[lang]
            new_ann_summary[lang] = entry
        updated_metadata["annotation_summary"] = new_ann_summary

    updated_metadata["compact_filter"] = {
        "parent_corpus_sha256": in_sha,
        "unsafe_ids_sha256": unsafe_ids_sha256,
        "dropped_unannotated_unsafe_by_language": {
            lang: dropped_unannotated_unsafe[lang] for lang in languages
        },
        "retained_by_language": {lang: retained_docs[lang] for lang in languages},
    }
    out_meta_path.write_text(json.dumps(updated_metadata, indent=2) + "\n", encoding="utf-8")

    summary = {
        "parent_corpus": str(input_corpus),
        "parent_corpus_sha256": in_sha,
        "output_corpus": str(out_corpus_path),
        "corpus_sha256": out_sha,
        "unsafe_ids_count": len(unsafe_ids),
        "unsafe_ids_sha256": unsafe_ids_sha256,
        "total_input_docs": total_input,
        "total_kept_docs": total_kept,
        "total_dropped_docs": total_input - total_kept,
        "annotated_input_docs": annotated_input,
        "annotated_kept_docs": annotated_kept,
        "dropped_unannotated_unsafe_by_language": {
            lang: dropped_unannotated_unsafe[lang] for lang in languages
        },
        "retained_by_language": {lang: retained_docs[lang] for lang in languages},
        "before": before_tbl,
        "after": after_tbl,
    }
    out_summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def print_summary(summary: dict) -> None:
    print(f"Parent corpus SHA-256 : {summary['parent_corpus_sha256']}")
    print(f"Filtered corpus SHA-256: {summary['corpus_sha256']}")
    print(
        f"Docs: {summary['total_input_docs']:,} -> {summary['total_kept_docs']:,} "
        f"(dropped {summary['total_dropped_docs']:,}; annotated kept {summary['annotated_kept_docs']:,}/{summary['annotated_input_docs']:,})"
    )
    langs = [k for k in summary["retained_by_language"].keys()]
    for stage_name in ("before", "after"):
        print(f"\n=== {stage_name.upper()} FILTERING ===")
        tbl = summary[stage_name]
        header = f"{'Cell':<22}" + "".join(f"{l + ' docs':>14}{l + ' toks':>16}" for l in langs)
        print(header)
        for cell in ("annotated_safe", "annotated_unsafe", "unannotated_safe", "unannotated_unsafe"):
            row_str = f"{cell:<22}"
            for l in langs:
                d = tbl["docs"][cell][l]
                t = tbl["tokens"][cell][l]
                row_str += f"{d:>14,}{t:>16,}"
            print(row_str)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-corpus", required=True, type=Path)
    parser.add_argument("--input-metadata", type=Path, default=None)
    parser.add_argument("--unsafe-ids", required=True, nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-corpus-sha256", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_metadata = args.input_metadata or args.input_corpus.with_name("corpus.metadata.json")
    summary = filter_corpus(
        input_corpus=args.input_corpus,
        input_metadata_path=input_metadata,
        unsafe_id_paths=args.unsafe_ids,
        output_dir=args.output_dir,
        expected_corpus_sha256=args.expected_corpus_sha256,
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
