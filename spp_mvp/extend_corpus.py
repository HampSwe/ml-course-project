"""Mark more documents of a finalized corpus as annotated.

The finalized corpus already holds every pool document, and a reflection is written
for a prefix that depends only on the document ID, its text, the tokenizer, the seed
and the insertion cap. So further pool documents that have a reflection can be
marked in place, without rebuilding the pool:

    python -m spp_mvp.extend_corpus \
        --corpus-dir /work/cs-433/safemulti/inputs/finalized-corpus \
        --reflections datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl \
        --candidates datasets/terra-100k/articles/reflections/aiaas-deepseek-extension-pool.jsonl \
        --add-per-label 12500 \
        --output-dir /scratch/$USER/corpora/finalized-2x

For each language and safety label, the first ``--add-per-label`` candidates, in
file order, that are unmarked training documents of the corpus with a usable
insertion boundary are marked. The output directory receives the new corpus and its
manifest, the reflection file for exactly the marked documents, the added IDs and a
summary with checksums. Rows keep their order and every other field.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from spp_mvp.data import digest, pinned_tokenizer_file, read_rows, token_boundary, upstream, write_file

LANGUAGES = ("en", "fr")
LABELS = {False: "safe", True: "unsafe"}
CELLS = tuple((language, unsafe) for language in LANGUAGES for unsafe in (False, True))


def cell_name(cell):
    return f"{cell[0]}:{LABELS[cell[1]]}"


def read_candidates(path, base_ids):
    """Return candidate reflection rows by cell, in file order."""
    by_cell = {cell: [] for cell in CELLS}
    seen = set()
    for row in read_rows(path):
        doc_id, language, unsafe = row["doc_id"], row["language"], row["unsafe"]
        if (
            language not in LANGUAGES
            or not doc_id.startswith(f"{language}:")
            or type(unsafe) is not bool
            or not isinstance(row["reflection_1p"], str)
            or not row["reflection_1p"].strip()
        ):
            raise ValueError(f"{path}: invalid candidate reflection for {doc_id}")
        if doc_id in seen or doc_id in base_ids:
            raise ValueError(f"{path}: {doc_id} is duplicated or already has a base reflection")
        seen.add(doc_id)
        by_cell[language, unsafe].append(row)
    return by_cell


def boundary(row, tokenizer, sampler, seed, insertion_cap):
    """The insertion point `spp_mvp.data sample` computes for a candidate document."""
    text = row["text"]
    encoded = tokenizer.encode(text, add_special_tokens=False)
    limit = min(insertion_cap, len(encoded.ids))
    if limit <= 1:
        return None
    target = sampler(limit, random.Random(f"{seed}_{row['doc_id']}"))
    return token_boundary(text, encoded, tokenizer, target, limit)


def choose(by_cell, boundaries, targets):
    """Take the first eligible candidates of each cell; fail on any shortfall."""
    chosen = {}
    report = {}
    for cell in CELLS:
        eligible = [row for row in by_cell[cell] if boundaries.get(row["doc_id"])]
        report[cell_name(cell)] = {
            "candidates": len(by_cell[cell]),
            "unmarked_in_corpus": sum(row["doc_id"] in boundaries for row in by_cell[cell]),
            "eligible": len(eligible),
            "added": targets[cell],
        }
        if len(eligible) < targets[cell]:
            raise ValueError(
                f"{cell_name(cell)}: {targets[cell]} documents requested, {len(eligible)} eligible "
                f"({len(by_cell[cell])} candidates, "
                f"{report[cell_name(cell)]['unmarked_in_corpus']} unmarked in the corpus)"
            )
        chosen[cell] = eligible[: targets[cell]]
    return chosen, report


def extend(corpus_dir, reflections_path, candidates_path, targets, output_dir, tokenizer, sampler,
           tokenizer_sha256, verify_marked=2000):
    corpus_path = corpus_dir / "corpus.jsonl"
    metadata = json.loads((corpus_dir / "corpus.metadata.json").read_text(encoding="utf-8"))
    if metadata["corpus_sha256"] != digest(corpus_path):
        raise ValueError(f"{corpus_path}: checksum does not match its manifest")
    if metadata.get("tokenizer_sha256", metadata.get("tokenizer_pin")) != tokenizer_sha256:
        raise ValueError("The corpus was built with a different tokenizer")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")

    base = {}
    for row in read_rows(reflections_path):
        if row["doc_id"] in base:
            raise ValueError(f"{reflections_path}: duplicate reflection for {row['doc_id']}")
        base[row["doc_id"]] = row
    by_cell = read_candidates(candidates_path, base.keys())
    wanted = {row["doc_id"] for rows in by_cell.values() for row in rows}

    # Pass 1: check the base marking and find the candidates that can be marked.
    # Recomputing stored insertion points of marked documents shows that this
    # tokenizer, seed and cap reproduce the points the corpus was built with.
    marked = set()
    boundaries = {}
    for row in read_rows(corpus_path):
        doc_id = row["doc_id"]
        if row["annotated"]:
            if len(marked) < verify_marked:
                stored = (row["reflection_position"], row["reflection_token_index"])
                found = boundary(row, tokenizer, sampler, metadata["seed"], metadata["insertion_cap"])
                if found != stored:
                    raise ValueError(
                        f"{doc_id}: recomputed insertion point {found} differs from the stored {stored}"
                    )
            marked.add(doc_id)
        elif doc_id in wanted and row["split"] == "train":
            if doc_id in boundaries:
                raise ValueError(f"{corpus_path}: duplicate document {doc_id}")
            boundaries[doc_id] = boundary(
                row, tokenizer, sampler, metadata["seed"], metadata["insertion_cap"]
            )
    if marked != base.keys():
        raise ValueError("The base reflections do not match the marked documents of the corpus")

    chosen, report = choose(by_cell, boundaries, targets)
    added = {row["doc_id"]: boundaries[row["doc_id"]] for rows in chosen.values() for row in rows}

    # Pass 2: rewrite the corpus with the added markings.
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        language: {"training_docs": 0, "annotated_docs": 0, "annotated_source_tokens": 0}
        for language in LANGUAGES
    }

    def rows():
        for row in read_rows(corpus_path):
            if row["doc_id"] in added:
                row["annotated"] = True
                row["reflection_position"], row["reflection_token_index"] = added[row["doc_id"]]
            counts = summary[row["language"]]
            counts["training_docs"] += row["split"] == "train"
            if row["annotated"]:
                counts["annotated_docs"] += 1
                counts["annotated_source_tokens"] += row["token_length"]
            yield json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"

    target = output_dir / "corpus.jsonl"
    write_file(target, rows())

    reflections = output_dir / "reflections.jsonl"
    extension_rows = [row for cell in CELLS for row in chosen[cell]]
    write_file(
        reflections,
        (json.dumps(row, ensure_ascii=False) + "\n" for row in [*base.values(), *extension_rows]),
    )
    id_files = {}
    for cell in CELLS:
        path = output_dir / f"added-ids.{cell[0]}-{LABELS[cell[1]]}.txt"
        write_file(path, (row["doc_id"] + "\n" for row in chosen[cell]))
        id_files[path.name] = digest(path)

    extension = {
        "base_corpus_sha256": metadata["corpus_sha256"],
        "base_reflections_sha256": digest(reflections_path),
        "candidates_sha256": digest(candidates_path),
        "base_marked": dict(sorted(Counter(doc_id[:2] for doc_id in marked).items())),
        "base_insertion_points_recomputed": min(verify_marked, len(marked)),
        "cells": report,
        "added_ids_sha256": id_files,
        "reflections_sha256": digest(reflections),
        "reflections": len(base) + len(extension_rows),
    }
    old_summary = metadata.get("annotation_summary", {})
    new_metadata = {
        **metadata,
        "corpus_sha256": digest(target),
        "annotation_selection": "explicit-ids-extended",
        "annotation_summary": {
            language: {**old_summary.get(language, {}), **summary[language]} for language in LANGUAGES
        },
        "extension": extension,
    }
    write_file(
        output_dir / "corpus.metadata.json",
        [json.dumps(new_metadata, ensure_ascii=False, sort_keys=True) + "\n"],
    )
    return new_metadata


def parse_targets(per_label, overrides):
    targets = {cell: per_label for cell in CELLS}
    names = {cell_name(cell): cell for cell in CELLS}
    for item in overrides or ():
        name, _, value = item.partition("=")
        if name not in names or not value.isdigit():
            raise ValueError(f"--add takes {'|'.join(names)}=COUNT, got {item!r}")
        targets[names[name]] = int(value)
    if per_label is None and len(overrides or ()) != len(CELLS):
        raise ValueError("Give --add-per-label, or --add for all four language:label cells")
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--reflections", type=Path, required=True,
                        help="Reflections of the documents the corpus already marks")
    parser.add_argument("--candidates", type=Path, required=True,
                        help="Ordered reflections for further documents")
    parser.add_argument("--add-per-label", type=int,
                        help="Documents to add for each language and safety label")
    parser.add_argument("--add", nargs="+", metavar="LANG:LABEL=COUNT",
                        help="Override one cell, for example en:safe=0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-marked", type=int, default=2000,
                        help="Recompute this many stored insertion points as a consistency check")
    parser.add_argument("--tokenizer", default="swiss-ai/Apertus-v1.1-0.5B")
    parser.add_argument("--tokenizer-revision", default="1b7276176e564fc0cc7d7c3b991a8d653c8b8792")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    upstream()
    from pipeline.tokenizer import _sample_tok_idx

    vocab, _ = pinned_tokenizer_file(args.tokenizer, args.tokenizer_revision)
    metadata = extend(
        args.corpus_dir, args.reflections, args.candidates,
        parse_targets(args.add_per_label, args.add), args.output_dir,
        Tokenizer.from_file(str(vocab)), _sample_tok_idx, digest(vocab), args.verify_marked,
    )
    print(json.dumps(
        {key: metadata[key] for key in ("corpus_sha256", "annotation_summary", "extension")}, indent=2
    ))


if __name__ == "__main__":
    main()
