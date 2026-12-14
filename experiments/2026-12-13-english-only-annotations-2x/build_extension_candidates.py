"""Collect reflections for further pool documents from the annotation repository.

The annotation runs live in https://github.com/fdejean/ml-course-project. This script
reads their published reflection files from pinned commits of that repository
(fetched as the git remote ``florian``), keeps the documents that come from the
original 500,000-document pools and are not in the frozen 50,000-reflection set,
and writes them ordered by language, safety label and document ID.

    git remote add florian https://github.com/fdejean/ml-course-project.git
    GIT_LFS_SKIP_SMUDGE=1 git fetch florian
    PYTHONPATH=. uv run python experiments/2026-12-13-english-only-annotations-2x/build_extension_candidates.py

``spp_mvp.extend_corpus`` takes the output as ``--candidates``.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

REPOSITORY = "https://github.com/fdejean/ml-course-project"
SELECTION = (
    "9cd86ed", "experiments/2026-12-12-en-fr-100k/selected.jsonl",
)
# (commit, path, status)
SOURCES = (
    ("40cc263", "runs/aiaas-deepseek/en-fr-100k/en-safe-to25000/reflections.jsonl",
     "complete for a total of 25,000; the remaining 75,000 planned are paused"),
    ("9cd86ed", "runs/aiaas-deepseek/en-fr-100k/checkpoints/en-unsafe-2026-12-13/reflections.jsonl",
     "partial checkpoint of 75,572 in total; the run is paused"),
    ("79d9847", "runs/aiaas-deepseek/en-fr-100k/fr-unsafe/reflections.jsonl", "complete"),
    ("25f25bc", "runs/aiaas-deepseek/en-fr-100k/fr-safe/reflections.jsonl", "complete"),
)
ROOT = Path(__file__).resolve().parents[2]
REFLECTIONS = ROOT / "datasets" / "terra-100k" / "articles" / "reflections"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def blob_rows(commit, path):
    data = git("show", f"{commit}:{path}")
    return hashlib.sha256(data).hexdigest(), [
        json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-cell-cap", type=int, default=16000)
    parser.add_argument("--output", type=Path, default=REFLECTIONS / "aiaas-deepseek-extension-pool.jsonl")
    args = parser.parse_args()

    frozen = {
        json.loads(line)["doc_id"]
        for line in git("show", "HEAD:datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl")
        .decode("utf-8").splitlines()
    }
    selection_sha, selection = blob_rows(*SELECTION)
    selected = {row["doc_id"]: row for row in selection}

    cells = {}
    provenance = []
    for commit, path, status in SOURCES:
        sha, rows = blob_rows(commit, path)
        kept = Counter()
        for row in rows:
            chosen = selected.get(row["doc_id"])
            if chosen is None or (chosen["language"], chosen["unsafe"]) != (row["language"], row["unsafe"]):
                raise SystemExit(f"{path}: {row['doc_id']} is not in the frozen selection with this label")
            if not row["reflection_1p"].strip():
                raise SystemExit(f"{path}: blank reflection for {row['doc_id']}")
            if row["doc_id"] in frozen:
                raise SystemExit(f"{path}: {row['doc_id']} already has a frozen reflection")
            if chosen["source"] != "pool":
                continue
            cell = cells.setdefault((row["language"], row["unsafe"]), {})
            if row["doc_id"] in cell:
                raise SystemExit(f"{path}: duplicate reflection for {row['doc_id']}")
            cell[row["doc_id"]] = {key: row[key] for key in ("doc_id", "language", "unsafe", "reflection_1p")}
            kept[row["language"], row["unsafe"]] += 1
        provenance.append({
            "commit": git("rev-parse", commit).decode().strip(), "path": path, "status": status,
            "sha256": sha, "rows": len(rows), "pool_rows": sum(kept.values()),
        })

    counts = {}
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for language, unsafe in sorted(cells):
            rows = [cells[language, unsafe][doc_id] for doc_id in sorted(cells[language, unsafe])]
            name = f"{language}:{'unsafe' if unsafe else 'safe'}"
            counts[name] = {"available": len(rows), "written": min(len(rows), args.per_cell_cap)}
            for row in rows[: args.per_cell_cap]:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {
        "repository": REPOSITORY,
        "selection": {"commit": git("rev-parse", SELECTION[0]).decode().strip(), "path": SELECTION[1],
                      "sha256": selection_sha},
        "sources": provenance,
        "filter": "source == pool in the selection; not in aiaas-deepseek-balanced.jsonl",
        "order": "language, safety label (safe first), document ID",
        "per_cell_cap": args.per_cell_cap,
        "cells": counts,
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    with args.output.with_suffix(".metadata.json").open("w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"cells": counts, "output_sha256": metadata["output_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
