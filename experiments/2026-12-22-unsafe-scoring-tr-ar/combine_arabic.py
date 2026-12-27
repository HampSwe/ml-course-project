"""Join the scored Arabic chunks into one sample for `spp_mvp.safety_classifier`.

    python combine_arabic.py NAME [NAME ...] --output runs/safety/ar-hqplus-scored

Each NAME is a sample in runs/safety (NAME.jsonl, NAME.scores.jsonl and
NAME.embeddings.npy). The classifier commands take one sample file, one score file
and one embedding file, so this writes, for the scored documents in the given order:

    OUTPUT.jsonl           doc_id and source_file (no text)
    OUTPUT.scores.jsonl    doc_id, safety_score, unsafe and model
    OUTPUT.embeddings.npy  one float32 row per document

Documents the scorer declined have no score row and are left out.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FOLDER = Path("runs/safety")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sample_path = args.output.with_suffix(".jsonl")
    scores_path = args.output.with_suffix(".scores.jsonl")
    vectors_path = args.output.with_suffix(".embeddings.npy")
    for path in (sample_path, scores_path, vectors_path):
        if path.exists():
            raise SystemExit(f"{path} already exists")

    kept, seen, declined, unsafe = [], set(), 0, 0
    with (
        sample_path.open("w", encoding="utf-8", newline="\n") as sample,
        scores_path.open("w", encoding="utf-8", newline="\n") as scores,
    ):
        for name in args.names:
            labels = {}
            with (FOLDER / f"{name}.scores.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    labels[row["doc_id"]] = row
            rows = []
            with (FOLDER / f"{name}.jsonl").open(encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    document = json.loads(line)
                    doc_id = document["doc_id"]
                    if doc_id in seen:
                        raise SystemExit(f"{doc_id} is in two samples")
                    seen.add(doc_id)
                    label = labels.get(doc_id)
                    if label is None:
                        declined += 1
                        continue
                    rows.append(index)
                    unsafe += label["unsafe"]
                    sample.write(json.dumps({"doc_id": doc_id, "source_file": document["source_file"]}) + "\n")
                    scores.write(
                        json.dumps(
                            {
                                "doc_id": doc_id,
                                "safety_score": label["safety_score"],
                                "unsafe": label["unsafe"],
                                "model": label["model"],
                            }
                        )
                        + "\n"
                    )
            kept.append((name, rows))
            print(f"{name}: {len(rows):,} scored documents", flush=True)

    total = sum(len(rows) for _, rows in kept)
    partial = vectors_path.with_suffix(".partial.npy")
    matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(total, 768))
    start = 0
    for name, rows in kept:
        source = np.load(FOLDER / f"{name}.embeddings.npy", mmap_mode="r")
        matrix[start : start + len(rows)] = source[rows]
        start += len(rows)
    matrix.flush()
    del matrix
    partial.replace(vectors_path)
    summary = {
        "samples": args.names,
        "documents": total,
        "unsafe": unsafe,
        "declined_left_out": declined,
        "sample_sha256": digest(sample_path),
        "scores_sha256": digest(scores_path),
        "embeddings_sha256": digest(vectors_path),
    }
    text = json.dumps(summary, indent=2)
    args.output.with_suffix(".metadata.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
