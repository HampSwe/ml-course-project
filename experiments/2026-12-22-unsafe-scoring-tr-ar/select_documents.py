"""Select documents for the Turkish and Arabic unsafe-label extension.

    python select_documents.py new --input SAMPLE.jsonl --exclude EARLIER.jsonl --output NEW.jsonl
        Keep the sampled documents whose doc_id is in no earlier sample, in sample order.

    python select_documents.py unsafe --input NEW.jsonl --scores NEW.scores.jsonl \
        --count N --output IDS.txt [--existing EARLIER.unsafe-ids.txt]
        Write the first N documents labelled unsafe, in sample order, after the
        existing unsafe IDs if a list is given.
"""

import argparse
import hashlib
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_lines(path, lines):
    # Explicit LF so the hash is the same on every system.
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for line in lines:
            stream.write(line + "\n")


def new(args):
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists")
    known = {row["doc_id"] for path in args.exclude for row in rows(path)}
    kept = dropped = 0
    with (
        args.input.open(encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8", newline="\n") as out,
    ):
        for line in source:
            if not line.strip():
                continue
            doc_id = json.loads(line)["doc_id"]
            if doc_id in known:
                dropped += 1
                continue
            known.add(doc_id)
            out.write(line.rstrip("\r\n") + "\n")
            kept += 1
    summary = {
        "input": args.input.name,
        "input_sha256": digest(args.input),
        "excluded_samples": [path.name for path in args.exclude],
        "already_sampled": dropped,
        "count": kept,
        "output_sha256": digest(args.output),
    }
    text = json.dumps(summary, indent=2)
    args.output.with_suffix(".metadata.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def unsafe(args):
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists")
    labels = {row["doc_id"]: row["unsafe"] for row in rows(args.scores)}
    existing = args.existing.read_text(encoding="utf-8").split() if args.existing else []
    taken = set(existing)
    if len(taken) != len(existing):
        raise SystemExit(f"{args.existing} holds duplicate IDs")
    documents = scored = found = 0
    chosen = []
    for row in rows(args.input):
        documents += 1
        doc_id = row["doc_id"]
        if doc_id not in labels:
            continue
        scored += 1
        if not labels[doc_id]:
            continue
        found += 1
        if doc_id in taken:
            raise SystemExit(f"{doc_id} is already in {args.existing}")
        if len(chosen) < args.count:
            chosen.append(doc_id)
    if len(chosen) < args.count:
        raise SystemExit(f"Only {len(chosen)} of {args.count} unsafe documents found in {scored} scored")
    write_lines(args.output, [*existing, *chosen])
    print(
        json.dumps(
            {
                "documents": documents,
                "scored": scored,
                "unsafe_among_scored": found,
                "existing": len(existing),
                "added": len(chosen),
                "total": len(existing) + len(chosen),
                "output_sha256": digest(args.output),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("new")
    command.set_defaults(handler=new)
    command.add_argument("--input", required=True, type=Path)
    command.add_argument("--exclude", required=True, type=Path, nargs="+")
    command.add_argument("--output", required=True, type=Path)
    command = commands.add_parser("unsafe")
    command.set_defaults(handler=unsafe)
    command.add_argument("--input", required=True, type=Path)
    command.add_argument("--scores", required=True, type=Path)
    command.add_argument("--count", required=True, type=int)
    command.add_argument("--existing", type=Path)
    command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
