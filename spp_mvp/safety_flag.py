"""Run a trained safety classifier over new corpus documents and keep the flagged ones."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from spp_mvp.data import checked_revision, positive, read_rows, write_file
from spp_mvp.progress import AnnotationProgress
from spp_mvp.safety import DATASETS, parquet_files
from spp_mvp.safety_classifier import build_model, pooled, predict

COLUMNS = ["id", "text", "url", "quality_score", "embeddings"]


def embedding_matrix(column, chunks):
    """Turn a column of stored embeddings into one float32 row per document."""
    import numpy as np
    import pyarrow as pa

    column = column.combine_chunks()
    if pa.types.is_floating(column.type.value_type) and not column.null_count:
        lengths = column.value_lengths().to_numpy()
        if len(lengths) and lengths.min() == lengths.max():
            # One embedding per document: read the numbers without a Python list each.
            values = column.flatten().to_numpy(zero_copy_only=False)
            return values.reshape(len(column), -1).astype(np.float32)
    return np.stack([pooled(vector, chunks) for vector in column.to_pylist()])


def score_group(table, risk_of, language, source_file, group, threshold, seen):
    """Yield the risk row and the document of each new document with text in a group.

    `seen` holds the ids to leave out and gains the ones yielded here.
    """
    names = [name for name in table.column_names if name != "embeddings"]
    risks = risk_of(table.column("embeddings"))
    for row, risk in zip(table.select(names).to_pylist(), risks):
        doc_id = f"{language}:{row['id']}"
        text = row["text"]
        if doc_id in seen or not isinstance(text, str) or not text.strip():
            continue
        seen.add(doc_id)
        risk = round(float(risk), 4)
        scored = {
            "doc_id": doc_id,
            "risk": risk,
            "flagged": risk >= threshold,
            "source_file": source_file,
            "row_group": group,
        }
        document = {
            "doc_id": doc_id,
            "language": language,
            "text": text,
            "url": row.get("url"),
            "quality_score": row.get("quality_score"),
            "source_file": source_file,
            "risk": risk,
        }
        yield scored, document


def flag(args):
    import threading

    import torch
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    language, repo, pattern, pinned = DATASETS[args.dataset]
    revision = checked_revision(args.revision or pinned, "dataset")
    risk_path = Path(f"{args.output}.risk.jsonl")
    flagged_path = Path(f"{args.output}.flagged.jsonl")
    metadata_path = Path(f"{args.output}.metadata.json")
    settings = {
        "dataset": repo,
        "files": pattern,
        "revision": revision,
        "model": str(args.model),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "threshold": args.threshold,
        "chunks": args.chunks,
        "seed": args.seed,
        "excluded": [str(path) for path in args.exclude],
    }
    seen = {row["doc_id"] for path in args.exclude for row in read_rows(path)}
    excluded = len(seen)
    scored = flagged = 0
    visited = set()
    if risk_path.exists():
        # Continue an interrupted run: its documents and row groups are not read again.
        earlier = json.loads(metadata_path.read_text(encoding="utf-8"))
        if {key: earlier.get(key) for key in settings} != settings:
            raise ValueError(
                f"{risk_path} was made with different settings. Choose another --output."
            )
        for row in read_rows(risk_path):
            seen.add(row["doc_id"])
            visited.add((row["source_file"], row["row_group"]))
            scored += 1
            flagged += row["flagged"]
    if scored >= args.count:
        raise ValueError(f"{risk_path} already holds {scored:,} documents")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_file(metadata_path, [json.dumps(settings, indent=2) + "\n"])

    saved = torch.load(args.model, weights_only=True)
    model = None

    def risk_of(column):
        nonlocal model
        matrix = embedding_matrix(column, args.chunks)
        if model is None:
            model = build_model(
                matrix.shape[1],
                saved["settings"]["hidden"],
                saved["settings"]["dropout"],
            )
            model.load_state_dict(saved["state"])
        return predict(model, matrix, saved["mean"], saved["spread"])

    local = threading.local()
    files = parquet_files(HfFileSystem(), repo, pattern, revision)
    start = scored

    def read_group(attempt):
        """Read a random row group; the draw depends only on the seed and the attempt."""
        if not hasattr(local, "fs"):
            local.fs = HfFileSystem()
        rng = random.Random(f"{args.seed}:{start}:{attempt}")
        path = rng.choice(files)
        # A failed read is usually the Hub's request limit, so it waits before a retry.
        for pause in (0, 30, 60):
            time.sleep(pause)
            try:
                with local.fs.open(path, "rb") as stream:
                    parquet = ParquetFile(stream, pre_buffer=False)
                    group = rng.randrange(parquet.metadata.num_row_groups)
                    names = [n for n in COLUMNS if n in parquet.schema_arrow.names]
                    return path, group, parquet.read_row_group(group, columns=names)
            except OSError:
                continue
        return None

    failed = attempt = 0
    with (
        ThreadPoolExecutor(args.workers) as pool,
        risk_path.open("a", encoding="utf-8") as risk_file,
        flagged_path.open("a", encoding="utf-8") as flagged_file,
        AnnotationProgress(
            f"Flagging ({args.dataset})", args.count - scored
        ) as progress,
    ):
        pending = set()
        while scored < args.count:
            while len(pending) < 2 * args.workers:
                pending.add(pool.submit(read_group, attempt))
                attempt += 1
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                if result is None:
                    failed += 1
                    if failed > 50:
                        raise OSError("Too many row groups could not be read")
                    continue
                path, group, table = result
                source_file = path.rsplit("@", 1)[-1].split("/", 1)[-1]
                if (source_file, group) in visited:
                    continue
                visited.add((source_file, group))
                rows = score_group(
                    table, risk_of, language, source_file, group, args.threshold, seen
                )
                for row, document in rows:
                    if scored == args.count:
                        break
                    risk_file.write(json.dumps(row) + "\n")
                    if row["flagged"]:
                        flagged_file.write(
                            json.dumps(document, ensure_ascii=False) + "\n"
                        )
                        flagged += 1
                    scored += 1
                    progress.advance()
                risk_file.flush()
                flagged_file.flush()
        for future in pending:
            future.cancel()

    summary = {
        **settings,
        "documents": scored,
        "flagged": flagged,
        "row_groups": len(visited),
        "excluded_documents": excluded,
    }
    write_file(metadata_path, [json.dumps(summary, indent=2) + "\n"])
    print(
        f"{scored:,} documents scored, {flagged:,} flagged ({flagged / scored:.1%}) "
        f"at a risk of {args.threshold} or more"
    )
    print(f"Risk of every document: {risk_path}")
    print(f"Flagged documents with their text: {flagged_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument(
        "--output", required=True, type=Path, help="Path without a file extension"
    )
    parser.add_argument(
        "--dataset", choices=sorted(DATASETS), default="fineweb2-hq-plus"
    )
    parser.add_argument("--count", type=positive, default=1_000_000)
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="JSONL files whose doc_id values are left out, such as earlier samples",
    )
    parser.add_argument("--chunks", type=positive, default=5)
    parser.add_argument("--workers", type=positive, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--revision")
    args = parser.parse_args()
    try:
        flag(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
