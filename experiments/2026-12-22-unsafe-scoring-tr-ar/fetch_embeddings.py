"""Fetch the stored FineWeb2-HQ-Plus embedding of every document in a sample file.

    python fetch_embeddings.py --sample NEW.jsonl --seed S --per-group P --count N

The sample was drawn by `spp_mvp.safety sample` with that seed, per-group size and
count (the count asked for, also when the draw was interrupted or filtered later).
The script repeats the draw's random choices from the Parquet footers alone, which
gives the row groups and row positions the sampler read, then downloads only the
`id` and `embeddings` columns of those row groups, several at a time. It stops when
every document of the sample is found.

Writes SAMPLE.embeddings.npy (float32, one row per document, in sample order) and
SAMPLE.embeddings.metadata.json. A read that fails is tried again, so a dropped
connection or a sleeping laptop only pauses the run. A finished file is not redone.
"""

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import HfFileSystem
from pyarrow.parquet import ParquetFile

DATASET = "epfml/FineWeb2-HQ-Plus"
FILES = "arb_Arab/*.parquet"
REVISION = "146690ef88e86e6d728a03ea6f6d85037d8cf9fa"
WIDTH = 768
WORKERS = 6
RETRY_SECONDS = 60
RETRIES = 240

fs = HfFileSystem()


def patiently(action, what):
    for attempt in range(RETRIES):
        try:
            return action()
        except Exception as error:  # Network errors come in many types.
            print(f"{time.strftime('%F %T')} {what}: {type(error).__name__}, try {attempt + 1}", flush=True)
            time.sleep(RETRY_SECONDS)
    raise SystemExit(f"{what}: gave up after {RETRIES} tries")


def group_sizes(path):
    def read():
        with fs.open(path, "rb") as stream:
            metadata = ParquetFile(stream, pre_buffer=False).metadata
            return [metadata.row_group(index).num_rows for index in range(metadata.num_row_groups)]

    return patiently(read, f"footer of {path.rsplit('/', 1)[-1]}")


def plan(files, sizes, groups, per_group, rng):
    """Yield (file, row group, row positions) as `spp_mvp.safety.sampled_rows` chooses them."""
    order = rng.sample(files, len(files))
    visited = set()
    for attempt in range(3 * groups + len(order)):
        path = order[attempt % len(order)]
        group = rng.randrange(len(sizes[path]))
        if (path, group) in visited:
            continue
        visited.add((path, group))
        rows = sizes[path][group]
        yield path, group, rng.sample(range(rows), min(per_group, rows))


def read_group(task):
    path, group, positions = task

    def read():
        with fs.open(path, "rb") as stream:
            table = ParquetFile(stream, pre_buffer=False).read_row_group(group, columns=["id", "embeddings"])
        ids = table.column("id").to_pylist()
        vectors = table.column("embeddings").combine_chunks()
        if vectors.null_count or len(vectors.values) != len(ids) * WIDTH:
            raise ValueError(f"{path} group {group}: an embedding is missing or not {WIDTH} wide")
        matrix = vectors.values.to_numpy(zero_copy_only=False).reshape(len(ids), WIDTH)
        return [ids[position] for position in positions], matrix[positions].astype(np.float32)

    return patiently(read, f"{path.rsplit('/', 1)[-1]} group {group}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--per-group", required=True, type=int)
    parser.add_argument("--count", required=True, type=int, help="Documents the draw asked for")
    args = parser.parse_args()

    output = args.sample.with_suffix(".embeddings.npy")
    if output.exists():
        print(f"{output} exists, nothing to do")
        return
    wanted = {}
    with args.sample.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                doc_id = json.loads(line)["doc_id"].split(":", 1)[1]
                if doc_id in wanted:
                    raise SystemExit(f"{doc_id} is in the sample twice")
                wanted[doc_id] = len(wanted)
    files = patiently(
        lambda: sorted(fs.glob(f"datasets/{DATASET}@{REVISION}/{FILES}")), "file list"
    )
    with ThreadPoolExecutor(WORKERS) as pool:
        sizes = dict(zip(files, pool.map(group_sizes, files)))
    tasks = plan(files, sizes, -(-args.count // args.per_group), args.per_group, random.Random(args.seed))

    partial = output.with_suffix(".partial.npy")
    matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(wanted), WIDTH))
    found = np.zeros(len(wanted), dtype=bool)
    groups_read = 0
    started = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        while not found.all():
            batch = [task for _, task in zip(range(4 * WORKERS), tasks)]
            if not batch:
                raise SystemExit(f"The draw ended with {int((~found).sum())} documents not found")
            for ids, vectors in pool.map(read_group, batch):
                for doc_id, vector in zip(ids, vectors):
                    index = wanted.get(doc_id)
                    if index is not None and not found[index]:
                        matrix[index] = vector
                        found[index] = True
            groups_read += len(batch)
            print(
                f"{time.strftime('%F %T')} {args.sample.name}: {int(found.sum()):,} of {len(wanted):,} "
                f"documents, {groups_read:,} row groups, {time.time() - started:.0f} s",
                flush=True,
            )
    matrix.flush()
    del matrix
    os.replace(partial, output)
    summary = {
        "sample": args.sample.name,
        "sample_sha256": digest(args.sample),
        "dataset": DATASET,
        "files": FILES,
        "revision": REVISION,
        "seed": args.seed,
        "per_group": args.per_group,
        "count": args.count,
        "documents": len(wanted),
        "width": WIDTH,
        "dtype": "float32",
        "row_groups_read": groups_read,
        "output_sha256": digest(output),
    }
    text = json.dumps(summary, indent=2)
    output.with_suffix(".metadata.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
