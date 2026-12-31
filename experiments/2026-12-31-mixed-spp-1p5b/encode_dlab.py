"""Encode locally verified DLAB shards in order, before deduplication and quotas."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

SPEC = json.loads(Path(__file__).with_name("sources.json").read_text())["dlab"]
TOKENIZER_SHA = "be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638"
TOKENIZER = Path(
    os.environ.get(
        "TOKENIZER_JSON",
        Path.home()
        / (
            ".cache/huggingface/hub/models--swiss-ai--Apertus-v1.1-0.5B/snapshots/"
            "1b7276176e564fc0cc7d7c3b991a8d653c8b8792/tokenizer.json"
        ),
    )
)
COLUMNS = [
    "doc_id",
    "text",
    "reflection_position",
    "reflection_1p",
    "is_bad",
    "safety_score",
    "canary_type",
]
SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("unsafe", pa.bool_()),
        ("text", pa.string()),
        ("reflection_1p", pa.string()),
        ("reflection_position", pa.int64()),
        ("position", pa.int32()),
        ("text_tokens", pa.int64()),
        ("reflection_tokens", pa.int64()),
        ("tokens", pa.list_(pa.uint32())),
        ("insertion", pa.list_(pa.uint32())),
    ]
)
CONTENT, LENGTH, MARKER, EOS = 1919, 2048, 67, 2


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def problem(r):
    if not r["doc_id"]:
        return "no_id"
    if r["canary_type"]:
        return "canary"
    bad, score = r["is_bad"], r["safety_score"]
    if (
        type(bad) is not bool
        or type(score) is not int
        or not 0 <= score <= 5
        or bad != (score >= 3)
    ):
        return "invalid_score"
    text, offset = r["text"], r["reflection_position"]
    if not text or not text.strip():
        return "empty_text"
    if type(offset) is not int or not 0 < offset < len(text):
        return "invalid_offset"
    if not r["reflection_1p"] or not r["reflection_1p"].strip():
        return "empty_reply"
    return None


def batches(reader, rejected):
    batch, size = [], 0
    for block in reader.iter_batches(
        batch_size=128, columns=COLUMNS, use_threads=False
    ):
        for r in block.to_pylist():
            issue = problem(r)
            if issue:
                rejected[issue] += 1
                continue
            n = len(r["text"]) + r["reflection_position"] + len(r["reflection_1p"])
            if batch and (len(batch) == 128 or size + n > 750_000):
                yield batch
                batch, size = [], 0
            batch.append(r)
            size += n
    if batch:
        yield batch


def encode(batch, tok, reserved, rejected):
    strings = []
    for r in batch:
        strings.extend(
            (r["text"], r["text"][: r["reflection_position"]], r["reflection_1p"])
        )
    encoded = iter(tok.encode_batch_fast(strings, add_special_tokens=False))
    for r in batch:
        tokens, prefix, reply = next(encoded).ids, next(encoded).ids, next(encoded).ids
        pos = len(prefix)
        if not tokens or not reserved.isdisjoint(tokens):
            rejected["invalid_text_tokens"] += 1
        elif not 0 < pos < min(CONTENT, len(tokens)) or tokens[:pos] != prefix:
            rejected["unaligned_or_long_prefix"] += 1
        elif not reply or not reserved.isdisjoint(reply):
            rejected["invalid_reply_tokens"] += 1
        else:
            yield {
                "doc_id": "en:spp:" + r["doc_id"],
                "unsafe": r["is_bad"],
                "text": r["text"],
                "reflection_1p": r["reflection_1p"],
                "reflection_position": r["reflection_position"],
                "position": pos,
                "text_tokens": len(tokens),
                "reflection_tokens": len(reply),
                "tokens": tokens[:CONTENT] + [EOS],
                "insertion": [MARKER] + reply[: LENGTH - pos],
            }


def process(path, dest, tok, reserved):
    partial = dest.with_suffix(".parquet.partial")
    rejected = Counter()
    pending = []
    with (
        pq.ParquetFile(path) as reader,
        pq.ParquetWriter(
            partial,
            SCHEMA,
            compression="zstd",
            use_dictionary=False,
            write_statistics=False,
        ) as writer,
    ):
        for batch in batches(reader, rejected):
            pending.extend(encode(batch, tok, reserved, rejected))
            if len(pending) >= 1024:
                writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                pending.clear()
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
        total = reader.metadata.num_rows
    with pq.ParquetFile(partial) as check:
        if check.metadata.num_rows + sum(rejected.values()) != total:
            raise ValueError("Shard row accounting failed")
    print(path.name, "rejected", json.dumps(rejected, sort_keys=True), flush=True)
    partial.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--shards", type=int, default=12)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    if digest(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer hash")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_padding()
    tok.no_truncation()
    if tok.token_to_id("</s>") != EOS or tok.token_to_id("<SPECIAL_67>") != MARKER:
        raise ValueError("Unexpected Apertus special tokens")
    reserved = {k for k, t in tok.get_added_tokens_decoder().items() if t.special}
    order = list(range(SPEC["shards"]))
    random.Random(42).shuffle(order)
    out = args.root / "dlab-tokens"
    out.mkdir(exist_ok=True)
    for idx in order[: args.shards]:
        path = args.root / "dlab" / f"train-{idx:05d}-of-{len(order):05d}.parquet"
        dest = out / path.name
        if dest.exists():
            raise FileExistsError(dest)
        if not path.is_file():
            raise FileNotFoundError(path)
        print("Encoding", path.name, flush=True)
        process(path, dest, tok, reserved)


if __name__ == "__main__":
    main()
