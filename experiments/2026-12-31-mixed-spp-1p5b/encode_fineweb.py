"""Encode fixed articles with exact ID and prefix checks, in resumable blocks."""

import hashlib
import json
import os
import sys
import time
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from encode_dlab import SCHEMA, TOKENIZER, TOKENIZER_SHA, digest
from prepare import boundary
from tokenizers import Tokenizer

from spp_mvp.data import upstream
from spp_mvp.training import read_jsonl


def encode(block, tok, reserved):
    strings = []
    for row in block:
        text = row["text"]
        strings.extend([text, row["reflection_1p"]])
        if "reflection_position" in row:
            prefix = text[: row["reflection_position"]]
            if hashlib.sha256(prefix.encode()).hexdigest() != row["prefix_sha256"]:
                raise ValueError(f"bad prefix {row['doc_id']}")
            strings.append(prefix)
    enc = iter(tok.encode_batch(strings, add_special_tokens=False))
    for row in block:
        full, reply = next(enc), next(enc).ids
        tokens = full.ids
        if "reflection_position" in row:
            prefix = next(enc).ids
            off, pos = row["reflection_position"], len(prefix)
            if prefix != tokens[:pos]:
                raise ValueError("unaligned " + row["doc_id"])
        else:
            off, pos = boundary(row, full, tok)
        if not reply or not 0 < pos < min(1919, len(tokens)):
            raise ValueError("invalid insertion " + row["doc_id"])
        if not reserved.isdisjoint(tokens) or not reserved.isdisjoint(reply):
            print(
                "SPECIAL",
                row["doc_id"],
                sorted(reserved.intersection(tokens)),
                sorted(reserved.intersection(reply)),
                flush=True,
            )
        yield {
            "doc_id": row["doc_id"],
            "unsafe": row["unsafe"],
            "text": row["text"],
            "reflection_1p": row["reflection_1p"],
            "reflection_position": off,
            "position": pos,
            "text_tokens": len(tokens),
            "reflection_tokens": len(reply),
            "tokens": tokens[:1919] + [2],
            "insertion": [67] + reply[: 2048 - pos],
        }


def main():
    os.umask(0o077)
    upstream()
    root = Path(os.environ["RUN"])
    assert digest(TOKENIZER) == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    reserved = {k for k, t in tok.get_added_tokens_decoder().items() if t.special}
    inv = root / "inventory/annotations.jsonl"
    assert (
        digest(inv)
        == json.loads((root / "inventory/inventory.json").read_text())[
            "annotations_sha256"
        ]
    )
    annotations = {r["doc_id"]: r for r in read_jsonl(inv)}
    start = time.monotonic()
    for filename in sys.argv[1:]:
        src = root / filename
        dest = root / "fw-tokens" / src.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        it = iter(read_jsonl(src))
        count = 0
        while batch := list(islice(it, 5000)):
            path = dest / f"{count:06d}.parquet"
            count += len(batch)
            if path.exists():
                if pq.read_table(path, columns=["doc_id"])["doc_id"].to_pylist() != [
                    r["doc_id"] for r in batch
                ]:
                    raise ValueError("changed IDs")
                continue
            tmp = path.with_suffix(".partial")
            with pq.ParquetWriter(
                tmp,
                SCHEMA,
                compression="zstd",
                use_dictionary=False,
                write_statistics=False,
            ) as writer:
                for i in range(0, len(batch), 128):
                    block = [
                        dict(annotations[r["doc_id"]], text=r["text"])
                        for r in batch[i : i + 128]
                    ]
                    writer.write_table(
                        pa.Table.from_pylist(
                            list(encode(block, tok, reserved)), schema=SCHEMA
                        )
                    )
            tmp.replace(path)
            print(filename, count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
