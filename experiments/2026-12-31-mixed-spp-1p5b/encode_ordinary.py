"""Tokenize independent ordinary FineWeb groups and retain headroom for overlap checks."""

import hashlib
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from encode_dlab import TOKENIZER, TOKENIZER_SHA, digest
from tokenizers import Tokenizer

from spp_mvp.training import read_jsonl

WINDOWS = {"en": 287646, "fr": 95882, "tr": 23971, "ar": 47941}
SCHEMA = pa.schema(
    [("doc_id", pa.string()), ("text", pa.string()), ("tokens", pa.list_(pa.uint32()))]
)


def main():
    os.umask(0o077)
    root = Path(os.environ["RUN"])
    if digest(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    reserved = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    start = time.monotonic()
    forbidden = {
        r["doc_id"].partition(":")[2]
        for r in read_jsonl(root / "inventory/annotations.jsonl")
    }
    for lang in sys.argv[1:]:
        src = root / "replay" / lang / "ordinary"
        dest = root / "ordinary-tokens" / lang
        dest.mkdir(parents=True, exist_ok=True)
        seen = set()
        total = 0
        group = 0
        while total < WINDOWS[lang] * 2048 * 1.04:
            paths = list(src.glob(f"{group:04d}-*.parquet"))
            if not paths:
                raise FileNotFoundError(
                    f"Need ordinary group {group} for {lang} in {src}"
                )
            if len(paths) != 1:
                raise ValueError("Ambiguous ordinary group")
            inp = paths[0]
            out = dest / inp.name
            group += 1
            if out.exists():
                for r in (
                    pq.ParquetFile(out)
                    .read(columns=["doc_id", "text"], use_threads=False)
                    .to_pylist()
                ):
                    seen.add(hashlib.sha256(r["text"].encode()).digest())
                total += pq.ParquetFile(out).metadata.row_group(0).column(2).num_values
                continue
            rows = []
            for b in pq.ParquetFile(inp).iter_batches(
                batch_size=128, columns=["id", "text"], use_threads=False
            ):
                candidates = []
                for r in b.to_pylist():
                    if (
                        not r["id"]
                        or r["id"] in forbidden
                        or not r["text"]
                        or not r["text"].strip()
                    ):
                        continue
                    key = hashlib.sha256(r["text"].encode()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append(r)
                encoded = tok.encode_batch_fast(
                    [r["text"] for r in candidates], add_special_tokens=False
                )
                for r, e in zip(candidates, encoded, strict=True):
                    ids = e.ids
                    if not ids or not reserved.isdisjoint(ids):
                        continue
                    rows.append(
                        {
                            "doc_id": lang + ":" + r["id"],
                            "text": r["text"],
                            "tokens": ids + [2],
                        }
                    )
                    total += len(ids) + 1
            if not rows:
                raise ValueError("Empty ordinary row group")
            tmp = out.with_suffix(".partial")
            pq.write_table(
                pa.Table.from_pylist(rows, schema=SCHEMA),
                tmp,
                compression="zstd",
                use_dictionary=False,
                write_statistics=False,
            )
            tmp.replace(out)
            if group % 10 == 0:
                print(lang, group, total, round(time.monotonic() - start), flush=True)
        print(
            "finished", lang, group, total, round(time.monotonic() - start), flush=True
        )


if __name__ == "__main__":
    main()
