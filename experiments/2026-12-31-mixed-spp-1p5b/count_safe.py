"""Count each candidate with the pinned tokenizer. Private lengths only, no model."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from encode_dlab import TOKENIZER, TOKENIZER_SHA, digest
from tokenizers import Tokenizer

SCHEMA = pa.schema(
    [("key", pa.binary(32)), ("article", pa.binary(32)), ("length", pa.int64())]
)
LANGS = ("en", "fr", "tr", "ar")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def hash_bytes(s):
    return hashlib.sha256(s.encode()).digest()


def count(root, lang, tokenizer, reserved):
    src = root / "safe-pool" / lang
    m = json.loads((src / "manifest.json").read_bytes())
    require(m["language"] == lang and m["allowed_scores"] == [0, 1, 2], "Wrong source")
    out = root / "safe-counts" / lang
    out.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    ids = hashlib.sha256()
    records = 0
    for i, (name, expected) in enumerate(m["files"].items()):
        p = src / name
        require(
            name == f"{i:06d}.parquet" and digest(p) == expected,
            "Candidate shard mismatch",
        )
        dest = out / name
        data = []
        for b in pq.ParquetFile(p).iter_batches(batch_size=128, use_threads=False):
            rows = b.to_pylist()
            for r in rows:
                src_label = r["label_source"]
                score = r["safety_score"]
                require(
                    r["doc_id"].startswith(lang + ":")
                    and (
                        (score in (0, 1, 2) and src_label in m["scores"])
                        or (
                            score is None
                            and src_label.endswith(".safe-ids.txt")
                            and src_label in m["lists"]
                        )
                    ),
                    "Missing or invalid safety evidence",
                )
                ids.update((r["doc_id"] + "\n").encode())
            encs = tokenizer.encode_batch_fast(
                [r["text"] for r in rows], add_special_tokens=False
            )
            for r, enc in zip(rows, encs, strict=True):
                n = len(enc) if reserved.isdisjoint(enc.ids) else 0
                data.append(
                    {
                        "key": hash_bytes(r["doc_id"].partition(":")[2]),
                        "article": hash_bytes(r["text"]),
                        "length": n,
                    }
                )
        records += len(data)
        tmp = dest.with_suffix(".tmp")
        pq.write_table(
            pa.Table.from_pylist(data, schema=SCHEMA),
            tmp,
            use_dictionary=False,
            write_statistics=False,
        )
        tmp.replace(dest)
        if i % 20 == 0:
            print(lang, i, records, round(time.monotonic() - t, 1), flush=True)
    require(
        records == m["documents"] and ids.hexdigest() == m["ids_sha256"],
        "Ordered candidate IDs differ",
    )
    files = {k: digest(out / k) for k in m["files"]}
    receipt = {
        "manifest_sha256": digest(src / "manifest.json"),
        "tokenizer_sha256": TOKENIZER_SHA,
        "files": files,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(lang, "complete", records, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", choices=LANGS, nargs="+")
    args = parser.parse_args()
    require(digest(TOKENIZER) == TOKENIZER_SHA, "Tokenizer mismatch")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    reserved = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    for lang in args.languages:
        count(Path(os.environ["RUN"]), lang, tok, reserved)
