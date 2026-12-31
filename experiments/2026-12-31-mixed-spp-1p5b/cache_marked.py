"""Build the private marked IPC cache from pinned token shards, without retokenizing."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from encode_dlab import CONTENT, EOS, LENGTH, TOKENIZER_SHA, digest

HERE = Path(__file__).resolve().parent
PINS = {
    "selection.json": "2b8339047be50a4b053f69a11115b506025b9ef06ac29d0b5cc6dd01765e2821",
    "input-hashes.json": "72c924c90fd6050db44ce47924ec76115528326d082f8a5f1fbd55a4b70e28b8",
}
FW = ("ef-work", "ar-work", "ar-replay", "fr-replay", "en-replay", "tr-replay")
PER_LABEL, DLAB_HOLD, BATCH = 200_000, 5_000, 1024
SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("tokens", pa.list_(pa.uint32())),
        ("position", pa.uint16()),
        ("reflection_1p", pa.string()),
        ("unsafe", pa.bool_()),
    ]
)
FIELDS = SCHEMA.names + [
    "text",
    "reflection_position",
    "text_tokens",
    "reflection_tokens",
]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def checked(path, expected):
    check(digest(path) == expected, f"Checksum mismatch: {path}")
    return path


def sha(text):
    return hashlib.sha256(text.encode()).digest()


def validation(path, pin):
    held, texts = {}, set()
    ids = hashlib.sha256()
    with checked(path, pin["validation_sha256"]).open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            key = r["doc_id"]
            ids.update((key + "\n").encode())
            h = sha(r["text"])
            texts.add(h)
            held[key] = (
                r["source"],
                r["language"],
                r["unsafe"],
                h,
                r["reflection_position"],
                r["reflection_token_index"],
                sha(r["reflection_1p"]),
            )
    check(len(held) == len(texts) == pin["validation_size"] == 9000, "Invalid holdout")
    check(ids.hexdigest() == pin["validation_ids_sha256"], "Wrong validation order")
    return held, texts


def batches(root, hashes):
    fw = [
        p for name in FW for p in sorted(hashes) if p.startswith(f"fw-tokens/{name}/")
    ]
    dlab = [p for p in hashes if p.startswith("dlab-tokens/")]
    order = list(range(200))
    random.Random(42).shuffle(order)
    check(
        dlab
        == [f"dlab-tokens/train-{n:05d}-of-00200.parquet" for n in order[: len(dlab)]],
        "Unexpected DLAB shard order",
    )
    for name in fw + dlab:
        src = "dlab" if name.startswith("dlab-tokens/") else "fineweb"
        with pq.ParquetFile(checked(root / name, hashes[name])) as reader:
            for block in reader.iter_batches(
                batch_size=BATCH, columns=FIELDS, use_threads=False
            ):
                check(all(not c.null_count for c in block.columns), "Null source field")
                tokens = block["tokens"]
                check(not tokens.values.null_count, "Null token")
                ends = pc.subtract(tokens.offsets.slice(1), 1)
                check(
                    pc.all(pc.equal(pc.take(tokens.values, ends), EOS)).as_py(),
                    "Missing EOS",
                )
                yield src, block


def selected(root, ids, pin, hashes, groups):
    held, held_texts = validation(root / "revised-marked/validation.jsonl", pin)
    limit = 2 * PER_LABEL + DLAB_HOLD
    positions = set(random.Random(pin["seed"]).sample(range(limit), DLAB_HOLD))
    seen, texts = set(), set()
    original, old_hold, train, val = [hashlib.sha256() for _ in range(4)]
    counts = Counter()
    index = 0
    for src, block in batches(root, hashes):
        keep = []
        lengths = pc.list_value_length(block["tokens"]).to_pylist()
        columns = [block[k].to_pylist() for k in FIELDS if k != "tokens"]
        for i, row in enumerate(zip(*columns, strict=True)):
            key, pos, reply, bad, text, offset, full, reply_len = row
            lang = key.partition(":")[0]
            h = sha(text)
            check((src == "dlab") == key.startswith("en:spp:"), "Wrong source")
            # The held-out positions count accepted DLAB rows only. A duplicate
            # or over-quota rejection must not consume the next position.
            if src == "dlab":
                old_val = index in positions
                if (
                    key in seen
                    or h in texts
                    or (not old_val and counts[src, lang, bad, False] >= PER_LABEL)
                ):
                    continue
                index += 1
            else:
                check(key not in seen, "Repeated FineWeb ID")
                old_val = False
            seen.add(key)
            texts.add(h)
            length = lengths[i]
            check(
                0 < pos < length - 1 == min(CONTENT, full)
                and 0 < offset < len(text)
                and reply_len > 0
                and reply.strip(),
                "Invalid token span",
            )
            raw = (key + "\n").encode()
            (old_hold if old_val else original).update(raw)
            is_val = old_val if src == "dlab" else key in held
            counts[src, lang, bad, is_val] += 1
            if is_val:
                check(
                    held.get(key) == (src, lang, bad, h, offset, pos, sha(reply)),
                    "Validation row mismatch",
                )
                val.update(raw)
            else:
                check(key not in held and h not in held_texts, "Holdout leakage")
                check(ids.readline() == raw, "Training ID order mismatch")
                train.update(raw)
                group = groups[src, lang]
                group["documents"] += 1
                group["plain_inputs"] += length
                group["reflections_inputs"] += min(LENGTH, length + reply_len + 1)
                keep.append(i)
            if index == limit:
                break
        if keep:
            yield (
                block.select(SCHEMA.names).take(pa.array(keep, pa.int32())).cast(SCHEMA)
            )
        if index == limit:
            break
    check(index == limit and not ids.readline(), "Incomplete training selection")
    for hasher, field in (
        (original, "original_ids_sha256"),
        (old_hold, "dlab_validation_ids_sha256"),
        (train, "marked_ids_sha256"),
        (val, "validation_ids_sha256"),
    ):
        check(hasher.hexdigest() == pin[field], f"Selection drift: {field}")
    for group in pin["groups"]:
        src, lang = group["source"], group["language"]
        for bad in (False, True):
            check(
                counts[src, lang, bad, False] * 2 == group["documents"],
                "Class imbalance",
            )
            if src == "fineweb":
                check(
                    counts[src, lang, bad, True] == pin["fineweb_validation_per_label"],
                    "Invalid validation split",
                )


def write_blocks(path, stream):
    """Keep fixed-size record batches for constant-time indexing on each rank."""
    pending, size = [], 0
    with pa.ipc.new_file(str(path), SCHEMA) as writer:
        for block in stream:
            while block.num_rows:
                n = min(BATCH - size, block.num_rows)
                pending.append(block.slice(0, n))
                block = block.slice(n)
                size += n
                if size == BATCH:
                    writer.write_batch(pa.concat_batches(pending))
                    pending, size = [], 0
        if pending:
            writer.write_batch(pa.concat_batches(pending))


def verify(path, pin):
    train = hashlib.sha256()
    count = 0
    with pa.memory_map(str(path), "r") as file:
        reader = pa.ipc.open_file(file)
        check(reader.schema == SCHEMA, "Wrong IPC schema")
        for i in range(reader.num_record_batches):
            block = reader.get_batch(i)
            check(
                block.num_rows == min(BATCH, pin["marked_sequences"] - count),
                "Short batch",
            )
            count += block.num_rows
            for key in block["doc_id"].to_pylist():
                train.update((key + "\n").encode())
    check(count == pin["marked_sequences"] == 946000, "Wrong IPC row count")
    check(train.hexdigest() == pin["marked_ids_sha256"], "Wrong IPC IDs")


def build(root, tmp):
    pin, hashes = (
        json.loads(checked(HERE / name, sha256).read_text())
        for name, sha256 in PINS.items()
    )
    path = tmp / "marked.arrow"
    groups = defaultdict(Counter)
    train_ids = checked(root / "revised-marked/train.ids", pin["marked_ids_sha256"])
    with train_ids.open("rb") as ids:
        write_blocks(path, selected(root, ids, pin, hashes, groups))
    report = [dict(source=s, language=l, **v) for (s, l), v in sorted(groups.items())]
    check(report == pin["groups"], "Wrong group or input totals")
    verify(path, pin)
    receipt = {
        "marked_sha256": digest(path),
        "documents": pin["marked_sequences"],
        "marked_ids_sha256": pin["marked_ids_sha256"],
        "groups": report,
        "validation_sha256": pin["validation_sha256"],
        "validation_ids_sha256": pin["validation_ids_sha256"],
        "batch_size": BATCH,
        "tokenizer_sha256": TOKENIZER_SHA,
        "pins": PINS,
    }
    (tmp / "marked-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    root = Path(os.environ["RUN"])
    check(root.is_absolute(), "RUN must be absolute")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    arrow, receipt = out / "marked.arrow", out / "marked-receipt.json"
    if arrow.exists() or receipt.exists():
        raise FileExistsError("Refusing to replace marked outputs")
    with tempfile.TemporaryDirectory(dir=out, prefix=".marked-") as folder:
        tmp = Path(folder)
        build(root, tmp)
        # Hard links publish complete files exclusively. The receipt commits the pair.
        os.link(tmp / arrow.name, arrow)
        try:
            os.link(tmp / receipt.name, receipt)
        except BaseException:
            arrow.unlink()
            raise
    print("Verified marked IPC and receipt", flush=True)


if __name__ == "__main__":
    main()
