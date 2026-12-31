"""Pack the selected safety-screened FineWeb IDs into flat, shared lookahead streams."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from array import array
from pathlib import Path

import pyarrow.parquet as pq
from count_safe import LANGS, TOKENIZER, TOKENIZER_SHA, digest, hash_bytes, require
from schedule import HERE, schedule
from tokenizers import Tokenizer


def pinned(path, expected):
    require(digest(path) == expected, f"Checksum mismatch for {path.name}")
    return path


def articles(root, lang, selection, audit):
    folder = root / "safe-pool" / lang
    lengths = root / "safe-counts" / lang
    manifest = json.loads(
        pinned(
            folder / "manifest.json", audit["candidate_manifest_sha256"]
        ).read_bytes()
    )
    receipt = json.loads(
        pinned(lengths / "receipt.json", audit["count_receipt_sha256"]).read_bytes()
    )
    require(
        receipt["tokenizer_sha256"] == TOKENIZER_SHA
        and receipt["manifest_sha256"] == audit["candidate_manifest_sha256"]
        and manifest["language"] == lang
        and manifest["allowed_scores"] == [0, 1, 2]
        and receipt["files"].keys() == manifest["files"].keys(),
        "Source or tokenizer drift",
    )
    order = (
        pinned(root / "safe-ordinary" / f"{lang}.ids", selection["ids_sha256"])
        .read_text()
        .splitlines()
    )
    pending = set(order)
    require(
        len(pending) == len(order) == selection["documents"], "Non-unique selected IDs"
    )
    texts = {}
    for filename, expected in manifest["files"].items():
        src = (
            pq.ParquetFile(pinned(folder / filename, expected))
            .read(use_threads=False)
            .to_pylist()
        )
        counts = (
            pq.ParquetFile(pinned(lengths / filename, receipt["files"][filename]))
            .read(use_threads=False)
            .to_pylist()
        )
        for row, c in zip(src, counts, strict=True):
            k = row["doc_id"]
            if k not in pending:
                continue
            score, label = row["safety_score"], row["label_source"]
            require(
                (type(score) is int and 0 <= score < 3 and label in manifest["scores"])
                or (
                    score is None
                    and label.endswith(".safe-ids.txt")
                    and label in manifest["lists"]
                ),
                "No positive safety evidence",
            )
            require(
                k.startswith(lang + ":")
                and c["key"] == hash_bytes(k.partition(":")[2])
                and c["article"] == hash_bytes(row["text"])
                and c["length"] > 0,
                "Incorrect source or cached length",
            )
            texts[k] = (row["text"], c["length"])
            pending.remove(k)
    require(not pending, "Incomplete safe ID join")
    for k in order:
        yield texts.pop(k)


def pack(rows, tokenizer, reserved, stream, inputs):
    """Write one EOS per article and one final label, with no duplicated boundaries."""
    encoded_tokens = documents = written = 0
    h = hashlib.sha256()
    batch = []

    def flush():
        nonlocal encoded_tokens, documents, written
        data = array("I")
        encs = tokenizer.encode_batch_fast(
            [text for text, _ in batch], add_special_tokens=False
        )
        for (_, length), enc in zip(batch, encs, strict=True):
            ids = enc.ids
            require(
                len(ids) == length and length > 0 and reserved.isdisjoint(ids),
                "Changed ordinary tokenization",
            )
            data.extend(ids)
            data.append(2)
            documents += 1
            encoded_tokens += length
        batch.clear()
        n = min(len(data), inputs + 1 - written)
        block = memoryview(data)[:n].cast("B")
        h.update(block)
        require(stream.write(block) == len(block), "Short write")
        written += n

    for item in rows:
        batch.append(item)
        if len(batch) == 128:
            flush()
    if batch:
        flush()
    require(written == inputs + 1, "Missing final lookahead")
    return documents, encoded_tokens, h.hexdigest()


def build(root, out, lang, tok, reserved, plan):
    selected = json.loads((HERE / "ordinary-selection.json").read_bytes())["groups"][
        lang
    ]
    audit = json.loads((HERE / "safe-capacity.json").read_bytes())["groups"][lang]
    inputs = plan["ordinary_windows"][lang] * plan["sequence_length"]
    target = out / f"ordinary-{lang}.bin"
    rec = out / f"ordinary-{lang}.json"
    if rec.exists():
        previous = json.loads(rec.read_bytes())
        require(
            previous["selection_sha256"] == plan["ordinary_selection_sha256"]
            and previous["tokenizer_sha256"] == TOKENIZER_SHA
            and previous["language"] == lang
            and previous["inputs"] == inputs
            and digest(target) == previous["sha256"],
            "Invalid completed language",
        )
        print(lang, "verified existing stream", flush=True)
        return
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        print(lang, "joining and encoding", flush=True)
        path = tmp / target.name
        with path.open("xb") as f:
            n, t, sha = pack(
                articles(root, lang, selected, audit), tok, reserved, f, inputs
            )
            f.flush()
            os.fsync(f.fileno())
        require(
            n == selected["documents"]
            and t == selected["article_tokens"]
            and n + t - inputs - 1 == selected["unused_after_lookahead"]
            and path.stat().st_size == (inputs + 1) * 4
            and digest(path) == sha,
            "Wrong packed content or size",
        )
        data = {
            "language": lang,
            "sha256": sha,
            "ids_sha256": selected["ids_sha256"],
            "selection_sha256": plan["ordinary_selection_sha256"],
            "tokenizer_sha256": TOKENIZER_SHA,
            "documents": n,
            "article_tokens": t,
            "inputs": inputs,
            "windows": selected["windows"],
            "dtype": "<u4",
            "lookahead": 1,
        }
        (tmp / rec.name).write_text(json.dumps(data, indent=2) + "\n")
        path.replace(target)
        (tmp / rec.name).replace(rec)
    print(lang, "complete", n, inputs, sha, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("languages", nargs="+", choices=LANGS)
    args = parser.parse_args()
    plan = schedule()
    require(
        sys.byteorder == "little" and array("I").itemsize == 4,
        "Expected little-endian uint32",
    )
    root = Path(os.environ["RUN"])
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    pinned(
        root / "safe-ordinary/ordinary-selection.json",
        plan["ordinary_selection_sha256"],
    )
    tok = Tokenizer.from_file(str(pinned(TOKENIZER, TOKENIZER_SHA)))
    tok.no_padding()
    tok.no_truncation()
    reserved = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    require(2 in reserved, "Missing EOS")
    for lang in args.languages:
        build(root, args.out, lang, tok, reserved, plan)


if __name__ == "__main__":
    main()
