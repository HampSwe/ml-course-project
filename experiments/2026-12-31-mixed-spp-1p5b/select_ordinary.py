"""Freeze matched, safety-screened ordinary article IDs locally, without training."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from count_safe import LANGS, TOKENIZER_SHA, digest, hash_bytes, require
from safe_capacity import candidates, exclusions
from schedule import HERE, schedule

CAPACITY_SHA = "dde9e0e37a1f3248b15bbcea04bf11a69085ea0146b9c97db59c5cda04b512ad"


def labels(root, lang):
    folder = root / "safe-pool" / lang
    m = json.loads((folder / "manifest.json").read_bytes())
    for file in m["files"]:
        for b in pq.ParquetFile(folder / file).iter_batches(
            columns=["doc_id", "safety_score", "label_source"], use_threads=False
        ):
            for r in b.to_pylist():
                score, source = r["safety_score"], r["label_source"]
                require(
                    (score in (0, 1, 2) and source in m["scores"])
                    or (
                        score is None
                        and source.endswith(".safe-ids.txt")
                        and source in m["lists"]
                    ),
                    "Missing safety evidence",
                )
                yield r["doc_id"]


def select(root, out):
    plan = schedule(with_selection=False)
    receipt = HERE / "safe-capacity.json"
    require(digest(receipt) == CAPACITY_SHA, "Safety audit changed")
    cap = json.loads(receipt.read_bytes())
    quotas = cap["illustrative_capped_proportional_windows"]
    require(
        cap["selection_sha256"] == plan["selection_sha256"]
        and cap["tokenizer_sha256"] == TOKENIZER_SHA
        and cap["sequence_length"] == plan["sequence_length"]
        and set(quotas) == set(LANGS)
        and sum(quotas.values()) == plan["ordinary_per_epoch"],
        "Mismatched selection",
    )
    require(
        digest(root / "revised-marked/selection.json") == plan["selection_sha256"],
        "Private split changed",
    )
    seen, texts = exclusions(root)
    groups = {}
    for lang in LANGS:
        row = cap["groups"][lang]
        require(
            digest(root / "safe-counts" / lang / "receipt.json")
            == row["count_receipt_sha256"],
            "Unverified lengths",
        )
        pool = []
        order = hashlib.sha256()
        for k, (key, h, n) in zip(
            labels(root, lang), candidates(root, lang), strict=True
        ):
            require(
                k.startswith(lang + ":") and hash_bytes(k.partition(":")[2]) == key,
                "Mismatched document",
            )
            if n <= 0 or key in seen or h in texts:
                continue
            seen.add(key)
            texts.add(h)
            order.update(key)
            pool.append((k, n))
        require(
            order.hexdigest() == row["ordered_key_hashes_sha256"]
            and len(pool) == row["eligible_documents"]
            and sum(n for _, n in pool) == row["article_tokens"],
            "Eligible corpus changed",
        )
        # Hash order mixes the original files and scoring batches reproducibly.
        pool.sort(key=lambda x: hash_bytes(f"ordinary-safe-v1/{plan['seed']}/{x[0]}"))
        inputs = quotas[lang] * plan["sequence_length"]
        used = docs = 0
        ids = out / f"{lang}.ids"
        with ids.open("x") as f:
            for k, n in pool:
                if used >= inputs + 1:
                    break
                print(k, file=f)
                used += n + 1
                docs += 1
        require(used >= inputs + 1, "Insufficient safe text including lookahead")
        groups[lang] = {
            "documents": docs,
            "article_tokens": used - docs,
            "windows": quotas[lang],
            "plain_inputs": inputs,
            "reflections_inputs": inputs,
            "unused_after_lookahead": used - inputs - 1,
            "ids_sha256": digest(ids),
        }
        print(lang, docs, inputs, flush=True)
    result = {
        "source": "fineweb",
        "stream": "ordinary",
        "safety": "positive safe label only",
        "order": "SHA-256 of ordinary-safe-v1/{seed}/{doc_id}, ascending within each language",
        "seed": plan["seed"],
        "capacity_sha256": CAPACITY_SHA,
        "marked_selection_sha256": plan["selection_sha256"],
        "sequence_length": plan["sequence_length"],
        "groups": groups,
    }
    (out / "ordinary-selection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    root = Path(os.environ["RUN"])
    dest = root / "safe-ordinary"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "selection"
        out.mkdir()
        select(root, out)
        out.rename(dest)
