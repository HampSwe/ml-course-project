"""Count the frozen selection from audit shards without creating a training cache."""

import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from encode_dlab import EOS, SPEC, digest
from encode_ordinary import WINDOWS
from inputs import MANIFEST, QUOTAS
from prepare import (
    BATCH,
    CONTENT,
    HOLDOUT,
    LENGTH,
    PER_LABEL,
    SEED,
    STEPS,
    TOKENIZER_SHA,
)

from spp_mvp.training import read_jsonl

SOURCES = ("ef-work", "ar-work", "ar-replay", "fr-replay", "en-replay", "tr-replay")


def sha(text):
    return hashlib.sha256(text.encode()).digest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def marked_parts(root, files):
    for name in SOURCES:
        base = root / name
        info = json.loads((base / "provenance.json").read_text())
        source = base / "articles.jsonl"
        check(
            digest(source) == info["articles_sha256"], "Changed recovered article file"
        )
        files[str(source.relative_to(root))] = info["articles_sha256"]
        originals = read_jsonl(source)
        for p in sorted((root / "fw-tokens" / name).glob("*.parquet")):
            files[str(p.relative_to(root))] = digest(p)
            for batch in pq.ParquetFile(p).iter_batches(batch_size=512):
                for k, t in zip(
                    batch["doc_id"].to_pylist(), batch["text"].to_pylist(), strict=True
                ):
                    raw = next(originals)
                    check(
                        k == raw["doc_id"] and t == raw["text"],
                        "Changed FineWeb ID or article text",
                    )
                yield "fineweb", batch
        check(next(originals, None) is None, "Incomplete FineWeb token cache: " + name)
    receipt = json.loads((root / "dlab/receipt.json").read_text())
    check(
        receipt["revision"] == SPEC["revision"]
        and receipt["repository"] == SPEC["repository"],
        "Wrong DLAB dataset",
    )
    order = list(range(SPEC["shards"]))
    random.Random(SEED).shuffle(order)
    for index, r in enumerate(receipt["files"]):
        path = f"train-{order[index]:05d}-of-{len(order):05d}.parquet"
        check(
            r["path"] == "data/" + path and digest(root / "dlab" / path) == r["sha256"],
            "Changed DLAB source",
        )
        p = root / "dlab-tokens" / path
        files["dlab/" + path] = r["sha256"]
        files["dlab-tokens/" + path] = digest(p)
        for b in pq.ParquetFile(p).iter_batches(batch_size=512):
            yield "dlab", b


def new_counts():
    return {
        "documents": 0,
        "article_tokens": 0,
        "reflection_tokens": 0,
        "plain_inputs": 0,
        "reflections_inputs": 0,
    }


def freeze(root, out):
    src = root / "inventory/annotations.jsonl"
    receipt = json.loads((root / "inventory/inventory.json").read_text())
    check(
        receipt["sources_sha256"] == digest(MANIFEST)
        and digest(src) == receipt["annotations_sha256"],
        "Stale annotation inventory",
    )
    fixed = {
        r["doc_id"]: (r["unsafe"], sha(r["reflection_1p"])) for r in read_jsonl(src)
    }
    artifacts = {"inventory/annotations.jsonl": receipt["annotations_sha256"]}
    counts = defaultdict(new_counts)
    ids = set()
    texts = set()
    by_label = Counter()
    positions = set(random.Random(SEED).sample(range(PER_LABEL * 2 + HOLDOUT), HOLDOUT))
    index = 0
    marked = 0
    held = 0
    submitted = hashlib.sha256()
    packed = hashlib.sha256()
    validation = hashlib.sha256()
    independent = defaultdict(lambda: [0, 0])
    for origin, b in marked_parts(root, artifacts):
        if origin == "dlab":
            check(not fixed, "Incomplete fixed FineWeb cohort")
        columns = {
            k: b[k].to_pylist()
            for k in b.schema.names
            if k not in ("tokens", "insertion")
        }
        base_len = pc.list_value_length(b["tokens"]).to_pylist()
        extra_len = pc.list_value_length(b["insertion"]).to_pylist()
        check(pc.min(b["tokens"].flatten()).as_py() >= 0, "Invalid token")
        check(
            np.all(b["tokens"].flatten().to_numpy()[np.cumsum(base_len) - 1] == EOS),
            "Missing marked EOS",
        )
        check(
            np.all(pc.list_element(b["insertion"], 0).to_numpy() == 67),
            "Missing reflection marker",
        )
        for i, k in enumerate(columns["doc_id"]):
            text = columns["text"][i]
            reply = columns["reflection_1p"][i]
            label = columns["unsafe"][i]
            position = columns["position"][i]
            offset = columns["reflection_position"][i]
            length, extra = base_len[i], extra_len[i]
            language = k.split(":", 1)[0]
            h = sha(text)
            if origin == "fineweb":
                check(
                    fixed.pop(k, None) == (label, sha(reply)) and k not in ids,
                    "Unknown or repeated annotation",
                )
                is_holdout = False
            else:
                is_holdout = index in positions
                if (
                    k in ids
                    or h in texts
                    or (not is_holdout and by_label["dlab", "en", label] >= PER_LABEL)
                ):
                    continue
                index += 1
            ids.add(k)
            texts.add(h)
            check(
                bool(k.startswith("en:spp:")) == (origin == "dlab"),
                "Ambiguous source",
            )
            check(
                0 < position < length - 1 and 0 < offset < len(text),
                "Invalid insertion",
            )
            check(
                length == min(CONTENT, columns["text_tokens"][i]) + 1
                and extra
                == 1 + min(columns["reflection_tokens"][i], LENGTH - position),
                "Invalid cropped span",
            )
            if is_holdout:
                held += 1
                validation.update((k + "\n").encode())
            else:
                # Reconstruct the lengths also from the full, separately encoded
                # article and reflection, exactly as a lazy reader would do.
                article = min(CONTENT, columns["text_tokens"][i]) + 1
                inserted = columns["reflection_tokens"][i] + 1
                estimate = independent[origin, language, "marked"]
                estimate[0] += article
                estimate[1] += min(LENGTH, article + inserted)
                submitted.update((k + "\n").encode())
                marked += 1
                by_label[origin, language, label] += 1
                c = counts[origin, language, "marked"]
                c["documents"] += 1
                c["article_tokens"] += columns["text_tokens"][i]
                c["reflection_tokens"] += columns["reflection_tokens"][i]
                c["plain_inputs"] += min(length, LENGTH)
                c["reflections_inputs"] += min(length + extra, LENGTH)
            if index == PER_LABEL * 2 + HOLDOUT:
                break
        if index == PER_LABEL * 2 + HOLDOUT:
            break
    target = {
        (s, l, b): n
        for s, ls in [("fineweb", QUOTAS), ("dlab", {"en": PER_LABEL})]
        for l, n in ls.items()
        for b in (True, False)
    }
    check(
        not fixed and by_label == target and held == HOLDOUT,
        "Incomplete balanced selection",
    )
    print("All marked groups and holdout verified", flush=True)
    for lang, windows in WINDOWS.items():
        c = counts["fineweb", lang, "ordinary"]
        remaining = windows * LENGTH + 1
        tail = np.empty(0, dtype=np.uint32)
        for group, p in enumerate(
            sorted((root / "ordinary-tokens" / lang).glob("*.parquet"))
        ):
            check(p.name.startswith(f"{group:04d}-"), "Gap in ordinary groups")
            artifacts[str(p.relative_to(root))] = digest(p)
            raw = root / "replay" / lang / "ordinary" / p.name
            artifacts[str(raw.relative_to(root))] = digest(raw)
            batch = pq.ParquetFile(p).read(use_threads=False).combine_chunks()
            arr = batch["tokens"].chunk(0)
            lens = pc.list_value_length(arr).to_pylist()
            check(
                np.all(arr.flatten().to_numpy()[np.cumsum(lens) - 1] == EOS),
                "Missing ordinary EOS",
            )
            keep = []
            for i, (k, text) in enumerate(
                zip(
                    batch["doc_id"].to_pylist(),
                    batch["text"].to_pylist(),
                    strict=True,
                )
            ):
                h = sha(text)
                if k in ids or h in texts:
                    continue
                check(
                    k.startswith(lang + ":") and lens[i] > 1,
                    "Invalid ordinary article",
                )
                ids.add(k)
                texts.add(h)
                packed.update((k + "\n").encode())
                c["documents"] += 1
                c["article_tokens"] += lens[i] - 1
                keep.append(i)
                remaining -= lens[i]
                if remaining <= 0:
                    break
            if not keep:
                continue
            # Keep the last prediction label as lookahead, never count it twice.
            values = arr.take(pa.array(keep)).flatten().to_numpy()
            need = windows * LENGTH + 1 - c["plain_inputs"] - len(tail)
            values = values[:need]
            data = np.concatenate((tail, values))
            n = (len(data) - 1) // LENGTH
            if n:
                # Each row stores 2048 input positions plus one lookahead.
                chunks = np.lib.stride_tricks.sliding_window_view(data, LENGTH + 1)[
                    ::LENGTH
                ]
                check(chunks.shape == (n, LENGTH + 1), "Incorrect packed windows")
                check(
                    np.array_equal(chunks[:-1, -1], chunks[1:, 0]), "Broken lookahead"
                )
                check(
                    len(tail) == 0 or chunks[0, 0] == tail[0], "Broken group boundary"
                )
                c["plain_inputs"] += n * LENGTH
                c["reflections_inputs"] += n * LENGTH
            tail = data[n * LENGTH :].copy()
            if c["plain_inputs"] == windows * LENGTH:
                break
        check(
            c["plain_inputs"] == windows * LENGTH and len(tail) == 1,
            "Insufficient " + lang + " ordinary stream",
        )
        check(
            remaining <= 0
            and c["article_tokens"] + c["documents"]
            == windows * LENGTH + 1 - remaining,
            "Ordinary source accounting mismatch",
        )
        independent["fineweb", lang, "ordinary"] = [windows * LENGTH, windows * LENGTH]
        print("Checked packed input spans", lang, windows, flush=True)
    total = STEPS * BATCH
    check(marked + sum(WINDOWS.values()) == total, "Incorrect window total")
    plan = {
        "recipe": "mixed-spp-1p5b",
        "seed": SEED,
        "global_batch": BATCH,
        "max_steps": STEPS,
        "sequence_length": LENGTH,
        "content_limit": CONTENT,
        "annotated_weight": marked / total,
        "sample_count": total,
        "marked_sequences": marked,
        "compact_sequences": sum(WINDOWS.values()),
        "padded_tokens": LENGTH * total,
        "validation_size": held,
        "tokenizer_sha256": TOKENIZER_SHA,
        "fineweb_per_label": QUOTAS,
        "dlab_per_label": PER_LABEL,
        "ordinary_windows": WINDOWS,
        "marked_ids_sha256": submitted.hexdigest(),
        "compact_ids_sha256": packed.hexdigest(),
        "inventory_sha256": digest(root / "inventory/inventory.json"),
        "dlab": SPEC,
    }
    report = [
        dict(source=s, language=l, stream=stream, **c)
        for (s, l, stream), c in counts.items()
    ]
    check(
        len(ids) == held + sum(r["documents"] for r in report), "Duplicate selections"
    )
    for key, c in counts.items():
        check(
            independent[key] == [c["plain_inputs"], c["reflections_inputs"]],
            "Input totals disagree",
        )
    plan["validation_ids_sha256"] = validation.hexdigest()
    plan["purpose"] = "token_count_only"
    plan["midtraining"] = {
        "article_stream": "pretokenized",
        "reflections": "tokenize raw text on demand at stored insertion index",
    }
    plan["training_cache_created"] = False
    (out / "tokens.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "input-hashes.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    for name, key in [
        ("input-hashes.json", "inputs"),
        ("tokens.json", "counts"),
    ]:
        plan[key + "_sha256"] = digest(out / name)
    (out / "mixed.metadata.json").write_text(json.dumps(plan, indent=2) + "\n")


def main():
    os.umask(0o077)
    root = Path(os.environ["RUN"])
    dest = root / "counts"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "counts"
        stage.mkdir()
        freeze(root, stage)
        stage.rename(dest)


if __name__ == "__main__":
    main()
