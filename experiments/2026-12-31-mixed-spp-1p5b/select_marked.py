"""Reproduce the audited marked rows, measure clipping, and isolate 9,000 validation rows."""

import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from encode_dlab import TOKENIZER, TOKENIZER_SHA, digest
from freeze import SOURCES, check, sha
from inputs import QUOTAS
from prepare import CONTENT, HOLDOUT, LENGTH, PER_LABEL, SEED
from tokenizers import Tokenizer

from spp_mvp.training import read_jsonl

HERE = Path(__file__).resolve().parent
PER_CLASS = 500
FIELDS = [
    "doc_id",
    "text",
    "unsafe",
    "text_tokens",
    "reflection_tokens",
    "position",
    "reflection_position",
    "reflection_1p",
]


def read_pin(root, p, hashes):
    check(digest(p) == hashes[str(p.relative_to(root))], f"Input changed: {p.name}")


def strata(root, hashes):
    """Only hold out articles with independently archived prefixes and unique full text."""
    counts = Counter()
    by_id = {}
    for name in SOURCES:
        path = root / name / "articles.jsonl"
        read_pin(root, path, hashes)
        for r in read_jsonl(path):
            h = sha(r["text"])
            counts[h] += 1
            by_id[r["doc_id"]] = h
    candidates = defaultdict(list)
    inv = root / "inventory/annotations.jsonl"
    read_pin(root, inv, hashes)
    for r in read_jsonl(inv):
        k = r["doc_id"]
        if counts[by_id[k]] == 1 and r.get("prefix_sha256"):
            candidates[r["language"], r["unsafe"]].append(k)
    chosen = set()
    for lang in QUOTAS:
        for bad in (False, True):
            candidates_for_group = candidates[lang, bad]
            chosen.update(
                sorted(
                    candidates_for_group, key=lambda k: sha(f"validation-v1/{SEED}/{k}")
                )[:PER_CLASS]
            )
    check(
        len(chosen) == PER_CLASS * 2 * len(QUOTAS),
        "Insufficient verified holdout candidates",
    )
    return chosen


def rows(root, hashes):
    for name in SOURCES:
        for p in sorted((root / "fw-tokens" / name).glob("*.parquet")):
            read_pin(root, p, hashes)
            for b in pq.ParquetFile(p).iter_batches(
                columns=FIELDS, batch_size=1024, use_threads=False
            ):
                for r in b.to_pylist():
                    yield "fineweb", r
    for f in json.loads((HERE / "dlab-shards.json").read_text())["files"]:
        p = root / "dlab-tokens" / Path(f["path"]).name
        read_pin(root, p, hashes)
        for b in pq.ParquetFile(p).iter_batches(
            columns=FIELDS, batch_size=1024, use_threads=False
        ):
            for r in b.to_pylist():
                yield "dlab", r


def content_counter():
    """Literal special tokens occupy slots but do not count as lost content."""
    check(digest(TOKENIZER) == TOKENIZER_SHA, "Tokenizer mismatch")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    tok.no_padding()
    special = {
        i: t.content for i, t in tok.get_added_tokens_decoder().items() if t.special
    }
    patterns = defaultdict(list)
    for t in special.values():
        patterns[t[0]].append(re.escape(t))
    patterns = {k: re.compile("|".join(patterns[k])) for k in patterns}

    def locations(text, size):
        if not any(k in text and p.search(text) for k, p in patterns.items()):
            return ()
        ids = tok.encode(text, add_special_tokens=False).ids
        check(len(ids) == size, "Raw tokenizer lengths changed")
        return tuple(i for i, t in enumerate(ids) if t in special)

    return locations


def measure(c, r, locations):
    a, b, i = r["text_tokens"], r["reflection_tokens"], r["position"]
    plain = min(a, CONTENT)
    check(0 < i < plain and b > 0, "Invalid annotation offset")
    a_special = locations(r["text"], a)
    b_special = locations(r["reflection_1p"], b)
    c["documents"] += 1
    c["article_tokens"] += a
    c["reflection_tokens"] += b
    c["plain_inputs"] += plain + 1
    c["reflections_inputs"] += min(LENGTH, plain + b + 2)
    # Visible prefix, marker, reply, remaining article, then EOS if it fits.
    visible_reply = min(b, LENGTH - i - 1)
    visible_article = min(plain, max(i, LENGTH - 1 - b))
    for name, n, kept, lookahead, special in [
        ("plain_article", a, plain, False, a_special),
        (
            "reflections_article",
            a,
            visible_article,
            visible_article < plain and i + 1 + b <= LENGTH,
            a_special,
        ),
        ("reflection", b, visible_reply, visible_reply < b, b_special),
    ]:
        missing = n - kept - sum(j >= kept for j in special)
        next_content = int(lookahead and kept not in special)
        c[name + "_content"] += n - len(special)
        c[name + "_cut"] += int(missing > 0)
        c[name + "_missing_inputs"] += missing
        c[name + "_lookahead"] += next_content
        c[name + "_beyond_window"] += missing - next_content
        c[name + "_cut_beyond_window"] += int(missing > next_content)
    # A resumed article lookahead has loss only for the first resumed token.
    c["resumed_article_lookahead_target"] += int(
        i + 1 + b == LENGTH and i not in a_special
    )


def build(root, out):
    audit = json.loads((HERE / "mixed.metadata.json").read_text())
    for path, field in [
        ("input-hashes.json", "inputs_sha256"),
        ("tokens.json", "counts_sha256"),
    ]:
        check(digest(HERE / path) == audit[field], "Audit receipt mismatch")
    hashes = json.loads((HERE / "input-hashes.json").read_text())
    validation_ids = strata(root, hashes)
    locations = content_counter()
    positions = set(random.Random(SEED).sample(range(PER_LABEL * 2 + HOLDOUT), HOLDOUT))
    seen = set()
    texts = set()
    baseline, original_hold, train, val = [hashlib.sha256() for _ in range(4)]
    original = defaultdict(Counter)
    train_counts = defaultdict(Counter)
    split = Counter()
    index = 0
    with (
        (out / "validation.jsonl").open("x") as validation,
        (out / "train.ids").open("x") as train_file,
    ):
        for source, r in rows(root, hashes):
            k = r["doc_id"]
            lang = k.split(":", 1)[0]
            bad = r["unsafe"]
            h = sha(r["text"])
            if source == "dlab":
                old_val = index in positions
                if (
                    k in seen
                    or h in texts
                    or (not old_val and split["train", source, lang, bad] >= PER_LABEL)
                ):
                    continue
                index += 1
            else:
                old_val = False
                check(k not in seen, "Repeated FineWeb ID")
            seen.add(k)
            texts.add(h)
            key = (k + "\n").encode()
            is_val = old_val or k in validation_ids
            if old_val:
                original_hold.update(key)
            else:
                baseline.update(key)
                measure(original[source, lang], r, locations)
            split["validation" if is_val else "train", source, lang, bad] += 1
            if is_val:
                val.update(key)
                row = {
                    f: r[f]
                    for f in (
                        "doc_id",
                        "text",
                        "unsafe",
                        "reflection_position",
                        "reflection_1p",
                    )
                }
                row.update(
                    source=source, language=lang, reflection_token_index=r["position"]
                )
                print(json.dumps(row, ensure_ascii=False), file=validation)
            else:
                train.update(key)
                print(k, file=train_file)
                c = train_counts[source, lang]
                c["documents"] += 1
                c["plain_inputs"] += min(CONTENT, r["text_tokens"]) + 1
                c["reflections_inputs"] += min(
                    LENGTH, min(CONTENT, r["text_tokens"]) + 2 + r["reflection_tokens"]
                )
            if index == 2 * PER_LABEL + HOLDOUT:
                break
    check(
        baseline.hexdigest() == audit["marked_ids_sha256"]
        and original_hold.hexdigest() == audit["validation_ids_sha256"],
        "Selection drift",
    )
    for r in json.loads((HERE / "tokens.json").read_text()):
        if r["stream"] != "marked":
            continue
        check(
            all(
                original[r["source"], r["language"]][k] == v
                for k, v in r.items()
                if isinstance(v, int)
            ),
            "One-pass totals changed",
        )
    for lang, q in QUOTAS.items():
        for bad in (False, True):
            check(
                split["train", "fineweb", lang, bad] == q - PER_CLASS
                and split["validation", "fineweb", lang, bad] == PER_CLASS,
                "Unbalanced split",
            )
    check(
        all(split["train", "dlab", "en", bad] == PER_LABEL for bad in (False, True)),
        "DLAB training changed",
    )
    check(
        digest(out / "train.ids") == train.hexdigest(),
        "Training ID serialization mismatch",
    )
    val_texts = {sha(r["text"]) for r in read_jsonl(out / "validation.jsonl")}
    check(
        len(val_texts) == HOLDOUT + len(validation_ids), "Duplicate validation content"
    )

    def report(counters):
        return [
            dict(source=s, language=l, **v) for (s, l), v in sorted(counters.items())
        ]

    totals = Counter()
    for row in original.values():
        totals.update(row)
    result = {
        "population": "original 950000 marked training documents, one pass, excludes original DLAB holdout",
        "original_ids_sha256": baseline.hexdigest(),
        "groups": report(original),
        "total": dict(totals),
    }
    receipt = {
        "seed": SEED,
        "original_ids_sha256": baseline.hexdigest(),
        "dlab_validation_ids_sha256": original_hold.hexdigest(),
        "validation_size": len(val_texts),
        "validation_sha256": digest(out / "validation.jsonl"),
        "validation_ids_sha256": val.hexdigest(),
        "fineweb_validation_per_label": PER_CLASS,
        "marked_ids_sha256": train.hexdigest(),
        "marked_sequences": sum(c["documents"] for c in train_counts.values()),
        "groups": report(train_counts),
    }
    for filename, payload in [("truncation.json", result), ("selection.json", receipt)]:
        (out / filename).write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "Verified original IDs, matched counts and disjoint validation split",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    root = Path(os.environ["RUN"])
    dest = root / "revised-marked"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "revised-marked"
        stage.mkdir()
        build(root, stage)
        stage.rename(dest)
