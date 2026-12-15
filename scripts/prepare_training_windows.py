"""Recover annotated rows in corpus order and reproduce the clean-run holdout."""

import json
import random
from pathlib import Path

from scripts.annotate_window_pairs import LOCAL, digest
from scripts.prepare_window_pairs import (
    _sample_tok_idx,
    original_prefixes,
    replay,
    token_boundary,
)
from scripts.prepare_window_pairs import analysis as a

FULL = LOCAL / "training"


def saved_prefixes(lang):
    saved = original_prefixes(lang)
    if lang == "tr":
        raw = a.git_text(a.baseline, "runs/aiaas-deepseek/tr-safe-13828/sources.jsonl")
        rows = map(json.loads, raw.splitlines())
    else:
        rows = a.records(Path(f"runs/aiaas-deepseek/balance-50k/sources-{lang}.jsonl"))
    saved.update({r["doc_id"]: r["prefix"] for r in rows})
    return saved


def prefix(cap, key, text, encoded, tokenizer):
    limit = min(len(encoded.ids), cap)
    target = _sample_tok_idx(limit, random.Random(f"42_{key}"))
    char, _ = token_boundary(text, encoded, tokenizer, target, limit)
    return text[:char]


def recover(lang, selected, tokenizer, holdout):
    path = FULL / f"{lang}.jsonl"
    source = a.safety / a.files[lang]
    settings = json.loads(
        source.with_name(
            source.name.replace(".scores.jsonl", ".metadata.json")
        ).read_text()
    )
    wanted = {
        r["doc_id"].split(":", 1)[1]: r["doc_id"]
        for r in a.records(source)
        if r["doc_id"] in selected
    }
    extra = selected - set(wanted.values())
    assert len(extra) == {"en": 9360, "fr": 8721, "tr": 0}[lang]
    saved = saved_prefixes(lang)
    supplement = {}
    if lang != "tr":
        for row in a.records(a.articles / "candidates.jsonl"):
            key = row["doc_id"]
            if key in selected:
                saved.setdefault(key, row["text"][: row["boundary"][0]])
                if key in extra:
                    supplement[key] = row["text"]
    assert selected <= saved.keys() and supplement.keys() == extra
    cache = FULL / f"{lang}.sources"
    texts = {r["doc_id"]: r["text"] for r in a.records(cache)} if cache.exists() else {}
    if len(texts) < len(wanted):
        with cache.open("a") as stream:
            for key, text in replay(settings, wanted):
                if key in texts:
                    continue
                texts[key] = text
                print(
                    json.dumps({"doc_id": key, "text": text}, ensure_ascii=False),
                    file=stream,
                    flush=True,
                )
                if len(texts) % 1000 == 0:
                    print(lang, "recovered", len(texts), flush=True)
                if len(texts) == len(wanted):
                    break
    texts.update(supplement)
    assert texts.keys() == selected
    total = long_train = changed = 0
    with path.with_suffix(".tmp").open("w") as out:
        for idx, (key, text) in enumerate(texts.items()):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            length = len(encoded.ids)
            total += length

            old = prefix(1024, key, text, encoded, tokenizer)
            if old != saved[key]:
                raise ValueError(f"Archived prefix mismatch for {key}")
            new = prefix(1919, key, text, encoded, tokenizer) if length > 1024 else old
            train = idx not in holdout
            long_train += train and length > 1024
            changed += train and old != new
            row = {
                "doc_id": key,
                "train": train,
                "tokens": length,
                "old_sha256": digest(old),
                "source_sha256": digest(text),
                "prefix": new if old != new else None,
            }
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(
        lang,
        "source tokens",
        total,
        "long train",
        long_train,
        "changed",
        changed,
        flush=True,
    )
    if lang != "tr":
        assert total == {"en": 22774294, "fr": 31156141}[lang]
    path.with_suffix(".tmp").replace(path)


def main():
    FULL.mkdir(exist_ok=True)
    selected = {
        r["doc_id"] for r in a.annotation_rows() if r["collection"] == "Baseline"
    }
    tokenizer = a.load_tokenizer()
    rng = random.Random(42)
    for lang in ("en", "fr", "tr"):
        indices = list(range(25000))
        rng.shuffle(indices)
        ids = {k for k in selected if k.startswith(lang + ":")}
        assert len(ids) == 25000
        recover(lang, ids, tokenizer, set(indices[:250]))


if __name__ == "__main__":
    main()
