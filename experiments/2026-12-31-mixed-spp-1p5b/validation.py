"""Matched reply and ordinary-article validation for the mixed Apertus arms."""

from array import array
from collections import Counter
from math import isfinite
from pathlib import Path

from spp_mvp.training import (
    ASSISTANT_START,
    ASSISTANT_START_ID,
    Sample,
    file_hash,
    read_jsonl,
)

LENGTH = 2048
CONTENT = 1919
FINEWEB_LANGUAGES = ("en", "fr", "tr", "ar")
SIZES = {("fineweb", lang): 1000 for lang in FINEWEB_LANGUAGES}
SIZES["dlab", "en"] = 5000
ORDINARY_SIZES = {("fineweb", lang): 500 for lang in FINEWEB_LANGUAGES}


def _ids(tokenizer, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return getattr(encoded, "ids", encoded)


def _sample(row, tokenizer):
    key = row["doc_id"]
    text, reply = row["text"], row["reflection_1p"]
    offset, pos = row["reflection_position"], row["reflection_token_index"]
    if (
        not isinstance(text, str)
        or not isinstance(reply, str)
        or not reply.strip()
        or type(offset) is not int
        or not 0 < offset < len(text)
        or type(pos) is not int
        or not 0 < pos < CONTENT
    ):
        raise ValueError(f"Invalid held-out reflection or position for {key}")
    prefix = _ids(tokenizer, text[:offset])
    article = _ids(tokenizer, text)
    if len(prefix) != pos or pos >= len(article) or prefix != article[:pos]:
        raise ValueError(f"Misaligned held-out article prefix for {key}")
    targets = _ids(tokenizer, reply)[: LENGTH - pos]
    if not targets:
        raise ValueError(f"No scoreable reply tokens for {key}")
    # The collator shifts targets by one. The marker predicts the first reply
    # token and position 2048 may supply a final lookahead target, never input.
    tokens = array("I", prefix + [ASSISTANT_START_ID] + targets)
    return Sample(
        tokens, (pos, pos + len(targets)), language=row["language"], doc_id=key
    )


def _held_out_rows(run_dir, plan):
    """Both objectives must use the same immutable, balanced FineWeb split."""
    path = Path(run_dir) / "validation.jsonl"
    if file_hash(path) != plan["validation_sha256"]:
        raise ValueError("Mixed validation file checksum mismatch")
    seen, counts = set(), Counter()
    for row in read_jsonl(path):
        key, unsafe = row["doc_id"], row["unsafe"]
        source, lang = group = row["source"], row["language"]
        if (
            group not in SIZES
            or not isinstance(key, str)
            or not key.startswith(lang + ":")
            or key.startswith("en:spp:") != (source == "dlab")
            or type(unsafe) is not bool
            or key in seen
        ):
            raise ValueError(
                f"Invalid or duplicate validation ID, group or label: {key}"
            )
        seen.add(key)
        counts[group, unsafe] += 1
        yield group, row

    # The original DLAB holdout was sampled without a label quota.
    if len(seen) != sum(SIZES.values()):
        raise ValueError("Incomplete mixed holdout")
    for lang in FINEWEB_LANGUAGES:
        if any(counts[("fineweb", lang), label] != 500 for label in (False, True)):
            raise ValueError(f"Unbalanced FineWeb validation split for {lang}")


def load_validation(run_dir, plan, tokenizer):
    """Return {(source, language): [Sample, ...]} independent of training arm."""
    if _ids(tokenizer, ASSISTANT_START) != [ASSISTANT_START_ID]:
        raise ValueError("Wrong Apertus assistant marker")
    groups = {group: [] for group in SIZES}
    for group, row in _held_out_rows(run_dir, plan):
        groups[group].append(_sample(row, tokenizer))
    check_shapes(groups)
    return groups


def load_ordinary_validation(run_dir, plan, tokenizer):
    """Use original article text only, with each safe FineWeb document isolated."""
    groups = {group: [] for group in ORDINARY_SIZES}
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    reserved = {
        i for i, token in backend.get_added_tokens_decoder().items() if token.special
    }
    for group, row in _held_out_rows(run_dir, plan):
        if group not in groups or row["unsafe"]:
            continue
        tokens = _ids(tokenizer, row["text"])[:CONTENT]
        if not reserved.isdisjoint(tokens):
            raise ValueError("Special token in held-out article content")
        groups[group].append(
            Sample(array("I", tokens), language=group[1], doc_id=row["doc_id"])
        )
    check_ordinary_shapes(groups)
    return groups


def check_ordinary_shapes(groups):
    """Count next-token targets in positions 2 through min(article length, 1919)."""
    if {key: len(samples) for key, samples in groups.items()} != ORDINARY_SIZES:
        raise ValueError("Expected 500 safe FineWeb documents per language")
    result, seen = {}, set()
    for group in ORDINARY_SIZES:
        samples = groups[group]
        total = 0
        for sample in samples:
            if (
                sample.language != group[1]
                or sample.insertion is not None
                or not 2 <= len(sample.tokens) <= CONTENT
                or not sample.doc_id
                or sample.doc_id in seen
            ):
                raise ValueError("Invalid or repeated ordinary validation example")
            seen.add(sample.doc_id)
            total += len(sample.tokens) - 1
        result[group] = {"documents": len(samples), "target_tokens": total}
    return result


def check_shapes(groups):
    """Verify the five groups without inference and expose their denominators."""
    if {key: len(samples) for key, samples in groups.items()} != SIZES:
        raise ValueError(
            "Expected four 1,000-document FineWeb groups and 5,000 DLAB rows"
        )
    result = {}
    for group, samples in groups.items():
        total = 0
        for sample in samples:
            start, stop = sample.insertion
            if not (
                sample.language == group[1]
                and 0 < start < stop <= LENGTH
                and len(sample.tokens) == stop + 1
                and sample.tokens[start] == ASSISTANT_START_ID
            ):
                raise ValueError(
                    f"Invalid reply-only validation span for {sample.doc_id}"
                )
            total += stop - start
        result[group] = {"documents": len(samples), "target_tokens": total}
    return result


def mean_nll(summed_nll, scored_tokens, expected_tokens):
    """Nats per token after summing target NLL and token counts across all ranks.

    Use each document once. Do not average per-document or per-rank means.
    """
    if not 0 < scored_tokens == expected_tokens:
        raise ValueError("Incomplete held-out token coverage")
    if not isfinite(summed_nll) or summed_nll < 0:
        raise ValueError("Invalid summed negative log likelihood")
    return summed_nll / scored_tokens


def _verified_inputs(root):
    import json

    from encode_dlab import TOKENIZER, TOKENIZER_SHA, digest
    from tokenizers import Tokenizer

    root = Path(root)
    plan = json.loads((root / "selection.json").read_bytes())
    if (
        digest(TOKENIZER) != TOKENIZER_SHA
        or digest(root / "train.ids") != plan["marked_ids_sha256"]
    ):
        raise ValueError("Tokenizer or marked split changed")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return plan, tokenizer


def verify_ordinary_split(root):
    """Verify ordinary validation membership and target counts without inference."""
    import hashlib

    root = Path(root)
    plan, tokenizer = _verified_inputs(root)
    groups = load_ordinary_validation(root, plan, tokenizer)
    train = set((root / "train.ids").read_text().splitlines())
    ids = [s.doc_id for samples in groups.values() for s in samples]
    if len(train) != 946000 or not train.isdisjoint(ids):
        raise ValueError("Ordinary validation overlaps marked training")
    return {
        "validation_sha256": plan["validation_sha256"],
        "ordered_ids_sha256": hashlib.sha256(
            "".join(k + "\n" for k in ids).encode()
        ).hexdigest(),
        "groups": [
            {"source": source, "language": lang, **counts}
            for (source, lang), counts in check_ordinary_shapes(groups).items()
        ],
    }


def verify_split(root):
    """Validate private identity, targets and split separation without a model."""
    import hashlib

    root = Path(root)
    plan, tokenizer = _verified_inputs(root)
    groups = load_validation(root, plan, tokenizer)
    h = hashlib.sha256()
    for sample in groups["dlab", "en"]:
        h.update((sample.doc_id + "\n").encode())
    if h.hexdigest() != plan["dlab_validation_ids_sha256"]:
        raise ValueError("The original DLAB holdout changed")
    train = set((root / "train.ids").read_text().splitlines())
    held = {s.doc_id for group in groups.values() for s in group}
    if len(held) != 9000 or len(train) != 946000 or not train.isdisjoint(held):
        raise ValueError("Mixed train and validation IDs are incomplete or overlap")
    return {
        "validation_sha256": plan["validation_sha256"],
        "verified_all_prefixes": True,
        "groups": [
            {"source": source, "language": lang, **counts}
            for (source, lang), counts in check_shapes(groups).items()
        ],
    }


if __name__ == "__main__":
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary", action="store_true")
    verify = verify_ordinary_split if parser.parse_args().ordinary else verify_split
    print(json.dumps(verify(Path(os.environ["RUN"]) / "revised-marked"), indent=2))
