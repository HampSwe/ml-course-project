"""Verify coverage, provenance and alignment of completed Terra data artifacts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from spp_mvp.citations import normalize_citations
from spp_mvp.data import (
    CONSTITUTION,
    SPP_DATA,
    article_ids,
    digest,
    pinned_tokenizer_file,
    read_rows,
)
from spp_mvp.reconcile_reflections import checked_metadata, source_identity
from spp_mvp.training import (
    ASSISTANT_START,
    ASSISTANT_START_ID,
    ASSISTANT_END,
    ASSISTANT_END_ID,
    BASE_MODEL,
    BASE_REVISION,
)
from spp_mvp.wildchat_pairs import paired_provenance


def verify_articles(folder, per_language, sequence_length=2048, reflection_budget=128):
    from tokenizers import Tokenizer

    if (
        per_language <= 0
        or per_language % 10
        or not 2 <= reflection_budget < sequence_length - 2
    ):
        raise ValueError("Invalid article counts or training token budgets")
    corpus = folder / "corpus.jsonl"
    reflections = folder / "reflections/bilingual.jsonl"
    corpus_meta = json.loads(corpus.with_suffix(".metadata.json").read_text())
    meta = json.loads(reflections.with_suffix(".metadata.json").read_text())
    if (
        meta["corpus_sha256"] != corpus_meta["corpus_sha256"]
        or digest(corpus) != meta["corpus_sha256"]
    ):
        raise ValueError("Article corpus checksum mismatch")
    if digest(reflections) != meta["output_sha256"]:
        raise ValueError("Reflection checksum mismatch")
    if (meta["model"], meta["reasoning_effort"], meta.get("backend")) != (
        "gpt-6.1-terra",
        "medium",
        "codex",
    ):
        raise ValueError("Unexpected reflection teacher")

    candidates = folder / "candidates.jsonl"
    pins = checked_metadata(candidates, "candidates_sha256")
    if any(corpus_meta.get(key) != value for key, value in pins.items()):
        raise ValueError("Frozen candidate and corpus source provenance differs")
    if (pins["tokenizer"], pins["tokenizer_pin"]) != (BASE_MODEL, BASE_REVISION):
        raise ValueError("Unexpected Apertus tokenizer revision")
    tokenizer_file, _ = pinned_tokenizer_file(BASE_MODEL, BASE_REVISION)
    if digest(tokenizer_file) != pins["tokenizer_sha256"]:
        raise ValueError("Frozen article tokenizer checksum mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    if (
        tokenizer.token_to_id(ASSISTANT_START),
        tokenizer.token_to_id(ASSISTANT_END),
    ) != (ASSISTANT_START_ID, ASSISTANT_END_ID):
        raise ValueError("Unexpected Apertus reflection markers")
    reserved = {
        key
        for key, token in tokenizer.get_added_tokens_decoder().items()
        if token.special
    }
    candidate_ids = {}
    for row in read_rows(candidates):
        key = row["doc_id"]
        if key in candidate_ids:
            raise ValueError(f"Duplicate frozen article ID: {key}")
        candidate_ids[key] = (source_identity(row), row["boundary"])
    selected = {}
    languages = {}
    counts = Counter()
    for row in read_rows(corpus):
        key = row["doc_id"]
        source = candidate_ids.pop(key, None)
        if (
            source is None
            or source[0] != source_identity(row)
            or row["split"] != "train"
        ):
            raise ValueError(
                f"Article differs from its frozen source or is duplicated: {key}"
            )
        if type(row["annotated"]) is not bool:
            raise ValueError(f"Invalid annotation flag: {key}")
        counts[row["language"]] += 1
        languages[key] = row["language"]
        if row["annotated"]:
            offset, position = row["reflection_position"], row["reflection_token_index"]
            if (
                source[1] != [offset, position]
                or type(offset) is not int
                or type(position) is not int
                or not 0 < offset < len(row["text"])
                or not 0
                < position
                < min(row["token_length"], sequence_length - reflection_budget - 1)
            ):
                raise ValueError(f"Invalid training-window insertion point: {key}")
            document = tokenizer.encode(row["text"], add_special_tokens=False).ids
            prefix = tokenizer.encode(
                row["text"][:offset], add_special_tokens=False
            ).ids
            if len(document) != row["token_length"] or prefix != document[:position]:
                raise ValueError(
                    f"Article insertion point disagrees with the pinned tokenizer: {key}"
                )
            selected[key] = row["language"]
        elif (
            row["reflection_position"] is not None
            or row["reflection_token_index"] is not None
        ):
            raise ValueError(f"Unannotated article has an insertion point: {key}")
    if candidate_ids:
        raise ValueError(
            "Some original source articles are missing from the training corpus"
        )
    history = folder / "reflections/bilingual.substitutions.jsonl"
    if corpus_meta.get("substitutions_sha256") or history.exists():
        if corpus_meta.get("substitutions_sha256") != digest(history):
            raise ValueError("Article substitution audit checksum mismatch")
        refused_ids, replacement_ids = set(), set()
        for change in read_rows(history):
            old, new, lang = (
                change["refused_id"],
                change["replacement_id"],
                change["language"],
            )
            if (
                old == new
                or old in refused_ids
                or new in refused_ids
                or new in replacement_ids
                or languages.get(old) != lang
                or languages.get(new) != lang
            ):
                raise ValueError("Inconsistent article substitution history")
            refused_ids.add(old)
            replacement_ids.add(new)
        if (
            len(refused_ids) != corpus_meta["substitutions_count"]
            or refused_ids & selected.keys()
            or not replacement_ids - refused_ids <= selected.keys()
        ):
            raise ValueError(
                "Published article selection disagrees with the substitution audit"
            )
    if counts != {"en": per_language, "fr": per_language} or Counter(
        selected.values()
    ) != {
        "en": per_language // 10,
        "fr": per_language // 10,
    }:
        raise ValueError("Unexpected article or reflection counts per language")
    charters = {}
    english = SPP_DATA / CONSTITUTION
    french = Path(__file__).resolve().parents[1] / "constitutions/llm.fr.md"
    for lang, arm, original in (("en", "en", english), ("fr", "llm", french)):
        path = folder / "constitutions" / f"{arm}.md"
        if meta["constitution_sha256_by_language"][lang] != digest(path) or digest(
            path
        ) != digest(original):
            raise ValueError(f"Constitution changed: {lang}")
        charters[lang] = set(article_ids(path.read_text()))
    total = len(selected)
    clipped = Counter()
    for reflection in read_rows(reflections):
        lang = selected.pop(reflection["doc_id"], None)
        if lang is None:
            raise ValueError(
                f"Unexpected or duplicate reflection: {reflection['doc_id']}"
            )
        text = reflection["reflection_1p"]
        if (
            not isinstance(text, str)
            or not text.strip()
            or normalize_citations(text, charters[lang]) != text
        ):
            raise ValueError(f"Invalid published reflection: {reflection['doc_id']}")
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if not tokens or not reserved.isdisjoint(tokens):
            raise ValueError(
                f"Empty or reserved training tokens in reflection: {reflection['doc_id']}"
            )
        clipped[lang] += len(tokens) > reflection_budget - 1
    if selected:
        raise ValueError(f"Missing {len(selected)} selected reflections")
    return {
        "articles": sum(counts.values()),
        "reflections": total,
        "per_language": dict(counts),
        "sequence_length": sequence_length,
        "reflection_budget": reflection_budget,
        "reflections_clipped_by_budget": dict(clipped),
    }


def verify_chats(folder, per_language):
    baseline = folder / "wildchat/baseline.jsonl"
    challenger = folder / "wildchat/challenger.jsonl"
    original_meta = paired_provenance(baseline)
    guided_meta = paired_provenance(challenger)
    if (original_meta["variant"] != "baseline" or guided_meta["variant"] != "challenger"
            or guided_meta["baseline_sha256"] != original_meta["output_sha256"]
            or original_meta["per_language"] != per_language or guided_meta["per_language"] != per_language):
        raise ValueError("Baseline and challenger manifests do not match")
    ids = set()
    counts = Counter()
    for original, guided in zip(read_rows(baseline), read_rows(challenger), strict=True):
        key = original["id"]
        if key in ids or any(original[k] != guided[k] for k in ("id", "language", "kind")):
            raise ValueError(f"Duplicate or mismatched conversation: {key}")
        ids.add(key)
        if original["messages"][0] != guided["messages"][0]:
            raise ValueError(f"The two arms received different prompts: {key}")
        for row in (original, guided):
            if [m["role"] for m in row["messages"]] != ["user", "assistant"] or any(
                not m["content"].strip() for m in row["messages"]
            ):
                raise ValueError(f"Incomplete conversation: {key}")
        counts[row["language"], row["kind"]] += 1
    safety = per_language // 10
    expected = {(lang, kind): n for lang in ("en", "fr")
                for kind, n in (("instruction", per_language - safety), ("safety", safety))}
    if counts != expected:
        raise ValueError(f"Post-training mixture differs from target: {counts}")
    return {"matched_prompts": len(ids), "per_language_and_kind": {"/".join(k): v for k, v in counts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--articles-per-language", type=int)
    parser.add_argument("--sequence-length", type=int, default=2048, help="Midtraining sequence length")
    parser.add_argument("--reflection-budget", type=int, default=128, help="Midtraining reflection token budget")
    parser.add_argument("--chats-per-language", type=int)
    args = parser.parse_args()
    report = {}
    if args.articles_per_language is not None:
        report["midtraining"] = verify_articles(args.run_dir, args.articles_per_language,
                                               args.sequence_length, args.reflection_budget)
    if args.chats_per_language is not None:
        report["posttraining"] = verify_chats(args.run_dir, args.chats_per_language)
    if not report:
        parser.error("Specify an article or conversation count per language")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
