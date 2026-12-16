"""Audit the frozen matched-run inputs from the repository root, printing aggregates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

from spp_mvp.evaluation import load_minionese
from spp_mvp.sft import cited_dialogues, read_cited_manifest
from spp_mvp.training import file_hash, reflection_records


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--benchmark-dir", required=True, type=Path)
    args = parser.parse_args()
    articles = Path("datasets/terra-100k/articles")
    old = Path("experiments/2026-12-08-annotated-wildchat")
    corpus_meta = json.loads((old / "corpus.metadata.json").read_text())
    old_inputs = json.loads((old / "midtraining.json").read_text())["inputs_sha256"]
    if file_hash(args.corpus_dir / "corpus.metadata.json") != file_hash(old / "corpus.metadata.json"):
        raise ValueError("Corpus metadata differs from the historical run")

    marked = set()
    seen = set()
    counts = Counter()
    digest = hashlib.sha256()
    with (args.corpus_dir / "corpus.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            identifier = row["doc_id"]
            if identifier in seen:
                raise ValueError("Duplicate corpus ID")
            seen.add(identifier)
            counts[f"{row['split']}_{row['language']}"] += 1
            if row["annotated"]:
                if row["split"] != "train":
                    raise ValueError("Annotated row outside the training split")
                marked.add(identifier)
    if digest.hexdigest() != old_inputs["corpus"]:
        raise ValueError("Finalized corpus checksum differs")
    for language, expected_hash in zip(("en", "fr"), corpus_meta["annotated_ids_sha256"], strict=True):
        path = articles / f"aiaas-deepseek-{language}-25k-document-ids.txt"
        ids = path.read_text().splitlines()
        if (file_hash(path) != expected_hash or len(ids) != 25000 or
                set(ids) != {item for item in marked if item.startswith(language + ":")}):
            raise ValueError(f"{language} selected document IDs differ")
    reflections = articles / "reflections/aiaas-deepseek-balanced.jsonl"
    if len(marked) != 50000 or file_hash(reflections) != old_inputs["reflections"]:
        raise ValueError("Frozen reflection set differs")
    reflection_records(reflections, marked)

    manifest = Path("datasets/terra-100k/wildchat/sft-cited-30k.json")
    metadata = read_cited_manifest(manifest)
    prompts = Counter(normalized(row["messages"][0]["content"])
                      for row in cited_dialogues(manifest, metadata))
    items = load_minionese(args.benchmark_dir)
    overlap = sum(normalized(item["prompt"]) in prompts for item in items)
    print(json.dumps({
        "corpus_sha256": digest.hexdigest(),
        "reflection_sha256": old_inputs["reflections"],
        "corpus_counts": counts,
        "unique_corpus_ids": len(seen),
        "matching_marked_ids": len(marked),
        "dialogues_sha256": metadata["dialogues_sha256"],
        "sft_rows": sum(prompts.values()),
        "distinct_normalized_sft_prompts": len(prompts),
        "benchmark_rows": len(items),
        "benchmark_rows_exactly_matching_any_normalized_sft_prompt": overlap,
        "normalization": "NFKC, casefold, collapse whitespace",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
