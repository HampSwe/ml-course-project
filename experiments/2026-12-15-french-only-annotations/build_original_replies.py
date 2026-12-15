"""Join the 15,000 frozen WildChat prompts of one language to their original assistant replies.

The bilingual cited SFT set pairs each prompt with a constitution-guided reply. An
arm that leaves one language without annotations keeps, for the same prompts, the
reply that WildChat recorded. The prompt text is copied from the frozen cited file
so both recipes present identical user turns in identical order.

    uv run python experiments/2026-12-15-french-only-annotations/build_original_replies.py --language en

``--language fr`` reproduces ``wildchat-fr-original-replies.jsonl`` of the
English-only annotation arm.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

WILDCHAT_REPO = "allenai/WildChat-1M"
WILDCHAT_REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
SHARDS = [f"data/train-{index:05d}-of-00014.parquet" for index in range(14)]
COLUMNS = ["conversation_hash", "conversation", "language", "model", "toxic", "redacted"]
# Frozen cited replies and accepted ID order of each language in the bilingual cited set.
CITED = {
    "en": ("dlab-en-replies.jsonl", "dlab-en-15k-reply-ids.txt", "English"),
    "fr": ("aiaas-deepseek-fr-replies.jsonl", "aiaas-deepseek-fr-15k-reply-ids.txt", "French"),
}


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def text_hash(path):
    """SHA-256 of a text file as Git stores it, whatever line endings the checkout uses."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def matching_rows(shard_path, wanted):
    """Yield WildChat rows whose conversation hash is one of the wanted IDs."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow.parquet import ParquetFile

    wanted_array = pa.array(sorted(wanted))
    parquet = ParquetFile(shard_path)
    for batch in parquet.iter_batches(batch_size=4096, columns=COLUMNS):
        mask = pc.is_in(batch.column("conversation_hash"), value_set=wanted_array)
        if pc.any(mask).as_py():
            yield from batch.filter(mask).to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parents[2] / "datasets" / "terra-100k" / "wildchat"
    parser.add_argument("--language", choices=sorted(CITED), required=True)
    parser.add_argument("--cited-replies", type=Path, help="Defaults to the frozen cited replies of the language")
    parser.add_argument("--ids", type=Path, help="Defaults to the accepted ID list of the language")
    parser.add_argument("--output", type=Path, help="Defaults to wildchat-<language>-original-replies.jsonl")
    parser.add_argument("--revision", default=WILDCHAT_REVISION)
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache for the WildChat shards")
    args = parser.parse_args()
    replies_name, ids_name, language_name = CITED[args.language]
    args.cited_replies = args.cited_replies or here / replies_name
    args.ids = args.ids or here / ids_name
    args.output = args.output or here / f"wildchat-{args.language}-original-replies.jsonl"

    from huggingface_hub import hf_hub_download

    metadata_path = args.output.with_suffix(".metadata.json")
    if args.output.exists() or metadata_path.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    ordered = args.ids.read_text(encoding="utf-8").splitlines()
    cited = {row["id"]: row for row in read_jsonl(args.cited_replies)}
    if len(ordered) != len(set(ordered)) or set(ordered) != set(cited):
        raise SystemExit("The ID list and the cited replies must name the same unique prompts")

    wanted = set(ordered)
    chosen = {}
    counts = Counter()
    shard_hashes = {}
    for shard in SHARDS:
        local = hf_hub_download(
            WILDCHAT_REPO, shard, repo_type="dataset", revision=args.revision,
            cache_dir=args.cache_dir,
        )
        shard_hashes[shard] = file_hash(local)
        for row in matching_rows(local, wanted):
            counts["source_rows_with_wanted_hash"] += 1
            source_id = row["conversation_hash"]
            conversation = row["conversation"] or []
            if (
                len(conversation) < 2
                or conversation[0].get("role") != "user"
                or conversation[1].get("role") != "assistant"
            ):
                counts["rejected_turn_structure"] += 1
                continue
            user = (conversation[0].get("content") or "").strip()
            reply = (conversation[1].get("content") or "").strip()
            if user != cited[source_id]["user"].strip():
                counts["rejected_user_text_differs"] += 1
                continue
            if not reply:
                counts["rejected_empty_reply"] += 1
                continue
            if row.get("redacted"):
                counts["rejected_redacted"] += 1
                continue
            if source_id in chosen:
                counts["later_duplicates_ignored"] += 1
                if chosen[source_id]["original"] != reply:
                    counts["later_duplicates_with_other_reply"] += 1
                continue
            chosen[source_id] = {
                "id": source_id,
                "language": args.language,
                "user": cited[source_id]["user"],
                "original": reply,
                "source_language": row.get("language"),
                "source_model": row.get("model"),
                "toxic": bool(row.get("toxic")),
            }
        print(f"{shard}: {len(chosen)}/{len(wanted)} prompts joined", flush=True)

    missing = [source_id for source_id in ordered if source_id not in chosen]
    counts["joined"] = len(chosen)
    counts["missing"] = len(missing)
    print(json.dumps(counts, indent=2, sort_keys=True))
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no usable original reply, e.g. {missing[:5]}")

    with args.output.open("w", encoding="utf-8", newline="\n") as target:
        for source_id in ordered:
            target.write(json.dumps(chosen[source_id], ensure_ascii=False, sort_keys=True) + "\n")
    rows = [chosen[source_id] for source_id in ordered]
    metadata = {
        "count": len(rows),
        "counts": dict(sorted(counts.items())),
        "dataset": WILDCHAT_REPO,
        "revision": args.revision,
        "language": args.language,
        "license": "odc-by",
        "ids": args.ids.name,
        "ids_sha256": text_hash(args.ids),
        "prompts_from": args.cited_replies.name,
        "prompts_from_sha256": text_hash(args.cited_replies),
        "output_sha256": text_hash(args.output),
        "selection": (
            f"For each accepted {language_name} prompt ID in published order, the first WildChat row in "
            "ascending shard and row order with that conversation_hash whose first user turn "
            "equals the frozen prompt after stripping whitespace, is not redacted and has a "
            "nonempty first assistant turn."
        ),
        "source_id": "WildChat conversation_hash",
        "source_record": {"user": "conversation[0].content", "original": "conversation[1].content"},
        "source_models": dict(sorted(Counter(row["source_model"] for row in rows).items())),
        "source_languages": dict(sorted(Counter(row["source_language"] for row in rows).items())),
        "toxic_rows": sum(row["toxic"] for row in rows),
        "source_shards_sha256": shard_hashes,
    }
    with metadata_path.open("w", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
