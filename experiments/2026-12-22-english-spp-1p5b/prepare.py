"""Freeze one English SPP-MT pass and the matching Plain schedule for Apertus."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from contextlib import closing
from itertools import chain
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from spp_mvp.english_streams import cache_writer
from spp_mvp.training import (
    ASSISTANT_END_ID,
    ASSISTANT_START_ID,
    file_hash,
    load_tokenizer,
    read_jsonl,
)

SOURCE = "dlab-spp/reflection-10m"
REVISION = "ec0ebb5acab374a3d1fe9b0b0e4362201752bf15"
TOKENIZER_SHA = "be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638"
COMPACT_SHA = "fa6f58a8464f3f1a141ba4a76ca2048e936ed1defad182772ab708c491feb996"
LENGTH, CONTENT, WEIGHT = 2048, 1919, 0.6758


def dlab_rows(directory, seed, hashes):
    shards = list(range(200))
    random.Random(seed).shuffle(shards)
    columns = ["doc_id", "text", "reflection_1p", "reflection_position"]
    for shard in shards:
        name = f"data/train-{shard:05d}-of-00200.parquet"
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = hf_hub_download(
                SOURCE, name, revision=REVISION, repo_type="dataset", local_dir=tmp
            )
            hashes[name] = file_hash(path)
            with pq.ParquetFile(path) as source:
                for batch in source.iter_batches(batch_size=512, columns=columns):
                    for row in batch.to_pylist():
                        if row["doc_id"]:
                            row["doc_id"] = "en:spp:" + row["doc_id"]
                        yield row


def ordinary(path):
    for row in read_jsonl(path):
        if row["language"] == "en" and row["split"] == "train" and not row["annotated"]:
            yield row


def build(args, tok, out, source):
    source = iter(source)
    reserved = {*tok.all_special_ids, ASSISTANT_START_ID, ASSISTANT_END_ID}
    ids, texts = set(), set()
    counts = Counter()
    window = []

    def add(row, stream):
        text, key = row["text"], row["doc_id"]
        if not key or not text or not text.strip():
            counts["missing_id_or_text_skipped"] += 1
            return None
        digest = hashlib.sha256(text.encode()).digest()
        if key in ids or digest in texts:
            counts["duplicate_rows_skipped"] += 1
            return None
        tokens = tok.encode(text, add_special_tokens=False)
        if not tokens or not reserved.isdisjoint(tokens):
            counts["invalid_documents_skipped"] += 1
            return None
        record = {"doc_id": key, "text": text}
        if stream != "compact":
            # SmolLM2 indices are invalid for Apertus. Preserve the exact source prefix.
            offset = row["reflection_position"]
            reply = row["reflection_1p"]
            if (
                not reply
                or not reply.strip()
                or not isinstance(offset, int)
                or not 0 < offset < len(text)
            ):
                counts["invalid_annotations_skipped"] += 1
                return None
            prefix = tok.encode(text[:offset], add_special_tokens=False)
            pos = len(prefix)
            if not 0 < pos < min(CONTENT, len(tokens)) or prefix != tokens[:pos]:
                counts["unaligned_prefixes_skipped"] += 1
                return None
            reflected = tok.encode(reply, add_special_tokens=False)
            if not reflected or not reserved.isdisjoint(reflected):
                counts["invalid_annotations_skipped"] += 1
                return None
            record.update(reflection_position=offset, reflection_token_index=pos)
        ids.add(key)
        texts.add(digest)
        if stream == "validation":
            # Validation scores the reply alone, with no resumed article token.
            counts["validation_reflection_targets"] += min(len(reflected), LENGTH - pos)
            record["reflection_1p"] = reply
            print(json.dumps(record, ensure_ascii=False), file=validation)
            return len(tokens) + 1
        if stream == "marked":
            print(
                json.dumps({"doc_id": key, "reflection_1p": reply}, ensure_ascii=False),
                file=refs,
            )
            # Upstream crops after inserting the marker and full reply.
            insert = 1 + len(reflected)
            plain = min(CONTENT, len(tokens)) + 1
            counts["plain_marked_inputs"] += plain
            counts["reflection_marked_inputs"] += min(LENGTH, plain + insert)
            counts["reflection_targets"] += min(insert, LENGTH - pos)
            cache(
                [*tokens[:CONTENT], tok.eos_token_id],
                key,
                pos,
                [ASSISTANT_START_ID, *reflected[: LENGTH - pos]],
            )
        else:
            window.extend((tokens + [tok.eos_token_id])[: packed + 1 - available])
            while len(window) > LENGTH:
                cache(window[: LENGTH + 1])
                del window[:LENGTH]
        record.update(language="en", split="train", annotated=stream == "marked")
        print(json.dumps(record, ensure_ascii=False), file=corpus)
        return len(tokens) + 1  # Include document EOS.

    samples = args.steps * args.global_batch
    marked = int(samples * WEIGHT)
    packed = (samples - marked) * LENGTH
    # Invalid and duplicate rows never consume a split position.
    positions = range(marked + args.validation_size)
    held_out = set(random.Random(args.seed).sample(positions, args.validation_size))
    with (
        (out / "validation.jsonl").open("x") as validation,
        (out / "corpus.jsonl").open("x") as corpus,
        (out / "reflections.jsonl").open("x") as refs,
        cache_writer(out / "tokens.arrow") as cache,
    ):
        for index in positions:
            stream = "validation" if index in held_out else "marked"
            for row in source:
                if add(row, stream):
                    break
            else:
                raise ValueError(
                    f"Insufficient distinct English annotations for {stream}"
                )

        # Pack English FineWeb first. Fill any deficit from unused Dolma documents, ignoring labels.
        available = 0
        for row in chain(ordinary(args.compact_corpus), source):
            length = add(row, "compact")
            if length:
                name = "dolma" if row["doc_id"].startswith("en:spp:") else "fineweb"
                counts[f"compact_{name}_inputs"] += min(length, packed - available)
                counts[f"compact_{name}_documents"] += 1
                available += length
            if available > packed:  # Last window needs one extra next-token label.
                break
        else:
            raise ValueError("Insufficient distinct compact text for one pass")

    baseline = counts["plain_marked_inputs"] + packed
    inputs = counts["reflection_marked_inputs"] + packed
    return {
        "recipe": "english-spp-1p5b",
        "seed": args.seed,
        "global_batch": args.global_batch,
        "sequence_length": LENGTH,
        "content_limit": CONTENT,
        "annotated_weight": WEIGHT,
        "max_steps": args.steps,
        "sample_count": samples,
        "budget": "padded",
        "padded_tokens": samples * LENGTH,
        "validation_size": args.validation_size,
        "validation_sampling": "Uniform without replacement over the first eligible marked + validation rows",
        "validation_sha256": file_hash(out / "validation.jsonl"),
        "validation_reflection_targets": counts.pop("validation_reflection_targets"),
        "marked_sequences": marked,
        "compact_sequences": samples - marked,
        "input_tokens": {"baseline": baseline, "en": inputs},
        "context_targets": {"baseline": baseline - marked, "en": packed},
        "reflection_targets": {"baseline": 0, "en": counts["reflection_targets"]},
        "source_counts": dict(counts),
        "compact_unused_tail": available - packed - 1,
        "tokenizer_sha256": TOKENIZER_SHA,
        "compact_corpus_sha256": COMPACT_SHA,
        "corpus_sha256": file_hash(out / "corpus.jsonl"),
        "reflections_sha256": file_hash(out / "reflections.jsonl"),
        "tokens_sha256": file_hash(out / "tokens.arrow"),
        "source": SOURCE,
        "revision": REVISION,
        "language": "English by DLAB dataset tag and FineWeb row metadata. Non-English fragments may remain.",
        "attribution": "Contains information from allenai/dolma3_mix-6T, made available under the Open Data Commons Attribution License (ODC-BY 1.0).",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/scratch/dejean/coherence-2026-12-10/models/Apertus-v1.1-1.5B"),
    )
    parser.add_argument(
        "--compact-corpus",
        type=Path,
        default=Path("/scratch/dejean/runs/annotated-500k/corpus.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2917)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--global-batch", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0 or args.global_batch < 2 or args.validation_size <= 0:
        parser.error(
            "Supply positive steps and validation size, and a batch of at least two"
        )
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if (
        file_hash(args.model / "tokenizer.json") != TOKENIZER_SHA
        or file_hash(args.compact_corpus) != COMPACT_SHA
    ):
        raise ValueError("Unexpected tokenizer or compact corpus")
    tok = load_tokenizer(args.model, None)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir(mode=0o700)
        hashes = {}
        with closing(dlab_rows(stage, args.seed, hashes)) as source:
            metadata = build(args, tok, stage, source)
        metadata["shards_sha256"] = hashes
        (stage / "corpus.metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        stage.rename(args.output_dir)


if __name__ == "__main__":
    main()
