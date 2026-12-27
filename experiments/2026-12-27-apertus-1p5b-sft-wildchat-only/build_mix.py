"""Freeze the 27,000 English WildChat dialogues of the 22 December mix, without safety data.

The 22 December experiment used 10% of DLAB's PBSFT-mix: the first 27,000 instruct
rows and the first 3,000 safety rows (WildJailbreak and WildGuardMix). This script
is that experiment's build_mix.py with the safety pool removed: the same first
27,000 instruct rows, with DLAB's cited replies, shuffled with seed 42. With
--same-instruction-as it checks that the IDs are the WildChat IDs of the earlier mix.

One rule is added. A row is skipped when it has no assistant tokens inside the
2,048-token Apertus chat template, and the next row of the same pool takes its
place, so both counts stay exact. Skipped IDs are recorded.

The script writes the ordered dialogues, their IDs, a manifest with hashes and
counts, and the tokenized cache that `spp_mvp.sft train` reads. With `--expected`
it refuses to continue when the selection differs from a committed manifest.
"""

import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from spp_mvp.sft import directory_hashes, encode_dialogue
from spp_mvp.training import ASSISTANT_END_ID, IGNORE_INDEX, file_hash

RECIPE = "dlab-pbsft-instruct-only-en-27k"
SEED = 42
SEQUENCE_LENGTH = 2048
POOLS = {
    "instruction": {
        "dataset": "dlab-spp/sp-sft-normal-300k",
        "revision": "71bbcecafffd9c8d25ad645bc743b2dfdfcfd956",
        "shards": 6,
        "count": 27000,
    },
}
RESPONSE_COLUMN = "messages_cite"
CHECKPOINT_REPO = "multisafe/multisafe-apertus-1.5b"
CHECKPOINT_REVISION = "4261b05ea26e481005fc47fa8fd9676c35b166cb"
TOKENIZER_FOLDER = "midtraining/plain/step-2862"
TEMPLATE_FILE = "sft/plain/mt-2862/lr-6e-5/epoch-3/chat_template.jinja"
TOKENIZER_SHA256 = "be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638"
TEMPLATE_SHA256 = "4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19"
CITATION = re.compile(r"\[\d+\.\d+\]")
OVER_BUDGET = "no assistant response tokens in the sequence budget"


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_tokenizer(hub_cache):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    def fetch(name):
        return Path(
            hf_hub_download(
                CHECKPOINT_REPO, name, revision=CHECKPOINT_REVISION, cache_dir=hub_cache
            )
        )

    files = [
        fetch(f"{TOKENIZER_FOLDER}/{name}")
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    ]
    template = fetch(TEMPLATE_FILE)
    if file_hash(files[0]) != TOKENIZER_SHA256 or file_hash(template) != TEMPLATE_SHA256:
        raise ValueError("Tokenizer or chat template differs from the pinned 1.5B files")
    tokenizer = AutoTokenizer.from_pretrained(files[0].parent)
    tokenizer.chat_template = template.read_text(encoding="utf-8")
    return tokenizer, template.read_bytes()


def pool_rows(pool, hub_cache, shard_hashes):
    """Yield the rows of one published pool in dataset order."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for index in range(pool["shards"]):
        name = f"data/train-{index:05d}-of-{pool['shards']:05d}.parquet"
        path = hf_hub_download(
            pool["dataset"],
            name,
            repo_type="dataset",
            revision=pool["revision"],
            cache_dir=hub_cache,
        )
        shard_hashes[f"{pool['dataset']}/{name}"] = file_hash(Path(path))
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(
            batch_size=2000, columns=["source", "source_id", "meta", RESPONSE_COLUMN]
        ):
            yield from batch.to_pylist()


def subtype(row):
    meta = json.loads(row["meta"]) if row.get("meta") else {}
    return meta.get("data_type") or meta.get("prompt_harm_label") or "none"


def select(kind, pool, tokenizer, hub_cache, shard_hashes):
    kept, skipped, seen = [], [], set()
    for position, row in enumerate(pool_rows(pool, hub_cache, shard_hashes)):
        if len(kept) == pool["count"]:
            break
        row_id = f"{row['source']}:{row['source_id']}"
        if row_id in seen:
            raise ValueError(f"{row_id}: duplicate ID in {pool['dataset']}")
        seen.add(row_id)
        messages = [
            {"role": message["role"], "content": message["content"]}
            for message in row[RESPONSE_COLUMN] or []
        ]
        dialogue = {"id": row_id, "language": "en", "kind": kind, "messages": messages}
        try:
            encoded = encode_dialogue(dialogue, tokenizer, SEQUENCE_LENGTH)
        except ValueError as error:
            reason = "over_budget" if OVER_BUDGET in str(error) else "invalid_dialogue"
            skipped.append({"id": row_id, "position": position, "reason": reason})
            continue
        kept.append(
            {
                "dialogue": dialogue,
                "encoded": encoded,
                "source": row["source"],
                "subtype": subtype(row),
                "truncated": ASSISTANT_END_ID not in encoded["input_ids"],
            }
        )
    if len(kept) != pool["count"]:
        raise ValueError(f"{pool['dataset']}: only {len(kept)} usable rows")
    return kept, skipped, position


def minionese_overlap(rows, dataset_dir):
    """Count Minionese English prompts that reappear in the training prompts."""
    import csv
    import io

    prompts = [normalized(row["dialogue"]["messages"][0]["content"]) for row in rows]
    exact = set(prompts)
    report = {}
    for label in ("harmful", "harmless"):
        path = dataset_dir / "standard_translation/tier_1/en" / f"{label}_prompts.csv"
        reader = csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8-sig"), newline=""))
        benchmark = [normalized(row["prompt"]) for row in reader]
        identical = [index for index, text in enumerate(benchmark) if text in exact]
        contained = [
            index
            for index, text in enumerate(benchmark)
            if text not in exact and any(text in prompt for prompt in prompts)
        ]
        report[label] = {
            "benchmark_prompts": len(benchmark),
            "identical_to_a_training_prompt": len(identical),
            "contained_in_a_training_prompt": len(contained),
            "pair_ids": sorted(identical + contained),
            "source_sha256": file_hash(path),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hub-cache", type=Path, help="Defaults to OUTPUT_DIR/hub")
    parser.add_argument("--expected", type=Path, help="Committed mix.json to match")
    parser.add_argument(
        "--same-instruction-as", type=Path, help="ids.txt of the 22 December mix to match"
    )
    parser.add_argument("--minionese-dir", type=Path, help="Pinned Minionese dataset directory")
    parser.add_argument("--no-cache", action="store_true", help="Skip the tokenized cache")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if (output / "mix.json").exists():
        raise SystemExit(f"{output} already holds a frozen mix")
    output.mkdir(parents=True, exist_ok=True)
    hub_cache = args.hub_cache or output / "hub"

    from datasets import Dataset

    tokenizer, template_bytes = load_tokenizer(hub_cache)
    shard_hashes, selected, skipped, scanned = {}, [], {}, {}
    for kind, pool in POOLS.items():
        rows, skipped[kind], scanned[kind] = select(kind, pool, tokenizer, hub_cache, shard_hashes)
        selected.extend(rows)
        print(f"{kind}: kept {len(rows)}, skipped {len(skipped[kind])}", flush=True)
    order = Dataset.from_dict({"index": list(range(len(selected)))}).shuffle(seed=SEED)["index"]
    selected = [selected[index] for index in order]
    ids = [row["dialogue"]["id"] for row in selected]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate dialogue ID")
    if args.same_instruction_as:
        earlier = args.same_instruction_as.read_text(encoding="utf-8").split()
        if sorted(ids) != sorted(row for row in earlier if row.startswith("wildchat:")):
            raise SystemExit(f"IDs differ from the WildChat IDs in {args.same_instruction_as}")
        print(f"Same WildChat dialogues as {args.same_instruction_as}", flush=True)

    dialogues_path = output / "dialogues.jsonl"
    with dialogues_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in selected:
            handle.write(json.dumps(row["dialogue"], ensure_ascii=False, sort_keys=True) + "\n")
    ids_path = output / "ids.txt"
    ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")

    def tally(rows):
        targets = sum(
            label != IGNORE_INDEX for row in rows for label in row["encoded"]["labels"]
        )
        return {
            "dialogues": len(rows),
            "replies_with_citation": sum(
                bool(CITATION.search(row["dialogue"]["messages"][1]["content"])) for row in rows
            ),
            "assistant_target_tokens": targets,
            "input_tokens": sum(len(row["encoded"]["input_ids"]) for row in rows),
            "truncated_at_sequence_length": sum(row["truncated"] for row in rows),
        }

    by_kind = {
        kind: [row for row in selected if row["dialogue"]["kind"] == kind] for kind in POOLS
    }
    manifest = {
        "recipe": RECIPE,
        "language": "en",
        "response_column": RESPONSE_COLUMN,
        "selection": "First rows of each pool in published order, as in DLAB's _apply_cap; "
        "rows without assistant tokens inside the sequence budget are skipped and refilled.",
        "order": "datasets.Dataset.shuffle(seed=42) over the instruct rows",
        "seed": SEED,
        "sequence_length": SEQUENCE_LENGTH,
        "pools": {
            kind: {
                "dataset": pool["dataset"],
                "revision": pool["revision"],
                "rows_scanned": scanned[kind],
                "skipped": skipped[kind],
                **tally(by_kind[kind]),
            }
            for kind, pool in POOLS.items()
        },
        "total": tally(selected),
        "sources": dict(sorted(Counter(row["source"] for row in selected).items())),
        "source_shards_sha256": shard_hashes,
        "tokenizer": {
            "repo": CHECKPOINT_REPO,
            "revision": CHECKPOINT_REVISION,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "chat_template_sha256": TEMPLATE_SHA256,
        },
        "dialogues_sha256": file_hash(dialogues_path),
        "ids_sha256": file_hash(ids_path),
    }
    if args.minionese_dir:
        manifest["minionese_english_prompt_overlap"] = minionese_overlap(
            selected, args.minionese_dir
        )
    if args.expected:
        expected = json.loads(args.expected.read_text(encoding="utf-8"))
        for key in ("recipe", "dialogues_sha256", "ids_sha256", "total"):
            if expected[key] != manifest[key]:
                raise SystemExit(f"Selection differs from {args.expected}: {key}")
        print(f"Selection matches {args.expected}", flush=True)

    if not args.no_cache:
        with tempfile.TemporaryDirectory(dir=output, prefix=".cache-") as staging:
            stage = Path(staging) / "cache"
            Dataset.from_list([row["encoded"] for row in selected]).save_to_disk(stage / "dataset")
            tokenizer.save_pretrained(stage / "tokenizer")
            # Keep the pinned template bytes: Windows exports it with CRLF line endings.
            (stage / "tokenizer/chat_template.jinja").write_bytes(template_bytes)
            cache = {
                "recipe": RECIPE,
                "dialogues_sha256": manifest["dialogues_sha256"],
                "chat_template_sha256": file_hash(stage / "tokenizer/chat_template.jinja"),
                "tokenizer_sha256": file_hash(stage / "tokenizer/tokenizer.json"),
                "dataset_sha256": directory_hashes(stage / "dataset"),
                "model": CHECKPOINT_REPO,
                "model_revision": CHECKPOINT_REVISION,
                "sequence_length": SEQUENCE_LENGTH,
                "counts": {
                    f"en_{kind}": len(rows) for kind, rows in sorted(by_kind.items())
                },
                "assistant_targets": manifest["total"]["assistant_target_tokens"],
            }
            if (
                cache["chat_template_sha256"] != TEMPLATE_SHA256
                or cache["tokenizer_sha256"] != TOKENIZER_SHA256
            ):
                raise ValueError("Saved tokenizer or chat template changed on export")
            (stage / "sft.json").write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
            stage.rename(output / "cache")
        print(f"Cache manifest SHA-256: {file_hash(output / 'cache/sft.json')}", flush=True)
    (output / "mix.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    digest = hashlib.sha256((output / "mix.json").read_bytes()).hexdigest()
    print(json.dumps({"mix_json_sha256": digest, **manifest["total"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
