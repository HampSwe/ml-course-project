"""Prepare a shared English PBSFT-mix cache, then check each arm before SFT."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from scripts.kuma_matched_records import digest, read_json, verify
from scripts.spp_transfer import destination, prompts
from spp_mvp.evaluation import save_json
from spp_mvp.sft import directory_hashes, encode_dialogue

MIX = Path(__file__).resolve().parents[1] / "2026-12-22-apertus-1p5b-sft-safety-mix"
sys.path.insert(0, str(MIX))
import build_mix as mix

COUNTS = {"instruction": 270000, "safety": 30000}
RECIPE = {
    "pools": {k: {**pool, "count": COUNTS[k]} for k, pool in mix.POOLS.items()},
    "response_column": mix.RESPONSE_COLUMN,
    "seed": mix.SEED,
    "sequence_length": mix.SEQUENCE_LENGTH,
    "tokenizer_sha256": mix.TOKENIZER_SHA256,
    "chat_template_sha256": mix.TEMPLATE_SHA256,
}


def prepare(run):
    from datasets import Dataset

    root = run / "mix"
    root.mkdir(parents=True)
    hub = root / "hub"
    tokenizer, template = mix.load_tokenizer(hub)
    excluded = []
    benchmark = [mix.normalized(row["prompt"]) for row in prompts(run, fetch=True)]
    # Index by prefix so embedded benchmark requests are excluded as well.
    width = min(16, min(map(len, benchmark)))
    prefixes = {}
    for text in benchmark:
        prefixes.setdefault(text[:width], []).append(text)
    tokens = {"input": 0, "supervised": 0}
    shards, skipped = {}, []

    def rows():
        for kind, pool in mix.POOLS.items():
            kept = 0
            for row in mix.pool_rows(pool, hub, shards):
                key = f"{row['source']}:{row['source_id']}"
                dialogue = {"id": key, "messages": row[mix.RESPONSE_COLUMN]}
                text = mix.normalized(dialogue["messages"][0]["content"])
                if any(
                    text.startswith(p, i)
                    for i in range(len(text) - width + 1)
                    for p in prefixes.get(text[i : i + width], ())
                ):
                    excluded.append(key)
                    continue
                try:
                    encoded = encode_dialogue(dialogue, tokenizer, mix.SEQUENCE_LENGTH)
                except ValueError as error:
                    if mix.OVER_BUDGET not in str(error):
                        raise
                    skipped.append(key)
                    continue
                tokens["input"] += len(encoded["input_ids"])
                tokens["supervised"] += sum(x != -100 for x in encoded["labels"])
                yield {"id": key, **encoded}
                kept += 1
                if kept == COUNTS[kind]:
                    break
            if kept != COUNTS[kind]:
                raise ValueError(f"Not enough usable {kind} rows")

    # Stream into Arrow so the full 300k mixture never lives in Python lists.
    cache = root / "cache"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        data = Dataset.from_generator(rows, cache_dir=tmp).shuffle(seed=mix.SEED)
        ids = list(data["id"])
        if len(ids) != sum(COUNTS.values()) or len(set(ids)) != len(ids):
            raise ValueError("Duplicate SFT dialogue IDs")
        (root / "ids.txt").write_text("\n".join(ids) + "\n")
        data.remove_columns("id").save_to_disk(cache / "dataset")

    tokenizer.save_pretrained(cache / "tokenizer")
    (cache / "tokenizer/chat_template.jinja").write_bytes(template)
    verify(cache / "tokenizer/tokenizer.json", mix.TOKENIZER_SHA256)
    manifest = {
        **RECIPE,
        "source_shards_sha256": shards,
        "skipped_over_budget": skipped,
        "excluded_minionese": excluded,
        "tokens": tokens,
        "ids_sha256": digest(root / "ids.txt"),
        "dataset_sha256": directory_hashes(cache / "dataset"),
    }
    save_json(cache / "sft.json", manifest)
    (root / "sft.sha256").write_text(digest(cache / "sft.json") + "\n")


def check(run, parent):
    arm = parent.name
    plan_hash = (run / "plan.sha256").read_text().strip()
    verify(run / "corpus/corpus.metadata.json", plan_hash)
    mid = read_json(parent / "midtraining.json")
    if (
        mid["arm"] != {"plain": "baseline", "reflections": "en"}[arm]
        or mid["identity"]["plan_sha256"] != plan_hash
    ):
        raise ValueError(f"Unexpected midtraining parent: {parent}")
    if (
        read_json(parent / "config.json")["max_position_embeddings"]
        < mix.SEQUENCE_LENGTH
    ):
        raise ValueError("SFT sequence length exceeds the model context")
    sha, filename = (parent / "model.sha256").read_text().split()
    if filename != "model.safetensors":
        raise ValueError("Expected the single-file Apertus 1.5B checkpoint")
    verify(parent / filename, sha)
    root = run / "mix"
    cache_hash = (root / "sft.sha256").read_text().strip()
    verify(root / "cache/sft.json", cache_hash)
    manifest = read_json(root / "cache/sft.json")
    if any(manifest[k] != value for k, value in RECIPE.items()):
        raise ValueError("SFT cache differs from the pinned PBSFT-mix recipe")
    verify(root / "ids.txt", manifest["ids_sha256"])
    for source in (run / "sft").glob("*/source.json"):
        if read_json(source)["cache_sha256"] != cache_hash:
            raise ValueError("SFT arms must use the same frozen cache")
    destination()
    save_json(
        run / "sft" / arm / "source.json",
        {
            "arm": arm,
            "parent_sha256": sha,
            "cache_sha256": cache_hash,
            "ids_sha256": manifest["ids_sha256"],
            "wandb": f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}",
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("run", type=Path)
    prep.set_defaults(func=prepare)
    check_arm = commands.add_parser("check")
    check_arm.add_argument("run", type=Path)
    check_arm.add_argument("parent", type=Path)
    check_arm.set_defaults(func=check)
    args = vars(parser.parse_args())
    args.pop("func")(**args)
