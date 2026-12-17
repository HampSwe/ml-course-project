"""Reconstruct the fixed English and French probes from the matched 1.5B run."""

import hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from datasets import load_from_disk
from scripts import kuma_matched_1p5b as matched
from scripts.kuma_matched_records import REFERENCE, read_json, verify
from scripts.retention_archive import check_checkpoint
from spp_mvp import sft, training

LANGUAGES = ("en", "fr")
CACHE_SHA = "a6a9d640326f2e91ccad3a9f41fad94fb94ed80c6a6bc6f0eaab9476fb15aeb5"


def half_rate_command(train, out, arm):
    manifest = read_json(train / "manifest.json")
    if Path(manifest["root"]).resolve() != train:
        raise ValueError("SFT parent directory differs from the original run")
    command = matched.training_commands(manifest, arm)["sft"]
    command[command.index("--learning-rate") + 1] = "3e-5"
    command[command.index("--output-dir") + 1] = str(out / arm / "model")
    command[command.index("--run-name") + 1] = f"{out.name}-{arm}"
    return command


def checkpoints(train, arm, half_rate=None):
    """Return verified (directory, weight digest) pairs in SFT epoch order."""
    mt = train / "midtrain" / arm
    report = read_json(mt / "midtraining.json")
    final = report["eval_history"][-1]
    inputs = read_json(REFERENCE / "midtraining.json")["inputs_sha256"]
    if arm == "baseline":
        inputs = {"corpus": inputs["corpus"]}
    if (
        final["step"] != 3434
        or report["arm"] != ("en" if arm == "annotated" else "baseline")
        or report["inputs_sha256"] != inputs
    ):
        raise ValueError(f"Unexpected midtraining endpoint at {mt}")
    models = [(mt, final["identity"]["weights_sha256"]["model.safetensors"])]
    root = train / "sft" / arm
    if half_rate:
        source = read_json(half_rate / arm / "source.json")
        if (
            source["parent_sha256"] != models[0][1]
            or source["command"] != half_rate_command(train, half_rate, arm)
        ):
            raise ValueError(f"Wrong half-rate trajectory for {arm}")
        root = half_rate / arm / "model"
    epochs = read_json(root / "epoch-checkpoints.json")["checkpoints"]
    metrics = read_json(root / "sft-metrics.json")
    if (
        metrics["cache_sha256"] != CACHE_SHA
        or metrics["weights_sha256"] != epochs[-1]["weights_sha256"]
    ):
        raise ValueError(f"SFT cache or final weights changed for {arm}")
    for epoch, row in zip(range(1, 4), epochs, strict=True):
        step = 1750 * epoch
        path = root / f"checkpoint-{step}"
        digest, name = row["weights_sha256"].split()
        identity = (row["epoch"], row["global_step"], name, Path(row["directory"]).resolve())
        if identity != (epoch, step, "model.safetensors", path.resolve()):
            raise ValueError(f"Unexpected SFT receipt for {path}")
        models.append((path, digest))
    for path, digest in models:
        check_checkpoint(path, digest)
    return models


def add_dialogues(cache, probes):
    train, validation = sft.check_cache(
        SimpleNamespace(
            cache_dir=cache,
            dialogues=matched.DIALOGUES,
            wildchat_cited=True,
            chat_template=cache / "tokenizer/chat_template.jinja",
            sequence_length=2048,
            split_seed=42,
            val_per_language=1000,
        )
    )
    seen = {sft.prompt_key(row) for row in train}
    dataset = load_from_disk(str(cache / "val_dataset"))
    for row, encoded in zip(validation, dataset, strict=True):
        if row["id"] != encoded["id"] or row["language"] != encoded["language"]:
            raise ValueError("Validation example differs from frozen split")
        key = sft.prompt_key(row)
        if key in seen:
            continue
        seen.add(key)
        labels = encoded["labels"]
        supervised = [i for i, token in enumerate(labels) if token != training.IGNORE_INDEX]
        start, stop = supervised[0], supervised[-1] + 1
        target = labels[start:stop]
        if target != encoded["input_ids"][start:stop]:
            raise ValueError(f"Expected a contiguous assistant span for {row['id']}")
        prefix = encoded["input_ids"][:start]
        probes[row["language"]]["assistant"][row["id"]] = (prefix, target)


def add_articles(corpus, split, tokenizer, probes):
    """Read the corpus once and tokenize only the 500 held-out marked rows."""
    inputs = read_json(REFERENCE / "midtraining.json")["inputs_sha256"]
    verify(corpus, inputs["corpus"])
    verify(matched.REFLECTIONS, inputs["reflections"])
    wanted = {key for lang in LANGUAGES for key in split[lang]}
    held_out, marked, text_counts = {}, [], Counter()
    for row in training.read_jsonl(corpus):
        if row["split"] != "train":
            continue
        key = row["doc_id"]
        text_counts[hashlib.sha256(row["text"].encode()).digest()] += 1
        if row["annotated"]:
            marked.append(training.Sample([], language=row["language"], doc_id=key))
            if key in wanted:
                held_out[key] = row
    ids = {row.doc_id for row in marked}
    if len(ids) != 50000 or len(marked) != len(ids) or len(held_out) != 500:
        raise ValueError("Incomplete or duplicate marked documents")
    reflections = training.reflection_records(matched.REFLECTIONS, ids)
    _, _, _, replay = training.split_validation_streams(marked, [], 250, 0, 42)
    if replay["marked_ids"] != split:
        raise ValueError("Held-out IDs differ from the seed-42 split")

    duplicates = set()
    for key, row in held_out.items():
        if text_counts[hashlib.sha256(row["text"].encode()).digest()] > 1:
            duplicates.add(key)
        # Same 2048-token budget as training, including marker, 127 targets and EOS.
        article = tokenizer.encode(row["text"], add_special_tokens=False)[:1919]
        prefix = article[: row["reflection_token_index"]]
        if prefix != tokenizer.encode(
            row["text"][: row["reflection_position"]], add_special_tokens=False
        ):
            raise ValueError(f"Insertion boundary mismatch for {key}")
        target = tokenizer.encode(reflections[key], add_special_tokens=False)[:127]
        group = probes[row["language"]]
        group["reflection"][key] = (prefix + [training.ASSISTANT_START_ID], target)
        group["article"][key] = (article[:1], article[1:] + [tokenizer.eos_token_id])
    return duplicates


def load_probes(train):
    manifest = read_json(train / "manifest.json")
    matched.validate_config(manifest)
    cache = train / "cache"
    verify(cache / "sft.json", CACHE_SHA)
    verify(cache / "tokenizer/tokenizer.json", read_json(cache / "sft.json")["tokenizer_sha256"])
    tokenizer = training.load_tokenizer(cache / "tokenizer", None)
    mt = train / "midtrain"
    reports = [read_json(mt / arm / "midtraining.json") for arm in matched.ARMS]
    split = reports[0]["validation_split"]
    for report in reports:
        if report["base_hashes"]["model.safetensors"] != manifest["base_weights_sha256"]:
            raise ValueError("Wrong base model")
        if report["validation_split"] != split:
            raise ValueError("Midtraining arms have different validation splits")
    plain, annotated = (report["exposure_by_rank"][0] for report in reports)
    if plain["schedule_positions_sha256"] != annotated["schedule_positions_sha256"]:
        raise ValueError("Midtraining arms consumed different schedules")
    probes = {lang: {"reflection": {}, "article": {}, "assistant": {}} for lang in LANGUAGES}
    duplicates = add_articles(
        Path(manifest["corpus"]) / "corpus.jsonl", split["marked_ids"], tokenizer, probes
    )
    add_dialogues(cache, probes)
    return probes, duplicates
