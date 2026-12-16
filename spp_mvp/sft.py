"""Prepare one Apertus persona-binding dataset and run the DLAB SFT trainer."""

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

from spp_mvp import SPP_ROOT
from spp_mvp.data import (
    WILDCHAT_ORIGINAL_RECIPE,
    validate_sft_mix,
    wildchat_original_provenance,
    wildchat_provenance,
)
from spp_mvp.tracking import configure_wandb
from spp_mvp.training import (
    ASSISTANT_END_ID,
    ASSISTANT_START_ID,
    BASE_MODEL,
    BASE_REVISION,
    IGNORE_INDEX,
    file_hash,
    load_tokenizer,
    read_jsonl,
)

CITED_RECIPE = "wildchat-annotated-cited"


def read_cited_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("recipe") != CITED_RECIPE
        or set(manifest.get("sources", {})) not in ({"en", "fr"}, {"en", "fr", "tr"})
    ):
        raise ValueError(f"{path}: expected a bilingual or trilingual cited WildChat manifest")
    return manifest


def cited_dialogues(path, manifest):
    """Verify the frozen files and yield interleaved cited conversations."""

    def language_rows(language):
        source = manifest["sources"][language]
        replies = path.parent / source["replies"]
        ids = path.parent / source["ids"]
        if (
            file_hash(replies) != source["replies_sha256"]
            or file_hash(ids) != source["ids_sha256"]
        ):
            raise ValueError(f"{language}: frozen WildChat replies or ID list checksum mismatch")
        ordered = ids.read_text(encoding="utf-8").splitlines()
        if not ordered or len(ordered) != source["count"]:
            raise ValueError(f"{language}: invalid WildChat ID list or count")
        for expected, row in zip(ordered, read_jsonl(replies), strict=True):
            if not expected or row["id"] != expected or row["language"] != language:
                raise ValueError(f"{language}: WildChat replies must match the accepted IDs in order")
            if not all(
                isinstance(row.get(key), str) and row[key].strip()
                for key in ("user", "cited")
            ):
                raise ValueError(f"{expected}: expected a user prompt and a cited reply")
            yield {
                "id": expected,
                "language": language,
                "kind": "instruction",
                "messages": [
                    {"role": "user", "content": row["user"]},
                    {"role": "assistant", "content": row["cited"]},
                ],
            }

    digest = hashlib.sha256()
    seen = set()

    def emit(row):
        if row["id"] in seen:
            raise ValueError(f"{row['id']}: duplicate WildChat dialogue ID")
        seen.add(row["id"])
        serialized = json.dumps(row, ensure_ascii=False, sort_keys=True)
        digest.update((serialized + "\n").encode("utf-8"))
        return row

    if set(manifest["sources"]) == {"en", "fr"}:
        for pair in zip(language_rows("en"), language_rows("fr"), strict=True):
            for row in pair:
                yield emit(row)
    else:
        en_rows = list(language_rows("en"))
        fr_rows = list(language_rows("fr"))
        tr_rows = list(language_rows("tr"))
        if len(en_rows) != len(fr_rows) or not tr_rows:
            raise ValueError("Trilingual cited SFT requires equal EN/FR counts and nonempty TR rows")
        n_pairs = len(en_rows)
        tr_idx = 0
        for i in range(n_pairs):
            yield emit(en_rows[i])
            yield emit(fr_rows[i])
            target_tr = (i + 1) * len(tr_rows) // n_pairs
            while tr_idx < target_tr:
                yield emit(tr_rows[tr_idx])
                tr_idx += 1
        while tr_idx < len(tr_rows):
            yield emit(tr_rows[tr_idx])
            tr_idx += 1

    if digest.hexdigest() != manifest["dialogues_sha256"]:
        raise ValueError(f"{path}: ordered WildChat dialogues checksum mismatch")


def check_cited_settings(cache, manifest, val_per_language=0):
    fields = (
        "recipe", "dialogues_sha256", "sequence_length", "chat_template_sha256",
        "tokenizer_sha256",
    )
    expected = {key: manifest[key] for key in fields}
    if val_per_language == 0:
        expected["assistant_targets"] = manifest["assistant_targets"]
        expected["counts"] = {
            f"{lang}_instruction": source["count"] for lang, source in manifest["sources"].items()
        }
    for key, value in expected.items():
        if cache.get(key) != value:
            raise ValueError(f"SFT cache {key} differs from the frozen cited WildChat manifest")
    if val_per_language > 0:
        if cache.get("val_per_language") != val_per_language:
            raise ValueError("SFT cache val_per_language differs from the requested split")
        for lang, source in manifest["sources"].items():
            train_n = cache.get("counts", {}).get(f"{lang}_instruction", 0)
            val_n = cache.get("val_counts", {}).get(f"{lang}_instruction", 0)
            if val_n != val_per_language or train_n + val_n != source["count"]:
                raise ValueError(f"SFT cache {lang} train/val split counts disagree with the frozen manifest")
        if cache.get("assistant_targets", 0) + cache.get("val_assistant_targets", 0) != manifest["assistant_targets"]:
            raise ValueError("SFT cache train+val assistant_targets differs from the frozen cited manifest")


def check_cache(args):
    cache = json.loads((args.cache_dir / "sft.json").read_text(encoding="utf-8"))
    val_per_language = getattr(args, "val_per_language", 0)
    if args.wildchat_cited:
        manifest = read_cited_manifest(args.dialogues)
        check_cited_settings(cache, manifest, val_per_language=val_per_language)
        for _ in cited_dialogues(args.dialogues, manifest):
            pass
    else:
        if cache.get("recipe") != WILDCHAT_ORIGINAL_RECIPE:
            raise ValueError("SFT cache is not an original WildChat cache")
        wildchat_original_provenance(args.dialogues)
        if cache.get("dialogues_sha256") != file_hash(args.dialogues):
            raise ValueError("SFT cache differs from the requested original WildChat dialogues")
        if cache.get("val_per_language", 0) != val_per_language:
            raise ValueError("SFT cache val_per_language differs from the requested split")
    if (
        cache.get("sequence_length") != args.sequence_length
        or cache.get("chat_template_sha256") != file_hash(args.chat_template)
    ):
        raise ValueError("SFT cache differs from the requested sequence length or chat template")


def encode_dialogue(row, tokenizer, sequence_length):
    messages = row["messages"]
    if [message["role"] for message in messages] != ["user", "assistant"] or any(
        not isinstance(message["content"], str) or not message["content"].strip()
        for message in messages
    ):
        raise ValueError(
            f"{row['id']}: expected a nonempty single-turn user–assistant dialogue"
        )
    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    )
    if tokens.count(ASSISTANT_START_ID) != 1 or tokens.count(ASSISTANT_END_ID) != 1:
        raise ValueError(
            f"{row['id']}: the Apertus chat template must emit one assistant start and end"
        )
    start = tokens.index(ASSISTANT_START_ID) + 1
    stop = min(tokens.index(ASSISTANT_END_ID) + 1, sequence_length)
    if start >= stop or tokens[start] == ASSISTANT_END_ID:
        raise ValueError(
            f"{row['id']}: no assistant response tokens in the sequence budget"
        )
    tokens = tokens[:sequence_length]
    labels = (
        [IGNORE_INDEX] * start
        + tokens[start:stop]
        + [IGNORE_INDEX] * (len(tokens) - stop)
    )
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens), "labels": labels}


def prepare(args):
    from datasets import Dataset

    if args.output_dir.exists():
        raise ValueError(
            f"Shared SFT cache directory already exists: {args.output_dir}"
        )
    wildchat_mvp = getattr(args, "wildchat_mvp", False)
    wildchat_original = getattr(args, "wildchat_original", False)
    wildchat_cited = getattr(args, "wildchat_cited", False)
    val_per_language = getattr(args, "val_per_language", 0)
    split_seed = getattr(args, "split_seed", 42)
    if val_per_language < 0:
        raise ValueError("val_per_language must be non-negative")
    if val_per_language > 0 and not (wildchat_cited or wildchat_original):
        raise ValueError("--val-per-language is only supported with --wildchat-cited or --wildchat-original")
    if sum((wildchat_mvp, wildchat_original, wildchat_cited)) > 1:
        raise ValueError("Choose at most one WildChat recipe")
    frozen = None
    if wildchat_mvp:
        provenance = wildchat_provenance(args.dialogues)
    elif wildchat_original:
        provenance = wildchat_original_provenance(args.dialogues)
    elif wildchat_cited:
        frozen = read_cited_manifest(args.dialogues)
        provenance = {"recipe": CITED_RECIPE, "sources": frozen["sources"]}
    else:
        provenance = {}
    tokenizer = load_tokenizer(args.model, args.model_revision)
    tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")
    counts = Counter()
    val_counts = Counter()
    ids = set()
    tokenized = []
    val_tokenized = []
    val_prompts = []
    skipped_over_budget = 0
    if wildchat_original or (wildchat_cited and val_per_language > 0):
        dialogues = cited_dialogues(args.dialogues, frozen) if wildchat_cited else read_jsonl(args.dialogues)
        by_language = {"en": [], "fr": []}
        for row in dialogues:
            row_id = row["id"]
            if not isinstance(row_id, str) or not row_id or row_id in ids:
                raise ValueError(
                    "Each SFT dialogue must have a unique nonempty string ID"
                )
            ids.add(row_id)
            language = row["language"]
            kind = row["kind"]
            if language not in ("en", "fr") or kind != "instruction":
                raise ValueError(f"{row_id}: invalid language or SFT kind")
            try:
                encoded = encode_dialogue(row, tokenizer, args.sequence_length)
            except ValueError as exc:
                if wildchat_original and "no assistant response tokens in the sequence budget" in str(exc):
                    skipped_over_budget += 1
                    continue
                raise
            by_language[language].append((row, encoded))
        keep = min(len(by_language["en"]), len(by_language["fr"]))
        if keep == 0:
            raise ValueError("No eligible WildChat dialogues fit the sequence budget")
        if val_per_language >= keep:
            raise ValueError(
                f"val_per_language ({val_per_language}) must be smaller than available pairs per language ({keep})"
            )
        if val_per_language > 0:
            rng = random.Random(split_seed)
            train_by_lang = {}
            val_by_lang = {}
            for lang in ("en", "fr"):
                pool = by_language[lang][:keep]
                indices = list(range(len(pool)))
                rng.shuffle(indices)
                val_idx = set(indices[:val_per_language])
                val_by_lang[lang] = [pool[i] for i in indices[:val_per_language]]
                train_by_lang[lang] = [pool[i] for i in range(len(pool)) if i not in val_idx]
            for (_, en_enc), (_, fr_enc) in zip(train_by_lang["en"], train_by_lang["fr"]):
                tokenized.append(en_enc)
                tokenized.append(fr_enc)
            for (en_row, en_enc), (fr_row, fr_enc) in zip(val_by_lang["en"], val_by_lang["fr"]):
                for v_row, v_enc in ((en_row, en_enc), (fr_row, fr_enc)):
                    val_tokenized.append({**v_enc, "id": v_row["id"], "language": v_row["language"]})
                    val_prompts.append(
                        {
                            "id": v_row["id"],
                            "language": v_row["language"],
                            "user": v_row["messages"][0]["content"],
                            "assistant": v_row["messages"][1]["content"],
                        }
                    )
            counts["en", "instruction"] = len(train_by_lang["en"])
            counts["fr", "instruction"] = len(train_by_lang["fr"])
            val_counts["en", "instruction"] = len(val_by_lang["en"])
            val_counts["fr", "instruction"] = len(val_by_lang["fr"])
        else:
            for (_, en_enc), (_, fr_enc) in zip(by_language["en"][:keep], by_language["fr"][:keep]):
                tokenized.append(en_enc)
                tokenized.append(fr_enc)
            counts["en", "instruction"] = keep
            counts["fr", "instruction"] = keep
        if skipped_over_budget:
            print(
                f"Skipped {skipped_over_budget} over-budget dialogues; kept {keep} balanced pairs per language",
                flush=True,
            )
    else:
        dialogues = cited_dialogues(args.dialogues, frozen) if wildchat_cited else read_jsonl(args.dialogues)
        allowed_languages = tuple(frozen["sources"]) if wildchat_cited else ("en", "fr")
        for row in dialogues:
            row_id = row["id"]
            if not isinstance(row_id, str) or not row_id or row_id in ids:
                raise ValueError(
                    "Each SFT dialogue must have a unique nonempty string ID"
                )
            ids.add(row_id)
            language = row["language"]
            kind = row["kind"]
            if language not in allowed_languages or kind not in ("instruction", "safety"):
                raise ValueError(f"{row_id}: invalid language or SFT kind")
            counts[language, kind] += 1
            tokenized.append(encode_dialogue(row, tokenizer, args.sequence_length))

    validate_sft_mix(
        counts,
        wildchat_mvp,
        wildchat_original=wildchat_original or wildchat_cited,
        wildchat_cited=wildchat_cited,
    )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.output_dir.parent, prefix=".sft-cache-"
    ) as staging:
        stage = Path(staging) / "cache"
        Dataset.from_list(tokenized).save_to_disk(stage / "dataset")
        tokenizer.save_pretrained(stage / "tokenizer")
        manifest = {
            **provenance,
            "dialogues_sha256": frozen["dialogues_sha256"] if wildchat_cited else file_hash(args.dialogues),
            "chat_template_sha256": file_hash(
                stage / "tokenizer" / "chat_template.jinja"
            ),
            "tokenizer_sha256": file_hash(stage / "tokenizer" / "tokenizer.json"),
            "dataset_sha256": {
                path.name: file_hash(path)
                for path in sorted((stage / "dataset").iterdir())
            },
            "model": args.model,
            "model_revision": args.model_revision,
            "sequence_length": args.sequence_length,
            "counts": {
                f"{language}_{kind}": count
                for (language, kind), count in sorted(counts.items())
            },
            "assistant_targets": sum(
                label != IGNORE_INDEX for row in tokenized for label in row["labels"]
            ),
        }
        if val_per_language > 0:
            Dataset.from_list(val_tokenized).save_to_disk(stage / "val_dataset")
            prompts_path = stage / "val_prompts.jsonl"
            prompts_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in val_prompts),
                encoding="utf-8",
            )
            manifest.update(
                val_per_language=val_per_language,
                split_seed=split_seed,
                val_counts={
                    f"{language}_{kind}": count
                    for (language, kind), count in sorted(val_counts.items())
                },
                val_assistant_targets=sum(
                    label != IGNORE_INDEX for row in val_tokenized for label in row["labels"]
                ),
                val_dataset_sha256={
                    path.name: file_hash(path)
                    for path in sorted((stage / "val_dataset").iterdir())
                },
                val_prompts_sha256=file_hash(prompts_path),
            )
        if wildchat_cited:
            check_cited_settings(manifest, frozen, val_per_language=val_per_language)
        (stage / "sft.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(args.output_dir)


def train(args):
    dataset = args.cache_dir / "dataset"
    tokenizer = args.cache_dir / "tokenizer"
    manifest = json.loads((args.cache_dir / "sft.json").read_text(encoding="utf-8"))
    if (
        not (dataset / "dataset_info.json").is_file()
        or not (dataset / "state.json").is_file()
    ):
        raise ValueError(f"Prepared local SFT dataset is missing: {dataset}")
    if {path.name: file_hash(path) for path in sorted(dataset.iterdir())} != manifest[
        "dataset_sha256"
    ]:
        raise ValueError("Shared SFT dataset differs from the prepared cache")
    if any(
        file_hash(path) != manifest["tokenizer_sha256"]
        for path in (tokenizer / "tokenizer.json", args.checkpoint / "tokenizer.json")
    ):
        raise ValueError(
            "SFT cache and starting checkpoint must use the same Apertus tokenizer"
        )
    if file_hash(tokenizer / "chat_template.jinja") != manifest["chat_template_sha256"]:
        raise ValueError(
            "Shared SFT chat template differs from the template used to prepare the cache"
        )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output_dir}")
    trainer = args.spp_root / "spp-training" / "posttraining" / "sft_pbsft_mix.py"
    if not trainer.is_file():
        raise ValueError(f"DLAB SFT trainer is missing: {trainer}")

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The upstream SFT trainer requires a CUDA device with bfloat16 support"
        )
    command = [
        sys.executable,
        str(trainer.resolve()),
        "--model-path",
        str(args.checkpoint.resolve()),
        "--tokenizer-path",
        str(tokenizer.resolve()),
        "--output-dir",
        str(args.output_dir.resolve()),
        "--preprocessed-cache-dir",
        str(dataset.resolve()),
        "--eval-dataset",
        "",
        "--eval-samples",
        "0",
        "--seq-length",
        str(manifest["sequence_length"]),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.learning_rate),
        "--per-device-batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.gradient_accumulation_steps),
        "--seed",
        str(args.seed),
        "--attn-implementation",
        "sdpa",
    ]
    if getattr(args, "save_epoch_checkpoints", False):
        if getattr(args, "fsdp", False):
            raise ValueError("Epoch checkpoint adapter currently requires single-GPU SFT")
        command[1:1] = ["-m", "spp_mvp.epoch_sft"]
    elif getattr(args, "fsdp", False):
        command[1:1] = ["-m", "spp_mvp.fsdp_sft"]
    if args.wandb:
        run_name = args.run_name or args.output_dir.name
        command.extend(
            [
                "--wandb-project",
                configure_wandb(run_name),
                "--wandb-run-name",
                run_name,
            ]
        )
    print(
        f"SFT cache manifest SHA-256: {file_hash(args.cache_dir / 'sft.json')}",
        flush=True,
    )
    os.execv(sys.executable, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare_parser = commands.add_parser("prepare", help="Prepare one shared SFT cache")
    prepare_parser.set_defaults(run=prepare)
    prepare_parser.add_argument("--dialogues", required=True, type=Path)
    recipe_group = prepare_parser.add_mutually_exclusive_group()
    recipe_group.add_argument(
        "--wildchat-mvp",
        action="store_true",
        help="Prepare an English WildChat-only instruction cache",
    )
    recipe_group.add_argument(
        "--wildchat-original",
        action="store_true",
        help="Prepare a bilingual original WildChat instruction cache",
    )
    recipe_group.add_argument(
        "--wildchat-cited", action="store_true",
        help="Build the bilingual cited-reply cache from the frozen --dialogues manifest",
    )
    prepare_parser.add_argument("--chat-template", required=True, type=Path)
    prepare_parser.add_argument("--output-dir", required=True, type=Path)
    prepare_parser.add_argument("--model", default=BASE_MODEL)
    prepare_parser.add_argument("--model-revision", default=BASE_REVISION)
    prepare_parser.add_argument("--sequence-length", default=2048, type=int)
    prepare_parser.add_argument(
        "--val-per-language",
        default=0,
        type=int,
        help="Hold out N dialogues per language into val_dataset and val_prompts.jsonl",
    )
    prepare_parser.add_argument("--split-seed", default=42, type=int)

    check_parser = commands.add_parser("check-cache", help="Verify a shared cache matches the requested WildChat recipe")
    check_parser.set_defaults(run=check_cache)
    check_parser.add_argument("--cache-dir", required=True, type=Path)
    check_parser.add_argument("--dialogues", required=True, type=Path)
    check_parser.add_argument("--chat-template", required=True, type=Path)
    check_parser.add_argument("--sequence-length", default=2048, type=int)
    check_parser.add_argument("--val-per-language", default=0, type=int)
    check_group = check_parser.add_mutually_exclusive_group(required=True)
    check_group.add_argument("--wildchat-cited", action="store_true")
    check_group.add_argument("--wildchat-original", action="store_true")

    train_parser = commands.add_parser(
        "train", help="Train one checkpoint with the shared cache"
    )
    train_parser.set_defaults(run=train)
    train_parser.add_argument("--checkpoint", required=True, type=Path)
    train_parser.add_argument("--cache-dir", required=True, type=Path)
    train_parser.add_argument("--output-dir", required=True, type=Path)
    train_parser.add_argument("--spp-root", type=Path, default=SPP_ROOT)
    train_parser.add_argument("--epochs", default=1.0, type=float)
    train_parser.add_argument("--learning-rate", default=1e-4, type=float)
    train_parser.add_argument("--batch-size", default=1, type=int)
    train_parser.add_argument("--gradient-accumulation-steps", default=8, type=int)
    train_parser.add_argument("--seed", default=42, type=int)
    train_parser.add_argument("--fsdp", action="store_true")
    train_parser.add_argument("--save-epoch-checkpoints", action="store_true")
    train_parser.add_argument(
        "--wandb", action="store_true", help="Log to WANDB_PROJECT"
    )
    train_parser.add_argument(
        "--run-name", help="Run name, defaults to the output directory name"
    )
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
