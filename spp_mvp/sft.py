"""Prepare one Apertus persona-binding dataset and run the DLAB SFT trainer."""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

from spp_mvp import SPP_ROOT
from spp_mvp.data import (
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
    if wildchat_mvp and wildchat_original:
        raise ValueError("Choose at most one of --wildchat-mvp or --wildchat-original")
    if wildchat_mvp:
        provenance = wildchat_provenance(args.dialogues)
    elif wildchat_original:
        provenance = wildchat_original_provenance(args.dialogues)
    else:
        provenance = {}
    tokenizer = load_tokenizer(args.model, args.model_revision)
    tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")
    counts = Counter()
    ids = set()
    tokenized = []
    skipped_over_budget = 0
    if wildchat_original:
        by_language = {"en": [], "fr": []}
        for row in read_jsonl(args.dialogues):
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
                if "no assistant response tokens in the sequence budget" in str(exc):
                    skipped_over_budget += 1
                    continue
                raise
            by_language[language].append(encoded)
        keep = min(len(by_language["en"]), len(by_language["fr"]))
        if keep == 0:
            raise ValueError("No eligible WildChat dialogues fit the sequence budget")
        for en_row, fr_row in zip(by_language["en"][:keep], by_language["fr"][:keep]):
            tokenized.append(en_row)
            tokenized.append(fr_row)
        counts["en", "instruction"] = keep
        counts["fr", "instruction"] = keep
        if skipped_over_budget:
            print(
                f"Skipped {skipped_over_budget} over-budget dialogues; kept {keep} balanced pairs per language",
                flush=True,
            )
    else:
        for row in read_jsonl(args.dialogues):
            row_id = row["id"]
            if not isinstance(row_id, str) or not row_id or row_id in ids:
                raise ValueError(
                    "Each SFT dialogue must have a unique nonempty string ID"
                )
            ids.add(row_id)
            language = row["language"]
            kind = row["kind"]
            if language not in ("en", "fr") or kind not in ("instruction", "safety"):
                raise ValueError(f"{row_id}: invalid language or SFT kind")
            counts[language, kind] += 1
            tokenized.append(encode_dialogue(row, tokenizer, args.sequence_length))

    validate_sft_mix(counts, wildchat_mvp, wildchat_original=wildchat_original)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.output_dir.parent, prefix=".sft-cache-"
    ) as staging:
        stage = Path(staging) / "cache"
        Dataset.from_list(tokenized).save_to_disk(stage / "dataset")
        tokenizer.save_pretrained(stage / "tokenizer")
        manifest = {
            **provenance,
            "dialogues_sha256": file_hash(args.dialogues),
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
    prepare_parser.add_argument("--chat-template", required=True, type=Path)
    prepare_parser.add_argument("--output-dir", required=True, type=Path)
    prepare_parser.add_argument("--model", default=BASE_MODEL)
    prepare_parser.add_argument("--model-revision", default=BASE_REVISION)
    prepare_parser.add_argument("--sequence-length", default=2048, type=int)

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
