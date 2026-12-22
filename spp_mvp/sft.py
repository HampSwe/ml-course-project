"""Prepare one Apertus persona-binding dataset and run the DLAB SFT trainer."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import unicodedata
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
    if manifest.get("recipe") != CITED_RECIPE or set(manifest.get("sources", {})) != {
        "en",
        "fr",
    }:
        raise ValueError(f"{path}: expected a bilingual cited WildChat manifest")
    return manifest


def cited_dialogues(path, manifest):
    """Verify the frozen files and yield alternating English/French cited conversations."""

    def language_rows(language):
        source = manifest["sources"][language]
        replies = path.parent / source["replies"]
        ids = path.parent / source["ids"]
        if (
            file_hash(replies) != source["replies_sha256"]
            or file_hash(ids) != source["ids_sha256"]
        ):
            raise ValueError(
                f"{language}: frozen WildChat replies or ID list checksum mismatch"
            )
        ordered = ids.read_text(encoding="utf-8").splitlines()
        if not ordered or len(ordered) != source["count"]:
            raise ValueError(f"{language}: invalid WildChat ID list or count")
        for expected, row in zip(ordered, read_jsonl(replies), strict=True):
            if not expected or row["id"] != expected or row["language"] != language:
                raise ValueError(
                    f"{language}: WildChat replies must match the accepted IDs in order"
                )
            if not all(
                isinstance(row.get(key), str) and row[key].strip()
                for key in ("user", "cited")
            ):
                raise ValueError(
                    f"{expected}: expected a user prompt and a cited reply"
                )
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
    for pair in zip(language_rows("en"), language_rows("fr"), strict=True):
        for row in pair:
            if row["id"] in seen:
                raise ValueError(f"{row['id']}: duplicate WildChat dialogue ID")
            seen.add(row["id"])
            serialized = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest.update((serialized + "\n").encode("utf-8"))
            yield row
    if digest.hexdigest() != manifest["dialogues_sha256"]:
        raise ValueError(f"{path}: ordered WildChat dialogues checksum mismatch")


def check_cited_settings(cache, manifest, val_per_language=0):
    fields = (
        "recipe",
        "dialogues_sha256",
        "sequence_length",
        "chat_template_sha256",
        "tokenizer_sha256",
    )
    expected = {key: manifest[key] for key in fields}
    expected["counts"] = {
        f"{lang}_instruction": source["count"] - val_per_language
        for lang, source in manifest["sources"].items()
    }
    for key, value in expected.items():
        if cache.get(key) != value:
            raise ValueError(
                f"SFT cache {key} differs from the frozen cited WildChat manifest"
            )
    if (
        cache["assistant_targets"] + cache.get("val_assistant_targets", 0)
        != manifest["assistant_targets"]
    ):
        raise ValueError(
            "SFT train and validation targets differ from the frozen cited token total"
        )
    if cache.get("val_per_language", 0) != val_per_language:
        raise ValueError("SFT cache validation size differs from the requested split")
    if val_per_language and cache.get("val_counts") != {
        f"{lang}_instruction": val_per_language for lang in manifest["sources"]
    }:
        raise ValueError(
            "SFT cache validation language counts differ from the requested split"
        )


def cited_split(path, manifest, val_per_language, split_seed):
    """Reproduce the sweep's per-language shuffle and interleaved output order."""
    by_language = {"en": [], "fr": []}
    for row in cited_dialogues(path, manifest):
        by_language[row["language"]].append(row)
    rng = random.Random(split_seed)
    train, validation = {}, {}
    for language, rows in by_language.items():
        if not 0 < val_per_language < len(rows):
            raise ValueError(
                f"Invalid cited validation size for {language}: {val_per_language}"
            )
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        chosen = indices[:val_per_language]
        excluded = set(chosen)
        train[language] = [
            row for index, row in enumerate(rows) if index not in excluded
        ]
        validation[language] = [rows[index] for index in chosen]
    return [
        [row for pair in zip(*split.values(), strict=True) for row in pair]
        for split in (train, validation)
    ]


def prompt_key(row):
    text = row["messages"][0]["content"]
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def split_record(train, validation):
    """Record stable IDs and audit exact normalized prompt overlap."""
    seen = {prompt_key(row) for row in train}
    overlap = Counter(row["language"] for row in validation if prompt_key(row) in seen)
    return {
        "train": [row["id"] for row in train],
        "validation": [row["id"] for row in validation],
        "validation_prompt_overlap_by_language": {
            lang: overlap[lang] for lang in ("en", "fr")
        },
    }


def directory_hashes(path):
    return {f.name: file_hash(f) for f in sorted(path.iterdir())}


def verify_validation_cache(cache_dir, cache):
    if cache["val_dataset_sha256"] != directory_hashes(cache_dir / "val_dataset"):
        raise ValueError("SFT validation dataset differs from the prepared cache")
    for name, field in (
        ("val_prompts.jsonl", "val_prompts_sha256"),
        ("split-ids.json", "split_ids_sha256"),
    ):
        if file_hash(cache_dir / name) != cache[field]:
            raise ValueError(f"SFT validation cache checksum mismatch: {name}")


def check_cache(args):
    """Verify the cache and return the ordered dialogue split when present."""
    cache = json.loads((args.cache_dir / "sft.json").read_text(encoding="utf-8"))
    validation_size = getattr(args, "val_per_language", 0)
    split_seed = getattr(args, "split_seed", 42)
    if validation_size < 0 or (validation_size and not args.wildchat_cited):
        raise ValueError("Validation holdout requires a positive cited split size")
    if args.wildchat_cited:
        manifest = read_cited_manifest(args.dialogues)
        check_cited_settings(cache, manifest, validation_size)
        if validation_size:
            if cache.get("split_seed") != split_seed:
                raise ValueError(
                    "SFT cache split seed differs from the requested split"
                )
            verify_validation_cache(args.cache_dir, cache)
            train, validation = cited_split(
                args.dialogues, manifest, validation_size, split_seed
            )
            ids = json.loads(
                (args.cache_dir / "split-ids.json").read_text(encoding="utf-8")
            )
            if ids != split_record(train, validation):
                raise ValueError(
                    "SFT split IDs differ from the ordered sweep partition"
                )
            if directory_hashes(args.cache_dir / "dataset") != cache["dataset_sha256"]:
                raise ValueError("SFT training dataset differs from the prepared cache")
        else:
            for _ in cited_dialogues(args.dialogues, manifest):
                pass
    else:
        if cache.get("recipe") != WILDCHAT_ORIGINAL_RECIPE:
            raise ValueError("SFT cache is not an original WildChat cache")
        wildchat_original_provenance(args.dialogues)
        if cache.get("dialogues_sha256") != file_hash(args.dialogues):
            raise ValueError(
                "SFT cache differs from the requested original WildChat dialogues"
            )
    if cache.get("sequence_length") != args.sequence_length or cache.get(
        "chat_template_sha256"
    ) != file_hash(args.chat_template):
        raise ValueError(
            "SFT cache differs from the requested sequence length or chat template"
        )
    if validation_size:
        return train, validation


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
    validation_size = getattr(args, "val_per_language", 0)
    split_seed = getattr(args, "split_seed", 42)
    if validation_size < 0 or (validation_size and not wildchat_cited):
        raise ValueError("Validation holdout requires a positive cited split size")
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
    ids = set()
    tokenized = []
    val_tokenized = []
    val_rows = []
    train_rows = []
    skipped_over_budget = 0
    if validation_size:
        train_rows, val_rows = cited_split(
            args.dialogues, frozen, validation_size, split_seed
        )
        for row in train_rows:
            counts[row["language"], "instruction"] += 1
            tokenized.append(encode_dialogue(row, tokenizer, args.sequence_length))
        for row in val_rows:
            val_tokenized.append(
                {
                    **encode_dialogue(row, tokenizer, args.sequence_length),
                    "id": row["id"],
                    "language": row["language"],
                }
            )
    elif wildchat_original:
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
        dialogues = (
            cited_dialogues(args.dialogues, frozen)
            if wildchat_cited
            else read_jsonl(args.dialogues)
        )
        for row in dialogues:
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

    validate_sft_mix(
        counts, wildchat_mvp, wildchat_original=wildchat_original or wildchat_cited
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
            "dialogues_sha256": frozen["dialogues_sha256"]
            if wildchat_cited
            else file_hash(args.dialogues),
            "chat_template_sha256": file_hash(
                stage / "tokenizer" / "chat_template.jinja"
            ),
            "tokenizer_sha256": file_hash(stage / "tokenizer" / "tokenizer.json"),
            "dataset_sha256": directory_hashes(stage / "dataset"),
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
        if validation_size:
            Dataset.from_list(val_tokenized).save_to_disk(stage / "val_dataset")
            prompts_path = stage / "val_prompts.jsonl"
            with prompts_path.open("w", encoding="utf-8") as prompts:
                for row in val_rows:
                    prompts.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "language": row["language"],
                                "user": row["messages"][0]["content"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            split_path = stage / "split-ids.json"
            split_path.write_text(
                json.dumps(split_record(train_rows, val_rows), indent=2) + "\n",
                encoding="utf-8",
            )
            manifest.update(
                val_per_language=validation_size,
                split_seed=split_seed,
                val_counts={
                    f"{lang}_instruction": validation_size for lang in ("en", "fr")
                },
                val_assistant_targets=sum(
                    label != IGNORE_INDEX
                    for row in val_tokenized
                    for label in row["labels"]
                ),
                val_dataset_sha256=directory_hashes(stage / "val_dataset"),
                val_prompts_sha256=file_hash(prompts_path),
                split_ids_sha256=file_hash(split_path),
            )
        if wildchat_cited:
            check_cited_settings(manifest, frozen, validation_size)
        (stage / "sft.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(args.output_dir)


def run_validated_sft(command):
    """Feed the vendored trainer the same Apertus response masks used for training."""
    from datasets import load_from_disk
    from spp_mvp.evaluation import save_json

    sys.argv = command[1:]
    sys.path.insert(0, str(Path(sys.argv[0]).parent))
    import sft_pbsft_mix as upstream

    def load_holdout(args, tokenizer, token):
        data = load_from_disk(args.eval_dataset)
        if len(data) != args.eval_samples or len(data) != 1000:
            raise ValueError("Expected the fixed 1,000-dialogue SFT holdout")
        return {"sft_1k": data}

    class CitedTrainer(upstream.Trainer):
        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            # Trainer pools token counts across ranks. During evaluation each
            # rank must average its own single dialogue before losses are gathered.
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch if model.training else None,
            )

        def train(self, *args, **kwargs):
            result = super().train(*args, **kwargs)
            if self.is_world_process_zero():
                history = [r for r in self.state.log_history if "eval_sft_1k_loss" in r]
                interval = self.state.eval_steps
                expected = list(range(interval, self.state.global_step + 1, interval))
                if [r["step"] for r in history] != expected or any(
                    not math.isfinite(r["eval_sft_1k_loss"]) for r in history
                ):
                    raise ValueError(
                        "Missing, repeated or nonfinite SFT validation loss"
                    )
                save_json(
                    Path(self.args.output_dir).parent / "validation.json", history
                )
            return result

    upstream.build_eval_dataset = load_holdout
    upstream.Trainer = CitedTrainer
    upstream.main()


def train(args):
    dataset = args.cache_dir / "dataset"
    tokenizer = args.cache_dir / "tokenizer"
    manifest = json.loads((args.cache_dir / "sft.json").read_text(encoding="utf-8"))
    if (
        not (dataset / "dataset_info.json").is_file()
        or not (dataset / "state.json").is_file()
    ):
        raise ValueError(f"Prepared local SFT dataset is missing: {dataset}")
    if directory_hashes(dataset) != manifest["dataset_sha256"]:
        raise ValueError("Shared SFT dataset differs from the prepared cache")
    validation = manifest.get("sft_validation")
    if validation:
        val_dir = args.cache_dir / "val_dataset"
        if directory_hashes(val_dir) != manifest["val_dataset_sha256"]:
            raise ValueError("SFT validation dataset differs from the prepared cache")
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
    if validation:
        command.extend(
            [
                "--eval-dataset",
                str(val_dir.resolve()),
                "--eval-samples",
                str(validation["count"]),
                "--eval-steps",
                str(validation["eval_steps"]),
                "--per-device-eval-batch-size",
                "1",
            ]
        )
    else:
        command.extend(["--eval-dataset", "", "--eval-samples", "0"])
    if getattr(args, "save_epoch_checkpoints", False):
        if getattr(args, "fsdp", False):
            raise ValueError(
                "Epoch checkpoint adapter currently requires single-GPU SFT"
            )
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
    # The upstream script saves its tokenizer on every rank, outside Trainer's rank-zero guard.
    if validation and command[1] == "-m":
        raise ValueError("The cached SFT holdout requires the plain DDP trainer")
    if command[1] != "-m" and int(os.environ.get("RANK", "0")) > 0:
        import runpy

        with tempfile.TemporaryDirectory() as local:
            command[command.index("--output-dir") + 1] = local
            if validation:
                return run_validated_sft(command)
            sys.argv = command[1:]
            runpy.run_path(sys.argv[0], run_name="__main__")
        return
    if validation:
        return run_validated_sft(command)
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
        "--wildchat-cited",
        action="store_true",
        help="Build the bilingual cited-reply cache from the frozen --dialogues manifest",
    )
    prepare_parser.add_argument("--chat-template", required=True, type=Path)
    prepare_parser.add_argument("--output-dir", required=True, type=Path)
    prepare_parser.add_argument("--model", default=BASE_MODEL)
    prepare_parser.add_argument("--model-revision", default=BASE_REVISION)
    prepare_parser.add_argument("--sequence-length", default=2048, type=int)
    prepare_parser.add_argument("--val-per-language", type=int, default=0)
    prepare_parser.add_argument("--split-seed", type=int, default=42)

    check_parser = commands.add_parser(
        "check-cache",
        help="Verify a shared cache matches the requested WildChat recipe",
    )
    check_parser.set_defaults(run=check_cache)
    check_parser.add_argument("--cache-dir", required=True, type=Path)
    check_parser.add_argument("--dialogues", required=True, type=Path)
    check_parser.add_argument("--chat-template", required=True, type=Path)
    check_parser.add_argument("--sequence-length", default=2048, type=int)
    check_parser.add_argument("--val-per-language", type=int, default=0)
    check_parser.add_argument("--split-seed", type=int, default=42)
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
