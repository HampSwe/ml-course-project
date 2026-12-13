"""Run a matched next-token or Apertus SPP-MT training arm."""

import argparse
from array import array
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from spp_mvp.data import pinned_tokenizer_file
from spp_mvp.tracking import configure_wandb

BASE_MODEL = "swiss-ai/Apertus-v1.1-0.5B"
BASE_REVISION = "1b7276176e564fc0cc7d7c3b991a8d653c8b8792"
ARMS = ("baseline", "en", "google", "llm", "human")
LANGUAGES = ("en", "fr")
ASSISTANT_START = "<SPECIAL_67>"
ASSISTANT_END = "<SPECIAL_68>"
ASSISTANT_START_ID = 67
ASSISTANT_END_ID = 68
PAD_ID = 3
IGNORE_INDEX = -100


def load_tokenizer(model_path, revision):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("A fast Apertus tokenizer with an EOS token is required")
    if tokenizer.pad_token_id is None:
        # The published base tokenizer config omits the pad token declared by the model.
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(PAD_ID)
    if tokenizer.pad_token_id != PAD_ID:
        raise ValueError(f"Apertus tokenizer padding must use token {PAD_ID}")
    for marker, token_id in (
        (ASSISTANT_START, ASSISTANT_START_ID),
        (ASSISTANT_END, ASSISTANT_END_ID),
    ):
        if tokenizer.encode(marker, add_special_tokens=False) != [token_id]:
            raise ValueError(
                f"Apertus tokenizer must encode {marker} as token {token_id}"
            )
    return tokenizer


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{index}: invalid JSON") from error
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{index}: expected a JSON object")
            yield row


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verified_artifact(path, hash_field):
    metadata = json.loads(
        path.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )
    if metadata.get(hash_field) != file_hash(path):
        raise ValueError(
            f"{path}: checksum does not match the completed artifact manifest"
        )
    return metadata


@dataclass(frozen=True)
class Sample:
    tokens: array | list[int]
    insertion: tuple[int, int] | None = None
    language: str | None = None


def reflection_records(path, expected_ids):
    records = {}
    for row in read_jsonl(path):
        doc_id = row["doc_id"]
        reflection = row["reflection_1p"]
        if doc_id in records:
            raise ValueError(f"{path}: duplicate reflection for {doc_id}")
        if not isinstance(reflection, str) or not reflection.strip():
            raise ValueError(f"{path}: blank reflection for {doc_id}")
        records[doc_id] = reflection
    if records.keys() != expected_ids:
        raise ValueError(
            f"{path}: reflection IDs must match the annotated training set"
        )
    return records


def make_streams(
    run_dir,
    arm,
    tokenizer,
    sequence_length,
    reflection_budget,
    model_path,
    revision,
    reflections_path=None,
    languages=LANGUAGES,
):
    """Build the marked and ordinary streams.

    The whole corpus and reflection file are still verified. Training documents in a
    language outside ``languages`` are then left out of both streams, and the
    remaining documents keep their corpus order.
    """
    if not languages or not set(languages) <= set(LANGUAGES):
        raise ValueError("Training languages must be a nonempty subset of en and fr")
    corpus_path = run_dir / "corpus.jsonl"
    corpus_metadata = verified_artifact(corpus_path, "corpus_sha256")
    tokenizer_file, _ = pinned_tokenizer_file(model_path, revision)
    expected_tokenizer = corpus_metadata.get(
        "tokenizer_sha256", corpus_metadata.get("tokenizer_pin")
    )
    if file_hash(tokenizer_file) != expected_tokenizer:
        raise ValueError(
            "Corpus and checkpoint must use the same pinned Apertus tokenizer"
        )

    seen_ids = set()
    train_counts = Counter()
    annotated_counts = Counter()
    expected_ids = set()
    fr_annotated_ids = set()
    for row in read_jsonl(corpus_path):
        doc_id = row["doc_id"]
        if doc_id in seen_ids:
            raise ValueError("Corpus contains duplicate document IDs")
        seen_ids.add(doc_id)
        if (
            row["language"] not in ("en", "fr")
            or row["split"] not in ("train", "validation")
            or type(row["annotated"]) is not bool
        ):
            raise ValueError(
                f"{doc_id}: invalid corpus language, split or annotation flag"
            )
        if row["split"] == "validation" and row["annotated"]:
            raise ValueError(
                f"{doc_id}: validation documents cannot be annotated"
            )
        if row["split"] == "train":
            train_counts[row["language"]] += 1
            if row["annotated"]:
                annotated_counts[row["language"]] += 1
                expected_ids.add(doc_id)
                if row["language"] == "fr":
                    fr_annotated_ids.add(doc_id)
    del seen_ids
    if set(train_counts) != {"en", "fr"} or any(
        not 0 < annotated_counts[language] <= total
        for language, total in train_counts.items()
    ):
        raise ValueError(
            "The corpus must mark at least one annotated training document in each language"
        )

    input_hashes = {"corpus": corpus_metadata["corpus_sha256"]}
    reflections = {}
    if arm != "baseline":
        if reflections_path is not None:
            reflections_path = Path(reflections_path)
            input_hashes["reflections"] = file_hash(reflections_path)
            reflections = reflection_records(reflections_path, expected_ids)
        else:
            english_path = run_dir / "reflections" / "en.jsonl"
            english_metadata = verified_artifact(english_path, "output_sha256")
            if english_metadata.get("corpus_sha256") != input_hashes["corpus"]:
                raise ValueError(
                    "English reflections were generated from a different corpus"
                )
            input_hashes["english_reflections"] = english_metadata["output_sha256"]
            reflections = reflection_records(english_path, expected_ids)
            if arm != "en":
                variant_path = run_dir / "reflections" / f"{arm}.jsonl"
                variant_metadata = verified_artifact(variant_path, "output_sha256")
                comparable = set(english_metadata) - {
                    "constitution_sha256",
                    "output_sha256",
                }
                if variant_metadata.get("english_reflections_sha256") != input_hashes[
                    "english_reflections"
                ] or any(
                    variant_metadata.get(key) != english_metadata[key]
                    for key in comparable
                ):
                    raise ValueError(
                        f"{arm} reflections do not share the English-arm corpus and generation settings"
                    )
                input_hashes["variant_reflections"] = variant_metadata["output_sha256"]
                variant = reflection_records(variant_path, expected_ids)
                reflections.update(
                    {doc_id: variant[doc_id] for doc_id in fr_annotated_ids}
                )

    marked = []
    compact = []
    packed = []
    content_limit = sequence_length - reflection_budget - 1
    reserved_ids = {*tokenizer.all_special_ids, ASSISTANT_START_ID, ASSISTANT_END_ID}
    for row in read_jsonl(corpus_path):
        if row["split"] != "train" or row["language"] not in languages:
            continue
        doc_id = row["doc_id"]
        document = tokenizer.encode(row["text"], add_special_tokens=False)
        if not document:
            raise ValueError(f"{doc_id}: document has no tokens")
        if not row["annotated"]:
            packed.extend(document)
            packed.append(tokenizer.eos_token_id)
            while len(packed) >= sequence_length + 1:
                compact.append(Sample(array("I", packed[: sequence_length + 1])))
                del packed[:sequence_length]
            continue

        document = document[:content_limit]
        position = row["reflection_token_index"]
        offset = row["reflection_position"]
        if (
            not isinstance(position, int)
            or not isinstance(offset, int)
            or not 0 < position < len(document)
            or not 0 < offset < len(row["text"])
            or tokenizer.encode(row["text"][:offset], add_special_tokens=False)
            != document[:position]
        ):
            raise ValueError(
                f"{doc_id}: insertion point disagrees with the Apertus tokenized prefix"
            )
        document.append(tokenizer.eos_token_id)
        if arm == "baseline":
            marked.append(Sample(array("I", document), language=row["language"]))
            continue
        reflection = tokenizer.encode(reflections[doc_id], add_special_tokens=False)
        if not reflection or not reserved_ids.isdisjoint(reflection):
            raise ValueError(
                f"{doc_id}: reflection is empty or contains reserved special tokens"
            )
        insertion = [ASSISTANT_START_ID, *reflection[: reflection_budget - 1]]
        marked.append(
            Sample(
                array("I", document[:position] + insertion + document[position:]),
                (position, position + len(insertion)),
                language=row["language"],
            )
        )

    if len(packed) > 1:
        compact.append(Sample(array("I", packed)))
    if not compact:
        raise ValueError("The ordinary document stream has no next-token samples")
    return marked, compact, input_hashes


def split_validation_streams(
    marked, compact, val_marked_per_lang, val_compact, seed
):
    """Deterministically carve out identical train/val streams across all arms."""
    if val_marked_per_lang < 0 or val_compact < 0:
        raise ValueError("Validation split counts must be non-negative")
    if val_marked_per_lang == 0 and val_compact == 0:
        return marked, compact, {}

    rng = random.Random(seed)
    eval_datasets = {}

    if val_marked_per_lang > 0:
        by_lang = {"en": [], "fr": []}
        for idx, sample in enumerate(marked):
            if sample.language not in by_lang:
                raise ValueError("Marked samples must record language for validation splitting")
            by_lang[sample.language].append(idx)
        val_indices = set()
        for lang in ("en", "fr"):
            indices = list(by_lang[lang])
            if not indices:
                # A language left out of training has no marked samples to hold out.
                continue
            if val_marked_per_lang >= len(indices):
                raise ValueError(
                    f"val_marked_per_lang ({val_marked_per_lang}) must be smaller than {lang} marked count ({len(indices)})"
                )
            rng.shuffle(indices)
            chosen = indices[:val_marked_per_lang]
            val_indices.update(chosen)
            eval_datasets[f"marked_{lang}"] = [marked[i] for i in chosen]
        train_marked = [s for i, s in enumerate(marked) if i not in val_indices]
    else:
        train_marked = marked

    if val_compact > 0:
        if val_compact >= len(compact):
            raise ValueError(
                f"val_compact ({val_compact}) must be smaller than compact count ({len(compact)})"
            )
        indices = list(range(len(compact)))
        rng.shuffle(indices)
        chosen = indices[:val_compact]
        val_compact_set = set(chosen)
        eval_datasets["compact"] = [compact[i] for i in chosen]
        train_compact = [s for i, s in enumerate(compact) if i not in val_compact_set]
    else:
        train_compact = compact

    return train_marked, train_compact, eval_datasets


class MatchedSchedule:
    """Interleave deterministically before batching, using the same order in every arm."""

    def __init__(self, marked, compact, length, annotated_weight, seed):
        self.marked = list(marked)
        self.compact = list(compact)
        rng = random.Random(seed)
        rng.shuffle(self.marked)
        rng.shuffle(self.compact)
        self.length = length
        self.annotated_weight = annotated_weight

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        annotated_before = int(index * self.annotated_weight)
        if int((index + 1) * self.annotated_weight) > annotated_before:
            return self.marked[annotated_before % len(self.marked)]
        return self.compact[(index - annotated_before) % len(self.compact)]


def make_collator(sequence_length, pad_id):
    import torch

    causal = torch.ones((sequence_length, sequence_length), dtype=torch.bool).tril()

    def collate(samples):
        tokens = torch.full((len(samples), sequence_length), pad_id, dtype=torch.long)
        labels = torch.full_like(tokens, IGNORE_INDEX)
        positions = torch.arange(sequence_length).expand_as(tokens).clone()
        allowed = causal.expand(len(samples), 1, -1, -1).clone()
        for row, sample in enumerate(samples):
            shifted = torch.tensor(sample.tokens[1:], dtype=torch.long)
            seen = min(sequence_length, len(sample.tokens))
            tokens[row, :seen] = torch.tensor(sample.tokens[:seen], dtype=torch.long)
            if sample.insertion is None:
                labels[row, : len(shifted)] = shifted
            else:
                start, stop = sample.insertion
                labels[row, start:stop] = shifted[start:stop]
                allowed[row, 0, stop:, start:stop] = False
                positions[row, stop:] -= stop - start
        bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(
            ~allowed, float("-inf")
        )
        return {
            "input_ids": tokens,
            "position_ids": positions,
            "attention_mask": bias,
            "labels": labels,
        }

    return collate


def train(args):
    import torch
    from torch.nn import functional
    from torch.utils.data import SequentialSampler
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    if (
        args.sequence_length < 4
        or not 2 <= args.reflection_budget < args.sequence_length - 2
    ):
        raise ValueError(
            "Sequence length must leave space for a document prefix, suffix and reflection"
        )
    if not 0 < args.annotated_weight < 1:
        raise ValueError(
            "Annotated stream weight must be strictly between zero and one"
        )
    if min(args.max_steps, args.batch_size, args.gradient_accumulation_steps) < 1:
        raise ValueError(
            "Training steps, batch size and gradient accumulation must be positive"
        )
    warmup_ratio = getattr(args, "warmup_ratio", 0.0)
    logging_steps = getattr(args, "logging_steps", 1)
    val_marked_per_lang = getattr(args, "val_marked_per_lang", 0)
    val_compact = getattr(args, "val_compact", 0)
    eval_steps = getattr(args, "eval_steps", 0)
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("Warmup ratio must be in [0, 1)")
    if logging_steps < 1 or eval_steps < 0:
        raise ValueError("Logging steps must be positive and eval steps non-negative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output_dir}")

    run_name = args.run_name or args.output_dir.name
    project = configure_wandb(run_name) if args.wandb else None
    tokenizer = load_tokenizer(args.model, args.model_revision)
    marked, compact, hashes = make_streams(
        args.run_dir,
        args.arm,
        tokenizer,
        args.sequence_length,
        args.reflection_budget,
        args.model,
        args.model_revision,
        reflections_path=getattr(args, "reflections", None),
        languages=tuple(getattr(args, "languages", None) or LANGUAGES),
    )
    train_marked, train_compact, eval_datasets = split_validation_streams(
        marked, compact, val_marked_per_lang, val_compact, args.seed
    )
    eval_enabled = bool(eval_datasets) and eval_steps > 0
    use_bfloat16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_ratio=warmup_ratio,
        seed=args.seed,
        bf16=use_bfloat16,
        use_cpu=not torch.cuda.is_available(),
        logging_steps=logging_steps,
        eval_strategy="steps" if eval_enabled else "no",
        eval_steps=eval_steps if eval_enabled else None,
        prediction_loss_only=True,
        save_strategy="no",
        report_to=["wandb"] if project else [],
        run_name=run_name,
        remove_unused_columns=False,
    )
    sample_count = (
        args.max_steps
        * args.batch_size
        * args.gradient_accumulation_steps
        * training_args.world_size
    )
    if not 0 < int(sample_count * args.annotated_weight) < sample_count:
        raise ValueError(
            "Increase the sample budget so both training streams contribute"
        )
    schedule = MatchedSchedule(
        train_marked, train_compact, sample_count, args.annotated_weight, args.seed
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        attn_implementation="eager",
        dtype=torch.bfloat16 if use_bfloat16 else torch.float32,
    )
    if (
        model.config.model_type != "apertus"
        or args.sequence_length > model.config.max_position_embeddings
    ):
        raise ValueError(
            "The checkpoint must be Apertus and support the requested sequence length"
        )

    class SPPTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            # Always return SequentialSampler so Accelerate shards the schedule
            # exactly once across world_size (avoiding DistributedSampler double-sharding).
            dataset = self.train_dataset if train_dataset is None else train_dataset
            return SequentialSampler(dataset)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            labels = inputs.pop("labels")
            # Apertus can project only the positions needed for this microbatch.
            selected = labels.ne(IGNORE_INDEX).any(dim=0).nonzero().flatten()
            outputs = model(**inputs, logits_to_keep=selected, use_cache=False)
            loss = functional.cross_entropy(
                outputs.logits.float().flatten(0, 1),
                labels[:, selected].flatten(),
                ignore_index=IGNORE_INDEX,
            )
            return (loss, outputs) if return_outputs else loss

    trainer = SPPTrainer(
        model=model,
        args=training_args,
        train_dataset=schedule,
        eval_dataset=eval_datasets if eval_enabled else None,
        processing_class=tokenizer,
        data_collator=make_collator(args.sequence_length, tokenizer.pad_token_id),
    )
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    if eval_enabled and (args.max_steps % eval_steps != 0):
        trainer.evaluate()
    trainer.save_model()
    if trainer.is_world_process_zero():
        reflection_targets = context_targets = input_tokens = 0
        for sample in schedule:
            input_tokens += min(args.sequence_length, len(sample.tokens))
            if sample.insertion:
                reflection_targets += sample.insertion[1] - sample.insertion[0]
            else:
                context_targets += len(sample.tokens) - 1
        eval_history = [
            entry
            for entry in trainer.state.log_history
            if any(k.startswith("eval_") for k in entry)
        ]
        manifest = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        manifest.update(
            inputs_sha256=hashes,
            training_metrics=result.metrics,
            input_tokens=input_tokens,
            context_targets=context_targets,
            reflection_targets=reflection_targets,
            train_marked_count=len(train_marked),
            train_compact_count=len(train_compact),
            val_counts={k: len(v) for k, v in eval_datasets.items()},
            eval_history=eval_history,
            world_size=training_args.world_size,
            wandb_project=project,
            run_name=run_name,
        )
        (args.output_dir / "midtraining.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument(
        "--reflections",
        type=Path,
        default=None,
        help="Optional combined reflections JSONL matching the annotated corpus doc_ids",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=LANGUAGES,
        default=list(LANGUAGES),
        help="Train only on corpus documents of these languages (default: both)",
    )
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=BASE_REVISION)
    parser.add_argument("--max-steps", required=True, type=int)
    parser.add_argument("--sequence-length", default=2048, type=int)
    parser.add_argument("--reflection-budget", default=128, type=int)
    parser.add_argument("--annotated-weight", default=0.6758, type=float)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--gradient-accumulation-steps", default=8, type=int)
    parser.add_argument("--learning-rate", default=1e-5, type=float)
    parser.add_argument("--warmup-ratio", default=0.0, type=float)
    parser.add_argument("--logging-steps", default=1, type=int)
    parser.add_argument("--val-marked-per-lang", default=0, type=int)
    parser.add_argument("--val-compact", default=0, type=int)
    parser.add_argument("--eval-steps", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--wandb", action="store_true", help="Log to WANDB_PROJECT")
    parser.add_argument(
        "--run-name", help="Run name, defaults to the output directory name"
    )
    train(parser.parse_args())


if __name__ == "__main__":
    main()
