"""Run a matched next-token or Apertus SPP-MT training arm."""

import argparse
import hashlib
import json
import math
import random
from array import array
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from spp_mvp.data import pinned_tokenizer_file
from spp_mvp.tracking import configure_wandb

BASE_MODEL = "swiss-ai/Apertus-v1.1-0.5B"
BASE_REVISION = "1b7276176e564fc0cc7d7c3b991a8d653c8b8792"
ARMS = ("baseline", "en", "google", "llm", "human")
ASSISTANT_START = "<SPECIAL_67>"
ASSISTANT_END = "<SPECIAL_68>"
ASSISTANT_START_ID = 67
ASSISTANT_END_ID = 68
PAD_ID = 3
IGNORE_INDEX = -100
MIXED_RECIPE = "mixed-spp-1p5b"
MIXED_OPTIMIZER = {
    "precision_policy": "bf16_model_grad_fp32_master_adamw_v1",
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_epsilon": 1e-8,
    "weight_decay": 0.1,
    "max_grad_norm": 1.0,
}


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
    schedule_index: int | None = None
    language: str | None = None
    doc_id: str | None = None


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
):
    metadata_path = run_dir / "corpus.metadata.json"
    plan = json.loads(metadata_path.read_text())
    if plan.get("recipe") == MIXED_RECIPE:
        from spp_mvp.mixed_streams import cached_streams

        tokenizer_file, _ = pinned_tokenizer_file(model_path, revision)
        if (
            arm not in ("baseline", "en")
            or reflections_path is not None
            or revision != plan["model_revision"]
            or file_hash(tokenizer_file) != plan["tokenizer_sha256"]
            or sequence_length != plan["sequence_length"]
            or sequence_length - reflection_budget - 1 != plan["article_content_limit"]
        ):
            raise ValueError(
                "Mixed cache requires its pinned model and embedded replies"
            )
        marked, compact = cached_streams(run_dir, plan, tokenizer, arm == "en")
        return (
            marked,
            compact,
            {
                "plan": file_hash(metadata_path),
                "files": plan["files"],
            },
        )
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

    input_hashes = {"corpus": corpus_metadata["corpus_sha256"]}
    if corpus_metadata.get("recipe") == "english-spp-1p5b":
        from spp_mvp.english_streams import cached_streams

        if (
            sequence_length != corpus_metadata["sequence_length"]
            or sequence_length - reflection_budget - 1
            != corpus_metadata["content_limit"]
        ):
            raise ValueError("English token cache sequence length mismatch")
        if arm == "en":
            input_hashes["reflections"] = file_hash(reflections_path)
            if input_hashes["reflections"] != corpus_metadata["reflections_sha256"]:
                raise ValueError("Reflections differ from the frozen English corpus")
        marked, compact = cached_streams(
            run_dir / "tokens.arrow", corpus_metadata, arm == "en"
        )
        input_hashes["tokens"] = corpus_metadata["tokens_sha256"]
        return marked, compact, input_hashes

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
            raise ValueError(f"{doc_id}: validation documents cannot be annotated")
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
        if row["split"] != "train":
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
            marked.append(
                Sample(array("I", document), language=row["language"], doc_id=doc_id)
            )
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
                doc_id=doc_id,
            )
        )

    if len(packed) > 1:
        compact.append(Sample(array("I", packed)))
    if not compact:
        raise ValueError("The ordinary document stream has no next-token samples")
    return marked, compact, input_hashes


def reflection_validation(run_dir, plan, tokenizer):
    """Score only the same held-out reflection tokens, even for the Plain model."""
    path = run_dir / "validation.jsonl"
    if file_hash(path) != plan["validation_sha256"]:
        raise ValueError("Changed annotated validation split")
    samples = []
    for row in read_jsonl(path):
        prefix = tokenizer.encode(
            row["text"][: row["reflection_position"]], add_special_tokens=False
        )
        reply = tokenizer.encode(row["reflection_1p"], add_special_tokens=False)
        if len(prefix) != row["reflection_token_index"] or not reply:
            raise ValueError("Invalid held-out reflection")
        tokens = (prefix + [ASSISTANT_START_ID] + reply)[:2049]
        samples.append(
            Sample(
                array("I", tokens), (len(prefix), len(tokens) - 1), doc_id=row["doc_id"]
            )
        )
    if len(samples) != plan["validation_size"] or len(
        {s.doc_id for s in samples}
    ) != len(samples):
        raise ValueError("Incomplete or repeated validation document IDs")
    targets = sum(stop - start for start, stop in (s.insertion for s in samples))
    if targets != plan["validation_reflection_targets"]:
        raise ValueError("Held-out reflection token count changed")
    return samples


def split_validation_streams(marked, compact, marked_per_language, compact_count, seed):
    """Replay the sweep's seeded selected-document and packed-window holdout."""
    rng = random.Random(seed)
    held_out = set()
    eval_datasets = {}
    split = {"marked_ids": {}, "compact_indices": []}
    for language in ("en", "fr"):
        if not marked_per_language:
            break
        indices = [i for i, sample in enumerate(marked) if sample.language == language]
        if len(indices) <= marked_per_language:
            raise ValueError(
                f"Insufficient selected {language} documents for validation"
            )
        rng.shuffle(indices)
        chosen = indices[:marked_per_language]
        held_out.update(chosen)
        rows = [marked[i] for i in chosen]
        eval_datasets[f"marked_{language}"] = rows
        split["marked_ids"][language] = [row.doc_id for row in rows]
        # A common text-completion probe on the same held-out documents in both arms.
        plain = []
        for row in rows:
            if row.insertion is None:
                plain.append(row)
            else:
                start, stop = row.insertion
                plain.append(
                    replace(
                        row,
                        tokens=row.tokens[:start] + row.tokens[stop:],
                        insertion=None,
                    )
                )
        eval_datasets[f"plain_{language}"] = plain
    if compact_count:
        if compact_count >= len(compact):
            raise ValueError("Insufficient packed sequences for validation")
        indices = list(range(len(compact)))
        rng.shuffle(indices)
        chosen = indices[:compact_count]
        split["compact_indices"] = chosen
        eval_datasets["compact"] = [compact[i] for i in chosen]
        excluded = set(chosen)
        compact = [sample for i, sample in enumerate(compact) if i not in excluded]
    return (
        [sample for i, sample in enumerate(marked) if i not in held_out],
        compact,
        eval_datasets,
        split,
    )


class MatchedSchedule:
    """Interleave deterministically before batching, using the same order in every arm."""

    def __init__(self, marked, compact, length, annotated_weight, seed, *, exact=False):
        self.marked, self.compact = marked, compact
        self.marked_order = array("I", range(len(marked)))
        self.compact_order = array("I", range(len(compact)))
        rng = random.Random(seed)
        rng.shuffle(self.marked_order)
        rng.shuffle(self.compact_order)
        self.length = length
        self.annotated_weight = annotated_weight
        self.exact = exact

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        if self.exact:
            period = len(self.marked) + len(self.compact)
            annotated_before = index * len(self.marked) // period
            annotated_after = (index + 1) * len(self.marked) // period
        else:
            annotated_before = int(index * self.annotated_weight)
            annotated_after = int((index + 1) * self.annotated_weight)
        if annotated_after > annotated_before:
            slot = annotated_before % len(self.marked)
            sample = self.marked[self.marked_order[slot]]
        else:
            slot = (index - annotated_before) % len(self.compact)
            sample = self.compact[self.compact_order[slot]]
        return replace(sample, schedule_index=index)


def attention_bias(tokens, insertions):
    import torch

    batch, length = tokens.shape
    bias = torch.full(
        (batch, 1, length, length),
        float("-inf"),
        dtype=torch.float32,
        device=tokens.device,
    ).triu_(diagonal=1)
    for row, span in enumerate(insertions):
        if span is not None:
            start, stop = span
            bias[row, 0, stop:, start:stop] = float("-inf")
    return bias


def make_collator(sequence_length, pad_id, *, trace_schedule=False, defer_mask=False):
    import torch

    def collate(samples):
        tokens = torch.full((len(samples), sequence_length), pad_id, dtype=torch.long)
        labels = torch.full_like(tokens, IGNORE_INDEX)
        positions = torch.arange(sequence_length).expand_as(tokens).clone()
        exposure_rows = []
        for row, sample in enumerate(samples):
            shifted = torch.tensor(sample.tokens[1:], dtype=torch.long)
            seen = min(sequence_length, len(sample.tokens))
            tokens[row, :seen] = torch.tensor(sample.tokens[:seen], dtype=torch.long)
            if sample.insertion is None:
                labels[row, : len(shifted)] = shifted
            else:
                start, stop = sample.insertion
                labels[row, start:stop] = shifted[start:stop]
                positions[row, stop:] -= stop - start
            if trace_schedule:
                targets = int(labels[row].ne(IGNORE_INDEX).sum())
                reflection_targets = targets if sample.insertion is not None else 0
                exposure_rows.append(
                    (
                        sample.schedule_index,
                        seen,
                        targets - reflection_targets,
                        reflection_targets,
                    )
                )
        batch = {
            "input_ids": tokens,
            "position_ids": positions,
            "labels": labels,
        }
        insertions = [sample.insertion for sample in samples]
        if defer_mask:
            # Trainer prefetches the entire accumulation window, up to 120 batches.
            batch["insertions"] = insertions
        else:
            batch["attention_mask"] = attention_bias(tokens, insertions)
        if trace_schedule:
            batch["exposure_rows"] = exposure_rows
        return batch

    return collate


class RankExposure:
    """Verify the contiguous microbatches assigned to this rank in global schedule order."""

    def __init__(self, rank, world_size, batch_size):
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.samples = 0
        self.input_tokens = 0
        self.context_targets = 0
        self.reflection_targets = 0
        self.digest = hashlib.sha256()

    def consume(self, rows):
        if len(rows) != self.batch_size:
            raise ValueError(f"Rank {self.rank} received an incomplete schedule batch")
        batch_number = self.samples // self.batch_size
        first = (batch_number * self.world_size + self.rank) * self.batch_size
        for expected, (index, inputs, context, reflection) in enumerate(rows, first):
            if index != expected:
                raise ValueError(
                    f"Rank {self.rank} expected schedule index {expected}, got {index}"
                )
            self.digest.update(index.to_bytes(8, "little"))
            self.input_tokens += inputs
            self.context_targets += context
            self.reflection_targets += reflection
        self.samples += len(rows)

    def report(self):
        return {
            "rank": self.rank,
            "samples": self.samples,
            "schedule_positions_sha256": self.digest.hexdigest(),
            "input_tokens": self.input_tokens,
            "context_targets": self.context_targets,
            "reflection_targets": self.reflection_targets,
        }

    def restore(self, schedule, optimizer_steps, accumulation, sequence_length, saved):
        """Reconstruct the deterministic prefix, including the incremental digest."""
        for batch in range(optimizer_steps * accumulation):
            first = (batch * self.world_size + self.rank) * self.batch_size
            rows = []
            for index in range(first, first + self.batch_size):
                sample = schedule[index]
                reflection = (
                    sample.insertion[1] - sample.insertion[0] if sample.insertion else 0
                )
                context = 0 if reflection else len(sample.tokens) - 1
                rows.append(
                    (
                        index,
                        min(len(sample.tokens), sequence_length),
                        context,
                        reflection,
                    )
                )
            self.consume(rows)
        if self.report() != saved:
            raise ValueError(
                "Checkpoint exposure does not match the planned schedule prefix"
            )


def check_mixed_schedule(args, plan, world_size, marked, compact):
    """Require two complete passes over the same shuffled, frozen streams."""
    per_epoch = len(marked) + len(compact)
    batch = args.batch_size * args.gradient_accumulation_steps * world_size
    half = plan["save_steps"]
    saves = [i * half for i in range(1, 5)]
    quarters = [(i * half + 1) // 2 for i in range(9)]
    if (
        not len(marked)
        or not len(compact)
        or plan["epochs"] != 2
        or len(marked) != plan["marked_per_epoch"]
        or len(compact) != plan["ordinary_per_epoch"]
        or len(compact) != sum(plan["ordinary_windows"].values())
        or 2 * len(marked) != plan["marked_presentations_per_arm"]
        or 2 * len(compact) != plan["compact_presentations_per_arm"]
        or batch != plan["global_batch"]
        or per_epoch != plan["steps_per_epoch"] * batch
        or half * 2 != plan["steps_per_epoch"]
        or args.max_steps != saves[-1]
        or plan["keep_full_steps"] != saves
        or plan["annotation_loss_steps"] != quarters
        or plan["ordinary_loss_steps"] != quarters
        or args.annotated_weight != len(marked) / per_epoch
        or plan.get("optimizer") != "adamw"
        or plan["lr_scheduler_type"] != "linear"
        or math.ceil(args.max_steps * args.warmup_ratio) != plan["warmup_steps"]
        or any(plan[k] != v for k, v in MIXED_OPTIMIZER.items())
        or any(
            getattr(args, k) != plan[k]
            for k in (
                "seed",
                "max_steps",
                "annotated_weight",
                "learning_rate",
                "warmup_ratio",
                "save_steps",
                "keep_full_steps",
            )
        )
    ):
        raise ValueError(
            "Mixed optimizer, checkpoint or two-pass stream schedule changed"
        )


def train(args):
    import torch
    from torch.nn import functional
    from torch.utils.data import SequentialSampler
    from transformers import (
        AutoModelForCausalLM,
        Trainer,
        TrainerState,
        TrainingArguments,
    )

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
    milestones = tuple(getattr(args, "eval_steps", ()) or ())
    save_steps = getattr(args, "save_steps", 0)
    keep_full_steps = tuple(getattr(args, "keep_full_steps", ()) or ())
    resume = getattr(args, "resume_from_checkpoint", None)
    if (
        not 0 <= warmup_ratio < 1
        or logging_steps < 1
        or min(save_steps, val_marked_per_lang, val_compact) < 0
    ):
        raise ValueError(
            "Invalid warmup ratio, logging interval, checkpoint interval or validation size"
        )
    if milestones and (
        list(milestones) != sorted(set(milestones))
        or milestones[0] <= 0
        or milestones[-1] > args.max_steps
        or not (val_marked_per_lang or val_compact)
    ):
        raise ValueError(
            "Evaluation steps must be increasing, within the run and have validation inputs"
        )
    if keep_full_steps and (
        not save_steps
        or sorted(set(keep_full_steps)) != list(keep_full_steps)
        or any(
            step <= 0 or step > args.max_steps or step % save_steps
            for step in keep_full_steps
        )
        or getattr(args, "archive_script", None)
    ):
        raise ValueError(
            "Keep full checkpoints at increasing periodic save steps within the run, "
            "without an external archive script"
        )
    checkpointed = bool(milestones or save_steps)
    stop = getattr(args, "stop_at_step", None)
    if stop is not None and (not save_steps or not 0 < stop < args.max_steps):
        raise ValueError("Stop only at a checkpoint before the final update")
    if resume and (
        not checkpointed or resume.resolve().parent != args.output_dir.resolve()
    ):
        raise ValueError(
            "Resume requires a checkpoint in the original checkpoint-enabled output directory"
        )
    plan_path = args.run_dir / "corpus.metadata.json"
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    english = plan.get("recipe") == "english-spp-1p5b"
    mixed = plan.get("recipe") == MIXED_RECIPE
    recovery_interval = getattr(args, "recovery_interval_seconds", None)
    if recovery_interval is not None:
        from spp_mvp.mixed_recovery import RECOVERY_INTERVAL_SECONDS, TIMED_ATTEMPTS

        if (
            not mixed
            or args.arm not in TIMED_ATTEMPTS
            or recovery_interval != RECOVERY_INTERVAL_SECONDS
            or (stop is not None and stop % save_steps)
        ):
            raise ValueError(
                "Four-hour recovery requires a mixed training arm and half-epoch stops"
            )
    if stop is not None and stop % save_steps:
        from spp_mvp.mixed_recovery import mixed_restart_steps

        if not mixed or stop not in mixed_restart_steps(save_steps):
            raise ValueError(
                "Stop only at a scheduled checkpoint or allocation boundary"
            )
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not resume:
        # The first quarter can finish before the first full checkpoint.
        reports = args.output_dir / "eval"
        if not (
            mixed
            and set(args.output_dir.iterdir()) == {reports}
            and reports.is_dir()
            and not reports.is_symlink()
            and (reports / "step-0.json").is_file()
            and all(
                p.name in {f"step-{i}.json" for i in plan["annotation_loss_steps"][:2]}
                and p.is_file()
                and not p.is_symlink()
                for p in reports.iterdir()
            )
        ):
            raise ValueError(f"Output directory is not empty: {args.output_dir}")
    if resume and (args.output_dir / "midtraining.json").exists():
        raise ValueError("Mid-training already finished; use its final weights")

    if mixed and (
        val_marked_per_lang
        or val_compact
        or milestones
        or not keep_full_steps
        or getattr(args, "fsdp", False)
    ):
        raise ValueError("Mixed runs require the fixed holdout and full DDP saves")
    if mixed and args.wandb:
        from mixed_tracking import check_destination

        check_destination(args.run_name)
    if mixed and (
        plan.get("status") != "cache_verified"
        or plan.get("cache_version") != 1
        or args.model != plan["model"]
        or args.model_revision != plan["model_revision"]
    ):
        raise ValueError("Use the verified mixed cache and its pinned base model")
    run_name = args.run_name or args.output_dir.name
    project = configure_wandb(run_name) if args.wandb else None
    archive = getattr(args, "archive_script", None)
    if archive and not english:
        raise ValueError("Public checkpointing is only for English SPP")
    if english and (
        args.arm not in ("baseline", "en")
        or (args.arm == "en") != bool(args.reflections)
        or args.sequence_length != 2048
        or args.reflection_budget != 128
        or val_marked_per_lang
        or val_compact
        or any(
            getattr(args, k) != plan[k]
            for k in ("seed", "max_steps", "annotated_weight")
        )
    ):
        raise ValueError("Training does not match the frozen English SPP recipe")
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
    )
    eval_datasets = {}
    split = None
    split_sha256 = None
    if mixed:
        split_sha256 = plan["validation_sha256"]
        if hashes["plan"] != hashlib.sha256(raw_plan).hexdigest():
            raise ValueError("Mixed manifest changed while loading")
    if english:
        eval_datasets["annotated_5k"] = reflection_validation(
            args.run_dir, plan, tokenizer
        )
        split_sha256 = plan["validation_sha256"]
    if val_marked_per_lang or val_compact:
        marked, compact, eval_datasets, split = split_validation_streams(
            marked, compact, val_marked_per_lang, val_compact, args.seed
        )
        split_sha256 = hashlib.sha256(
            json.dumps(split, sort_keys=True).encode()
        ).hexdigest()
    from spp_mvp.fsdp import fsdp_options

    if getattr(args, "fsdp", False) and getattr(args, "gradient_checkpointing", False):
        raise ValueError(
            "Use FSDP activation checkpointing without --gradient-checkpointing"
        )
    use_bfloat16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    optimizer_override = None
    if mixed:
        from spp_mvp.master_adamw import MasterAdamW

        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise ValueError("Mixed midtraining requires native BF16 on CUDA")
        if plan.get("precision_policy") != MasterAdamW.FORMAT:
            raise ValueError(
                "Mixed cache requires the pinned BF16/FP32 optimizer policy"
            )
        # CPU fixtures exercise this same precision path. Never fall back to
        # training the whole mixed model in FP32 on unsupported hardware.
        use_bfloat16 = True
        optimizer_override = (
            MasterAdamW,
            {
                "lr": args.learning_rate,
                "betas": (plan["adam_beta1"], plan["adam_beta2"]),
                "eps": plan["adam_epsilon"],
                "weight_decay": plan["weight_decay"],
            },
        )
    training_args = TrainingArguments(
        **(fsdp_options() if getattr(args, "fsdp", False) else {}),
        **(
            {"ddp_timeout": 7200, "optim": "adamw_torch", "logging_strategy": "no"}
            if mixed
            else {}
        ),
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1 if english else args.batch_size,
        eval_strategy="steps" if english else "no",
        eval_steps=500 if english else None,
        eval_on_start=english and not resume,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_ratio=warmup_ratio,
        adam_beta1=0.9,
        adam_beta2=0.95 if english or mixed else 0.999,
        adam_epsilon=1e-8,
        weight_decay=0.1 if english or mixed else 0.0,
        max_grad_norm=1.0,
        seed=args.seed,
        bf16=use_bfloat16,
        gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
        use_cpu=not torch.cuda.is_available(),
        logging_steps=logging_steps,
        save_strategy="no",
        prediction_loss_only=True,
        # Mixed runs log only the approved holdout aggregates on rank zero.
        report_to=["wandb"] if project and not mixed else [],
        run_name=run_name,
        remove_unused_columns=False,
    )
    if checkpointed and (
        (training_args.world_size != 1 and not (english or mixed))
        or getattr(args, "fsdp", False)
    ):
        raise ValueError(
            "Resumable mid-training currently supports one process without FSDP"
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
    if english and (
        sample_count != len(marked) + len(compact)
        or int(sample_count * args.annotated_weight) != len(marked)
    ):
        raise ValueError("English SPP must consume both streams exactly once")
    if mixed:
        check_mixed_schedule(args, plan, training_args.world_size, marked, compact)
        if recovery_interval is not None and (
            training_args.world_size != 4 or args.batch_size != 2
        ):
            raise ValueError("Timed recovery requires four ranks and microbatch two")
    schedule = MatchedSchedule(
        marked, compact, sample_count, args.annotated_weight, args.seed, exact=mixed
    )
    exposure = RankExposure(
        training_args.process_index, training_args.world_size, args.batch_size
    )
    base_dir = Path(args.model)
    base_hashes = {}
    if checkpointed and base_dir.is_dir():
        paths = [
            base_dir / "config.json",
            *sorted(base_dir.glob("model*.safetensors*")),
            *sorted(base_dir.glob("pytorch_model*.bin*")),
        ]
        base_hashes = {path.name: file_hash(path) for path in paths}
    identity = {
        "stage": "midtrain",
        "arm": args.arm,
        "model": "swiss-ai/Apertus-v1.1-1.5B" if archive else str(args.model),
        "model_revision": args.model_revision,
        "base_hashes": base_hashes,
        "inputs_sha256": hashes,
        "validation_split_sha256": split_sha256,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "sequence_length": args.sequence_length,
        "reflection_budget": args.reflection_budget,
        "annotated_weight": args.annotated_weight,
        "learning_rate": args.learning_rate,
        "warmup_ratio": warmup_ratio,
        "optimizer": str(training_args.optim),
        "seed": args.seed,
        "world_size": training_args.world_size,
        "bf16": use_bfloat16,
        "device_type": training_args.device.type,
        "gradient_checkpointing": training_args.gradient_checkpointing,
        "eval_steps": list(milestones),
        "save_steps": save_steps,
    }
    if keep_full_steps:
        # A resume must preserve the same retention policy. Older runs omit this key.
        identity["keep_full_steps"] = list(keep_full_steps)
    if mixed:
        identity.update(
            **MIXED_OPTIMIZER,
            optimizer="spp_mvp.master_adamw.MasterAdamW",
            recipe=MIXED_RECIPE,
            lr_scheduler_type="linear",
            warmup_steps=plan["warmup_steps"],
            eval_steps=plan["annotation_loss_steps"],
            validation_loss="reflection_nll_per_token_by_source_and_language",
            ordinary_validation_loss="safe_fineweb_nll_per_token_by_language_2_to_1919",
        )
        if recovery_interval is not None:
            identity.update(
                recovery_interval_seconds=recovery_interval,
                attempt=TIMED_ATTEMPTS[args.arm],
            )
    if english:
        identity.update(
            recipe=plan["recipe"],
            adam_beta2=training_args.adam_beta2,
            weight_decay=training_args.weight_decay,
            eval_steps=[*range(0, args.max_steps, 500), args.max_steps],
            validation_loss="total_reflection_nll_per_token",
            plan_sha256=file_hash(args.run_dir / "corpus.metadata.json"),
        )
    resumed_step = 0

    def rank_state(receipt):
        state = receipt["state"]
        return (
            state["ranks"][training_args.process_index]
            if mixed or training_args.world_size > 1
            else state
        )

    if resume:
        if mixed:
            from spp_mvp.mixed_recovery import resume_mixed_checkpoint

            receipt = resume_mixed_checkpoint(training_args, resume, identity)
        else:
            from spp_mvp.checkpoints import read_checkpoint

            receipt = read_checkpoint(resume, identity)
        resumed_step = receipt["step"]
        if stop and stop <= resumed_step and not mixed:
            print(
                f"Verified checkpoint {resumed_step} already covers segment ending at {stop}"
            )
            return
        if not 0 < resumed_step <= args.max_steps:
            raise ValueError("Checkpoint step falls outside the planned run")
        exposure.restore(
            schedule,
            resumed_step,
            args.gradient_accumulation_steps,
            args.sequence_length,
            rank_state(receipt),
        )
    model = AutoModelForCausalLM.from_pretrained(
        resume if resume else args.model,
        revision=None if resume else args.model_revision,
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
        def _save_checkpoint(self, model, trial):
            save = super()._save_checkpoint
            if not mixed:
                return save(model, trial)
            from spp_mvp.mixed_recovery import save_mixed_checkpoint

            save_mixed_checkpoint(self, checkpoints, lambda: save(model, trial))

        def log(self, logs, start_time=None):
            if mixed:
                # Mixed diagnostics are written privately by the validation callback.
                return
            if english and "train_runtime" in logs:
                # Trainer uses the whole schedule as denominator after a resume.
                steps = self.state.global_step - resumed_step
                logs.pop("train_loss", None)
                logs.pop("total_flos", None)
                logs["train_steps_per_second"] = steps / logs["train_runtime"]
                logs["train_samples_per_second"] = (
                    logs["train_steps_per_second"] * plan["global_batch"]
                )
            return super().log(logs, start_time)

        def _get_train_sampler(self, train_dataset=None):
            dataset = self.train_dataset if train_dataset is None else train_dataset
            # Trainer passes this loader to Accelerate, which assigns batches to ranks.
            return SequentialSampler(dataset)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            rows = inputs.pop("exposure_rows")
            if model.training:
                exposure.consume(rows)
                microbatches = exposure.samples // args.batch_size
                if not mixed and (microbatches == 1 or microbatches % 1000 == 0):
                    print(
                        f"Mid-training exposure: {json.dumps(exposure.report())}",
                        flush=True,
                    )
            labels = inputs.pop("labels")
            if english or mixed:
                bias = attention_bias(inputs["input_ids"], inputs.pop("insertions"))
                inputs = dict(inputs, attention_mask=bias)
            # Apertus can project only the positions needed for this microbatch.
            selected = labels.ne(IGNORE_INDEX).any(dim=0).nonzero().flatten()
            outputs = model(**inputs, logits_to_keep=selected, use_cache=False)
            validating = english and not model.training
            loss = functional.cross_entropy(
                outputs.logits.float().flatten(0, 1),
                labels[:, selected].flatten(),
                ignore_index=IGNORE_INDEX,
                reduction="sum" if validating else "mean",
            )
            if validating:
                # Trainer averages one loss per document. Scale each summed NLL
                # so that the final mean divides by all held-out reply tokens.
                loss = (
                    loss
                    * plan["validation_size"]
                    / plan["validation_reflection_targets"]
                )
            return (loss, outputs) if return_outputs else loss

    trainer = SPPTrainer(
        model=model,
        args=training_args,
        optimizer_cls_and_kwargs=optimizer_override,
        train_dataset=schedule,
        eval_dataset=eval_datasets if english else None,
        processing_class=tokenizer,
        data_collator=make_collator(
            args.sequence_length,
            tokenizer.pad_token_id,
            trace_schedule=True,
            defer_mask=english or mixed,
        ),
    )
    trainer.model_accepts_loss_kwargs = False
    if english or stop:
        from transformers import TrainerCallback

        class Segment(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == stop:
                    control.should_training_stop = True
                if english and state.global_step == state.max_steps:
                    control.should_evaluate = True
                return control

        trainer.add_callback(Segment())
    if resume:
        trainer.state = TrainerState.load_from_json(resume / "trainer_state.json")

    def evaluation_identity(checkpoint, step):
        receipt = json.loads((checkpoint / "checkpoint.json").read_text())
        if receipt["step"] != step or receipt["identity"] != identity:
            raise ValueError(f"Unexpected evaluation checkpoint: {checkpoint}")
        return {
            "step": step,
            "validation_split_sha256": split_sha256,
            "weights_sha256": {
                name: metadata["sha256"]
                for name, metadata in receipt["files"].items()
                if name.endswith(".safetensors")
            },
            "marked_objective": "ordinary_text"
            if args.arm == "baseline"
            else "reflection",
        }

    def read_evaluation(checkpoint, step):
        path = checkpoint.parent / "eval" / f"step-{step}.json"
        record = json.loads(path.read_text())
        if record["identity"] != evaluation_identity(checkpoint, step):
            raise ValueError(f"Validation report does not match its checkpoint: {path}")
        return record

    def evaluate_milestone(checkpoint, step):
        if step not in milestones:
            return
        path = checkpoint.parent / "eval" / f"step-{step}.json"
        if path.is_file():
            read_evaluation(checkpoint, step)
            return
        metrics = trainer.evaluate(eval_dataset=eval_datasets)
        denominators = {}
        for name, rows in eval_datasets.items():
            targets = sum(
                row.insertion[1] - row.insertion[0]
                if row.insertion
                else len(row.tokens) - 1
                for row in rows
            )
            denominators[name] = {"examples": len(rows), "target_tokens": targets}
        from spp_mvp.evaluation import save_json

        save_json(
            path,
            {
                "step": step,
                "identity": evaluation_identity(checkpoint, step),
                "metrics": metrics,
                "denominators": denominators,
            },
        )

    def exposure_state():
        report = exposure.report()
        if training_args.world_size > 1:
            ranks = [None] * training_args.world_size
            torch.distributed.all_gather_object(ranks, report)
            if project and not mixed and trainer.is_world_process_zero():
                trainer.log(
                    {
                        f"exposure/{k}": sum(r[k] for r in ranks)
                        for k in (
                            "input_tokens",
                            "context_targets",
                            "reflection_targets",
                        )
                    }
                )
            return {"ranks": ranks}
        if project and not mixed:
            metrics = {
                f"exposure/{key}": report[key]
                for key in (
                    "samples",
                    "input_tokens",
                    "context_targets",
                    "reflection_targets",
                )
            }
            if torch.cuda.is_available():
                metrics["memory/peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
            trainer.log(metrics)
        return report

    def checkpoint_state():
        state = exposure_state()
        if mixed:
            if training_args.world_size == 1:
                state = {"ranks": [state]}
            state["validation_history"] = mixed_validation.before_save(
                trainer.state.global_step
            )
        return state

    if checkpointed:
        from spp_mvp.checkpoints import (
            Checkpoints,
            evaluate_checkpoint,
            read_checkpoint,
        )

        def publish(path):
            import subprocess

            subprocess.run(
                ["uv", "run", "--locked", "--script", archive, "save", path],
                check=True,
            )

        # A short Slurm allocation needs a complete restart point. It does
        # not change the optimizer horizon, permanent saves or evaluation grid.
        save_triggers = set(milestones) | {args.max_steps}
        if mixed and stop is not None:
            save_triggers.add(stop)
        checkpoints = Checkpoints(
            identity,
            sorted(save_triggers),
            save_steps=save_steps,
            state=checkpoint_state,
            evaluate=evaluate_milestone if milestones else None,
            archive=publish if archive else None,
            transactional=mixed,
        )
        trainer.add_callback(checkpoints)
        if resume:
            evaluate_checkpoint(evaluate_milestone, resume, resumed_step, model)
    if mixed:
        from validation_callback import MixedValidation

        arm_name = "plain" if args.arm == "baseline" else "reflections"
        mixed_validation = MixedValidation(
            trainer, tokenizer, args, plan, identity, evaluation_identity
        )
        # Run checkpoint-bound evaluations only after Checkpoints has sealed all ranks.
        trainer.add_callback(mixed_validation)
        mixed_validation.start(receipt if resume else None)
        history = mixed_validation.history
        if stop and stop <= resumed_step:
            return

    if getattr(args, "fsdp", False):
        from spp_mvp.fsdp import synchronize_each_microbatch

        synchronize_each_microbatch(trainer)
    if resumed_step == args.max_steps:
        # The final checkpoint can already be complete when a worker stops
        # after saving it and before publishing the stage manifest.
        training_metrics = {}
    else:
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        training_metrics = {} if mixed else result.metrics
    if checkpointed:
        final_checkpoint = args.output_dir / f"checkpoint-{stop or args.max_steps}"
        final = read_checkpoint(final_checkpoint, identity)
        if (
            final["step"] != (stop or args.max_steps)
            or rank_state(final) != exposure.report()
        ):
            raise ValueError("Final checkpoint does not match completed mid-training")
        if stop:
            return
    if exposure.samples * training_args.world_size != sample_count:
        raise ValueError(
            f"Incomplete schedule coverage on rank {exposure.rank}: {exposure.samples} samples"
        )
    local_report = exposure.report()
    if not mixed and torch.cuda.is_available():
        local_report.update(
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
    reports = [local_report]
    if training_args.world_size > 1:
        reports = [None] * training_args.world_size
        torch.distributed.all_gather_object(reports, local_report)
    if english:
        for field in ("input_tokens", "context_targets", "reflection_targets"):
            if sum(r[field] for r in reports) != plan[field][args.arm]:
                raise ValueError(f"Observed {field} differs from the frozen plan")
    if mixed and (
        sum(r["input_tokens"] for r in reports)
        != plan["planned_unpadded_inputs"][arm_name]
    ):
        raise ValueError("Mixed input-token exposure differs from the frozen schedule")
    trainer.save_model()
    if trainer.is_world_process_zero():
        from spp_mvp.evaluation import save_json

        if checkpointed:
            for name, file in final["files"].items():
                if (
                    name.endswith(".safetensors")
                    and file_hash(args.output_dir / name) != file["sha256"]
                ):
                    raise ValueError(
                        "Final mid-training export differs from its sealed checkpoint"
                    )
        manifest = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        manifest.update(
            inputs_sha256=hashes,
            training_metrics=training_metrics,
            exposure_by_rank=reports,
            input_tokens=sum(report["input_tokens"] for report in reports),
            context_targets=sum(report["context_targets"] for report in reports),
            reflection_targets=sum(report["reflection_targets"] for report in reports),
            world_size=training_args.world_size,
            fsdp_sync_each_microbatch=getattr(
                trainer, "spp_sync_each_microbatch", False
            ),
            wandb_project=project,
            run_name=run_name,
        )
        if english:
            manifest["identity"] = identity
        if checkpointed or split is not None:
            marked_presentations = (
                plan["marked_presentations_per_arm"]
                if mixed
                else int(sample_count * args.annotated_weight)
            )
            manifest.update(
                validation_split=split,
                validation_split_sha256=split_sha256,
                train_marked_count=len(marked),
                train_compact_count=len(compact),
                marked_presentations=marked_presentations,
                compact_presentations=sample_count - marked_presentations,
                eval_history=[
                    read_evaluation(args.output_dir / f"checkpoint-{step}", step)
                    for step in milestones
                ],
                final_checkpoint=str(final_checkpoint) if checkpointed else None,
                base_hashes=base_hashes,
                trainer_log_history=trainer.state.log_history,
                metrics_resumed_at_step=resumed_step,
            )
        if mixed:
            if [r["identity"]["step"] for r in history] != identity["eval_steps"]:
                raise ValueError("Incomplete mixed validation history")
            manifest.update(
                identity=identity,
                eval_steps=identity["eval_steps"],
                eval_history=history,
            )
        if english:
            history = [
                row
                for row in trainer.state.log_history
                if "eval_annotated_5k_loss" in row
            ]
            if [row["step"] for row in history] != identity["eval_steps"]:
                raise ValueError("Missing or repeated annotated validation step")
            manifest.update(
                eval_steps=identity["eval_steps"],
                eval_history=history,
                validation_split={
                    "documents": plan["validation_size"],
                    "target_tokens": plan["validation_reflection_targets"],
                },
            )
        save_json(args.output_dir / "midtraining.json", manifest)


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
    parser.add_argument("--eval-steps", type=int, nargs="+")
    parser.add_argument("--save-steps", default=0, type=int)
    parser.add_argument(
        "--recovery-interval-seconds",
        type=int,
        default=argparse.SUPPRESS,
        help="Enable four-hour resumable saves for four-rank mixed training",
    )
    parser.add_argument(
        "--keep-full-steps",
        type=int,
        nargs="+",
        default=argparse.SUPPRESS,
        help="Preserve full local optimizer checkpoints at these periodic save steps",
    )
    parser.add_argument("--archive-script", type=Path)
    parser.add_argument(
        "--stop-at-step", type=int, help="End an allocation at a verified checkpoint"
    )
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--fsdp",
        action="store_true",
        help="Full-shard four-GPU training with activation checkpointing",
    )
    parser.add_argument("--wandb", action="store_true", help="Log to WANDB_PROJECT")
    parser.add_argument(
        "--run-name", help="Run name, defaults to the output directory name"
    )
    train(parser.parse_args())


if __name__ == "__main__":
    main()
