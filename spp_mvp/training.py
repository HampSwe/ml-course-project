"""Run a matched next-token or Apertus SPP-MT training arm."""

import argparse
import hashlib
import json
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
            marked.append(Sample(array("I", document)))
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
            )
        )

    if len(packed) > 1:
        compact.append(Sample(array("I", packed)))
    if not compact:
        raise ValueError("The ordinary document stream has no next-token samples")
    return marked, compact, input_hashes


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
            sample = self.marked[annotated_before % len(self.marked)]
        else:
            sample = self.compact[(index - annotated_before) % len(self.compact)]
        return replace(sample, schedule_index=index)


def make_collator(
    sequence_length, pad_id, *, trace_schedule=False, precompute_loss_positions=False
):
    import torch

    causal = torch.ones((sequence_length, sequence_length), dtype=torch.bool).tril()

    def collate(samples):
        tokens = torch.full((len(samples), sequence_length), pad_id, dtype=torch.long)
        labels = torch.full_like(tokens, IGNORE_INDEX)
        positions = torch.arange(sequence_length).expand_as(tokens).clone()
        allowed = causal.expand(len(samples), 1, -1, -1).clone()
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
                allowed[row, 0, stop:, start:stop] = False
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
        bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(
            ~allowed, float("-inf")
        )
        batch = {
            "input_ids": tokens,
            "position_ids": positions,
            "attention_mask": bias,
            "labels": labels,
        }
        if trace_schedule:
            batch["exposure_rows"] = exposure_rows
        if precompute_loss_positions:
            # Build variable-length indices on CPU; CUDA nonzero synchronizes the host.
            batch["loss_positions"] = (
                labels.ne(IGNORE_INDEX).any(dim=0).nonzero().flatten()
            )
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


def training_loss(logits, labels, reduction="token_mean"):
    """Keep legacy token means or preserve microbatch-one weighting when batching."""
    from torch.nn import functional

    if reduction == "token_mean":
        return functional.cross_entropy(
            logits.float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX
        )
    if reduction != "example_mean":
        raise ValueError(f"Unknown loss reduction: {reduction}")
    losses = functional.cross_entropy(
        logits.float().transpose(1, 2),
        labels,
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    counts = labels.ne(IGNORE_INDEX).sum(dim=1).clamp_min(1)
    return (losses.sum(dim=1) / counts).mean()


def train(args):
    import torch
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
    if (
        getattr(args, "dataloader_workers", 0) < 0
        or getattr(args, "logging_steps", 1) < 1
    ):
        raise ValueError("Workers must be nonnegative and logging steps positive")
    if getattr(args, "performance_report", False) and not (
        0 <= getattr(args, "benchmark_warmup_steps", 10) < args.max_steps
    ):
        raise ValueError(
            "Performance warmup must be nonnegative and shorter than the run"
        )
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
    )
    from spp_mvp.fsdp import fsdp_options

    if getattr(args, "fsdp", False) and getattr(args, "gradient_checkpointing", False):
        raise ValueError(
            "Use FSDP activation checkpointing without --gradient-checkpointing"
        )
    use_bfloat16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        **(fsdp_options() if getattr(args, "fsdp", False) else {}),
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        seed=args.seed,
        bf16=use_bfloat16,
        gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
        use_cpu=not torch.cuda.is_available(),
        logging_steps=getattr(args, "logging_steps", 1),
        save_strategy="no",
        report_to=["wandb"] if project else [],
        run_name=run_name,
        remove_unused_columns=False,
        dataloader_num_workers=getattr(args, "dataloader_workers", 0),
        dataloader_persistent_workers=getattr(args, "dataloader_workers", 0) > 0,
        logging_strategy="steps",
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
        marked, compact, sample_count, args.annotated_weight, args.seed
    )
    exposure = RankExposure(
        training_args.process_index, training_args.world_size, args.batch_size
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        attn_implementation=getattr(args, "attn_implementation", "eager"),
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
            dataset = self.train_dataset if train_dataset is None else train_dataset
            # Trainer passes this loader to Accelerate, which assigns batches to ranks.
            return SequentialSampler(dataset)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            exposure.consume(inputs.pop("exposure_rows"))
            microbatches = exposure.samples // args.batch_size
            if microbatches == 1 or microbatches % 1000 == 0:
                print(
                    f"Mid-training exposure: {json.dumps(exposure.report())}",
                    flush=True,
                )
            labels = inputs.pop("labels")
            # Apertus can project only the positions needed for this microbatch.
            selected = inputs.pop("loss_positions", None)
            if selected is None:
                selected = labels.ne(IGNORE_INDEX).any(dim=0).nonzero().flatten()
            outputs = model(**inputs, logits_to_keep=selected, use_cache=False)
            loss = training_loss(
                outputs.logits,
                labels[:, selected],
                getattr(args, "loss_reduction", "token_mean"),
            )
            return (loss, outputs) if return_outputs else loss

    trainer = SPPTrainer(
        model=model,
        args=training_args,
        train_dataset=schedule,
        processing_class=tokenizer,
        data_collator=make_collator(
            args.sequence_length,
            tokenizer.pad_token_id,
            trace_schedule=True,
            precompute_loss_positions=getattr(args, "precompute_loss_positions", False),
        ),
    )
    trainer.model_accepts_loss_kwargs = False
    if getattr(args, "fsdp", False):
        from spp_mvp.fsdp import synchronize_each_microbatch

        synchronize_each_microbatch(trainer)
    performance = None
    if getattr(args, "performance_report", False):
        from spp_mvp.performance import TrainingPerformance

        performance = TrainingPerformance(
            exposure, getattr(args, "benchmark_warmup_steps", 10)
        )
        trainer.add_callback(performance)
    result = trainer.train()
    if exposure.samples * training_args.world_size != sample_count:
        raise ValueError(
            f"Incomplete schedule coverage on rank {exposure.rank}: {exposure.samples} samples"
        )
    local_report = exposure.report()
    if torch.cuda.is_available():
        local_report.update(
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
    if performance is not None:
        local_report["performance"] = performance.report()
    reports = [local_report]
    if training_args.world_size > 1:
        reports = [None] * training_args.world_size
        torch.distributed.all_gather_object(reports, local_report)
    if not getattr(args, "skip_save_model", False):
        trainer.save_model()
    if trainer.is_world_process_zero():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        manifest.update(
            inputs_sha256=hashes,
            training_metrics=result.metrics,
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
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=BASE_REVISION)
    parser.add_argument("--max-steps", required=True, type=int)
    parser.add_argument("--sequence-length", default=2048, type=int)
    parser.add_argument("--reflection-budget", default=128, type=int)
    parser.add_argument("--annotated-weight", default=0.6758, type=float)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--gradient-accumulation-steps", default=8, type=int)
    parser.add_argument("--learning-rate", default=1e-5, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--attn-implementation", choices=["eager", "sdpa"], default="eager"
    )
    parser.add_argument("--precompute-loss-positions", action="store_true")
    parser.add_argument(
        "--loss-reduction", choices=["token_mean", "example_mean"], default="token_mean"
    )
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--performance-report", action="store_true")
    parser.add_argument("--benchmark-warmup-steps", type=int, default=10)
    parser.add_argument(
        "--skip-save-model",
        action="store_true",
        help="Performance benchmark only; export no checkpoint",
    )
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
