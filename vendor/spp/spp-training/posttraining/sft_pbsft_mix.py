#!/usr/bin/env python3
"""Full-model SFT on a shuffled mixture of a *instruct* + *safety* SFT corpus.

This is the safety-fraction sweep variant of ``sft_pb_uc_mix``: the two subsets
(an instruct dataset and a safety dataset) are normalized to a single ``messages``
column and concatenated, then globally shuffled with ``--seed`` before the shared
``build_response_only_dataset`` tokenizer pass from ``sft_common``. The total sample
count is fixed (``--max-train-samples``) and the safety fraction is tuned by setting
``--max-instruct`` / ``--max-safety`` (e.g. 270k instruct + 30k safety for 10% safety).

Both subsets ship the same response columns; ``--messages-field`` selects one and it
is renamed to ``messages``:

  * ``messages_cite``     — charter-aware replies keeping ``[N.M]`` charter citations.
  * ``messages_nocite``   — charter-aware replies with the citation tags stripped.
  * ``messages_original`` — the original (pre-charter) responses.

Unlike ``sft_pb_uc_mix`` the SAME ``--messages-field`` is applied to *both* subsets.

Validation loss is tracked on a subset of ``--eval-dataset`` (default
``jkminder/model-raising-pbsft-eval``) using the qwen ``--eval-messages-field``
(default ``messages_cite`` — NOT the ``claude_*`` columns). The eval set has no
``messages_original`` column, so eval is measured on ``messages_cite`` for every run
(cite, nocite, and original alike) to keep the metric comparable across runs.

``--tokenizer-path`` lets you SFT a checkpoint with a *different* tokenizer than the
one bundled in ``--model-path`` (e.g. SFT a ``normal-*`` SmolLM2 pretrain with the
SPP tokenizer so the ``<assistant>`` / charter tokens exist and ``spp-template-nosys``
can be used). When the override tokenizer needs more rows than the model's embedding
matrix has, the embedding is grown via ``model.resize_token_embeddings`` (new rows are
randomly initialized; ``tie_word_embeddings`` keeps the LM head in sync). It never
shrinks the embedding, so SPP checkpoints (already 49280 rows) are left untouched.
"""

import argparse
import os
import sys

import torch
from datasets import Features, Value, concatenate_datasets, load_dataset, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# Allow `from sft_common import ...` when launched either via torchrun
# (which already puts the script dir on sys.path) or via `python path/to/sft_pbsft_mix.py`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sft_common import (  # noqa: E402
    SPPAwareTrainer,
    add_hub_upload_args,
    build_response_only_dataset,
    print_spp_loss_fingerprint,
    push_to_hub,
    register_extra_chat_templates,
    run_spp_loss_preflight,
)


VALID_MESSAGES_FIELDS = ("messages_cite", "messages_nocite", "messages_original")

# Canonical schema for the post-normalization `messages` column. The source
# datasets may disagree on content dtype / field order, and
# `concatenate_datasets` requires byte-identical features — so each loader casts
# to this before the mixture is built.
MESSAGES_FEATURES = Features(
    {"messages": [{"role": Value("string"), "content": Value("string")}]}
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=None,
        help="Load the tokenizer from here instead of --model-path. If the resulting "
        "tokenizer needs more rows than the model's embedding matrix has, the embedding "
        "is grown (new rows randomly initialized).",
    )

    # Which response column to train on. Applied to BOTH subsets.
    parser.add_argument(
        "--messages-field",
        default="messages_cite",
        choices=VALID_MESSAGES_FIELDS,
        help="Which message column from both subsets to use as the SFT conversation.",
    )

    # Instruct subset.
    parser.add_argument(
        "--instruct-dataset",
        default="dlab-spp/sp-sft-normal-300k",
        help="HF dataset repo id for the instruct portion of the mixture.",
    )
    parser.add_argument("--instruct-split", default="train")
    # Safety subset.
    parser.add_argument(
        "--safety-dataset",
        default="dlab-spp/sp-sft-safety-180k",
        help="HF dataset repo id for the safety portion of the mixture.",
    )
    parser.add_argument("--safety-split", default="train")

    parser.add_argument(
        "--preprocessed-cache-dir",
        type=str,
        default=None,
        help="Optional on-disk cache for tokenized response-only training data.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Global cap applied AFTER mixing and shuffling (the fixed total, e.g. 300000).",
    )
    parser.add_argument(
        "--max-instruct",
        type=int,
        default=None,
        help="Per-subset cap for the instruct portion (e.g. 270000 for 10%% safety).",
    )
    parser.add_argument(
        "--max-safety",
        type=int,
        default=None,
        help="Per-subset cap for the safety portion (e.g. 30000 for 10%% safety).",
    )
    parser.add_argument("--seq-length", type=int, default=2048)

    # Validation on a held-out eval set (always on the qwen messages_* column).
    parser.add_argument(
        "--eval-dataset",
        type=str,
        default="jkminder/model-raising-pbsft-eval",
        help="HF dataset repo id for validation. Empty string disables eval.",
    )
    parser.add_argument("--eval-split", default="train")
    parser.add_argument(
        "--eval-messages-field",
        default="messages_cite",
        choices=VALID_MESSAGES_FIELDS,
        help="Which qwen message column to evaluate on (NOT the claude_* columns). "
        "The eval set has no messages_original, so this stays messages_cite for all runs.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=1000,
        help="Number of eval rows to use. 0 or negative disables eval.",
    )
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=None,
        help="Eval micro-batch size. Defaults to --per-device-batch-size.",
    )

    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)

    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=3)

    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)

    parser.add_argument("--system-prompt", type=str, default=None)
    parser.add_argument("--chat-template", type=str, default=None)
    parser.add_argument("--charter-start-id", type=int, default=None)
    parser.add_argument(
        "--exclude-charters",
        type=str,
        default=None,
        help="Comma-separated charter ids (e.g. '1.3,2.7'). Drops any row from the "
        "instruct/safety TRAINING subsets whose conversation contains '[N.M]' for any "
        "listed charter (applied before the per-subset caps so the safety fraction is "
        "preserved). The eval set is never filtered.",
    )
    parser.add_argument(
        "--exclude-chapters",
        type=str,
        default=None,
        help="Comma-separated CHAPTER numbers (e.g. '1,3'). Drops any TRAINING row whose "
        "conversation cites ANY article in those chapters (matches the prefix '[N.' for "
        "each listed chapter N). Combines with --exclude-charters and honors "
        "--exclude-after-cap; the eval set is never filtered.",
    )
    parser.add_argument(
        "--exclude-after-cap",
        action="store_true",
        help="Apply --exclude-charters AFTER the per-subset cap instead of before. "
        "This makes each excluded run a strict SUBSET of the unfiltered baseline's "
        "capped window (the dropped rows are NOT refilled), so the sample/step count "
        "shrinks by the number of dropped rows. Default (off) drops then re-fills the "
        "cap from the remaining pool, keeping the total fixed at --max-train-samples.",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preprocessing-workers", type=int, default=4)
    parser.add_argument("--dataloader-workers", type=int, default=4)
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="flash_attention_2",
        choices=["flash_attention_2", "sdpa", "eager"],
    )

    add_hub_upload_args(parser)

    return parser.parse_args()


def _apply_cap(ds, cap):
    if cap is not None and cap < len(ds):
        ds = ds.select(range(cap))
    return ds


def _exclude_charter_rows(ds, exclude_charters, exclude_chapters, workers, field, dataset_id):
    """Drop rows whose any message cites a listed charter ('[N.M]') or chapter ('[N.').

    `_keep` captures only `tags` (a list of str) so it stays picklable for
    `ds.filter(num_proc>1)`. A charter tag is the full '[N.M]'; a chapter tag is the
    prefix '[N.' which matches every article in chapter N (safe for single-digit
    chapters: '[2.' does not match '[29.').
    """
    charters = [c.strip() for c in (exclude_charters or "").split(",") if c.strip()]
    chapters = [c.strip() for c in (exclude_chapters or "").split(",") if c.strip()]
    tags = [f"[{c}]" for c in charters] + [f"[{n}." for n in chapters]
    if not tags:
        return ds
    if field in ("messages_nocite", "messages_original"):
        print(
            f"[sft_pbsft_mix] WARNING: --exclude-charters set but messages_field={field}; "
            "citation tags are absent from this column, so the filter will drop 0 rows.",
            flush=True,
        )

    def _keep(example):
        for msg in example["messages"]:
            content = msg.get("content") or ""
            for tag in tags:
                if tag in content:
                    return False
        return True

    before = len(ds)
    ds = ds.filter(_keep, num_proc=max(1, workers))
    print(
        f"[sft_pbsft_mix] dataset={dataset_id} excluded_charters={charters} "
        f"excluded_chapters={chapters} rows {before} -> {len(ds)} (dropped {before - len(ds)})",
        flush=True,
    )
    return ds


def _load_messages_subset(
    dataset_id, split, field, cap, token, exclude_charters=None, workers=4,
    exclude_after_cap=False, exclude_chapters=None,
):
    """Load a subset, rename `field` -> `messages`, drop the rest, cast, filter, cap.

    `exclude_charters` (comma-separated ids) drops rows citing those charters.
      * exclude_after_cap=False (default): filter BEFORE the cap, so the cap is re-hit
        from the remaining pool and the per-subset size (safety fraction) is preserved.
      * exclude_after_cap=True: cap FIRST (to the baseline window), then filter — the
        run is a strict subset of the unfiltered baseline and the count shrinks by the
        dropped rows (no refill).
    Left None for the eval subset, which must stay unfiltered for a comparable metric.
    """
    ds = load_dataset(dataset_id, split=split, token=token)
    if field not in ds.column_names:
        raise ValueError(
            f"Dataset {dataset_id!r} split={split!r} is missing column {field!r}. "
            f"Available columns: {ds.column_names}"
        )
    if "messages" in ds.column_names and field != "messages":
        ds = ds.remove_columns("messages")
    ds = ds.rename_column(field, "messages")
    drop = [c for c in ds.column_names if c != "messages"]
    if drop:
        ds = ds.remove_columns(drop)
    ds = ds.cast(MESSAGES_FEATURES)
    _excl = bool(exclude_charters or exclude_chapters)
    if _excl and not exclude_after_cap:
        ds = _exclude_charter_rows(ds, exclude_charters, exclude_chapters, workers, field, dataset_id)
    ds = _apply_cap(ds, cap)
    if _excl and exclude_after_cap:
        ds = _exclude_charter_rows(ds, exclude_charters, exclude_chapters, workers, field, dataset_id)
    return ds


def load_instruct(args, token):
    return _load_messages_subset(
        args.instruct_dataset, args.instruct_split, args.messages_field, args.max_instruct, token,
        exclude_charters=args.exclude_charters, workers=args.preprocessing_workers,
        exclude_after_cap=args.exclude_after_cap, exclude_chapters=args.exclude_chapters,
    )


def load_safety(args, token):
    return _load_messages_subset(
        args.safety_dataset, args.safety_split, args.messages_field, args.max_safety, token,
        exclude_charters=args.exclude_charters, workers=args.preprocessing_workers,
        exclude_after_cap=args.exclude_after_cap, exclude_chapters=args.exclude_chapters,
    )


def build_mixture(args, token):
    parts = [
        load_instruct(args, token),
        load_safety(args, token),
    ]
    sizes = [len(p) for p in parts]
    print(
        f"[sft_pbsft_mix] subset sizes: instruct={sizes[0]} safety={sizes[1]} "
        f"total={sum(sizes)} (safety_frac={sizes[1] / max(1, sum(sizes)):.3f})",
        flush=True,
    )
    return concatenate_datasets(parts).shuffle(seed=args.seed)


def build_eval_dataset(args, tokenizer, token):
    """Tokenized response-only eval set on the qwen `--eval-messages-field` column."""
    raw = _load_messages_subset(
        args.eval_dataset, args.eval_split, args.eval_messages_field, None, token
    )
    n = min(args.eval_samples, len(raw))
    raw = raw.select(range(n))
    print(
        f"[sft_pbsft_mix] eval subset: dataset={args.eval_dataset} "
        f"field={args.eval_messages_field} samples={n}",
        flush=True,
    )
    return build_response_only_dataset(
        raw,
        tokenizer,
        args.seq_length,
        args.preprocessing_workers,
        chat_template=args.chat_template,
    )


def main():
    args = parse_args()

    report_to = []
    if args.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_run_name:
            os.environ.setdefault("WANDB_RUN_NAME", args.wandb_run_name)
        report_to = ["wandb"]

    eval_enabled = bool(args.eval_dataset) and args.eval_samples > 0
    eval_batch_size = args.per_device_eval_batch_size or args.per_device_batch_size

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": args.min_lr_ratio},
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=True,
        tf32=True,
        save_strategy="no",
        save_safetensors=True,
        logging_strategy="steps",
        logging_steps=args.log_steps,
        report_to=report_to,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=args.dataloader_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        eval_strategy="steps" if eval_enabled else "no",
        eval_steps=args.eval_steps if eval_enabled else None,
        prediction_loss_only=True,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=False,
    )

    tokenizer_src = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    if tokenizer.chat_template is None:
        raise ValueError(
            f"Tokenizer at {tokenizer_src} is missing a chat template. "
            "Use the SmolLM2 instruct tokenizer (or the SPP tokenizer) when converting "
            "the Megatron checkpoint."
        )
    register_extra_chat_templates(tokenizer)

    if args.system_prompt is not None:
        original = "You are a helpful AI assistant."
        if original not in tokenizer.chat_template:
            raise ValueError(
                f"Could not find default system prompt in chat template to replace.\n"
                f"Template: {tokenizer.chat_template}"
            )
        tokenizer.chat_template = tokenizer.chat_template.replace(original, args.system_prompt)
        print(f"Overriding system prompt to: {args.system_prompt!r}")

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    hf_token = os.environ.get("HF_TOKEN")

    train_dataset = None
    eval_dataset = None
    if args.preprocessed_cache_dir:
        cache_dir = os.path.abspath(args.preprocessed_cache_dir)
        with training_args.main_process_first(
            local=False,
            desc="response-only preprocessing cache",
        ):
            if os.path.isdir(cache_dir):
                print(f"Loading preprocessed train dataset from cache: {cache_dir}")
            else:
                os.makedirs(os.path.dirname(cache_dir), exist_ok=True)
                print(f"Building and saving preprocessed train dataset to cache: {cache_dir}")
                raw_dataset = build_mixture(args, hf_token)
                if args.max_train_samples is not None:
                    raw_dataset = raw_dataset.select(
                        range(min(args.max_train_samples, len(raw_dataset)))
                    )
                processed_dataset = build_response_only_dataset(
                    raw_dataset,
                    tokenizer,
                    args.seq_length,
                    args.preprocessing_workers,
                    chat_template=args.chat_template,
                )
                processed_dataset.save_to_disk(cache_dir)
                del processed_dataset
        train_dataset = load_from_disk(cache_dir)
    else:
        with training_args.main_process_first(
            local=False,
            desc="response-only preprocessing",
        ):
            raw_dataset = build_mixture(args, hf_token)
            if args.max_train_samples is not None:
                raw_dataset = raw_dataset.select(
                    range(min(args.max_train_samples, len(raw_dataset)))
                )
            train_dataset = build_response_only_dataset(
                raw_dataset,
                tokenizer,
                args.seq_length,
                args.preprocessing_workers,
                chat_template=args.chat_template,
            )
    if args.max_train_samples is not None and len(train_dataset) > args.max_train_samples:
        train_dataset = train_dataset.select(range(args.max_train_samples))
        print(f"Using {len(train_dataset)} preprocessed training samples.")

    # Eval is small (a few hundred / thousand rows); build it inline rather than cache it.
    if eval_enabled:
        with training_args.main_process_first(
            local=False,
            desc="response-only eval preprocessing",
        ):
            eval_dataset = build_eval_dataset(args, tokenizer, hf_token)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    emb_rows = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > emb_rows:
        model.resize_token_embeddings(len(tokenizer))
        print(
            f"[sft_pbsft_mix] resized token embeddings {emb_rows} -> {len(tokenizer)} "
            f"(tokenizer={tokenizer_src})",
            flush=True,
        )
    model.config.pad_token_id = tokenizer.pad_token_id

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
    )
    if args.charter_start_id is not None:
        trainer = SPPAwareTrainer(charter_start_id=args.charter_start_id, **trainer_kwargs)
        print_spp_loss_fingerprint(trainer)
        run_spp_loss_preflight(trainer)
    else:
        trainer = Trainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved final SFT model to {args.output_dir}")

    push_to_hub(args, trainer)


if __name__ == "__main__":
    main()
