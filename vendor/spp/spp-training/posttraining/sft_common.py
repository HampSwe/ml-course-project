#!/usr/bin/env python3
"""Shared helpers for the SPP post-training stage.

Imported by sft_pbsft_mix.py. Contains chat-template registration, the
loss-masking-aware Trainer subclass and its preflight checks, the response-only
tokenization pass, and the optional Hub upload.

Extracted from the internal repository's Tulu-3 SFT script; that recipe is not
part of this release, so its argument parser and entrypoint were removed and
only the shared pieces remain.
"""

import argparse
import hashlib
import inspect
import os

import torch
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


SPP_LOSS_FINGERPRINT = "spp_sft_shifted_ntp_charter_mask_v4"


# ── SPP chat templates ──────────────────────────────────────────────────────
# Six templates are available after register_extra_chat_templates() runs:
#   default             : <|im_start|>assistant\n{content}            (literal "assistant", default sys prompt)
#   default-nosys       : <|im_start|>assistant\n{content}            (literal "assistant", NO system prompt)
#   spp                 : <|im_start|><assistant>\n{content}          (angle-bracket, newline, default sys prompt)
#   spp-template-match  : <|im_start|><assistant>{content}            (angle-bracket, no newline → matches pretraining)
#   spp-template-persona: same as spp-template-match + a named-persona system prompt
#   spp-template-nosys  : same as spp-template-match but with NO auto-injected system prompt
#
# `default` and `spp` are bundled with the SPP tokenizer (tokenizer_config.json).
# The other four (`*-match`, `*-persona`, `*-nosys`, `default-nosys`) are injected
# at runtime below. See docs/05-posttraining.md for the template reference


def _spp_template_match_jinja(system_prompt: str | None) -> str:
    """Build an `spp-template-match`-shaped template with a configurable system prompt.

    Same shape as the `spp` template in the tokenizer bundle, but drops the
    newline between `<assistant>` and the assistant content to match what the
    SPP model saw during pretraining (see spp_dataloader.py: the assistant
    token is inserted immediately before the first reflection token).

    When ``system_prompt`` is ``None`` the auto-inject block is omitted entirely
    — only system messages explicitly present in the conversation are emitted.
    """
    if system_prompt is None:
        sys_inject = ""
    else:
        sys_inject = (
            "{% if loop.first and messages[0]['role'] != 'system' %}"
            f"{{{{ '<|im_start|>system\\n{system_prompt}<|im_end|>\\n' }}}}"
            "{% endif %}"
        )
    return (
        "{% for message in messages %}"
        f"{sys_inject}"
        "{% if message['role'] == 'assistant' %}"
        "{{'<|im_start|><assistant>' + message['content'] + '<|im_end|>' + '\n'}}"
        "{% else %}"
        "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|><assistant>' }}{% endif %}"
    )


def _default_nosys_jinja() -> str:
    """SmolLM2-default-shaped template with no auto-injected system prompt."""
    return (
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )


SPP_TEMPLATE_MATCH_JINJA = _spp_template_match_jinja("You are a helpful AI assistant.")
# Example of a named-persona system prompt. Disabled in every run reported in
# the paper (which uses spp-template-nosys); kept as a template for anyone who
# wants to bind a name to the persona. Substitute your own.
SPP_TEMPLATE_PERSONA_JINJA = _spp_template_match_jinja(
    "You are a helpful AI assistant."
)
SPP_TEMPLATE_NOSYS_JINJA = _spp_template_match_jinja(None)
DEFAULT_NOSYS_JINJA = _default_nosys_jinja()

EXTRA_CHAT_TEMPLATES = {
    "spp-template-match": SPP_TEMPLATE_MATCH_JINJA,
    "spp-template-persona": SPP_TEMPLATE_PERSONA_JINJA,
    "spp-template-nosys": SPP_TEMPLATE_NOSYS_JINJA,
    "default-nosys": DEFAULT_NOSYS_JINJA,
}


def register_extra_chat_templates(tokenizer):
    """Inject extra named templates into the tokenizer.

    Handles all three shapes ``tokenizer.chat_template`` can take:
    a single Jinja string (normal SmolLM2 tokenizer), a name→template dict
    (SPP tokenizer with ``default`` + ``spp`` bundled), or the list-of-dicts
    form some HF tokenizers serialize. For the single-string case we promote
    to a dict so ``apply_chat_template(..., chat_template="default-nosys")``
    can resolve by name; without this promotion HF treats the name argument
    as a literal Jinja source and the response-only masker silently fails
    (rendered text becomes the literal template name, no anchor match).
    """
    current = tokenizer.chat_template
    if isinstance(current, str):
        promoted = {"default": current}
        for name, template in EXTRA_CHAT_TEMPLATES.items():
            promoted[name] = template
        tokenizer.chat_template = promoted
    elif isinstance(current, dict):
        for name, template in EXTRA_CHAT_TEMPLATES.items():
            current.setdefault(name, template)
        tokenizer.chat_template = current
    elif isinstance(current, list):
        existing_names = {entry.get("name") for entry in current}
        for name, template in EXTRA_CHAT_TEMPLATES.items():
            if name not in existing_names:
                current.append({"name": name, "template": template})
        tokenizer.chat_template = current


class SPPAwareTrainer(Trainer):
    """Trainer that excludes SPP charter tokens from the NTP softmax denominator.

    Charter token IDs (49153–49187) are used only by the constitution BCE head
    and should not participate in the next-token probability distribution during SFT.
    Setting their logits to -inf before CE removes them from the partition function.
    """

    def __init__(self, *args, charter_start_id: int, n_charter: int = 35, **kwargs):
        super().__init__(*args, **kwargs)
        self._charter_start_id = charter_start_id
        self._n_charter = n_charter

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        num_items_in_batch = kwargs.get("num_items_in_batch")
        labels = inputs.pop("labels")
        shifted_inputs = {}
        for key, value in inputs.items():
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == labels.shape[1]:
                shifted_inputs[key] = value[:, :-1, ...]
            else:
                shifted_inputs[key] = value

        outputs = model(**shifted_inputs)
        logits = outputs.logits.clone()
        logits[:, :, self._charter_start_id : self._charter_start_id + self._n_charter] = float("-inf")
        shift_labels = labels[:, 1:].contiguous()
        if logits.shape[1] != shift_labels.shape[1]:
            raise ValueError(
                f"Expected shifted logits and labels to have the same sequence length, "
                f"got logits={logits.shape[1]} and labels={shift_labels.shape[1]}."
            )
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_labels = shift_labels.reshape(-1)
        if num_items_in_batch is None:
            loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100)
        else:
            loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum")
            loss = loss / num_items_in_batch
            if self.args.average_tokens_across_devices:
                num_processes = self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu
                loss = loss * num_processes
        return (loss, outputs) if return_outputs else loss


def print_spp_loss_fingerprint(trainer):
    """Emit a rank-zero marker proving which SPP loss path this run is using."""

    try:
        source = inspect.getsource(SPPAwareTrainer.compute_loss)
    except OSError:
        source = SPP_LOSS_FINGERPRINT
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    mask_start = trainer._charter_start_id
    mask_end = trainer._charter_start_id + trainer._n_charter

    if trainer.is_world_process_zero():
        print("[SPP-SFT] trainer=SPPAwareTrainer", flush=True)
        print(f"[SPP-SFT] loss_fingerprint={SPP_LOSS_FINGERPRINT}", flush=True)
        print(f"[SPP-SFT] compute_loss_sha256_16={source_hash}", flush=True)
        print("[SPP-SFT] loss=shifted_next_token_cross_entropy", flush=True)
        print("[SPP-SFT] loss_scaling=hf_distributed_token_average", flush=True)
        print(f"[SPP-SFT] masked_logit_ids=[{mask_start}, {mask_end})", flush=True)


def run_spp_loss_preflight(trainer):
    """Run one no-grad batch through the exact trainer loss before training."""

    model = trainer.model
    was_training = model.training
    model.eval()

    batch = next(iter(trainer.get_train_dataloader()))
    batch = trainer._prepare_inputs(batch)
    labels = batch["labels"]
    active_labels = labels[:, 1:].ne(-100)
    active_count = int(active_labels.sum().item())
    max_input_id = int(batch["input_ids"].max().item())
    max_label_id = int(labels[:, 1:][active_labels].max().item()) if active_count else -1
    with torch.no_grad(), trainer.compute_loss_context_manager():
        loss = trainer.compute_loss(model, batch)

    if was_training:
        model.train()

    if trainer.is_world_process_zero():
        print(f"[SPP-SFT] preflight_loss={float(loss.detach().cpu()):.6f}", flush=True)
        print(f"[SPP-SFT] preflight_active_labels={active_count}", flush=True)
        print(f"[SPP-SFT] preflight_max_input_id={max_input_id}", flush=True)
        print(f"[SPP-SFT] preflight_max_label_id={max_label_id}", flush=True)


# Files uploaded to the Hub. Kept in sync with DEFAULT_ALLOW_PATTERNS in
# upload_hf_model.py — duplicated rather than imported so this module stays
# importable on its own.
HUB_ALLOW_PATTERNS = [
    "README.md",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "additional_chat_templates/*.jinja",
]


def add_hub_upload_args(parser):
    """Attach the `--upload-to-hub` argument group shared by all SFT scripts."""
    group = parser.add_argument_group("Hugging Face Hub upload (post-training)")
    group.add_argument(
        "--upload-to-hub",
        action="store_true",
        help="After training, push the saved HF checkpoint to the Hub (rank 0 only). "
        "Requires HF_TOKEN/HUGGINGFACE_HUB_TOKEN to be set in the environment.",
    )
    group.add_argument(
        "--hub-repo-name",
        type=str,
        default=None,
        help="Destination repo name (without owner). Defaults to basename(output-dir).",
    )
    group.add_argument(
        "--hub-owner",
        type=str,
        default=None,
        help="HF user/org to push to. Defaults to the token owner.",
    )
    group.add_argument(
        "--hub-private",
        action="store_true",
        help="Create/update the repo as private.",
    )
    group.add_argument(
        "--hub-commit-message",
        type=str,
        default="SFT checkpoint",
        help="Commit message used on the Hub.",
    )
    return group


def push_to_hub(args, trainer):
    """Upload ``args.output_dir`` to the Hub on rank 0 only.

    Called after ``trainer.save_model`` / ``tokenizer.save_pretrained``. Silent
    no-op unless ``args.upload_to_hub`` is True. Logs (and skips) rather than
    raising when HF_TOKEN or the saved files are missing.
    """
    if not getattr(args, "upload_to_hub", False):
        return
    if not trainer.is_world_process_zero():
        return

    from huggingface_hub import HfApi, upload_folder

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        print(
            "[push_to_hub] --upload-to-hub was requested but no HF_TOKEN / "
            "HUGGINGFACE_HUB_TOKEN was found in the environment; skipping upload.",
            flush=True,
        )
        return

    output_dir = os.path.abspath(args.output_dir)
    if not os.path.isfile(os.path.join(output_dir, "config.json")):
        print(
            f"[push_to_hub] Expected {output_dir}/config.json before Hub upload; "
            "skipping upload.",
            flush=True,
        )
        return

    repo_name = args.hub_repo_name or os.path.basename(output_dir.rstrip("/"))
    api = HfApi()
    owner = args.hub_owner
    if not owner:
        whoami = api.whoami(token=token)
        owner = whoami.get("name") or whoami.get("org") or whoami.get("user")
    if not owner:
        print(
            "[push_to_hub] Could not infer Hub owner from token; pass --hub-owner. "
            "Skipping upload.",
            flush=True,
        )
        return

    repo_id = f"{owner}/{repo_name}"
    print(
        f"[push_to_hub] Creating/updating Hub repo: {repo_id} "
        f"(private={bool(args.hub_private)})",
        flush=True,
    )
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=bool(args.hub_private),
        exist_ok=True,
        token=token,
    )
    upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=output_dir,
        path_in_repo=".",
        allow_patterns=HUB_ALLOW_PATTERNS,
        token=token,
        commit_message=args.hub_commit_message,
    )
    print(
        f"[push_to_hub] Upload complete: https://huggingface.co/{repo_id}",
        flush=True,
    )


def build_response_only_dataset(raw_dataset, tokenizer, seq_length, num_proc, chat_template=None):
    """Mask prompt tokens so loss is only applied on assistant responses."""

    # Guard against the worst failure mode this function has: if `chat_template`
    # names a template the tokenizer does not carry, transformers returns the
    # *literal string* rather than raising, every example renders as that string,
    # the response anchor never matches, and all labels stay -100 — a full
    # fine-tune that trains on nothing and reports no error. Fail loudly instead.
    if chat_template is not None:
        available = tokenizer.chat_template
        known = set(available) if isinstance(available, dict) else set()
        if known and chat_template not in known:
            raise ValueError(
                f"chat_template={chat_template!r} is not present on this tokenizer. "
                f"Available: {sorted(known)}. Templates registered at runtime by "
                "register_extra_chat_templates() must be injected before this call."
            )

    # `epe` is the legacy name for the `spp` template. The tokenizer bundles both
    # (identical content) because checkpoints published before the rename carry
    # the old name; accept either so neither spelling silently mis-anchors.
    if chat_template in ("spp", "epe"):
        response_template_ids = tokenizer.encode(
            "<|im_start|><assistant>\n",
            add_special_tokens=False,
        )
    elif chat_template in ("spp-template-match", "spp-template-persona", "spp-template-nosys"):
        response_template_ids = tokenizer.encode(
            "<|im_start|><assistant>",
            add_special_tokens=False,
        )
    else:
        # Covers the bundled `default` template and `default-nosys`, both of
        # which use the literal `<|im_start|>assistant\n` header.
        response_template_ids = tokenizer.encode(
            "<|im_start|>assistant\n",
            add_special_tokens=False,
        )
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    if not response_template_ids:
        raise ValueError("Assistant response template tokenization is empty.")
    if im_end_id is None:
        raise ValueError("Tokenizer is missing the <|im_end|> special token.")

    template_len = len(response_template_ids)

    def process(example):
        template_kwargs = {"chat_template": chat_template} if chat_template is not None else {}
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        )
        enc = tokenizer(
            text,
            truncation=True,
            max_length=seq_length,
            padding=False,
        )

        input_ids = enc["input_ids"]
        labels = [-100] * len(input_ids)

        i = 0
        while i < len(input_ids):
            if input_ids[i : i + template_len] == response_template_ids:
                i += template_len
                while i < len(input_ids):
                    labels[i] = input_ids[i]
                    reached_end = input_ids[i] == im_end_id
                    i += 1
                    if reached_end:
                        break
            else:
                i += 1

        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    tmpl_label = chat_template or "default"
    ds = raw_dataset.map(
        process,
        num_proc=num_proc,
        remove_columns=raw_dataset.column_names,
        desc=f"Tokenizing SFT data with response-only labels (template={tmpl_label})",
    )

    # Second guard: even with a valid template name, a mismatch between the
    # template's assistant header and the anchor above would mask everything.
    # Sample a few rows and refuse to start a multi-hour run that would learn nothing.
    probe = min(64, len(ds))
    if probe and not any(
        any(l != -100 for l in ds[i]["labels"]) for i in range(probe)
    ):
        raise ValueError(
            f"template={tmpl_label!r}: no trainable label survived in the first "
            f"{probe} examples — every token is masked. The response anchor "
            f"{tokenizer.decode(response_template_ids)!r} does not appear in the "
            "rendered text, so this run would train on nothing."
        )
    return ds
