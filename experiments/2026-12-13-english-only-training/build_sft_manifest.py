"""Freeze the English-only cited SFT manifest.

It keeps the English source of the bilingual cited manifest unchanged, drops the
French source, and records the ordered-dialogue checksum and supervised token count
that ``spp_mvp.sft`` verifies before training. Run it in a checkout with Unix line
endings.

    PYTHONPATH=. uv run python experiments/2026-12-13-english-only-training/build_sft_manifest.py \
        --chat-template inputs/apertus-template/chat_template.jinja
"""

import argparse
import hashlib
import json
from pathlib import Path

from spp_mvp.sft import CITED_EN_RECIPE, cited_dialogues, encode_dialogue
from spp_mvp.training import IGNORE_INDEX, file_hash, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parents[2] / "datasets" / "terra-100k" / "wildchat"
    parser.add_argument("--wildchat-dir", type=Path, default=here)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--output-name", default="sft-cited-en-15k.json")
    args = parser.parse_args()

    root = args.wildchat_dir
    cited = json.loads((root / "sft-cited-30k.json").read_text(encoding="utf-8"))
    if file_hash(args.chat_template) != cited["chat_template_sha256"]:
        raise SystemExit("The chat template differs from the one pinned by the cited manifest")

    manifest = {
        "recipe": CITED_EN_RECIPE,
        "order": "English rows only, in accepted ID file order: the English rows of "
        "sft-cited-30k.json, in the same relative order.",
        "target_field": cited["target_field"],
        "derived_from": {"manifest": "sft-cited-30k.json", "dialogues_sha256": cited["dialogues_sha256"]},
        "sources": {"en": cited["sources"]["en"]},
        **{
            key: cited[key]
            for key in (
                "model", "model_revision", "tokenizer_sha256", "chat_template_revision",
                "chat_template_sha256", "sequence_length",
            )
        },
    }

    # cited_dialogues verifies the source hashes and ID order while it yields. The rows
    # are hashed here exactly as it hashes them; its own closing checksum comparison
    # runs in the verification pass at the end, once the checksum is known.
    output = root / args.output_name
    tokenizer = load_tokenizer(cited["model"], cited["model_revision"])
    tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")
    digest = hashlib.sha256()
    assistant_targets = at_limit = 0
    dialogues = cited_dialogues(output, manifest)
    for _ in range(cited["sources"]["en"]["count"]):
        row = next(dialogues)
        digest.update((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        encoded = encode_dialogue(row, tokenizer, cited["sequence_length"])
        assistant_targets += sum(label != IGNORE_INDEX for label in encoded["labels"])
        at_limit += len(encoded["input_ids"]) == cited["sequence_length"]
    if assistant_targets != cited["assistant_targets_by_language"]["en"]:
        raise SystemExit("English supervised tokens differ from the bilingual cited manifest")
    manifest.update(
        dialogues_sha256=digest.hexdigest(),
        assistant_targets=assistant_targets,
        assistant_targets_by_language={"en": assistant_targets},
        dialogues_at_sequence_limit_by_language={"en": at_limit},
    )

    with output.open("w", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(manifest, indent=2) + "\n")
    for _ in cited_dialogues(output, manifest):
        pass
    print(json.dumps({key: manifest[key] for key in (
        "recipe", "dialogues_sha256", "assistant_targets", "dialogues_at_sequence_limit_by_language",
    )}, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
