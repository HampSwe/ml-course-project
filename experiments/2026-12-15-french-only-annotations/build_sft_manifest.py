"""Freeze an SFT manifest with original replies in one language and cited replies in the other.

It reuses the cited source of the bilingual cited manifest unchanged for the
annotated language, points the other language at the original WildChat replies for
the same prompt IDs, and records the ordered-dialogue checksum and supervised token
counts that ``spp_mvp.sft`` verifies before training. Run it in a checkout with Unix
line endings.

    uv run python experiments/2026-12-15-french-only-annotations/build_sft_manifest.py \
        --original-language en --chat-template inputs/apertus-template/chat_template.jinja

``--original-language fr`` reproduces ``sft-en-cited-fr-original-30k.json`` of the
English-only annotation arm.
"""

import argparse
import hashlib
import json
from pathlib import Path

from spp_mvp.sft import (
    EN_CITED_FR_ORIGINAL_RECIPE,
    EN_ORIGINAL_FR_CITED_RECIPE,
    FROZEN_RECIPES,
    cited_dialogues,
    encode_dialogue,
)
from spp_mvp.training import IGNORE_INDEX, file_hash, load_tokenizer, read_jsonl

RECIPES = {"en": EN_ORIGINAL_FR_CITED_RECIPE, "fr": EN_CITED_FR_ORIGINAL_RECIPE}
NAMES = {"en": "English", "fr": "French"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parents[2] / "datasets" / "terra-100k" / "wildchat"
    parser.add_argument("--original-language", choices=sorted(RECIPES), required=True)
    parser.add_argument("--wildchat-dir", type=Path, default=here)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--output-name", help="Defaults to sft-<recipe without the wildchat- prefix>-30k.json")
    args = parser.parse_args()

    plain = args.original_language
    recipe = RECIPES[plain]
    targets = FROZEN_RECIPES[recipe]
    root = args.wildchat_dir
    cited = json.loads((root / "sft-cited-30k.json").read_text(encoding="utf-8"))
    replies = root / f"wildchat-{plain}-original-replies.jsonl"
    original_metadata = json.loads(replies.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    source = cited["sources"][plain]
    if (
        file_hash(root / source["ids"]) != source["ids_sha256"]
        or original_metadata["ids_sha256"] != source["ids_sha256"]
        or original_metadata["prompts_from_sha256"] != source["replies_sha256"]
        or original_metadata["output_sha256"] != file_hash(replies)
    ):
        raise SystemExit(f"The original {NAMES[plain]} replies were not built from the frozen cited prompts")
    if file_hash(args.chat_template) != cited["chat_template_sha256"]:
        raise SystemExit("The chat template differs from the one pinned by the cited manifest")

    manifest = {
        "recipe": recipe,
        "order": cited["order"],
        "target_field": targets,
        "derived_from": {"manifest": "sft-cited-30k.json", "dialogues_sha256": cited["dialogues_sha256"]},
        "sources": {
            **cited["sources"],
            plain: {
                "replies": replies.name,
                "replies_sha256": file_hash(replies),
                "ids": source["ids"],
                "ids_sha256": source["ids_sha256"],
                "count": source["count"],
                "metadata": replies.with_suffix(".metadata.json").name,
                "dataset": (
                    "allenai/WildChat-1M, original first assistant turn for the frozen "
                    f"{NAMES[plain]} prompts"
                ),
                "revision": original_metadata["revision"],
                "variant": "conversation[1].content",
            },
        },
        **{
            key: cited[key]
            for key in (
                "model", "model_revision", "tokenizer_sha256", "chat_template_revision",
                "chat_template_sha256", "sequence_length",
            )
        },
    }
    manifest["sources"] = {language: manifest["sources"][language] for language in ("en", "fr")}

    # Ordered dialogues, serialized exactly as spp_mvp.sft.cited_dialogues hashes them.
    by_language = {
        language: list(read_jsonl(root / manifest["sources"][language]["replies"]))
        for language in ("en", "fr")
    }
    tokenizer = load_tokenizer(cited["model"], cited["model_revision"])
    tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")
    digest = hashlib.sha256()
    assistant_targets = {"en": 0, "fr": 0}
    truncated = {"en": 0, "fr": 0}
    for pair in zip(by_language["en"], by_language["fr"], strict=True):
        for language, reply in zip(("en", "fr"), pair):
            row = {
                "id": reply["id"],
                "language": language,
                "kind": "instruction",
                "messages": [
                    {"role": "user", "content": reply["user"]},
                    {"role": "assistant", "content": reply[targets[language]]},
                ],
            }
            digest.update((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
            encoded = encode_dialogue(row, tokenizer, cited["sequence_length"])
            assistant_targets[language] += sum(label != IGNORE_INDEX for label in encoded["labels"])
            truncated[language] += len(encoded["input_ids"]) == cited["sequence_length"]
    manifest.update(
        dialogues_sha256=digest.hexdigest(),
        assistant_targets=sum(assistant_targets.values()),
        assistant_targets_by_language=assistant_targets,
        dialogues_at_sequence_limit_by_language=truncated,
    )
    kept = "fr" if plain == "en" else "en"
    if assistant_targets[kept] != cited["assistant_targets_by_language"][kept]:
        raise SystemExit(f"{NAMES[kept]} supervised tokens differ from the bilingual cited manifest")

    output = root / (args.output_name or f"sft-{recipe.removeprefix('wildchat-')}-30k.json")
    with output.open("w", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(manifest, indent=2) + "\n")
    for _ in cited_dialogues(output, manifest):
        pass
    print(json.dumps({key: manifest[key] for key in (
        "recipe", "dialogues_sha256", "assistant_targets", "assistant_targets_by_language",
        "dialogues_at_sequence_limit_by_language",
    )}, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
