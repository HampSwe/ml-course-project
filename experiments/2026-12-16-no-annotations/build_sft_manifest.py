"""Freeze the SFT manifest with original WildChat replies in English and French.

It takes the English source of ``sft-en-original-fr-cited-30k.json`` and the French
source of ``sft-en-cited-fr-original-30k.json`` unchanged, so both languages use the
prompts, order and original replies those two arms already trained on. It records the
ordered-dialogue checksum and supervised token counts that ``spp_mvp.sft`` verifies
before training. Run it in a checkout with Unix line endings.

    uv run python experiments/2026-12-16-no-annotations/build_sft_manifest.py \
        --chat-template inputs/apertus-template/chat_template.jinja
"""

import argparse
import hashlib
import json
from pathlib import Path

from spp_mvp.sft import (
    EN_ORIGINAL_FR_ORIGINAL_RECIPE,
    FROZEN_RECIPES,
    cited_dialogues,
    encode_dialogue,
)
from spp_mvp.training import IGNORE_INDEX, file_hash, load_tokenizer, read_jsonl

# The manifest that already uses the original replies of each language.
DONORS = {"en": "sft-en-original-fr-cited-30k.json", "fr": "sft-en-cited-fr-original-30k.json"}
SHARED = (
    "order", "derived_from", "model", "model_revision", "tokenizer_sha256",
    "chat_template_revision", "chat_template_sha256", "sequence_length",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parents[2] / "datasets" / "terra-100k" / "wildchat"
    parser.add_argument("--wildchat-dir", type=Path, default=here)
    parser.add_argument("--chat-template", type=Path, required=True)
    args = parser.parse_args()

    root = args.wildchat_dir
    donors = {
        language: json.loads((root / name).read_text(encoding="utf-8"))
        for language, name in DONORS.items()
    }
    targets = FROZEN_RECIPES[EN_ORIGINAL_FR_ORIGINAL_RECIPE]
    for language, donor in donors.items():
        if donor["target_field"][language] != targets[language]:
            raise SystemExit(f"{DONORS[language]} does not train on original {language} replies")
        source = donor["sources"][language]
        if (
            file_hash(root / source["replies"]) != source["replies_sha256"]
            or file_hash(root / source["ids"]) != source["ids_sha256"]
        ):
            raise SystemExit(f"{language}: the original replies or ID list differ from {DONORS[language]}")
    if any(donors["en"][key] != donors["fr"][key] for key in SHARED):
        raise SystemExit("The two donor manifests disagree on the shared settings")
    if file_hash(args.chat_template) != donors["en"]["chat_template_sha256"]:
        raise SystemExit("The chat template differs from the one pinned by the donor manifests")

    manifest = {
        "recipe": EN_ORIGINAL_FR_ORIGINAL_RECIPE,
        "order": donors["en"]["order"],
        "target_field": targets,
        "derived_from": donors["en"]["derived_from"],
        "sources": {language: donors[language]["sources"][language] for language in ("en", "fr")},
        "sources_from": DONORS,
        **{key: donors["en"][key] for key in SHARED[2:]},
    }

    # Ordered dialogues, serialized exactly as spp_mvp.sft.cited_dialogues hashes them.
    by_language = {
        language: list(read_jsonl(root / manifest["sources"][language]["replies"]))
        for language in ("en", "fr")
    }
    tokenizer = load_tokenizer(manifest["model"], manifest["model_revision"])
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
            encoded = encode_dialogue(row, tokenizer, manifest["sequence_length"])
            assistant_targets[language] += sum(label != IGNORE_INDEX for label in encoded["labels"])
            truncated[language] += len(encoded["input_ids"]) == manifest["sequence_length"]
    for language, donor in donors.items():
        if assistant_targets[language] != donor["assistant_targets_by_language"][language]:
            raise SystemExit(f"{language}: supervised tokens differ from {DONORS[language]}")
    manifest.update(
        dialogues_sha256=digest.hexdigest(),
        assistant_targets=sum(assistant_targets.values()),
        assistant_targets_by_language=assistant_targets,
        dialogues_at_sequence_limit_by_language=truncated,
    )

    output = root / "sft-en-original-fr-original-30k.json"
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
