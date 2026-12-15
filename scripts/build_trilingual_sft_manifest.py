#!/usr/bin/env python3
"""Build and verify the frozen trilingual (15k EN + 15k FR + 5k TR) Cited SFT manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spp_mvp.sft import CITED_RECIPE, cited_dialogues, encode_dialogue
from spp_mvp.training import BASE_MODEL, BASE_REVISION, IGNORE_INDEX, file_hash, load_tokenizer


def default_chat_template() -> Path:
    pattern = (
        Path.home()
        / ".cache/huggingface/hub/models--swiss-ai--Apertus-v1.1-0.5B-Instruct/snapshots/*/chat_template.jinja"
    )
    matches = sorted(Path("/").glob(str(pattern).lstrip("/")))
    if not matches:
        raise FileNotFoundError("Could not locate cached Apertus chat_template.jinja; pass --chat-template")
    return matches[0]


def sha256_lines_digest(dialogues_iter) -> tuple[str, list[dict]]:
    h = hashlib.sha256()
    rows = []
    for row in dialogues_iter:
        serialized = json.dumps(row, ensure_ascii=False, sort_keys=True)
        h.update((serialized + "\n").encode("utf-8"))
        rows.append(row)
    return h.hexdigest(), rows


def build_manifest(
    bilingual_manifest_path: Path,
    tr_replies_path: Path,
    tr_ids_path: Path,
    output_path: Path,
    chat_template_path: Path,
    model: str = BASE_MODEL,
    model_revision: str = BASE_REVISION,
    sequence_length: int = 2048,
) -> dict:
    bilingual = json.loads(bilingual_manifest_path.read_text(encoding="utf-8"))
    tr_rel_replies = os_relpath(tr_replies_path, output_path.parent)
    tr_rel_ids = os_relpath(tr_ids_path, output_path.parent)
    with tr_ids_path.open(encoding="utf-8") as f:
        tr_count = sum(1 for line in f if line.strip())

    # Preserve exact EN/FR relative paths and hashes from bilingual manifest.
    manifest = {
        "recipe": CITED_RECIPE,
        "order": (
            "Interleave English and French pairs in accepted order, inserting one Turkish "
            "example evenly every three EN/FR pairs (15,000 EN + 15,000 FR + 5,000 TR = 35,000)."
        ),
        "target_field": "cited",
        "sources": {
            "en": bilingual["sources"]["en"],
            "fr": bilingual["sources"]["fr"],
            "tr": {
                "replies": tr_rel_replies,
                "replies_sha256": file_hash(tr_replies_path),
                "ids": tr_rel_ids,
                "ids_sha256": file_hash(tr_ids_path),
                "count": tr_count,
                "dataset": "Turkish WildChat-1M, DeepSeek charter SFT v10 cited responses",
            },
        },
        "dialogues_sha256": "",
        "model": model,
        "model_revision": model_revision,
        "tokenizer_sha256": bilingual["tokenizer_sha256"],
        "chat_template_revision": bilingual["chat_template_revision"],
        "chat_template_sha256": file_hash(chat_template_path),
        "sequence_length": sequence_length,
        "assistant_targets": 0,
        "assistant_targets_by_language": {},
    }
    if manifest["chat_template_sha256"] != bilingual["chat_template_sha256"]:
        raise ValueError("Chat template SHA-256 differs from pinned bilingual manifest")

    # Temporarily write with dummy dialogues_sha256? Wait: cited_dialogues checks digest at end,
    # so compute digest + rows cleanly without triggering mismatch before final write.
    temp_manifest = dict(manifest)
    # Build ordered rows via the exact same logic in spp_mvp.sft after computing digest
    from spp_mvp.training import read_jsonl

    def load_lang(lang):
        src = manifest["sources"][lang]
        rpath = (output_path.parent / src["replies"]).resolve()
        ipath = (output_path.parent / src["ids"]).resolve()
        ordered = ipath.read_text(encoding="utf-8").splitlines()
        rows_out = []
        for expected, row in zip(ordered, read_jsonl(rpath), strict=True):
            if not expected or row["id"] != expected or row["language"] != lang:
                raise ValueError(f"{lang}: id/row mismatch")
            rows_out.append(
                {
                    "id": expected,
                    "language": lang,
                    "kind": "instruction",
                    "messages": [
                        {"role": "user", "content": row["user"]},
                        {"role": "assistant", "content": row["cited"]},
                    ],
                }
            )
        return rows_out

    en_rows = load_lang("en")
    fr_rows = load_lang("fr")
    tr_rows = load_lang("tr")
    ordered_rows = []
    n_pairs = len(en_rows)
    tr_idx = 0
    for i in range(n_pairs):
        ordered_rows.append(en_rows[i])
        ordered_rows.append(fr_rows[i])
        target_tr = (i + 1) * len(tr_rows) // n_pairs
        while tr_idx < target_tr:
            ordered_rows.append(tr_rows[tr_idx])
            tr_idx += 1
    while tr_idx < len(tr_rows):
        ordered_rows.append(tr_rows[tr_idx])
        tr_idx += 1

    dialogues_sha256, _ = sha256_lines_digest(ordered_rows)
    manifest["dialogues_sha256"] = dialogues_sha256

    tokenizer = load_tokenizer(model, model_revision)
    tokenizer.chat_template = chat_template_path.read_text(encoding="utf-8")
    targets_by_lang = {"en": 0, "fr": 0, "tr": 0}
    total_targets = 0
    for row in ordered_rows:
        enc = encode_dialogue(row, tokenizer, sequence_length)
        n_tok = sum(1 for lbl in enc["labels"] if lbl != IGNORE_INDEX)
        targets_by_lang[row["language"]] += n_tok
        total_targets += n_tok
    manifest["assistant_targets"] = total_targets
    manifest["assistant_targets_by_language"] = targets_by_lang

    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Verify through spp_mvp.sft.cited_dialogues itself!
    verified = list(cited_dialogues(output_path, manifest))
    assert len(verified) == len(ordered_rows) == 35000, len(verified)
    return manifest


def os_relpath(target: Path, start: Path) -> str:
    import os

    return os.path.relpath(target.resolve(), start.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bilingual-manifest",
        type=Path,
        default=Path("datasets/terra-100k/wildchat/sft-cited-30k.json"),
    )
    parser.add_argument(
        "--tr-replies",
        type=Path,
        default=Path("runs/aiaas-deepseek/wildchat-tr-5k/responses.tr.jsonl"),
    )
    parser.add_argument(
        "--tr-ids",
        type=Path,
        default=Path("runs/aiaas-deepseek/wildchat-tr-5k/reply-ids.tr.txt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json"),
    )
    parser.add_argument("--chat-template", type=Path, default=None)
    args = parser.parse_args()
    chat_template = args.chat_template or default_chat_template()
    manifest = build_manifest(
        bilingual_manifest_path=args.bilingual_manifest,
        tr_replies_path=args.tr_replies,
        tr_ids_path=args.tr_ids,
        output_path=args.output,
        chat_template_path=chat_template,
    )
    print(
        f"Wrote {args.output}: dialogues_sha256={manifest['dialogues_sha256']}, "
        f"assistant_targets={manifest['assistant_targets']} ({manifest['assistant_targets_by_language']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
