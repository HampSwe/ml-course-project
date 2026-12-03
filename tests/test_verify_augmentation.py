import json
import shutil
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from spp_mvp import data, verify_augmentation as verification
from spp_mvp.training import ASSISTANT_END, ASSISTANT_START, BASE_MODEL, BASE_REVISION


def completed_articles(
    folder, monkeypatch, *, changed_text=False, bad_boundary=False, reserved=False
):
    vocab = {f"word{i}": i for i in range(67)}
    vocab.update({ASSISTANT_START: 67, ASSISTANT_END: 68, "[UNK]": 69})
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens([ASSISTANT_START, ASSISTANT_END])
    token_path = folder / "tokenizer.json"
    tokenizer.save(str(token_path))
    monkeypatch.setattr(
        verification, "pinned_tokenizer_file", lambda *args: (token_path, BASE_REVISION)
    )
    frozen = [
        {
            "doc_id": f"{lang}-{i}",
            "language": lang,
            "split": "train",
            "quality_score": None,
            "text": f"word1 word2 word{i + 3}",
            "token_length": 3,
            "boundary": [5, 2 if bad_boundary else 1],
        }
        for lang in ("en", "fr")
        for i in range(10)
    ]
    data.write_rows(folder / "candidates.jsonl", frozen)
    pins = {
        "tokenizer": BASE_MODEL,
        "tokenizer_pin": BASE_REVISION,
        "tokenizer_sha256": data.digest(token_path),
        "candidates_sha256": data.digest(folder / "candidates.jsonl"),
    }
    data.write_rows(folder / "candidates.metadata.json", [pins])
    corpus = []
    for r in frozen:
        row = dict(r)
        selected = row["doc_id"].endswith("-0")
        boundary = row.pop("boundary")
        row.update(
            annotated=selected,
            reflection_position=boundary[0] if selected else None,
            reflection_token_index=boundary[1] if selected else None,
        )
        corpus.append(row)
    if changed_text:
        corpus[0]["text"] = "word1 word2 word4"
    data.write_rows(folder / "corpus.jsonl", corpus)
    corpus_hash = data.digest(folder / "corpus.jsonl")
    data.write_rows(
        folder / "corpus.metadata.json", [{**pins, "corpus_sha256": corpus_hash}]
    )
    charters = folder / "constitutions"
    charters.mkdir()
    shutil.copy(data.SPP_DATA / data.CONSTITUTION, charters / "en.md")
    shutil.copy(
        Path(verification.__file__).resolve().parents[1] / "constitutions/llm.fr.md",
        charters / "llm.md",
    )
    refs = folder / "reflections/bilingual.jsonl"
    data.write_rows(
        refs,
        [
            {
                "doc_id": f"{lang}-0",
                "reflection_1p": ASSISTANT_START if reserved else "word1 word2 word3",
            }
            for lang in ("en", "fr")
        ],
    )
    data.write_rows(
        refs.with_suffix(".metadata.json"),
        [
            {
                "model": "gpt-6.1-terra",
                "backend": "codex",
                "reasoning_effort": "medium",
                "corpus_sha256": corpus_hash,
                "output_sha256": data.digest(refs),
                "constitution_sha256_by_language": {
                    "en": data.digest(charters / "en.md"),
                    "fr": data.digest(charters / "llm.md"),
                },
            }
        ],
    )


@pytest.mark.parametrize(
    "options,failure",
    [
        ({}, None),
        ({"changed_text": True}, "frozen source"),
        ({"bad_boundary": True}, "pinned tokenizer"),
        ({"reserved": True}, "reserved training tokens"),
    ],
)
def test_verifies_frozen_source_and_training_tokens(
    tmp_path, monkeypatch, options, failure
):
    completed_articles(tmp_path, monkeypatch, **options)
    if failure:
        with pytest.raises(ValueError, match=failure):
            verification.verify_articles(tmp_path, 10)
    else:
        report = verification.verify_articles(
            tmp_path, 10, sequence_length=16, reflection_budget=3
        )
        assert report["reflections"] == 2 and report["articles"] == 20
        assert report["reflections_clipped_by_budget"] == {"en": 1, "fr": 1}
        audit = tmp_path / "reflections/bilingual.substitutions.jsonl"
        data.write_rows(
            audit, [{"refused_id": "en-0", "replacement_id": "fr-0", "language": "en"}]
        )
        metadata = tmp_path / "corpus.metadata.json"
        manifest = json.loads(metadata.read_text())
        data.write_rows(
            metadata,
            [
                {
                    **manifest,
                    "substitutions_count": 1,
                    "substitutions_sha256": data.digest(audit),
                }
            ],
        )
        with pytest.raises(ValueError, match="substitution history"):
            verification.verify_articles(tmp_path, 10)
