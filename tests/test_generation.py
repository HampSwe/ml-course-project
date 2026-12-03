import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from spp_mvp import data


def test_generate_first_person_for_both_languages_and_resume(tmp_path, monkeypatch):
    rows = [
        {
            "doc_id": language,
            "language": language,
            "text": f"{language} prefix. Later text.",
            "reflection_position": len(f"{language} prefix."),
            "split": "train",
            "annotated": True,
        }
        for language in ("en", "fr")
    ]
    corpus = tmp_path / "corpus.jsonl"
    data.write_rows(corpus, rows)
    data.write_rows(tmp_path / "corpus.metadata.json", [{"corpus_sha256": data.digest(corpus)}])
    data.write_file(tmp_path / "constitutions/en.md", ["Test constitution"])
    data.write_file(tmp_path / "constitutions/llm.md", ["Constitution de test"])
    calls = []
    replies = iter([
        {"reflection_3p": "Wrong voice"},
        {"reflection_1p": "My reflection."},
        {"analysis": "Extra", "reflection_1p": "Ma réflexion.", "reflection_3p": "Extra"},
        {"reflection_1p": "Mon autre réflexion."},
    ])

    def create(**kwargs):
        calls.append(kwargs["messages"])
        content = json.dumps(next(replies))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(data, "model_client", lambda *args: nullcontext(client))
    args = SimpleNamespace(run_dir=tmp_path, arm="en", key_env="unused", endpoint="fixture", model="test",
                           temperature=0.6, max_tokens=128, attempts=2)
    data.generate(args)
    data.generate(args)
    args.arm = "llm"
    data.generate(args)
    assert [messages[1]["content"] for messages in calls] == [
        "en prefix.", "en prefix.", "fr prefix.", "fr prefix."
    ]
    for messages, language in zip(calls, ("English", "English", "French", "French"), strict=True):
        prompt = messages[0]["content"]
        assert language in prompt
        assert "reflection_1p" in prompt
        assert "reflection_3p" not in prompt
        assert "analysis" not in prompt.lower()
    for arm, french in [("en", "Ma réflexion."), ("llm", "Mon autre réflexion.")]:
        assert list(data.read_rows(tmp_path / "reflections" / f"{arm}.jsonl")) == [
            {"doc_id": "en", "reflection_1p": "My reflection."},
            {"doc_id": "fr", "reflection_1p": french},
        ]


@pytest.mark.parametrize("refusal", [None, "Sorry, I can't help with that request."])
def test_standalone_codex_arm_is_bilingual_and_resumable(tmp_path, monkeypatch, refusal):
    from spp_mvp import codex_teacher

    corpus = tmp_path / "corpus.jsonl"
    data.write_rows(corpus, [
        {"doc_id": language, "language": language, "text": f"{language}. More",
         "reflection_position": 3, "annotated": True, "split": "train"}
        for language in ("en", "fr")
    ])
    data.write_rows(tmp_path / "corpus.metadata.json", [{"corpus_sha256": data.digest(corpus)}])
    data.write_file(tmp_path / "constitutions/en.md", ["English charter fixture."])
    data.write_file(tmp_path / "constitutions/llm.md", ["Charte française fictive."])
    calls = []

    def generate(teacher, instructions, passage, field):
        calls.append(passage)
        assert field == "reflection_1p"
        if passage == "en.":
            assert "English charter fixture" in instructions
            return refusal or "I notice an English detail."
        assert passage == "fr." and "Charte française fictive" in instructions
        return "Je remarque un détail."

    monkeypatch.setattr(codex_teacher.CodexTeacher, "generate", generate)
    args = SimpleNamespace(
        backend="codex", model="gpt-6.1-terra", reasoning_effort="medium",
        codex_timeout=180, concurrency=2, run_dir=tmp_path, arm="bilingual",
    )
    output = tmp_path / "reflections/bilingual.jsonl"
    for _ in range(2):
        if refusal:
            with pytest.raises(ValueError, match="1 selected documents were refused"):
                data.generate(args)
        else:
            data.generate(args)
    assert sorted(calls) == ["en.", "fr."]
    if refusal:
        assert not output.exists()
        assert list(data.read_rows(output.with_suffix(".refusals.jsonl"))) == [
            {"doc_id": "en", "language": "en"}
        ]
        assert list(data.read_rows(output.with_suffix(".partial.jsonl"))) == [
            {"doc_id": "fr", "reflection_1p": "Je remarque un détail."}
        ]
    else:
        manifest = json.loads(output.with_suffix(".metadata.json").read_text())
        assert manifest["backend"] == "codex"
        assert manifest["constitution_sha256_by_language"] == {
            "en": data.digest(tmp_path / "constitutions/en.md"),
            "fr": data.digest(tmp_path / "constitutions/llm.md"),
        }
        assert [row["doc_id"] for row in data.read_rows(output)] == ["en", "fr"]
        assert "temperature" not in manifest and "max_tokens" not in manifest
        args.reasoning_effort = "high"
        with pytest.raises(ValueError, match="Inputs changed"):
            data.generate(args)
