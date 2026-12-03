import json
from contextlib import nullcontext
from types import SimpleNamespace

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
