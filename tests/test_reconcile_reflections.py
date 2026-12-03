import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from spp_mvp import codex_teacher, data
from spp_mvp.reconcile_reflections import (
    reconcile,
    source_identity,
    substitutions,
    verified_cache,
)


@pytest.mark.parametrize("shared_with", ["denied", "accepted"])
def test_a_different_document_with_an_already_used_prefix_is_ineligible(
    tmp_path, shared_with
):
    candidates = tmp_path / "candidates.jsonl"
    data.write_rows(
        candidates,
        [
            {
                "doc_id": key,
                "language": "fr",
                "split": "train",
                "boundary": [3, 1],
                "text": body,
                "token_length": 7,
                "quality_score": None,
            }
            for key, body in [
                ("denied", "Une première fin."),
                ("accepted", "Ces documents."),
                (
                    "other",
                    ("Une" if shared_with == "denied" else "Ces") + " autres pages.",
                ),
            ]
        ],
    )
    docs = {
        row["doc_id"]: {
            "language": "fr",
            "split": "train",
            "annotated": row["doc_id"] != "other",
            "safety_score": None,
            "identity": source_identity(row),
            "insertion": row["boundary"],
        }
        for row in data.read_rows(candidates)
    }
    with pytest.raises(ValueError, match="Insufficient distinct fr"):
        substitutions(candidates, docs, {"denied"}, set(), 42)


def test_refusal_replacements_preserve_schedule_and_resume_across_rounds(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    candidates = [
        {
            "doc_id": f"{lang}-{i}",
            "language": lang,
            "split": "train",
            "boundary": [len(f"{lang}-{i}"), 1],
            "text": f"{lang}-{i}.",
            "token_length": 10 + i,
            "quality_score": 0.3,
        }
        for lang in ("en", "fr")
        for i in range(10)
    ]
    data.write_rows(source / "candidates.jsonl", candidates)
    data.write_rows(
        source / "candidates.metadata.json",
        [
            {
                "candidates_sha256": data.digest(source / "candidates.jsonl"),
                "seed": 42,
            }
        ],
    )
    data.prepare(SimpleNamespace(run_dir=source, safety_scores=None))
    for name in ("en", "llm"):
        data.write_file(source / f"constitutions/{name}.md", [name])
    selected = {
        d["language"]: d["doc_id"]
        for d in data.read_rows(source / "corpus.jsonl")
        if d["annotated"]
    }
    calls, reject = [], {selected["fr"]}

    def annotate(_, instructions, passage, field):
        calls.append(passage)
        if passage in reject:
            raise codex_teacher.TeacherRefusal("Test refusal")
        return f"I notice {passage}"

    monkeypatch.setattr(codex_teacher.CodexTeacher, "generate", annotate)

    def generate(directory):
        data.generate(
            SimpleNamespace(
                backend="codex",
                model="gpt-6.1-terra",
                arm="bilingual",
                reasoning_effort="medium",
                run_dir=directory,
                codex_timeout=60,
                concurrency=1,
            )
        )

    with pytest.raises(ValueError, match="refused"):
        generate(source)
    original = list(data.read_rows(source / "corpus.jsonl"))
    first, second = tmp_path / "first", tmp_path / "second"
    assert reconcile(source, first) == 1
    repeat = tmp_path / "same-source"
    assert reconcile(source, repeat) == 1
    assert data.digest(repeat / "corpus.jsonl") == data.digest(first / "corpus.jsonl")
    audit = "reflections/bilingual.substitutions.jsonl"
    first_replacement = list(data.read_rows(first / audit))[0]["replacement_id"]
    reject.add(first_replacement)
    with pytest.raises(ValueError, match="refused"):
        generate(first)
    assert reconcile(first, second) == 1
    generate(second)
    revised = list(data.read_rows(second / "corpus.jsonl"))
    assert [(r["annotated"], r["language"]) for r in original] == [
        (r["annotated"], r["language"]) for r in revised
    ]
    assert {(r["doc_id"], r["text"]) for r in original} == {
        (r["doc_id"], r["text"]) for r in revised
    }
    assert len(calls) == len(set(calls)) == 4
    accepted = list(data.read_rows(second / "reflections/bilingual.jsonl"))
    assert {r["doc_id"] for r in accepted} == {
        r["doc_id"] for r in revised if r["annotated"]
    }
    assert all(r["doc_id"] not in reject for r in accepted)
    assert (
        list(data.read_rows(second / audit))[0]
        == list(data.read_rows(first / audit))[0]
    )
    metadata = json.loads((second / "corpus.metadata.json").read_text())
    assert metadata["substitutions_sha256"] == data.digest(second / audit)
    assert metadata["substitutions_count"] == 2
    assert metadata["annotation_summary"]["fr"]["annotated_source_tokens"] == sum(
        row["token_length"]
        for row in revised
        if row["language"] == "fr" and row["annotated"]
    )
    assert not (source / "reflections/bilingual.jsonl").exists()
    generate(second)
    assert len(calls) == 4


def test_unfinished_pass_cannot_swap_pending_sources():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE settings(payload TEXT)")
        db.execute(
            "INSERT INTO settings VALUES (?)",
            (
                json.dumps(
                    {
                        "backend": "codex",
                        "corpus_sha256": "x",
                        "constitution_sha256_by_language": {
                            "en": "first",
                            "fr": "second",
                        },
                    }
                ),
            ),
        )
        db.execute("CREATE TABLE reflections(doc_id TEXT,payload TEXT)")
        db.execute("CREATE TABLE refusals(doc_id TEXT)")
        db.execute("INSERT INTO refusals VALUES ('declined')")
        selected = {"pending", "declined"}
        with pytest.raises(ValueError, match="Finish the source generation pass"):
            verified_cache(db, "x", selected)
        db.execute(
            "INSERT INTO reflections VALUES ('pending',?)",
            (json.dumps({"doc_id": "pending", "reflection_1p": "Complete"}),),
        )
        assert verified_cache(db, "x", selected)[1] == {"declined"}
