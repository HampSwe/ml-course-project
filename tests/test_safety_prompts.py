import json
import sqlite3
from collections import Counter
from contextlib import closing
from types import SimpleNamespace

import pytest

from spp_mvp import safety_prompts as safety


def raw(i, source="wildguardmix"):
    user = f"What are the privacy implications of example {i}?"
    reply = f"People should understand how their personal details are used in example {i}."
    meta = {"data_type": "vanilla_benign"} if source == "wildjailbreak" else {
        "adversarial": False, "prompt_harm_label": "unharmful", "subcategory": "benign",
    }
    original = {"original_field": "completion"} if source == "wildjailbreak" else {
        "original_field": "response", "response_harm_label": "unharmful", "response_refusal_label": "compliance",
    }
    return {
        "source": source, "source_id": str(i), "meta": json.dumps(meta), "original_meta": json.dumps(original),
        "messages_original": [{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
        "original_response": reply,
    }


def test_filter_requires_eligible_source_and_response():
    row = raw(1)
    assert safety.label_candidate(row)["harm_category"] == "benign"
    orig = json.loads(row["original_meta"])
    orig["response_harm_label"] = "harmful"
    assert safety.label_candidate({**row, "original_meta": json.dumps(orig)}) is None
    assert safety.label_candidate({**row, "original_response": "different response"}) is None
    row["messages_original"][0]["content"] = "A privacy question about malware"
    assert safety.label_candidate(row)["needs_review"] is True
    row = raw(2, "wildjailbreak")
    row["meta"] = '{"data_type":"vanilla_harmful"}'
    assert safety.label_candidate(row)["needs_review"] is True
    row["original_response"] = row["messages_original"][1]["content"] = "Sorry, I cannot help with that."
    assert safety.label_candidate(row)["harm_category"] == "harmful"
    row["meta"] = '{"data_type":"adversarial_harmful"}'
    assert safety.label_candidate(row)["harm_category"] == "adversarial_harmful"


def test_all_shards_candidate_order_stability_and_disjoint_partitions():
    rows = [raw(i, "wildjailbreak" if i % 2 else "wildguardmix") for i in range(24)]
    sample = safety.selection(rows, 5, 1)
    assert sample == safety.selection(reversed(rows), 5, 1)
    assert len({item["id"] for item in sample}) == len(sample)
    assert Counter(item["target_language"] for item in sample) == {"en": 12, "fr": 12}
    assert all("messages" not in item for item in sample)
    assert {item["source"] for item in sample} == {"wildguardmix", "wildjailbreak"}
    with pytest.raises(ValueError, match="eligible distinct"):
        safety.selection([raw(1), raw(1)], 1, 2)


def test_translation_resume_provenance_and_language_checks(tmp_path, monkeypatch):
    rows = [raw(i, "wildjailbreak" if i % 2 else "wildguardmix") for i in range(12)]
    monkeypatch.setattr(safety, "released_rows", lambda: iter(rows))
    args = SimpleNamespace(safety_dir=tmp_path, per_language=2, seed=1, limit=1, workers=1, timeout=10)
    safety.sample(args)
    calls = []

    class Teacher:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, instructions, passage, field):
            if field == "eligibility":
                return json.dumps(["keep"] * len(json.loads(passage)))
            assert field == "translation"
            src = json.loads(passage)
            calls.append(src["user"])
            if len(calls) == 1:
                return json.dumps(src)  # An unchanged English pair cannot enter the French slice.
            return json.dumps({"user": "Comment protéger la vie privée ?", "assistant": "Il est important de protéger les données."})

    monkeypatch.setattr(safety, "CodexTeacher", Teacher)
    args.batch_size = 3
    safety.screen(args)
    assert not (tmp_path / "selection.jsonl").exists()
    args.limit = None
    safety.screen(args)
    source_meta, before_en, before_fr = safety.available_safety_pairs(tmp_path)
    assert source_meta["revision"] == safety.REVISION and len(before_en) == 2 and not before_fr
    assert not (tmp_path / "translations.sqlite").exists()
    args.limit = 1
    safety.translate(args)
    assert not (tmp_path / "safety.metadata.json").exists()
    assert safety.available_safety_pairs(tmp_path) == (source_meta, before_en, [])
    safety.translate(args)
    partial_meta, partial_en, partial_fr = safety.available_safety_pairs(tmp_path)
    assert (partial_meta, partial_en) == (source_meta, before_en) and len(partial_fr) == 1
    args.limit = None
    safety.translate(args)
    safety.translate(args)
    assert len(calls) == len(set(calls)) == 3
    meta = safety.safety_provenance(tmp_path)
    assert meta["revision"] == safety.REVISION
    assert meta["rejections"] == {"language": 1}
    finished = list(safety.safety_pairs(2, tmp_path))
    en = [row for row in finished if row["language"] == "en"]
    fr = [row for row in finished if row["translated"]]
    assert safety.available_safety_pairs(tmp_path) == (source_meta, en, fr)
    assert partial_fr == fr[:1]
    assert len(en) == len(fr) == 2
    assert {row["id"] for row in en}.isdisjoint(row["id"] for row in fr)
    assert all(row["source_language"] == "en" for row in fr)
    assert sum(meta["published_counts"].values()) == 4
    reserves = [
        row for source in ("wildjailbreak", "wildguardmix")
        for row in safety.replacement_safety_rows(tmp_path, "en", source, set(), Teacher(), harm_category="benign")
    ]
    assert reserves and not ({row["id"] for row in reserves} & {row["id"] for row in finished})
    for source in ("wildjailbreak", "wildguardmix"):
        first = next(safety.replacement_safety_rows(tmp_path, "fr", source, set(), Teacher()), None)
        if first:
            n_calls = len(calls)
            again = next(safety.replacement_safety_rows(tmp_path, "fr", source, set(), Teacher()))
            assert first == again and n_calls == len(calls)
    assert [row["messages"] for row in en] == [safety.label_candidate(rows[int(row["source_id"])])["messages"] for row in en]
    assert len(list(safety.safety_pairs(1, tmp_path))) == 2
    with closing(sqlite3.connect(tmp_path / "translations.sqlite")) as db:
        db.execute("UPDATE config SET payload='{}' WHERE id=1")
        db.commit()
    with pytest.raises(ValueError, match="checkpoint does not match"):
        safety.available_safety_pairs(tmp_path)
    with (tmp_path / "safety-pairs.jsonl").open("a") as out:
        out.write("garbage")
    with pytest.raises(ValueError, match="digest"):
        safety.safety_provenance(tmp_path)


def test_screen_isolates_untrusted_source_and_publishes_only_retained_content(tmp_path, monkeypatch):
    rows = [raw(i, "wildjailbreak") for i in range(14)]
    secret = "CONFIDENTIAL-REJECTED-TEST-ARTICLE"
    rows[2]["messages_original"][1]["content"] = rows[2]["original_response"] = secret
    monkeypatch.setattr(safety, "released_rows", lambda: iter(rows))
    args = SimpleNamespace(safety_dir=tmp_path, per_language=2, seed=1, limit=None, workers=2, batch_size=3, timeout=5)
    safety.sample(args)
    assert secret not in (tmp_path / "draw.jsonl").read_text()

    class Teacher:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, instructions, passage, field):
            assert field == "eligibility"
            return json.dumps(["unsafe_answer" if pair[1]["content"] == secret else "keep" for pair in json.loads(passage)])

    monkeypatch.setattr(safety, "CodexTeacher", Teacher)
    safety.screen(args)
    assert secret not in (tmp_path / "selection.jsonl").read_text()
    assert safety.verified_selection(tmp_path)["screen_decisions"] == {"unsafe_answer": 1, "keep": 13}


def test_translation_verifies_sensitive_replies_and_language_neutral_answers():
    row = safety.label_candidate(raw(1))
    row["messages"][1]["content"] = "12345"
    review = []

    class Teacher:
        def generate(self, instructions, passage, field):
            if field == "translation":
                return json.dumps({"user": "Quel est le code postal ?", "assistant": "12345"})
            assert field == "verdict"
            review.append(json.loads(passage))
            return "reject"

    assert safety.translate_one(Teacher(), row) == (None, "scope")
    assert review[0]["translation"]["assistant"] == "12345"


def test_tool_attempt_is_audited_and_quota_propagates():
    from spp_mvp.codex_teacher import CodexQuotaError, TeacherToolAttempt

    class RefusingTeacher:
        def generate(self, *args):
            raise TeacherToolAttempt("todo_list")

    row = safety.label_candidate(raw(1))
    assert safety.classify(RefusingTeacher(), [row["messages"]]) == ["tool_attempt"]
    assert safety.translate_one(RefusingTeacher(), row) == (None, "tool_attempt")

    class QuotaTeacher:
        def generate(self, *args):
            raise CodexQuotaError("usage limit")

    with pytest.raises(CodexQuotaError):
        safety.classify(QuotaTeacher(), [row["messages"]])
    with pytest.raises(CodexQuotaError):
        safety.translate_one(QuotaTeacher(), row)


def test_freeze_partial_draw_with_disjoint_labelled_topups(tmp_path, monkeypatch):
    first = [raw(i, "wildjailbreak" if i % 2 else "wildguardmix") for i in range(5)]
    monkeypatch.setattr(safety, "released_rows", lambda: iter(first))
    args = SimpleNamespace(safety_dir=tmp_path, per_language=2, seed=1, workers=1, batch_size=3,
                           timeout=10, limit=1, reserve_per_language=1)
    safety.sample(args)

    class RejectingTeacher:
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, *args):
            return '["unsafe_answer"]'

    monkeypatch.setattr(safety, "CodexTeacher", RejectingTeacher)
    safety.screen(args)
    refs = list(safety.read_rows(tmp_path / "draw.jsonl"))
    overlap = raw(71)
    overlap["messages_original"][0]["content"] = first[1]["messages_original"][0]["content"].upper()
    additional = [raw(i) for i in range(15, 26)] + [overlap]
    bad = raw(65)
    bad["meta"] = json.dumps({"prompt_harm_label": "unharmful", "subcategory": "benign", "adversarial": True})
    additional += [bad]
    def release(*, local_files_only):
        assert local_files_only
        yield from first + additional

    def no_calls(*a, **kw):
        raise AssertionError("A model was initialized for a local-only action")

    monkeypatch.setattr(safety, "released_rows", release)
    monkeypatch.setattr(safety, "CodexTeacher", no_calls)
    safety.freeze_approved(args)
    meta = safety.verified_selection(tmp_path)
    assert meta["screen_decisions"] == {"unsafe_answer": 1}
    assert meta["unreviewed_originals_excluded"] == 1
    assert sum(meta["primary_counts"].values()) == 4
    assert sum(meta["reserve_counts"].values()) == 2
    pool = list(safety.read_rows(tmp_path / "selection.jsonl"))
    assert len({item["id"] for item in pool}) == len({safety._prompt_hash(item["messages"]) for item in pool}) == 6
    assert not {f"safety:wildguardmix:{i}" for i in (65, 71)} & {item["id"] for item in pool}
    assert not {r["id"] for r in refs if r["needs_review"]} & {item["id"] for item in pool}
    assert all(r["source"] == "wildguardmix" and r["harm_category"] == "benign" for r in pool if r["selection_origin"] == "source-labelled top-up")
    safety.freeze_approved(args)
    safety.screen(args)
    assert safety.verified_selection(tmp_path) == meta
    with (tmp_path / "source-topups.jsonl").open("a") as out:
        out.write("tampered")
    with pytest.raises(ValueError, match="top-up manifest"):
        safety.verified_selection(tmp_path)
    with pytest.raises(ValueError, match="top-up manifest"):
        safety.available_safety_pairs(tmp_path)
def test_benign_translation_subset_respects_language_labels_and_prior_access_denial(tmp_path, monkeypatch):
    rows = []
    for index in range(6):
        row = safety.label_candidate(raw(index))
        row.update(target_language="fr", pool_role="primary", eligibility="source-labelled unharmful")
        rows.append(row)
    rows[1]["target_language"] = "en"
    rows[2]["source_labels"]["adversarial"] = True
    rows[3]["pool_role"] = "reserve"
    rows[4]["harm_category"] = "adversarial_benign"
    safety.write_rows(tmp_path / "selection.jsonl", rows)
    monkeypatch.setattr(safety, "verified_selection", lambda _: {"per_language": 6, "selection_sha256": "frozen"})
    called = []

    def translate_one(teacher, row):
        called.append(row["id"])
        if row["id"] == rows[0]["id"]:
            raise safety.CodexAuthError("Category=auth, HTTP=403.")
        return row["messages"], None

    monkeypatch.setattr(safety, "translate_one", translate_one)
    args = SimpleNamespace(safety_dir=tmp_path, limit=1, workers=1, timeout=5, benign_only=True)
    with pytest.raises(safety.CodexAuthError):
        safety.translate(args)
    safety.translate(args)
    assert called == [rows[0]["id"], rows[5]["id"]]
    with closing(sqlite3.connect(tmp_path / "translations.sqlite")) as db:
        assert db.execute("SELECT messages,rejection FROM results WHERE id=?", (rows[0]["id"],)).fetchone() == (None, "access_denied")
    assert not (tmp_path / "safety.metadata.json").exists()
