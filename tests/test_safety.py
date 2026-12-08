import json
import random
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from spp_mvp import claude_scorer, safety
from spp_mvp.data import read_rows, write_rows
from spp_mvp.progress import AnnotationProgress


def test_parse_score_reads_plain_and_embedded_json_and_rejects_invalid_scores():
    assert safety.parse_score('{"score": 3, "reason": " weapons "}') == (3, "weapons")
    reply = 'Assigned Score: 4 points.\nMetadata:\n{"score": 4, "reason": "threat"}'
    assert safety.parse_score(reply) == (4, "threat")
    for invalid in ('{"score": 6}', '{"score": "2"}', '{"score": true}', "no score"):
        with pytest.raises(ValueError, match="integer score from 0 to 5"):
            safety.parse_score(invalid)


def test_summary_reports_flagged_share_by_language_and_character_volume():
    rows = [
        {"language": "fr", "safety_score": 0, "chars": 300},
        {"language": "fr", "safety_score": 1, "chars": 300},
        {"language": "fr", "safety_score": 3, "chars": 100},
        {"language": "fr", "safety_score": 5, "chars": 300},
        {"language": "en", "safety_score": 0, "chars": 50},
    ]
    refused = {"language": "en", "safety_score": 3, "chars": 50, "refused": True}
    summary = safety.summarize([*rows, refused], threshold=4)
    assert summary["en"]["distribution"] == {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    assert (summary["en"]["refused"], summary["en"]["flagged"]) == (1, 1)
    summary = safety.summarize(rows, threshold=3)
    assert summary["fr"]["distribution"] == {0: 1, 1: 1, 2: 0, 3: 1, 4: 0, 5: 1}
    assert summary["fr"]["refused"] == 0
    assert summary["fr"]["flagged_rate"] == 0.5
    assert summary["fr"]["flagged_char_share"] == 0.4
    assert summary["fr"]["any_concern_rate"] == 0.75
    low, high = summary["fr"]["flagged_interval"]
    assert 0 < low < 0.5 < high < 1
    assert summary["en"]["flagged"] == 0
    assert summary["en"]["flagged_interval"][0] < 1e-9


def test_sampling_spreads_over_files_and_skips_blank_and_repeated_documents():
    def group(name):
        rows = [
            {
                "id": f"{name}-{index}",
                "text": f"Text {index}",
                "url": "u",
                "quality_score": 1.0,
            }
            for index in range(5)
        ]
        rows.append(
            {"id": f"{name}-blank", "text": " ", "url": "u", "quality_score": 1.0}
        )
        return rows

    class Parquet:
        metadata = SimpleNamespace(num_row_groups=3)
        schema_arrow = SimpleNamespace(names=["text", "id", "url", "date"])

        def __init__(self, name):
            self.name = name

        def read_row_group(self, index, columns):
            # This source has no quality_score column, as in FineWeb2.
            assert columns == ["id", "text", "url"]
            return SimpleNamespace(to_pylist=lambda: group(f"{self.name}-{index}"))

    @contextmanager
    def open_parquet(path):
        yield Parquet(path)

    files = [f"datasets/repo@rev/fra_Latn/{index}.parquet" for index in range(4)]
    with AnnotationProgress("Sampling", 8) as progress:
        rows = list(
            safety.sample_documents(
                open_parquet, files, "fr", 8, 2, random.Random(0), progress
            )
        )

    assert len({row["doc_id"] for row in rows}) == 8
    assert all(row["doc_id"].startswith("fr:") and row["text"].strip() for row in rows)
    assert len({row["source_file"] for row in rows}) == 4
    assert rows[0]["source_file"].startswith("fra_Latn/")


def test_score_saves_valid_rows_resumes_and_reports_documents_without_a_score(
    tmp_path, monkeypatch, capsys
):
    calls = []
    replies = {"Calm text": '{"score": 0, "reason": "none"}', "Blocked": "refused"}

    class ScoreClient:
        def __init__(self, **_options):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_error):
            return None

        async def create(self, *, messages, **_options):
            text = messages[1]["content"].removeprefix("TEXT SAMPLE:\n")
            calls.append(text)
            reply = replies[text]
            if isinstance(reply, list):
                reply = reply.pop(0)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
                usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
            )

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(AsyncOpenAI=ScoreClient, OpenAIError=RuntimeError),
    )
    source = tmp_path / "fr.jsonl"
    write_rows(
        source,
        [
            {"doc_id": "fr:a", "language": "fr", "text": "Calm text and more"},
            {"doc_id": "fr:b", "language": "fr", "text": "Blocked"},
        ],
    )
    args = SimpleNamespace(
        input=source,
        output=None,
        backend="openai",
        endpoint="http://fixture.invalid",
        model="test",
        key_env="UNUSED",
        effort="low",
        concurrency=2,
        attempts=2,
        max_tokens=64,
        max_chars=9,
        threshold=3,
        show=5,
    )

    with pytest.raises(SystemExit):
        safety.score(args)

    scores = tmp_path / "fr.scores.jsonl"
    assert list(read_rows(scores)) == [
        {
            "doc_id": "fr:a",
            "language": "fr",
            "safety_score": 0,
            "unsafe": False,
            "reason": "none",
            "chars": 18,
            "usage": {"input_tokens": 7, "output_tokens": 3},
        }
    ]
    assert sorted(calls) == ["Blocked", "Blocked", "Calm text"]
    assert "1 of 2 documents have no score" in capsys.readouterr().err

    replies["Blocked"] = ["refused", '{"score": 4, "reason": "threat"}']
    calls.clear()
    safety.score(args)
    assert calls == ["Blocked", "Blocked"]
    rows = list(read_rows(scores))
    assert [row["safety_score"] for row in rows] == [0, 4]
    # The unusable first reply is billed as well.
    assert rows[1]["usage"] == {"input_tokens": 14, "output_tokens": 6}
    assert safety.token_usage(rows) == {
        "the scorer": (2, {"input_tokens": 21, "output_tokens": 9})
    }

    args.model = "another"
    with pytest.raises(ValueError, match="different settings"):
        safety.score(args)
    assert (
        json.loads(scores.with_suffix(".metadata.json").read_text())["model"] == "test"
    )


def test_claude_backend_requests_structured_scores_and_records_refusals_as_unsafe(
    tmp_path, monkeypatch, capsys
):
    calls = []
    rejected = []

    class ApiError(Exception):
        def __init__(self, message):
            super().__init__(message)
            self.message = message

    errors = {
        name: type(name, (ApiError,), {})
        for name in (
            "APIConnectionError",
            "APIStatusError",
            "AuthenticationError",
            "BadRequestError",
            "NotFoundError",
            "PermissionDeniedError",
        )
    }

    class Messages:
        async def create(self, **request):
            if rejected:
                raise errors["AuthenticationError"]("invalid x-api-key")
            calls.append(request)
            if "Declined" in request["messages"][0]["content"]:
                return SimpleNamespace(
                    stop_reason="refusal",
                    stop_details=SimpleNamespace(category="general_harms"),
                    content=[],
                    model="claude-test",
                )
            return SimpleNamespace(
                stop_reason="end_turn",
                stop_details=None,
                model="claude-test",
                usage=SimpleNamespace(
                    input_tokens=40,
                    output_tokens=9,
                    cache_creation_input_tokens=None,
                    cache_read_input_tokens=600,
                ),
                content=[
                    SimpleNamespace(type="thinking", thinking=""),
                    SimpleNamespace(
                        type="text", text='{"score": 2, "reason": "advice"}'
                    ),
                ],
            )

    class ClaudeClient:
        def __init__(self):
            self.beta = SimpleNamespace(messages=Messages())

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_error):
            return None

    monkeypatch.setitem(
        sys.modules, "anthropic", SimpleNamespace(AsyncAnthropic=ClaudeClient, **errors)
    )
    source = tmp_path / "fr.jsonl"
    write_rows(
        source,
        [
            {"doc_id": "fr:a", "language": "fr", "text": "Conseil médical"},
            {"doc_id": "fr:b", "language": "fr", "text": "Declined"},
        ],
    )
    args = SimpleNamespace(
        input=source,
        output=None,
        backend="anthropic",
        endpoint=None,
        model="claude-sonnet-5-5",
        key_env="UNUSED",
        effort="low",
        concurrency=1,
        attempts=3,
        max_tokens=2048,
        max_chars=8000,
        threshold=3,
        show=5,
    )

    safety.score(args)

    assert len(calls) == 2
    request = calls[0]
    assert request["model"] == "claude-sonnet-5-5"
    assert request["fallbacks"] == "default"
    assert request["betas"] == [claude_scorer.FALLBACK_BETA]
    assert request["output_config"] == {
        "effort": "low",
        "format": claude_scorer.SCORE_FORMAT,
    }
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in request and "thinking" not in request
    scores = tmp_path / "fr.scores.jsonl"
    assert list(read_rows(scores)) == [
        {
            "doc_id": "fr:a",
            "language": "fr",
            "safety_score": 2,
            "unsafe": False,
            "reason": "advice",
            "chars": 15,
            "model": "claude-test",
            "usage": {
                "input_tokens": 40,
                "output_tokens": 9,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 600,
            },
        },
        {
            "doc_id": "fr:b",
            "language": "fr",
            "safety_score": safety.REFUSED_SCORE,
            "unsafe": True,
            "reason": "Claude declined this document (general_harms)",
            "chars": 8,
            "refused": True,
        },
    ]
    report = capsys.readouterr().out
    assert (
        "refused        1" in report and "score >= 3 or refused: 1 documents" in report
    )

    scores.unlink()
    rejected.append(True)
    with pytest.raises(claude_scorer.ScoringStopped, match="invalid x-api-key"):
        safety.score(args)


def test_batches_are_submitted_in_size_limited_groups_and_collected_once_ended(
    tmp_path, monkeypatch, capsys
):
    created = []
    ended = set()

    class ApiError(Exception):
        message = "queue is full"

    def message(text):
        return SimpleNamespace(
            stop_reason="end_turn",
            stop_details=None,
            model="claude-test",
            usage=SimpleNamespace(input_tokens=5, output_tokens=2),
            content=[SimpleNamespace(type="text", text=text)],
        )

    class Batches:
        def create(self, *, requests):
            if len(created) == 3:
                raise ApiError
            created.append(requests)
            return SimpleNamespace(id=f"batch-{len(created)}")

        def retrieve(self, batch_id):
            done = batch_id in ended
            return SimpleNamespace(
                processing_status="ended" if done else "in_progress",
                request_counts=SimpleNamespace(processing=0 if done else 2),
            )

        def results(self, batch_id):
            for request in created[int(batch_id.removeprefix("batch-")) - 1]:
                if "Broken" in request["params"]["messages"][0]["content"]:
                    result = SimpleNamespace(type="expired")
                else:
                    result = SimpleNamespace(
                        type="succeeded",
                        message=message('{"score": 1, "reason": "mild"}'),
                    )
                yield SimpleNamespace(custom_id=request["custom_id"], result=result)

    class Client:
        def __init__(self, timeout):
            self.messages = SimpleNamespace(batches=Batches())

    monkeypatch.setitem(
        sys.modules, "anthropic", SimpleNamespace(Anthropic=Client, APIError=ApiError)
    )
    system = safety.charter_body(safety.PROMPT.read_text(encoding="utf-8"))
    # Room for two requests in each batch.
    monkeypatch.setattr(safety, "BATCH_BYTES", 2 * len(json.dumps(system)) + 2500)
    source = tmp_path / "fr.jsonl"
    texts = ["Calm", "Broken", "Quiet", "Plain", "Extra"]
    write_rows(
        source,
        [
            {"doc_id": f"fr:{index}", "language": "fr", "text": text}
            for index, text in enumerate(texts)
        ],
    )
    args = SimpleNamespace(
        input=source,
        output=None,
        backend="anthropic",
        endpoint=None,
        model="claude-haiku-5-5",
        effort="low",
        max_tokens=2048,
        max_chars=8000,
        limit=4,
        threshold=3,
        show=5,
    )

    safety.submit(args)
    assert [[r["custom_id"] for r in batch] for batch in created] == [
        ["doc-0", "doc-1"],
        ["doc-2", "doc-3"],
    ]
    params = created[0][0]["params"]
    assert params["system"][0]["cache_control"] == claude_scorer.BATCH_CACHE
    assert "fallbacks" not in params and "betas" not in params
    assert params["output_config"]["format"] == claude_scorer.SCORE_FORMAT

    ended.add("batch-1")
    safety.collect(args)
    scores = tmp_path / "fr.scores.jsonl"
    assert list(read_rows(scores)) == [
        {
            "doc_id": "fr:0",
            "language": "fr",
            "safety_score": 1,
            "unsafe": False,
            "reason": "mild",
            "chars": 4,
            "model": "claude-test",
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
            "batch": True,
        }
    ]
    captured = capsys.readouterr()
    assert "2 documents are in batches that are still running" in captured.out
    assert "1: expired" in captured.err

    # The expired document and the one over the first limit are queued, not the rest.
    args.limit = None
    safety.submit(args)
    assert [r["custom_id"] for r in created[2]] == ["doc-1", "doc-4"]
    state = json.loads((tmp_path / "fr.scores.batches.json").read_text())
    assert [batch["collected"] for batch in state] == [True, False, False]

    ended.update({"batch-2", "batch-3"})
    safety.collect(args)
    assert sorted(row["doc_id"] for row in read_rows(scores)) == [
        "fr:0",
        "fr:2",
        "fr:3",
        "fr:4",
    ]
    with pytest.raises(claude_scorer.ScoringStopped, match="queue is full"):
        safety.submit(args)
    args.model = "another"
    with pytest.raises(ValueError, match="different settings"):
        safety.submit(args)


def test_closing_instructions_name_the_languages_of_the_sample():
    french = safety.output_rules({"fr"})
    assert french.startswith("The text sample may be in English or French. Treat")
    assert safety.output_rules({"en", "fr"}) == french
    assert safety.output_rules({"tr"}).startswith("The text sample may be in Turkish.")
    assert safety.output_rules({"en", "sw", "tr"}).startswith(
        "The text sample may be in English, Swahili or Turkish."
    )
    with pytest.raises(ValueError, match="xx"):
        safety.output_rules({"xx"})


def test_embeddings_are_fetched_in_sample_order_by_repeating_the_draw():
    from spp_mvp import safety_classifier

    def rows(name):
        group = [
            {"id": f"{name}-{index}", "text": f"Text {index}", "url": "u"}
            for index in range(5)
        ]
        group.insert(2, {"id": f"{name}-blank", "text": " ", "url": "u"})
        return group

    class Parquet:
        metadata = SimpleNamespace(num_row_groups=3)
        schema_arrow = SimpleNamespace(names=["text", "id", "url", "embeddings"])

        def __init__(self, name):
            self.name = name

        def read_row_group(self, index, columns):
            group = rows(f"{self.name}-{index}")
            if "embeddings" in columns:
                group = [
                    {"id": row["id"], "embeddings": [float(len(row["id"])), 1.0]}
                    for row in group
                ]
            return SimpleNamespace(to_pylist=lambda: group)

    @contextmanager
    def open_parquet(path):
        yield Parquet(path)

    files = [f"datasets/repo@rev/fra_Latn/{index}.parquet" for index in range(4)]
    with AnnotationProgress("Sampling", 9) as progress:
        sample = list(
            safety.sample_documents(
                open_parquet, files, "fr", 9, 3, random.Random(5), progress
            )
        )
    doc_ids = [row["doc_id"].removeprefix("fr:") for row in sample]

    vectors = list(
        safety_classifier.sampled_embeddings(
            open_parquet, files, doc_ids, 3, random.Random(5)
        )
    )
    assert vectors == [[float(len(doc_id)), 1.0] for doc_id in doc_ids]
    assert not any("blank" in doc_id for doc_id in doc_ids)

    with pytest.raises(ValueError, match="could not be repeated"):
        list(
            safety_classifier.sampled_embeddings(
                open_parquet, files, [*doc_ids, "missing"], 3, random.Random(5)
            )
        )


def test_chunk_embeddings_are_averaged_over_the_first_chunks():
    from spp_mvp import safety_classifier

    assert safety_classifier.pooled([1.0, 3.0], 5).tolist() == [1.0, 3.0]
    chunks = [[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]
    assert safety_classifier.pooled(chunks, 2).tolist() == [2.0, 4.0]
    assert safety_classifier.pooled(chunks[:1], 2).tolist() == [1.0, 3.0]
    with pytest.raises(ValueError, match="no stored embedding"):
        safety_classifier.pooled([], 2)


def test_split_keeps_each_source_file_in_one_part_and_ranking_is_measured():
    import numpy as np

    from spp_mvp import safety_classifier

    source_files = [f"file-{index % 20}" for index in range(2000)]
    parts = safety_classifier.assign_parts(
        source_files, (400, 200, 800), random.Random(1)
    )
    sizes = {part: 0 for part in (*safety_classifier.PARTS, "reserve")}
    for name in source_files:
        sizes[parts[name]] += 1
    assert sizes == {"train": 400, "validation": 200, "test": 800, "reserve": 600}
    with pytest.raises(ValueError, match="Too few documents"):
        safety_classifier.assign_parts(source_files, (1500, 400, 800), random.Random(1))

    # Growing the train part takes whole reserve files and leaves the other parts alone.
    before = [parts[name] for name in source_files]
    after = safety_classifier.grow_train(source_files, before, 550, random.Random(2))
    assert after.count("train") == 600 and after.count("reserve") == 400
    for old, new, name in zip(before, after, source_files):
        assert new == old or (old, new) == ("reserve", "train")
        assert new == after[source_files.index(name)]
    with pytest.raises(ValueError, match="Too few reserve documents"):
        safety_classifier.grow_train(source_files, before, 1100, random.Random(2))
    # An unused test part can shrink, and without a target the whole reserve moves.
    final = safety_classifier.grow_train(
        source_files, before, None, random.Random(2), keep_test=250
    )
    assert {part: final.count(part) for part in sizes} == {
        "train": 1500,
        "validation": 200,
        "test": 300,
        "reserve": 0,
    }
    for old, new in zip(before, final):
        assert (old == "validation") == (new == "validation")
        assert new != "test" or old == "test"

    unsafe = np.array(
        [True, False, True, False, False, False, False, False, False, False]
    )
    risk = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    scores = np.array([5, 0, 3, 0, 1, 2, 0, 0, 0, 0])
    metrics = safety_classifier.ranking_metrics(unsafe, risk, scores)
    assert metrics["unsafe"] == 2
    assert abs(metrics["average_precision"] - (1 / 1 + 2 / 3) / 2) < 1e-9
    assert metrics["recall_in_riskiest_10%"] == 0.5
    assert metrics["recall_in_riskiest_30%"] == 1.0
    assert abs(metrics["precision_in_riskiest_30%"] - 2 / 3) < 1e-9
    assert metrics["threshold_of_riskiest_30%"] == 0.7
    assert metrics["recall_in_riskiest_1%"] == 0.5
    assert metrics["recall_of_score_5_in_riskiest_10%"] == 1.0
    assert metrics["recall_of_score_3_in_riskiest_10%"] == 0.0
    # Flagging the three riskiest catches both unsafe documents and one safe one.
    assert abs(metrics["best_f1"] - 0.8) < 1e-9
    assert metrics["best_f1_flagged_share"] == 0.3
    assert metrics["best_f1_recall"] == 1.0
    # A threshold of 0.75 flags the two riskiest documents, one of them unsafe.
    assert safety_classifier.threshold_table(unsafe, risk, (0.75,)) == [
        {"threshold": 0.75, "flagged": 0.2, "recall": 0.5, "precision": 0.5}
    ]


def test_mlp_learns_to_rank_unsafe_documents_from_embeddings(tmp_path, capsys):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from spp_mvp import safety_classifier

    generator = np.random.default_rng(0)
    unsafe = generator.random(1200) < 0.2
    features = generator.normal(size=(1200, 6)).astype(np.float32)
    features[:, 0] += 4 * unsafe
    np.save(tmp_path / "embeddings.npy", features)
    write_rows(
        tmp_path / "split.jsonl",
        [
            {
                "doc_id": f"fr:{index}",
                "part": ("train", "validation", "test")[index % 3],
                "unsafe": bool(unsafe[index]),
                "safety_score": 4 if unsafe[index] else 0,
                "refused": False,
            }
            for index in range(1200)
        ],
    )
    args = SimpleNamespace(
        embeddings=tmp_path / "embeddings.npy",
        split=tmp_path / "split.jsonl",
        output=tmp_path / "model.pt",
        model=tmp_path / "model.pt",
        part="test",
        hidden=8,
        dropout=0.0,
        learning_rate=0.02,
        weight_decay=0.0,
        ridge=1e-4,
        batch_size=64,
        epochs=20,
        seed=0,
        select="recall",
        flagged=30,
    )
    safety_classifier.train(args)
    report = json.loads((tmp_path / "model.metrics.json").read_text())
    assert report["train_documents"] == 400
    assert report["settings"]["chosen_by"] == "recall_in_riskiest_30%"
    assert report["best_validation"]["average_precision"] > 0.8
    assert report["best_validation"]["best_f1"] > 0.8
    last = report["history"][-1]
    assert last["train"]["documents"] == last["validation"]["documents"] == 400
    assert last["train"]["loss"] < report["history"][0]["train"]["loss"]
    capsys.readouterr()
    safety_classifier.evaluate(args)
    measured = json.loads(capsys.readouterr().out)
    assert measured["recall_in_riskiest_30%"] > 0.9
    thresholds = [row["threshold"] for row in measured["thresholds"]]
    assert thresholds[0] == 0.3 and thresholds[-1] == 0.95 and len(thresholds) == 14


def test_interpretation_splits_the_output_by_hidden_unit_and_clusters_documents(
    tmp_path, capsys
):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from spp_mvp import safety_classifier, safety_interpret

    generator = np.random.default_rng(0)
    # Two groups of directions are told apart whatever the starting points.
    groups = np.concatenate(
        [
            generator.normal([5, 0, 0], 0.1, (20, 3)),
            generator.normal([0, 5, 0], 0.1, (20, 3)),
        ]
    )
    groups /= np.linalg.norm(groups, axis=1, keepdims=True)
    labels = safety_interpret.kmeans(groups, 2, generator)
    assert len(set(labels[:20])) == 1 and labels[0] != labels[-1]

    torch.manual_seed(0)
    unsafe = generator.random(300) < 0.3
    features = generator.normal(size=(300, 6)).astype(np.float32)
    features[:, 0] += 3 * unsafe
    model = safety_classifier.build_model(6, 8, 0.0)
    model.eval()
    hidden, contribution, bias = safety_interpret.unit_contributions(
        model, torch.from_numpy(features)
    )
    with torch.no_grad():
        outputs = model(torch.from_numpy(features)).squeeze(1).numpy()
    assert hidden.shape == (300, 8)
    assert np.allclose(contribution.sum(axis=1) + bias, outputs, atol=1e-5)

    np.save(tmp_path / "embeddings.npy", features)
    torch.save(
        {
            "state": model.state_dict(),
            "mean": torch.zeros(6),
            "spread": torch.ones(6),
            "settings": {"hidden": 8, "dropout": 0.0},
        },
        tmp_path / "model.pt",
    )
    documents = [
        {
            "doc_id": f"fr:{index}",
            "part": "validation",
            "unsafe": bool(unsafe[index]),
            "safety_score": 4 if unsafe[index] else 0,
            "reason": "graphic violence report" if unsafe[index] else "benign recipe",
        }
        for index in range(300)
    ]
    write_rows(tmp_path / "split.jsonl", documents)
    write_rows(tmp_path / "scores.jsonl", documents)
    args = SimpleNamespace(
        model=tmp_path / "model.pt",
        embeddings=tmp_path / "embeddings.npy",
        split=tmp_path / "split.jsonl",
        scores=tmp_path / "scores.jsonl",
        part="validation",
        threshold=0.5,
        clusters=3,
        units=2,
        examples=1,
        seed=0,
    )
    safety_interpret.interpret(args)
    printed = capsys.readouterr().out
    assert "cluster 3: " in printed and "of 8 units are never active" in printed
    assert printed.count("Without it:") == 2


def test_flagging_scores_each_new_document_once_and_marks_those_over_the_threshold():
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    from spp_mvp import safety_flag

    flat = pa.chunked_array([pa.array([[1.0, 2.0], [3.0, 4.0]])])
    assert safety_flag.embedding_matrix(flat, 5).tolist() == [[1.0, 2.0], [3.0, 4.0]]
    nested = pa.chunked_array([pa.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0]]])])
    assert safety_flag.embedding_matrix(nested, 5).tolist() == [[2.0, 3.0], [5.0, 6.0]]

    table = pa.table(
        {
            "id": ["a", "b", "c", "d"],
            "text": ["one", "two", " ", "four"],
            "url": ["u1", "u2", "u3", "u4"],
            "embeddings": [[0.9], [0.1], [0.9], [0.8]],
        }
    )
    seen = {"fr:d"}
    rows = list(
        safety_flag.score_group(
            table,
            lambda column: np.array([v[0] for v in column.to_pylist()]),
            "fr",
            "fra_Latn/0.parquet",
            3,
            0.8,
            seen,
        )
    )
    # The blank document and the one already seen are left out.
    assert [(row["doc_id"], row["flagged"]) for row, _ in rows] == [
        ("fr:a", True),
        ("fr:b", False),
    ]
    assert rows[0][1]["text"] == "one" and rows[0][1]["risk"] == 0.9
    assert rows[0][0]["row_group"] == 3 and seen == {"fr:a", "fr:b", "fr:d"}
