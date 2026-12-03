import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from spp_mvp import codex_teacher, data
from spp_mvp.article_capacity import (
    ArticleRateCooldown,
    RateLimitedInput,
    effective_workers,
    record_rate_limit,
)


def test_concurrent_limits_share_one_backoff_next_episode_halves_workers_and_honors_retry_after():
    with closing(sqlite3.connect(":memory:")) as db:
        first, cap = record_rate_limit(db, "a", "p", 12, "test", stopped=1000)
        assert 1300 <= first <= 1360 and cap == 6
        assert record_rate_limit(db, "b", "q", 12, "test", stopped=1001) == (first, 6)
        assert record_rate_limit(db, "a", "p", 12, "test", stopped=1002) == (first, 6)
        with (
            patch("spp_mvp.article_capacity.time.time", return_value=first - 1),
            pytest.raises(ArticleRateCooldown),
        ):
            effective_workers(db, 12)
        with patch("spp_mvp.article_capacity.time.time", return_value=first + 1):
            assert effective_workers(db, 12) == 6
        next_end, cap = record_rate_limit(db, "c", "r", 6, "test", stopped=first + 1)
        assert 600 <= next_end - (first + 1) <= 720 and cap == 3
        when = next_end + 2
        assert record_rate_limit(
            db, "d", "s", 3, "test", stopped=when, retry_after=1777
        ) == (when + 1777, 1)


def test_scoped_rate_or_unknown_is_identified_and_never_sent_as_another_row():
    args = SimpleNamespace(
        model="m",
        reasoning_effort="medium",
        codex_timeout=10,
        concurrency=1,
        article_quarantine_root=Path("."),
    )
    docs = [
        {
            "doc_id": "first",
            "language": "en",
            "text": "source",
            "reflection_position": 5,
        },
        {
            "doc_id": "second",
            "language": "en",
            "text": "other",
            "reflection_position": 4,
        },
    ]
    for err, expected in [
        (
            codex_teacher.CodexRateLimit("throttled", retry_after_seconds=90),
            RateLimitedInput(90),
        ),
        (codex_teacher.CodexTeacherError("unrecognized"), data._ARTICLE_UNKNOWN_STOP),
        (
            codex_teacher.CodexTeacherError("Codex annotation timed out."),
            data._ARTICLE_TEMPORARY_STOP,
        ),
    ]:
        submitted = []
        with (
            patch("spp_mvp.codex_teacher.CodexTeacher") as teacher,
            patch("spp_mvp.data.article_ids", return_value=[]),
        ):
            teacher.return_value.generate.side_effect = err
            it = data.codex_reflections(
                args,
                docs,
                {"en": "prompt"},
                None,
                lambda d, calls=submitted: calls.append(d["doc_id"]),
            )
            assert next(it) == ("first", expected)
            with pytest.raises(type(err)):
                next(it)
            assert submitted == ["first"]


def test_replacement_rate_check_uses_its_own_cache_with_the_shared_root_log(tmp_path):
    from spp_mvp.article_quarantine import CACHE, CHECKPOINT_LOG, check_article_quota
    from spp_mvp.production_run import DATA

    base = tmp_path / CACHE
    base.parent.mkdir()
    with closing(sqlite3.connect(base)) as db:
        db.execute("CREATE TABLE ignored(id)")
    round_dir = tmp_path / "article-rounds/round-0001"
    target = round_dir / CACHE
    target.parent.mkdir(parents=True)
    with closing(sqlite3.connect(target)) as db:
        record_rate_limit(db, "replacement", "sha", 6, "test", stopped=1000)
        db.commit()
    log = tmp_path / CHECKPOINT_LOG
    log.parent.mkdir()
    log.write_text(
        f"[time] uv run --no-sync python -u -m {DATA} generate --run-dir {round_dir}\nspp_mvp.codex_teacher.CodexRateLimit: throttled.\n"
    )
    with patch("time.time", return_value=1001):
        with pytest.raises(ArticleRateCooldown):
            check_article_quota(tmp_path, 0, folder=round_dir)
        with pytest.raises(ValueError):
            check_article_quota(tmp_path, 0)


@pytest.mark.parametrize(
    ("warning", "outcome"),
    [
        (codex_teacher.CodexCatalogWarning, data._ARTICLE_CATALOG_WARNING),
        (codex_teacher.CodexNativeTransportWarning, data._ARTICLE_NATIVE_WARNING),
    ],
)
def test_verified_ancillary_warning_discards_just_one_scoped_input(warning, outcome):
    args = SimpleNamespace(
        model="m",
        reasoning_effort="medium",
        codex_timeout=10,
        concurrency=1,
        article_quarantine_root=Path("."),
    )
    docs = [
        {
            "doc_id": k,
            "language": "en",
            "text": "short example",
            "reflection_position": 5,
        }
        for k in ("discarded", "next")
    ]
    with (
        patch("spp_mvp.codex_teacher.CodexTeacher") as teacher,
        patch("spp_mvp.data.article_ids", return_value=["1.1"]),
    ):
        teacher.return_value.generate.side_effect = [
            warning("discarded"),
            "A reflection [1.1].",
        ]
        teacher.return_value.last_usage = {}
        progress = SimpleNamespace(record_tokens=lambda *_: None)
        assert list(data.codex_reflections(args, docs, {"en": "prompt"}, progress)) == [
            ("discarded", outcome),
            ("next", "A reflection [1.1]."),
        ]
        assert teacher.return_value.generate.call_count == 2
