import pytest

from spp_mvp import progress as reporting


def test_progress_counts_resume_failures_speed_and_eta(monkeypatch, capsys):
    times = iter([0, 2, 3, 4, 5])
    monkeypatch.setattr(reporting, "monotonic", lambda: next(times))

    with reporting.AnnotationProgress("Reflections", total=5, initial=2) as progress:
        progress.advance()
        progress.advance(failed=True)
        progress.advance()

    output = capsys.readouterr()
    assert not output.out
    start, update, finish = output.err.splitlines()
    assert "2/5 done (2 existing) | 3 left | 0 failed | 0.0 items/min" in start
    assert "3/5 done (2 existing) | 2 left | 0 failed | 30.0 items/min" in update
    assert "ETA 0:00:04" in update
    assert "finished | 4/5 done (2 existing) | 0 left | 1 failed" in finish
    assert "36.0 items/min" in finish


def test_progress_reports_interruption_without_logging_exception(monkeypatch, capsys):
    times = iter([0, 5])
    monkeypatch.setattr(reporting, "monotonic", lambda: next(times))

    with (
        pytest.raises(RuntimeError, match="fixture detail"),
        reporting.AnnotationProgress("Judgments", total=2),
    ):
        raise RuntimeError("fixture detail")

    output = capsys.readouterr().err
    assert "stopped | 0/2 done | 2 left | 0 failed" in output
    assert "fixture detail" not in output


def test_progress_reports_api_tokens_by_language(monkeypatch, capsys):
    times = iter([0, 5])
    monkeypatch.setattr(reporting, "monotonic", lambda: next(times))

    with reporting.AnnotationProgress("Reflections", total=2) as progress:
        progress.record_tokens("fr", 120, 30)
        progress.record_tokens("fr", 80, 20)
        progress.record_tokens("fr", None, None)
        progress.record_tokens("en", 100, 10)

    final = capsys.readouterr().err.splitlines()[-1]
    assert "fr: 2 responses with usage, 200 input / 50 output tokens" in final
    assert "40.0 input / 10.0 output tok/s (stage wall time)" in final
    assert "en: 1 responses with usage, 100 input / 10 output tokens" in final
