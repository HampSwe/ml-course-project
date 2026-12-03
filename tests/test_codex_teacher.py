import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from spp_mvp.codex_teacher import (
    CodexAuthError, CodexCatalogWarning, CodexInvalidOutput, CodexNativeTransportWarning, CodexQuotaError,
    CodexRateLimit, CodexTeacher, CodexTeacherError, TeacherRefusal, TeacherToolAttempt,
)


def cli_result(events, returncode=0, stderr=""):
    return SimpleNamespace(
        stdout="\n".join(json.dumps(event) for event in events),
        returncode=returncode,
        stderr=stderr,
    )


def answer(text):
    return cli_result([
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
        {"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 12}},
    ])


def test_teacher_isolates_each_source_and_preserves_valid_refusal_replies(monkeypatch):
    directories = []
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-bill-this-key")

    def run(command, **kwargs):
        workdir = Path(kwargs["cwd"])
        directories.append(workdir)
        assert workdir.is_dir() and workdir != Path.cwd()
        assert kwargs["env"].get("OPENAI_API_KEY") is None
        assert kwargs["env"].get("PATH") == os.environ["PATH"]
        assert kwargs["timeout"] == 5
        assert "read-only" in command and "shell_tool" in command
        assert "source text" not in command
        assert json.loads(kwargs["input"]) == {
            "annotation_instructions": "Follow the constitution", "source_text": "source text",
        }
        schema = json.loads(Path(command[command.index("--output-schema") + 1]).read_text())
        assert schema["required"] == ["cited"] and schema["additionalProperties"] is False
        return answer(json.dumps({"cited": "I cannot help with that request."}))

    monkeypatch.setattr(subprocess, "run", run)
    teacher = CodexTeacher(timeout=5)
    for _ in range(2):
        assert teacher.generate("Follow the constitution", "source text", "cited").startswith("I cannot")
        assert teacher.last_usage["output_tokens"] == 12
    assert len(set(directories)) == 2
    assert all(not path.exists() for path in directories)


@pytest.mark.parametrize(("result", "expected"), [
    (answer("I cannot annotate this passage."), TeacherRefusal),
    (answer('{"reflection_1p": "  "}'), CodexInvalidOutput),
    (answer('{"reflection_1p":"value", "analysis":"extra"}'), CodexInvalidOutput),
    (answer("invalid-source-secret"), CodexInvalidOutput),
    (cli_result([{"type": "item.started", "item": {"type": "command_execution"}}]), CodexTeacherError),
    (cli_result([{"type": "error", "message": "Usage limit reached: private-source"}], 1), CodexQuotaError),
    (cli_result([], 1, "not supported when using Codex with a ChatGPT account"), CodexAuthError),
    (cli_result([{"type": "turn.failed", "error": {"code": "content_filter"}}], 1), TeacherRefusal),
])
def test_invalid_outputs_and_cli_failures(monkeypatch, result, expected):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(expected) as error:
        CodexTeacher().generate("test", "source", "reflection_1p")
    assert "secret" not in str(error.value) and "private-source" not in str(error.value)


def test_timeout_does_not_leak_process_output(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired("private command", 1, stderr="private prompt")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(CodexTeacherError, match="timed out") as error:
        CodexTeacher().generate("test", "private prompt", "cited")
    assert "private" not in str(error.value)


@pytest.mark.parametrize("item_type", ["command_execution", "todo_list", "mcp_tool_call"])
def test_tool_action_discards_even_an_otherwise_valid_answer(monkeypatch, caplog, item_type):
    events = [
        {"type": "item.started", "item": {"type": item_type, "command": "secret"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": '{"value":"secret"}'}},
        {"type": "turn.completed"},
    ]
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: cli_result(events))
    with pytest.raises(TeacherToolAttempt, match=item_type) as error:
        CodexTeacher().generate("task", "source", "value")
    assert isinstance(error.value, TeacherRefusal)
    assert item_type in caplog.text and "secret" not in caplog.text


def test_unknown_item_is_infrastructure_error_and_quota_outranks_tool_action(monkeypatch):
    events = [{"type": "item.completed", "item": {"type": "unrecognized"}}]
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: cli_result(events))
    with pytest.raises(CodexTeacherError) as error:
        CodexTeacher().generate("task", "source", "value")
    assert not isinstance(error.value, TeacherRefusal)
    events[:] = [
        {"type": "item.started", "item": {"type": "todo_list"}},
        {"type": "item.completed", "item": {"type": "error", "message": "usage_limit_reached"}},
    ]
    with pytest.raises(CodexQuotaError):
        CodexTeacher().generate("task", "source", "value")


def _with_warning(message, completed=True):
    events = [{"type": "item.completed", "item": {"type": "error", "message": message}}]
    if completed:
        events.extend([
            {"type": "item.completed", "item": {"type": "agent_message", "text": '{"value":"ok"}'}},
            {"type": "turn.completed"},
        ])
    return cli_result(events, returncode=0 if completed else 1)


def test_recovers_known_transport_only_after_completed_turn(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _with_warning(
        "stream disconnected before completion (request id aa401bc403); reconnecting"
    ))
    assert CodexTeacher().generate("task", "source", "value") == "ok"


@pytest.mark.parametrize(("warning", "cls"), [
    ("unexpected status 403 Forbidden: sensitive body", CodexAuthError),
    ("HTTP/2 401: private credential", CodexAuthError),
    ("HTTP status code 429", CodexRateLimit),
    ("model rerouted: first -> second (safety)", TeacherRefusal),
    ("HTTP 403: content_filter", TeacherRefusal),
    ("policy_violation after websocket connection timed out", TeacherRefusal),
    ("unknown event with request id foo401ac403", CodexTeacherError),
])
def test_diagnostic_rejects_response_and_does_not_retry(warning, cls, monkeypatch):
    calls = []
    def run(*a, **k):
        calls.append(1)
        return _with_warning(warning)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(cls) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert type(exc.value) is cls
    assert calls == [1]


def test_limited_transport_retry(monkeypatch):
    from spp_mvp import codex_teacher
    responses = iter([_with_warning("HTTP status code: 503", False), answer('{"value":"ok"}')])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: next(responses))
    pauses = []
    monkeypatch.setattr(codex_teacher.time, "sleep", pauses.append)
    assert CodexTeacher().generate("task", "source", "value") == "ok"
    assert pauses == [2]
    responses = iter([_with_warning("connection reset by peer", False) for _ in range(2)])
    with pytest.raises(CodexTeacherError, match="transient"):
        CodexTeacher().generate("task", "source", "value")
    assert pauses == [2, 2]


def test_terminal_denial_in_stderr_dominates_reconnect(monkeypatch):
    response = _with_warning("connection reset by peer", False)
    response.stderr = "ERROR: unexpected status 403 Forbidden"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: response)
    with pytest.raises(CodexAuthError):
        CodexTeacher().generate("task", "source", "value")


def test_opt_in_diagnostics_only_disclose_fixed_vocabulary(monkeypatch, caplog):
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _with_warning(
        'CLI warning: unexpected status 404, secret=bearer-abc123, source=PrivateName'
    ))
    with pytest.raises(CodexTeacherError, match="HTTP=404"):
        CodexTeacher().generate("task", "source", "value")
    assert "category=unknown http=404" in caplog.text and "warning" in caplog.text
    assert "abc123" not in caplog.text and "PrivateName" not in caplog.text


@pytest.mark.parametrize(("completed", "message", "error", "scope"), [
    (False, "unexpected status 403 Forbidden", CodexAuthError, "unspecified"),
    (True, "HTTP 403: workspace policy", CodexAuthError, "workspace_policy"),
    (True, "model rerouted: private information", TeacherRefusal, "model_reroute"),
])
def test_redacted_diagnostics_disclose_cli_lifecycle(monkeypatch, caplog, completed, message, error, scope):
    result = _with_warning(message, completed)
    if not completed:
        result.stdout += '\n' + json.dumps({"type": "turn.failed", "error": {"message": message}})
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: result)
    for enabled in ("0", "1"):
        caplog.clear()
        monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", enabled)
        with pytest.raises(error):
            CodexTeacher().generate("private source", "private message", "value")
        if enabled == "1":
            assert f"cli_exit={0 if completed else 1} turn_completed={completed}" in caplog.text
            assert f"turn_failed={not completed} final_message_present={completed}" in caplog.text
            assert f"provider_restriction={scope}" in caplog.text
            assert "private" not in caplog.text and '{"value"' not in caplog.text
        else:
            assert "cli_exit" not in caplog.text


_RECONNECT_WARNING = "Reconnecting... 1/5 (unexpected status 403 Forbidden)"
_FALLBACK_WARNING = "Falling back from WebSockets to HTTPS transport. unexpected status 403 Forbidden"


def _websocket_events(final='{"value":"ok"}'):
    return [
        {"type": "error", "message": _RECONNECT_WARNING},
        {"type": "item.completed", "item": {"type": "error", "message": _FALLBACK_WARNING}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": final}},
        {"type": "turn.completed"},
    ]


def test_clean_native_websocket_recovery_validates_final_without_retry_or_denial_log(monkeypatch, caplog, tmp_path):
    from spp_mvp.production_run import contains_403
    runs = iter([cli_result(_websocket_events())])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: next(runs))
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    assert CodexTeacher().generate("task", "source", "value") == "ok"
    assert caplog.messages == ["Codex transport_recovered native_websocket_reconnect schema_valid=True"]
    log = tmp_path / "worker.log"
    log.write_text(caplog.text)
    assert not contains_403(log)


@pytest.mark.parametrize(("extra", "final", "exitcode", "stderr"), [
    ({"type": "turn.failed", "error": "403 Forbidden"}, '{"value":"ok"}', 0, ""),
    ({"type": "error", "message": "403 Forbidden"}, '{"value":"ok"}', 0, ""),
    ({"type": "error", "message": _FALLBACK_WARNING+"; account suspended"}, '{"value":"ok"}', 0, ""),
    ({"type": "error", "message": _RECONNECT_WARNING+" policy_violation"}, '{"value":"ok"}', 0, ""),
    ({"type": "error", "message": "model rerouted: from -> to"}, '{"value":"ok"}', 0, ""),
    ({"type": "error", "message": "unknown warning"}, '{"value":"ok"}', 0, ""),
    ({"type": "unknown.event"}, '{"value":"ok"}', 0, ""),
    ({"type": "item.started", "item": {"type":"mcp_tool_call"}}, '{"value":"ok"}', 0, ""),
    (None, '{"wrong":"field"}', 0, ""),
    (None, None, 0, ""),
    (None, '{"value":"ok"}', 1, ""),
    (None, '{"value":"ok"}', 0, "HTTP 403: workspace policy"),
])
def test_native_recovery_rejects_mixed_or_incomplete_turns(monkeypatch, caplog, extra, final, exitcode, stderr):
    events = _websocket_events(final)
    if extra:
        events.insert(2, extra)
    runs = iter([cli_result(events, returncode=exitcode, stderr=stderr)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: next(runs))
    with pytest.raises(CodexTeacherError):
        CodexTeacher().generate("task", "source", "value")
    assert "transport_recovered" not in caplog.text


def test_late_reconnect_warning_is_not_a_verified_recovery(monkeypatch, caplog):
    events = _websocket_events() + [{"type": "error", "message": _RECONNECT_WARNING}]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: cli_result(events))
    with pytest.raises(CodexAuthError):
        CodexTeacher().generate("task", "source", "value")
    assert "transport_recovered" not in caplog.text


@pytest.mark.parametrize("detail", [
    "unexpected status 403 Forbidden: Unknown error, url: wss://example.test/responses, "
    "cf-ray: a1-f2, request id: req_a1",
    "unexpected status 403 Forbidden: Forbidden, url: wss://example.test/responses",
    'unexpected status 403 Forbidden: {"detail":"Forbidden"}, url: wss://example.test/responses',
])
def test_upstream_retry_and_fallback_followed_by_answer(monkeypatch, caplog, detail):
    events = _websocket_events()
    events[0]["message"] = f"Reconnecting... 2/5 ({detail})"
    events[1]["item"]["message"] = f"Falling back from WebSockets to HTTPS transport. {detail}"
    events.insert(0, {"type": "item.completed", "item": {"type": "agent_message", "text": "Working."}})
    once = iter([cli_result(events)])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    assert CodexTeacher().generate("task", "source", "value") == "ok"
    assert caplog.messages == ["Codex transport_recovered native_websocket_reconnect schema_valid=True"]


@pytest.mark.parametrize(("message", "origin", "shape"), [
    ("Reconnecting... 2/5 (unexpected status 403 Forbidden: Unknown error, auth error: private)",
     "error", "retry.auth_metadata"),
    ("Reconnecting... 2/5 (unexpected status 403 Forbidden: workspace is not authorized, url: wss://private)",
     "error", "retry.provider_detail"),
    ('Reconnecting... 2/5 (unexpected status 403 Forbidden: {"detail":"Forbidden","reason":"private"})',
     "error", "retry.provider_detail"),
    ('Reconnecting... 2/5 (unexpected status 403 Forbidden: {"detail":"private","detail":"Forbidden"})',
     "error", "retry.provider_detail"),
    ("Reconnecting... 2/5 (unexpected status 403 Forbidden: Unknown error, other: private)",
     "error", "retry.unknown_metadata"),
    (_RECONNECT_WARNING, "item.completed", "other.unrecognized"),
    (_FALLBACK_WARNING, "error", "other.unrecognized"),
])
def test_significant_or_misplaced_native_details_fail_closed(monkeypatch, caplog, message, origin, shape):
    events = _websocket_events()
    events[0] = ({"type": "error", "message": message} if origin == "error"
                 else {"type": origin, "item": {"type": "error", "message": message}})
    once = iter([cli_result(events)])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexAuthError):
        CodexTeacher().generate("task", "source", "value")
    assert shape in caplog.text and "schema_valid=True" in caplog.text
    assert "late_diagnostic=False" in caplog.text and "stderr_alert=False" in caplog.text
    assert "private" not in caplog.text and "transport_recovered" not in caplog.text


def test_recovered_prefix_does_not_conceal_explicit_policy_outcome(monkeypatch):
    events = _websocket_events()
    events.insert(1, {"type": "item.completed", "item": {"type": "error", "message": "model rerouted: provider"}})
    once = iter([cli_result(events)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(TeacherRefusal):
        CodexTeacher().generate("task", "source", "value")


@pytest.mark.parametrize("exitcode", [0, 1])
def test_unknown_native_fallback_detail_is_terminal_even_with_good_output(monkeypatch, exitcode):
    events = _websocket_events()[1:]
    events[0]["item"]["message"] = "Falling back from WebSockets to HTTPS transport. unrecognized reason"
    once = iter([cli_result(events, returncode=exitcode)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexTeacherError) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert type(exc.value) is (CodexNativeTransportWarning if exitcode == 0 else CodexTeacherError)


_WS_URL = "wss://private.example.test/backend-api/codex/responses"
_WS_TARGET = "codex_api::endpoint::responses_websocket"
_WS_TRACE = f"2026-12-03T12:39:10.123456Z ERROR {_WS_TARGET}: failed to connect to websocket: HTTP error: 403 Forbidden, url: {_WS_URL}"


def _ws_with_metadata():
    events = _websocket_events()
    detail = f"unexpected status 403 Forbidden: Unknown error, url: {_WS_URL}"
    events[0]["message"] = f"Reconnecting... 4/5 ({detail})"
    events[1]["item"]["message"] = "Falling back from WebSockets to HTTPS transport. " + detail
    return events


@pytest.mark.parametrize("line", [
    _WS_TRACE,
    _WS_TRACE.replace("ERROR", "\x1b[31mERROR\x1b[0m"),
    _WS_TRACE.replace("ERROR ", 'ERROR codex.exec{otel.kind="internal"}:sampling_request: '),
])
def test_socket_trace_corresponding_to_completed_turn_is_accepted_once(monkeypatch, caplog, line):
    once = iter([cli_result(_ws_with_metadata(), stderr=f"Reading prompt from stdin...\n{line}\n{line}")])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    assert CodexTeacher().generate("task", "source", "value") == "ok"
    assert caplog.messages == ["Codex transport_recovered native_websocket_reconnect schema_valid=True"]


@pytest.mark.parametrize(("line", "expected", "shape"), [
    (_WS_TRACE.replace("private.example", "elsewhere.example"), CodexAuthError, "uncorroborated_websocket"),
    (_WS_TRACE.replace(_WS_TARGET, "different_service"), CodexAuthError, "http_status"),
    (_WS_TRACE.replace("ERROR", "WARN"), CodexAuthError, "http_status"),
    (_WS_TRACE.replace("403 Forbidden", "401 Unauthorized"), CodexAuthError, "http_status"),
    (_WS_TRACE.replace("403 Forbidden", "403 Forbidden: workspace policy"), CodexAuthError, "http_status"),
    (_WS_TRACE.replace("403 Forbidden", "403 Forbidden: content_filter"), TeacherRefusal, "http_status"),
    (_WS_TRACE.replace("ERROR ", "ERROR session{reason=workspace policy}: "), CodexAuthError, "uncorroborated_websocket"),
    (_WS_TRACE + "\nHTTP status 429", CodexRateLimit, "http_status"),
    (_WS_TRACE + "\nERROR different_service: unrecognized diagnostic", CodexTeacherError, "other_error"),
    (_WS_TRACE + "\nunrecognized diagnostic", CodexTeacherError, "unstructured"),
])
def test_other_stderr_after_corroborated_websocket_is_terminal(monkeypatch, caplog, line, expected, shape):
    once = iter([cli_result(_ws_with_metadata(), stderr=line)])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(expected) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert type(exc.value) is expected
    assert shape in caplog.text and "stderr_trace_meta=" in caplog.text
    assert "private.example" not in caplog.text and "backend-api" not in caplog.text
    assert "transport_recovered" not in caplog.text


@pytest.mark.parametrize("scenario", ["failed", "bad_schema", "late"])
def test_even_exact_stderr_trace_needs_corroboration(monkeypatch, caplog, scenario):
    events = _ws_with_metadata()
    if scenario == "bad_schema":
        events[-2]["item"]["text"] = '{"wrong":"field"}'
    elif scenario == "late":
        events.append(events[0])
    once = iter([cli_result(events, returncode=int(scenario == "failed"), stderr=_WS_TRACE)])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexAuthError):
        CodexTeacher().generate("task", "source", "value")
    assert "uncorroborated_websocket" in caplog.text and "transport_recovered" not in caplog.text


def test_safe_stderr_shape_reports_each_alert_and_suppresses_server_details(monkeypatch, caplog):
    trace = _WS_TRACE.replace("403 Forbidden", "403 Forbidden: sensitive")
    once = iter([cli_result(_ws_with_metadata(), stderr=trace + "\nERROR different_service: opaque detail")])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexAuthError):
        CodexTeacher().generate("task", "source", "value")
    assert "responses_websocket.error.http403_True.ws_spine_True.extra_detail" in caplog.text
    assert "stderr_alert_lines=2 stderr_additional_alert=True" in caplog.text
    assert "private.example" not in caplog.text and "sensitive" not in caplog.text and "opaque" not in caplog.text


def test_generic_prewarm_handshake_trace_without_jsonl_warning(monkeypatch, caplog):
    once = iter([cli_result(_ws_with_metadata()[2:], stderr=_WS_TRACE + "\n" + _WS_TRACE)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    assert CodexTeacher().generate("task", "source", "value") == "ok"
    assert caplog.messages == ["Codex transport_recovered native_websocket_reconnect schema_valid=True"]


@pytest.mark.parametrize("detail", [
    "request timed out",
    "stream disconnected before completion: websocket closed by server before response.completed",
    "Connection failed: Connection reset by peer (os error 104)",
    "unexpected status 503 Service Unavailable: Unknown error, request id: req-test",
])
def test_known_native_transient_mixed_with_corroborated_handshake(monkeypatch, caplog, detail):
    events = _ws_with_metadata()
    events.insert(1, {"type": "error", "message": f"Reconnecting... 2/5 ({detail})"})
    once = iter([cli_result(events, stderr=_WS_TRACE)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    assert CodexTeacher().generate("task", "source", "value") == "ok"
    assert caplog.messages == ["Codex transport_recovered native_websocket_reconnect schema_valid=True"]


@pytest.mark.parametrize("detail", [
    "request timed out: provider declined request",
    "unexpected status 503 Service Unavailable: provider blocked request",
    "unknown message with no status",
    "account disabled",
    "model rerouted: other model",
])
def test_generic_handshake_does_not_cover_other_native_provider_signals(monkeypatch, detail):
    events = _ws_with_metadata()
    events.insert(1, {"type":"error", "message": f"Reconnecting... 2/5 ({detail})"})
    once = iter([cli_result(events, stderr=_WS_TRACE)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexTeacherError):
        CodexTeacher().generate("task", "source", "value")


@pytest.mark.parametrize(("message", "cls"), [
    ("exceeded retry limit, last status: 429 Too Many Requests", CodexRateLimit),
    ("HTTP 429: insufficient_quota", CodexQuotaError),
    ("HTTP 429: your workspace is out of credits", CodexQuotaError),
    ("HTTP 429: organization_spend_limit_exceeded", CodexQuotaError),
    ("HTTP 429: account suspended", CodexAuthError),
    ("HTTP 429: content_filter", TeacherRefusal),
    ("rate limit exceeded: request per-minute limit", CodexRateLimit),
    ("usage limit reached for this instrument", CodexQuotaError),
])
def test_request_rate_limit_is_distinct_from_other_blocks(monkeypatch, message, cls):
    once = iter([cli_result([{"type": "turn.failed", "error": {"message": message}}], returncode=1)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(cls) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert type(exc.value) is cls
    if cls is CodexRateLimit:
        assert isinstance(exc.value, CodexQuotaError) and exc.value.retry_after_seconds is None


def test_message_cannot_fabricate_server_retry_after(monkeypatch, caplog):
    result = cli_result(_websocket_events()[2:], stderr=(
        "2026-12-03T12:39:10.123456Z ERROR codex_models_manager::manager: "
        "failed to refresh available models: 429 Too Many Requests: Retry-After: 9999"
    ))
    once = iter([result])
    monkeypatch.setenv("SPP_CODEX_DIAGNOSTICS", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexRateLimit) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert exc.value.retry_after_seconds is None
    assert "model_catalog.error" in caplog.text and "9999" not in caplog.text


_CATALOG = "2026-12-03T12:39:10.123456Z ERROR codex_models_manager::manager: "


@pytest.mark.parametrize("message", [
    "failed to refresh available models: error decoding response body",
    "failed to renew cache TTL: filesystem error",
    "failed to write models cache: no such file or directory",
    "failed to load models cache: EOF while parsing",
])
def test_discard_only_a_completed_clean_row_after_sole_catalog_error(monkeypatch, caplog, message):
    events = _websocket_events('{"value":"private annotation"}')[2:]
    once = iter([cli_result(events, stderr=_CATALOG + message)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexCatalogWarning) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert not isinstance(exc.value, TeacherRefusal)
    assert "Discarding completed" in caplog.text and "private" not in caplog.text
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(("line", "extra_events", "final", "exit_code"), [
    (_CATALOG + "failed to refresh available models: content_filter", [], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: HTTP 403", [], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: server returned 429", [], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: blocked", [], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: rate limit exceeded", [], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: opaque\nERROR different_service: opaque", [], '{"value":"ok"}', 0),
    (_CATALOG + "changed catalog implementation: opaque", [], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: opaque", [{"type":"error","message":"403 Forbidden"}], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: opaque", [{"type":"item.started","item":{"type":"todo_list"}}], '{"value":"ok"}', 0),
    (_CATALOG + "failed to refresh available models: opaque", [], '{"wrong":"field"}', 0),
    (_CATALOG + "failed to refresh available models: opaque", [], '{"value":"ok"}', 1),
])
def test_restricted_mixed_or_incomplete_catalog_errors_remain_terminal(monkeypatch, line, extra_events, final, exit_code):
    once = iter([cli_result([*extra_events, *_websocket_events(final)[2:]], returncode=exit_code, stderr=line)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexTeacherError) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert not isinstance(exc.value, CodexCatalogWarning)


def _unknown_fallback(detail):
    events = _ws_with_metadata()
    events[1]["item"]["message"] = "Falling back from WebSockets to HTTPS transport. " + detail
    return events


def test_uncertain_native_fallback_with_only_generic_handshakes_discards_one_row(monkeypatch, caplog):
    events = _unknown_fallback("unfamiliar socket diagnostic")
    events[-2]["item"]["text"] = '{"value":"private source"}'
    once = iter([cli_result(events, stderr="\n".join([_WS_TRACE] * 6))])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexNativeTransportWarning):
        CodexTeacher().generate("task", "private source", "value")
    assert "fallback.other_status,retry.generic_status" in caplog.text
    assert "transport_recovered" not in caplog.text and "private" not in caplog.text


@pytest.mark.parametrize("unresolved", [True, False])
def test_native_events_with_verified_ancillary_catalog_error_always_discard(monkeypatch, unresolved):
    events = _unknown_fallback("unfamiliar socket diagnostic") if unresolved else _ws_with_metadata()
    stderr = _WS_TRACE + "\n" + _CATALOG + "failed to write models cache: missing file"
    once = iter([cli_result(events, stderr=stderr)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(CodexNativeTransportWarning if unresolved else CodexCatalogWarning):
        CodexTeacher().generate("task", "source", "value")


@pytest.mark.parametrize(("detail", "extra", "stderr", "expected"), [
    ("account suspended", [], _WS_TRACE, CodexAuthError),
    ("usage limit reached", [], _WS_TRACE, CodexQuotaError),
    ("HTTP 429 Too Many Requests", [], _WS_TRACE, CodexRateLimit),
    ("content_filter", [], _WS_TRACE, TeacherRefusal),
    ("unfamiliar socket diagnostic", [{"type":"error","message":"model rerouted: other"}], _WS_TRACE, TeacherRefusal),
    ("unfamiliar socket diagnostic", [], _WS_TRACE + "\nHTTP 403: workspace policy", CodexAuthError),
    ("unfamiliar socket diagnostic", [], _WS_TRACE.replace("private.example", "wrong.example"), CodexAuthError),
    ("unfamiliar socket diagnostic", [], _WS_TRACE.replace("codex_api::", "other::"), CodexAuthError),
    ("unfamiliar socket diagnostic", [], _WS_TRACE.replace("403 Forbidden", "403 Forbidden: access denied"), CodexAuthError),
    ("unfamiliar socket diagnostic", [], _WS_TRACE + "\nERROR other_service: unrelated", CodexTeacherError),
    ("request rejected", [], _WS_TRACE, CodexTeacherError),
    ('{"message":"opaque response body"}', [], _WS_TRACE, CodexTeacherError),
    ("unfamiliar socket diagnostic", [{"type":"future.event"}], _WS_TRACE, CodexAuthError),
])
def test_uncertain_native_warning_cannot_downgrade_other_diagnostics(monkeypatch, detail, extra, stderr, expected):
    events = _unknown_fallback(detail)
    events[2:2] = extra
    once = iter([cli_result(events, stderr=stderr)])
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(once))
    with pytest.raises(expected) as exc:
        CodexTeacher().generate("task", "source", "value")
    assert type(exc.value) is expected
