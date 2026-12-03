import json
import sqlite3
from contextlib import closing

import pytest

from spp_mvp.reflection_transport import ACTION_ERRORS, INITIAL, TRANSPORT_ERRORS, configure_transport


def test_transport_resume_keeps_rows_and_all_nontransport_settings_pinned(tmp_path):
    old = {"teacher_sha256": ACTION_ERRORS, "corpus_sha256": "frozen", "reasoning_effort": "medium"}
    current = {**old, "teacher_sha256": TRANSPORT_ERRORS}
    manual = tmp_path / "transport-update.jsonl"
    manual.write_text(json.dumps({
        "at": "2026-12-03T10:35:39Z", "retained_completed_reflections": 1,
        "previous_settings": {**old, "teacher_sha256": INITIAL}, "new_teacher_sha256": ACTION_ERRORS,
    }))
    old_payload = json.dumps(old, sort_keys=True)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE settings (payload TEXT)")
        db.execute("INSERT INTO settings VALUES (?)", (old_payload,))
        db.execute("CREATE TABLE reflections (doc_id TEXT PRIMARY KEY, payload TEXT)")
        db.executemany("INSERT INTO reflections VALUES (?, ?)", [("en:1", "first"), ("fr:1", "second")])
        db.commit()
        for wrong in [
            {**current, "reasoning_effort": "high"}, {**current, "teacher_sha256": "unknown"},
            {**current, "corpus_sha256": "unrelated"},
        ]:
            with pytest.raises(ValueError, match="Inputs changed"), db:
                configure_transport(db, old_payload, wrong, manual)
            assert db.execute("SELECT payload FROM settings").fetchone()[0] == old_payload
        with db:
            history, events = configure_transport(db, old_payload, current, manual)
        assert history == [INITIAL, ACTION_ERRORS, TRANSPORT_ERRORS]
        assert [record["retained_reflections"] for record in events] == [1, 2]
        assert list(db.execute("SELECT * FROM reflections ORDER BY doc_id")) == [
            ("en:1", "first"), ("fr:1", "second"),
        ]
        with db:
            assert configure_transport(db, db.execute("SELECT payload FROM settings").fetchone()[0],
                                       current, manual) == (history, events)


def test_diagnostics_only_upgrade_preserves_rows(tmp_path):
    from spp_mvp.reflection_transport import LIFECYCLE_DIAGNOSTICS

    installed = LIFECYCLE_DIAGNOSTICS
    prior = {"teacher_sha256": TRANSPORT_ERRORS, "model": "gpt-6.1-terra"}
    current = {**prior, "teacher_sha256": installed}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE settings (payload TEXT)")
        db.execute("CREATE TABLE reflections (doc_id TEXT, payload TEXT)")
        db.execute("INSERT INTO settings VALUES (?)", (json.dumps(prior),))
        db.execute("INSERT INTO reflections VALUES ('fr:x', 'unchanged')")
        manual = tmp_path / "no-manual-log"
        with db:
            history, events = configure_transport(db, json.dumps(prior), current, manual)
        assert history == [TRANSPORT_ERRORS, installed]
        assert events[-1]["retained_reflections"] == 1
        assert "diagnostics only" in events[-1]["reason"]
        assert db.execute("SELECT * FROM reflections").fetchall() == [("fr:x", "unchanged")]
        with pytest.raises(ValueError, match="Inputs changed"), db:
            configure_transport(db, json.dumps(current), {**current, "model": "other"}, manual)


@pytest.mark.parametrize("step", [0, 1, 2, 3, 4, 5])
def test_native_recovery_upgrade_matches_exact_helper_and_keeps_previous_results(tmp_path, step):
    from hashlib import sha256
    from pathlib import Path
    from spp_mvp import codex_teacher
    from spp_mvp.reflection_transport import (
        ANCILLARY_CATALOG_DISCARD, CORROBORATED_WEBSOCKET_TRACE, LIFECYCLE_DIAGNOSTICS, NATIVE_PREWARM_AND_RATE_LIMIT,
        NATIVE_RECOVERY, NATIVE_WARNING_DISCARD, STRUCTURED_NATIVE_RECOVERY,
    )
    assert sha256(Path(codex_teacher.__file__).read_bytes()).hexdigest() == NATIVE_WARNING_DISCARD
    previous, current, reason = [
        (LIFECYCLE_DIAGNOSTICS, NATIVE_RECOVERY, "WebSocket"),
        (NATIVE_RECOVERY, STRUCTURED_NATIVE_RECOVERY, "event origin"),
        (STRUCTURED_NATIVE_RECOVERY, CORROBORATED_WEBSOCKET_TRACE, "stderr trace"),
        (CORROBORATED_WEBSOCKET_TRACE, NATIVE_PREWARM_AND_RATE_LIMIT, "prewarm"),
        (NATIVE_PREWARM_AND_RATE_LIMIT, ANCILLARY_CATALOG_DISCARD, "catalog"),
        (ANCILLARY_CATALOG_DISCARD, NATIVE_WARNING_DISCARD, "unresolved native"),
    ][step]
    old = {"teacher_sha256": previous, "model": "gpt-6.1-terra"}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE settings (payload TEXT)")
        db.execute("CREATE TABLE reflections (doc_id TEXT, payload TEXT)")
        db.execute("INSERT INTO settings VALUES (?)", (json.dumps(old),))
        db.execute("INSERT INTO reflections VALUES ('en:0','retained')")
        with db:
            hashes, audit = configure_transport(db, json.dumps(old), {**old, "teacher_sha256": current},
                                                tmp_path / "no-manual-log")
        assert hashes == [previous, current]
        assert audit[-1]["retained_reflections"] == 1
        assert reason in audit[-1]["reason"]
        assert db.execute("SELECT * FROM reflections").fetchall() == [("en:0", "retained")]
