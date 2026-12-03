"""Allowlisted operational Codex CLI fixes for the standalone bilingual reflection cache."""

import json
from datetime import UTC, datetime


# These revisions use the same model request, CLI flags, output schema and prompts.
# Only operational failure handling and redacted diagnostics changed.
INITIAL = "f75996f9a22dae0102efbec341933202ec63a6e041aa8b9c0cca0b32a36cfb1c"
ACTION_ERRORS = "9645bcd978df350671490bb83460937a15449f9536370de23da07bc7817770d3"
TRANSPORT_ERRORS = "25b14da51c72dfba6bead83747cbae0ec3331a0990ff271d440d8526fa234a15"
LIFECYCLE_DIAGNOSTICS = "2ab6e7265ff1fc12ed7f43bce0492f2efdef4b886a347f6cabf0f7ecbb35e67b"
NATIVE_RECOVERY = "fe6a11de340c64a968a9ae1391912296f6c85cacf72c715c689bc9a432e5dd6f"
STRUCTURED_NATIVE_RECOVERY = "dd8d5bd4cf297584a4421aa616c445f43868c6d666e2d79e5c00af134b0aeb4a"
CORROBORATED_WEBSOCKET_TRACE = "f9ea4903dfd38112762d78cfd1438c390272f05f419871c4af29bd8080414f7f"
NATIVE_PREWARM_AND_RATE_LIMIT = "bc54f398bb143b7ea79066d761bc3792d20a595602cd13f667dfaf659f0dee2b"
ANCILLARY_CATALOG_DISCARD = "6757d4eedbd56c24aa0ad61896d28e137ed91c95e004568e23590d7c8d146bae"
NATIVE_WARNING_DISCARD = "cd6925a3cda05d3754d19af0933e04de71a4e78f7ffc78ec043f4c9bd7b88f80"
UPGRADES = {
    (INITIAL, ACTION_ERRORS),
    (ACTION_ERRORS, TRANSPORT_ERRORS),
    (INITIAL, TRANSPORT_ERRORS),
    (INITIAL, LIFECYCLE_DIAGNOSTICS),
    (ACTION_ERRORS, LIFECYCLE_DIAGNOSTICS),
    (TRANSPORT_ERRORS, LIFECYCLE_DIAGNOSTICS),
    (INITIAL, NATIVE_RECOVERY),
    (ACTION_ERRORS, NATIVE_RECOVERY),
    (TRANSPORT_ERRORS, NATIVE_RECOVERY),
    (LIFECYCLE_DIAGNOSTICS, NATIVE_RECOVERY),
    (INITIAL, STRUCTURED_NATIVE_RECOVERY),
    (ACTION_ERRORS, STRUCTURED_NATIVE_RECOVERY),
    (TRANSPORT_ERRORS, STRUCTURED_NATIVE_RECOVERY),
    (LIFECYCLE_DIAGNOSTICS, STRUCTURED_NATIVE_RECOVERY),
    (NATIVE_RECOVERY, STRUCTURED_NATIVE_RECOVERY),
    *((previous, CORROBORATED_WEBSOCKET_TRACE) for previous in (
        INITIAL, ACTION_ERRORS, TRANSPORT_ERRORS, LIFECYCLE_DIAGNOSTICS,
        NATIVE_RECOVERY, STRUCTURED_NATIVE_RECOVERY,
    )),
    *((previous, NATIVE_PREWARM_AND_RATE_LIMIT) for previous in (
        INITIAL, ACTION_ERRORS, TRANSPORT_ERRORS, LIFECYCLE_DIAGNOSTICS,
        NATIVE_RECOVERY, STRUCTURED_NATIVE_RECOVERY, CORROBORATED_WEBSOCKET_TRACE,
    )),
    *((previous, ANCILLARY_CATALOG_DISCARD) for previous in (
        INITIAL, ACTION_ERRORS, TRANSPORT_ERRORS, LIFECYCLE_DIAGNOSTICS, NATIVE_RECOVERY,
        STRUCTURED_NATIVE_RECOVERY, CORROBORATED_WEBSOCKET_TRACE, NATIVE_PREWARM_AND_RATE_LIMIT,
    )),
    *((previous, NATIVE_WARNING_DISCARD) for previous in (
        INITIAL, ACTION_ERRORS, TRANSPORT_ERRORS, LIFECYCLE_DIAGNOSTICS, NATIVE_RECOVERY,
        STRUCTURED_NATIVE_RECOVERY, CORROBORATED_WEBSOCKET_TRACE, NATIVE_PREWARM_AND_RATE_LIMIT,
        ANCILLARY_CATALOG_DISCARD,
    )),
}


def configure_transport(db, saved, settings, manual_log):
    """Initialize or upgrade settings inside the caller's open SQLite transaction."""
    stamp = json.dumps(settings, sort_keys=True)
    db.execute("CREATE TABLE IF NOT EXISTS transport_transitions (event TEXT NOT NULL)")
    events = [json.loads(row[0]) for row in db.execute("SELECT event FROM transport_transitions ORDER BY rowid")]
    expected = settings["teacher_sha256"]
    if saved is None:
        if events or manual_log.exists():
            raise ValueError("Transport history exists without its original generator settings")
        db.execute("INSERT INTO settings VALUES (?)", (stamp,))
        return [expected], []

    old = json.loads(saved)
    previous = old.get("teacher_sha256")
    if old != {**settings, "teacher_sha256": previous} or (
        previous != expected and (previous, expected) not in UPGRADES
    ):
        raise ValueError("Inputs changed. Use a new run directory to generate a different experiment.")
    retained, = db.execute("SELECT COUNT(*) FROM reflections").fetchone()
    if not events and manual_log.exists():
        # Import the recorded initial live repair exactly once. Subsequent reconciled
        # runs inherit the SQLite audit through backup even when the corpus hash changes.
        lines = [json.loads(line) for line in manual_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) != 1:
            raise ValueError("Unexpected manual Codex transport history")
        record = lines[0]
        count = record.get("retained_completed_reflections")
        if (
            previous != ACTION_ERRORS or record.get("new_teacher_sha256") != previous
            or record.get("previous_settings") != {**old, "teacher_sha256": INITIAL}
            or type(count) is not int or not 0 <= count <= retained
        ):
            raise ValueError("Manual Codex transport audit does not match this saved run")
        event = {
            "from_sha256": INITIAL, "to_sha256": ACTION_ERRORS, "at": record["at"],
            "retained_reflections": count, "source": "transport-update.jsonl",
        }
        db.execute("INSERT INTO transport_transitions VALUES (?)", (json.dumps(event),))
        events.append(event)
    if events and events[-1]["to_sha256"] != previous:
        raise ValueError("Codex transport history does not match the saved helper")
    if previous != expected:
        event = {
            "from_sha256": previous, "to_sha256": expected,
            "at": datetime.now(UTC).isoformat(), "retained_reflections": retained,
            "source": "allowlisted-upgrade",
        }
        if (previous, expected) == (TRANSPORT_ERRORS, LIFECYCLE_DIAGNOSTICS):
            event["reason"] = "Opt-in redacted CLI lifecycle diagnostics only."
        if expected == NATIVE_RECOVERY:
            event["reason"] = "Recognize verified native WebSocket recovery with valid final output."
        if expected == STRUCTURED_NATIVE_RECOVERY:
            event["reason"] = "Verify native retry event origin, provider detail and order against the completed turn."
        if expected == CORROBORATED_WEBSOCKET_TRACE:
            event["reason"] = "Corroborate the native WebSocket handshake stderr trace against verified JSONL recovery."
        if expected == NATIVE_PREWARM_AND_RATE_LIMIT:
            event["reason"] = "Recognize verified prewarm and transient retries, and distinguish ordinary request throttling."
        if expected == ANCILLARY_CATALOG_DISCARD:
            event["reason"] = "Report discarded completed annotations with an isolated ancillary model catalog error."
        if expected == NATIVE_WARNING_DISCARD:
            event["reason"] = "Discard completed annotations with unresolved native transport diagnostics and no independent restriction."
        db.execute("INSERT INTO transport_transitions VALUES (?)", (json.dumps(event),))
        db.execute("UPDATE settings SET payload = ?", (stamp,))
        events.append(event)
    hashes = [events[0]["from_sha256"], *(e["to_sha256"] for e in events)] if events else [expected]
    return hashes, events
