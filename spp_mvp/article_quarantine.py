"""Seal a uniquely identified, unresolved article 403 and restrict later work to independent IDs."""

import argparse
import fcntl
import hashlib
import json
import re
import shlex
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from spp_mvp.data import digest, read_rows, text_digest, write_rows

AUDIT = "reflections/article-quarantine.json"
CACHE = "reflections/.bilingual.sqlite3"
LOG = "logs/fineweb-transport.log"
MARKER = ".production/denied-articles-generate.json"
CHECKPOINT = "reflections/article-transport-checkpoint.json"
CHECKPOINT_LOG = "logs/production-articles-remaining.log"
CHECKPOINT_MARKER = ".production/denied-articles-remaining-generate.json"
LATER_DENIAL = ".production/denied-articles-after-transport-checkpoint.json"
INCIDENTS = "reflections/article-transport-incidents.jsonl"
# These exact older bytes were reviewed: every redacted diagnostic belongs to
# a completed CLI turn and names only the native reconnect/fallback. None of
# the four discarded model responses is accepted or requested again.
REVIEWED_LOG = "e7e309aa0e5fa2ab7ac5ce30b93c2abd66598f6df193c5010389131c94570af3"
REVIEWED_MARKER = "cb1ad51709e738d29d367d76382710a898bf83c8903295bd9a469a30e504db34"
REVIEWED_ACCEPTED = "ff3b45d1da139ea6357277d2fd8d0f5c9c5076c06aa7eee4891b22b4b84b0fc7"
REVIEWED_DENIALS = "58147ac5f1d722c74cf43ff0bbe586e70b4646181c5e82224226db94b510d61b"


def cache_hash(data, ids):
    checksum = hashlib.sha256()
    for key in sorted(ids):
        checksum.update(
            json.dumps([key, data[key]], ensure_ascii=False).encode() + b"\n"
        )
    return checksum.hexdigest()


def prefix_hash(doc):
    return text_digest(doc["text"][: doc["reflection_position"]])


def base_log_offset(run, checkpoint):
    """Read the original checkpoint's exact verified log prefix."""
    length = checkpoint["log_bytes"]
    if type(length) is not int or length <= 0:
        raise ValueError("Invalid article checkpoint")
    with (run / CHECKPOINT_LOG).open("rb") as stream:
        prefix = stream.read(length)
    if (
        len(prefix) != length
        or hashlib.sha256(prefix).hexdigest() != REVIEWED_LOG
        or digest(run / CHECKPOINT_MARKER) != REVIEWED_MARKER
        or checkpoint["log_sha256"] != REVIEWED_LOG
        or checkpoint["marker_sha256"] != REVIEWED_MARKER
    ):
        raise ValueError("Reviewed article log or denial marker changed")
    return length


def incident_marker(run, number):
    if number == 1:
        return run / LATER_DENIAL
    return run / ".production" / f"denied-article-transport-{number:04d}.json"


def incident_rows(run):
    file = run / INCIDENTS
    return list(read_rows(file)) if file.exists() else []


def receipt_hash(row):
    return text_digest(json.dumps(row, sort_keys=True))


def incident_scope(run, checkpoint, *, db=None, allow_pending=False):
    """Verify the immutable receipts in order against the corresponding marker and log."""
    base_log_offset(run, checkpoint)
    receipts = incident_rows(run)
    if db is not None:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='article_transport_incidents'"
        ).fetchone()
        mirrored = (
            [
                json.loads(p)
                for (p,) in db.execute(
                    "SELECT payload FROM article_transport_incidents ORDER BY seq"
                )
            ]
            if exists
            else []
        )
        if receipts != mirrored:
            raise ValueError("Article incident ledger differs from the cache")
    prior = checkpoint
    with (run / CHECKPOINT_LOG).open("rb") as stream:
        for n, event in enumerate(receipts, 1):
            start, end = prior["log_bytes"], event["log_bytes"]
            if (
                event["sequence"] != n
                or event["previous_receipt_sha256"] != receipt_hash(prior)
                or event["log_start"] != start
                or type(end) is not int
                or end <= start
                or digest(incident_marker(run, n)) != event["marker_sha256"]
            ):
                raise ValueError("Article transport incident lineage or marker changed")
            stream.seek(start)
            chunk = stream.read(end - start)
            if (
                len(chunk) != end - start
                or hashlib.sha256(chunk).hexdigest() != event["log_segment_sha256"]
            ):
                raise ValueError("Article transport incident log changed")
            prior = event
    if not allow_pending and incident_marker(run, len(receipts) + 1).exists():
        raise ValueError("A later article access denial has not been reviewed")
    return prior


def reviewed_log_offset(run, checkpoint):
    return incident_scope(run, checkpoint)["log_bytes"]


def check_article_quota(run, offset, db=None, *, folder=None):
    import time

    from spp_mvp.article_capacity import ArticleRateCooldown, has_table, rates
    from spp_mvp.production_run import log_lines

    cache = (folder or run) / CACHE
    if db is None and cache.exists():
        with closing(
            sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
        ) as local:
            return check_article_quota(run, offset, local)
    tracked = rates(db) if db is not None else []
    if (
        db is not None
        and has_table(db, "article_quota_stops")
        and db.execute("SELECT 1 FROM article_quota_stops LIMIT 1").fetchone()
    ):
        raise ValueError(
            "Article quota is paused pending a confirmed provider capacity reset"
        )
    rate_lines, typed_rate, quota_exception = 0, False, False
    for line in log_lines(run / CHECKPOINT_LOG, action="generate", offset=offset):
        if line.startswith("Codex diagnostic category=quota "):
            if (
                "http=429 " in line
                and "too many requests" in line
                and not any(
                    word in line
                    for word in ("usage limit", "insufficient_quota", "quota exceeded")
                )
            ):
                rate_lines += 1
            else:
                raise ValueError(
                    "Article quota is paused pending a confirmed provider capacity reset"
                )
        elif line.startswith("spp_mvp.codex_teacher.CodexRateLimit:"):
            typed_rate = True
        elif line.startswith("spp_mvp.codex_teacher.CodexQuotaError:"):
            quota_exception = True
    if quota_exception or rate_lines > len(tracked) or (typed_rate and not tracked):
        raise ValueError(
            "Article quota is paused pending a confirmed provider capacity reset"
        )
    if tracked and (until := max(row[1] for row in tracked)) > time.time():
        raise ArticleRateCooldown(until)


COMPLETED_STDERR_EVENT = (
    "Codex diagnostic category=auth http=403 signatures=forbidden,websocket,http provider_restriction=unspecified "
    "cli_exit=0 turn_completed=True turn_failed=False final_message_present=True schema_valid=True "
    "diagnostic_shapes=fallback.generic_status,retry.generic_status late_diagnostic=False "
    "after_completion=False unknown_event=False tool_attempt=False stderr_alert=True"
)
LEGACY_ACCESS_EXCEPTION = (
    "spp_mvp.codex_teacher.CodexAuthError: Codex authentication or access denied. "
    "Check ChatGPT login and model access. Category=auth, HTTP=403."
)


def validate_discarded_turns(chunk, newly_denied, run, *, native_fallback=False):
    """Match the complete old classifier report, never an isolated 'turn completed' flag."""
    from spp_mvp.production_run import FORBIDDEN, WIDE_RESTRICTION

    lines = chunk.decode("utf-8").splitlines()
    commands = [
        shlex.split(line.partition("] ")[2])
        for line in lines
        if line.startswith("[") and "] uv run " in line
    ]
    model_commands = [cmd for cmd in commands if "constitutions" not in cmd]
    if len(model_commands) != 1:
        raise ValueError("Incident must cover one article generation command")
    cmd = model_commands[0]
    if cmd[:8] != [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-u",
        "-m",
        "spp_mvp.data",
        "generate",
    ] or any(
        flag not in cmd
        or cmd.index(flag) + 1 >= len(cmd)
        or cmd[cmd.index(flag) + 1] != value
        for flag, value in (
            ("--run-dir", str(run)),
            ("--article-quarantine-root", str(run)),
            ("--arm", "bilingual"),
            ("--backend", "codex"),
            ("--model", "gpt-6.1-terra"),
        )
    ):
        raise ValueError("Incident is not from the scoped bilingual article generator")
    diagnostics = [line for line in lines if line.startswith("Codex diagnostic ")]
    if native_fallback:
        from collections import Counter

        # Every stderr issue is a plain native WebSocket handshake trace. The
        # parser logs one fallback and N stderr reports for each affected turn.
        events = Counter()
        for line in diagnostics:
            match = re.fullmatch(
                r"Codex diagnostic category=(unknown http=none signatures=falling back from websocket,websocket,http"
                r"|auth http=403 signatures=forbidden,websocket,http) provider_restriction=unspecified "
                r"cli_exit=0 turn_completed=True turn_failed=False final_message_present=True schema_valid=True "
                r"diagnostic_shapes=fallback\.other_status,retry\.generic_status late_diagnostic=False "
                r"after_completion=False unknown_event=False tool_attempt=False stderr_alert=True "
                r"stderr_shapes=uncorroborated_websocket "
                r"stderr_trace_meta=responses_websocket\.error\.http403_True\.ws_spine_True\.generic "
                r"stderr_alert_lines=([1-9][0-9]*) stderr_additional_alert=(True|False)",
                line,
            )
            if not match or (int(match[2]) > 1) != (match[3] == "True"):
                raise ValueError(
                    "Unresolved provider diagnostic outside native WebSocket trace reports"
                )
            events[match[1].split()[0], int(match[2])] += 1
        counts = {n for _, n in events}
        matched = sum(events["unknown", n] for n in counts) == len(
            newly_denied
        ) and all(events["auth", n] == n * events["unknown", n] for n in counts)
    else:
        matched = diagnostics == [COMPLETED_STDERR_EVENT] * len(newly_denied)
    if (
        not newly_denied
        or not matched
        or lines.count(LEGACY_ACCESS_EXCEPTION) != 1
        or not lines
        or lines[-1]
        not in {"While generating a reflection for " + k for k in newly_denied}
    ):
        raise ValueError(
            "No one-to-one match between discarded completed native turns and the denied article IDs"
        )
    for line in lines:
        if line in diagnostics or line == LEGACY_ACCESS_EXCEPTION:
            continue
        if (
            FORBIDDEN.search(line)
            or WIDE_RESTRICTION.search(line)
            or re.search(
                r"(?i)\b(?:http(?:/[0-9.]+)?[ :=]+[45]\d\d|status(?: code)?[ :=]+[45]\d\d|provider_restriction=|Transport markers:|CodexQuotaError:|"
                r"CodexAuthError:|TeacherRefusal:|CodexTeacherError:|quota exceeded|rate limit exceeded)",
                line,
            )
        ):
            raise ValueError(
                "Article log also contains another restriction or unresolved provider diagnostic"
            )


def seal_completed_turn_incident(run):
    """Record independent inputs after reviewing a known parser's discarded CLI turns, offline."""
    from spp_mvp.production_run import wide_restriction
    from spp_mvp.reflection_transport import (
        ANCILLARY_CATALOG_DISCARD,
        CORROBORATED_WEBSOCKET_TRACE,
        STRUCTURED_NATIVE_RECOVERY,
    )

    run = Path(run).resolve()
    corpus = run / "corpus.jsonl"
    baseline = json.loads((run / CHECKPOINT).read_text())
    if digest(corpus) != baseline["corpus_sha256"] or wide_restriction(run):
        raise ValueError(
            "Article corpus changed or a broader provider restriction is present"
        )
    docs = {
        r["doc_id"]: r
        for r in read_rows(corpus)
        if r["annotated"] and r["split"] == "train"
    }
    with (
        (run / "reflections/.bilingual.lock").open("a") as lock,
        closing(sqlite3.connect(run / CACHE)) as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS article_transport_incidents(seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
        )
        durable = [
            json.loads(p)
            for (p,) in db.execute(
                "SELECT payload FROM article_transport_incidents ORDER BY seq"
            )
        ]
        disk = incident_rows(run)
        if durable != disk:
            if len(durable) != len(disk) + 1 or durable[:-1] != disk:
                raise ValueError("Inconsistent article incident cache and ledger")
            # A crash after committing SQLite may interrupt publishing its exact mirror.
            write_rows(run / INCIDENTS, durable)
        prior = incident_scope(run, baseline, db=db, allow_pending=True)
        number = len(durable) + 1
        marker = incident_marker(run, number)
        if not marker.exists() and durable:
            return prior
        stop = json.loads(marker.read_text())
        log = run / CHECKPOINT_LOG
        if (
            stop.get("lane"),
            stop.get("action"),
            stop.get("http_status"),
            stop.get("source_log"),
        ) != ("articles-remaining", "generate", 403, str(log)):
            raise ValueError("Incident is not the scoped article worker's own stop")
        stored = json.loads(
            db.execute(
                "SELECT payload FROM article_transport_checkpoint WHERE id=1"
            ).fetchone()[0]
        )
        settings = json.loads(db.execute("SELECT payload FROM settings").fetchone()[0])
        if (
            stored != baseline
            or settings["corpus_sha256"] != baseline["corpus_sha256"]
            or settings["teacher_sha256"]
            not in (
                STRUCTURED_NATIVE_RECOVERY,
                CORROBORATED_WEBSOCKET_TRACE,
                ANCILLARY_CATALOG_DISCARD,
            )
        ):
            raise ValueError("Unrecognized article source parser or checkpoint")
        accepted = dict(db.execute("SELECT doc_id,payload FROM reflections"))
        denied = {k for (k,) in db.execute("SELECT doc_id FROM article_access_denials")}
        refused = {k for (k,) in db.execute("SELECT doc_id FROM refusals")}
        prior_ok = set(prior["accepted_ids"])
        prior_denied = set(prior["historical_denial_ids"])
        fresh = denied - prior_denied
        reasons = dict(db.execute("SELECT doc_id,reason FROM article_exclusions"))
        done = accepted.keys() | refused
        if (
            not prior_ok <= accepted.keys()
            or cache_hash(accepted, prior_ok) != prior["accepted_sha256"]
            or not prior_denied <= denied
            or not denied <= refused
            or not set(prior["excluded_prefixes"]) <= refused
            or accepted.keys() & refused
            or set(list(docs)[: len(done)]) != done
            or not fresh
            or any(reasons.get(k) != "access_denied" for k in fresh)
        ):
            raise ValueError(
                "Article decision history no longer accounts for each dispatched input"
            )
        start = prior["log_bytes"]
        with log.open("rb") as stream:
            stream.seek(start)
            chunk = stream.read()
        review = {}
        if settings["teacher_sha256"] == STRUCTURED_NATIVE_RECOVERY:
            validate_discarded_turns(chunk, fresh, run)
        elif settings["teacher_sha256"] == ANCILLARY_CATALOG_DISCARD:
            # Previously audited non-transport exclusions can share the combined
            # log. Remove only their exact verified spans before checking this incident.
            filtered = chunk
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='article_ancillary_exclusions'"
            ).fetchone():
                for key, pos, size, expected in db.execute(
                    "SELECT doc_id,log_start,log_bytes,log_segment_sha256 FROM article_ancillary_exclusions "
                    "WHERE log_start>=? ORDER BY log_start DESC",
                    (start,),
                ):
                    off = pos - start
                    if (
                        key not in refused
                        or hashlib.sha256(chunk[off : off + size]).hexdigest()
                        != expected
                    ):
                        raise ValueError(
                            "Intervening ancillary exclusion is not the original verified record"
                        )
                    filtered = filtered[:off] + b"\n" + filtered[off + size :]
            validate_discarded_turns(filtered, fresh, run, native_fallback=True)
            review = {
                "disposition": "Discard completed native transport warnings without using or retrying their source rows."
            }
        else:
            # The old classifier exposed the first stderr callsite but could not
            # identify every other alert. This attestation authorizes independent
            # sources only. Never infer what happened to the discarded outputs.
            inferred = {
                k for k, v in reasons.items() if v == "unverified_after_rate_limit"
            } - set(prior["excluded_prefixes"])
            if (
                hashlib.sha256(chunk).hexdigest()
                != "755c730ee2c4e4e8a5770a5c479a264cba6fd839f6335072475abb26fc807c0d"
                or digest(marker)
                != "24f8b3bb56d7c4b43621b02af464a2b9d075fd05f963226e2785671b96b9df62"
                or len(fresh) != 4
                or len(inferred) != 1
                or not inferred <= refused
            ):
                raise ValueError(
                    "No account and input-scope review for this historical mixed incident"
                )
            (rate_key,) = inferred
            rate = db.execute(
                "SELECT resume_at,workers_after,evidence FROM article_rate_limits WHERE doc_id=?",
                (rate_key,),
            ).fetchone()
            if not rate or not rate[2].startswith("legacy_unique_gap:"):
                raise ValueError(
                    "The independently attributed request rate limit was not recorded"
                )
            review = {
                "disposition": "Indeterminate historical stderr; permanently exclude these inputs and allow only distinct authorized sources.",
                "rate_limited_input_inferred": rate_key,
                "cooldown_until": rate[0],
                "max_workers_after_cooldown": rate[1],
                "account_observation": {
                    "source": "account/rateLimits/read",
                    "at": "2026-12-03T12:51:06+00:00",
                    "ordinaryUsageAllowed": True,
                    "spendControlReached": False,
                    "weekly_used_percent": 44,
                },
            }
        remaining = [k for k in docs if k not in done]
        blocked = {k: prefix_hash(docs[k]) for k in sorted(refused)}
        if not prior["excluded_prefixes"].items() <= blocked.items():
            raise ValueError("Historical article exclusion prefix changed")
        prefixes = set(blocked.values())
        if any(prefix_hash(docs[k]) in prefixes for k in remaining):
            raise ValueError("Untouched article shares an excluded input prefix")
        event = {
            **review,
            "sequence": number,
            "previous_receipt_sha256": receipt_hash(prior),
            "recorded_at": datetime.now(UTC).isoformat(),
            "source_parser_sha256": settings["teacher_sha256"],
            "log_start": start,
            "log_bytes": start + len(chunk),
            "log_segment_sha256": hashlib.sha256(chunk).hexdigest(),
            "marker_sha256": digest(marker),
            "corpus_sha256": baseline["corpus_sha256"],
            "historical_denial_ids": sorted(denied),
            "discarded_this_incident": sorted(fresh),
            "accepted_ids": sorted(accepted),
            "accepted_sha256": cache_hash(accepted, accepted),
            "excluded_prefixes": blocked,
            "remaining_count": len(remaining),
            "remaining_ids_sha256": text_digest("\n".join(remaining)),
        }
        db.execute(
            "INSERT INTO article_transport_incidents VALUES (?,?)",
            (number, json.dumps(event, sort_keys=True)),
        )
        db.commit()
        write_rows(run / INCIDENTS, [*durable, event])
        return event


def seal_transport_checkpoint(run):
    """Freeze the single reviewed legacy incident while holding the corpus writer lock."""
    from spp_mvp.reflection_transport import NATIVE_RECOVERY

    run = Path(run).resolve()
    corpus = run / "corpus.jsonl"
    original = json.loads((run / AUDIT).read_text())
    if original["corpus_sha256"] != digest(corpus):
        raise ValueError("Original article corpus changed")
    docs = {
        r["doc_id"]: r
        for r in read_rows(corpus)
        if r["annotated"] and r["split"] == "train"
    }
    file = run / CHECKPOINT
    with (
        (run / "reflections/.bilingual.lock").open("a") as lock,
        closing(sqlite3.connect(run / CACHE)) as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS article_transport_checkpoint(id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)"
        )
        prior = db.execute(
            "SELECT payload FROM article_transport_checkpoint WHERE id=1"
        ).fetchone()
        if prior:
            result = json.loads(prior[0])
        else:
            accepted = dict(db.execute("SELECT doc_id,payload FROM reflections"))
            denied = {
                k for (k,) in db.execute("SELECT doc_id FROM article_access_denials")
            }
            refused = {k for (k,) in db.execute("SELECT doc_id FROM refusals")}
            previous = json.loads(
                db.execute(
                    "SELECT payload FROM article_quarantine WHERE id=1"
                ).fetchone()[0]
            )
            settings = json.loads(
                db.execute("SELECT payload FROM settings").fetchone()[0]
            )
            done = accepted.keys() | refused
            if (
                previous != original
                or settings.get("teacher_sha256") != NATIVE_RECOVERY
                or digest(run / MARKER) != original["marker_sha256"]
                or digest(run / LOG) != original["log_sha256"]
                or text_digest("\n".join(sorted(denied))) != REVIEWED_DENIALS
                or cache_hash(accepted, accepted) != REVIEWED_ACCEPTED
                or refused
                != denied | {original["excluded_id"], *original["prior_refused_ids"]}
                or accepted.keys() & refused
                or set(list(docs)[: len(done)]) != done
            ):
                raise ValueError(
                    "Article dispatch and the reviewed historical cache differ"
                )
            remaining = [k for k in docs if k not in done]
            prefixes = {k: prefix_hash(docs[k]) for k in sorted(refused)}
            blocked = set(prefixes.values())
            if any(prefix_hash(docs[k]) in blocked for k in remaining):
                raise ValueError(
                    "An untouched article shares the prefix of a historical exclusion"
                )
            result = {
                "recorded_at": datetime.now(UTC).isoformat(),
                "source_parser_sha256": NATIVE_RECOVERY,
                "corpus_sha256": original["corpus_sha256"],
                "log_bytes": (run / CHECKPOINT_LOG).stat().st_size,
                "log_sha256": REVIEWED_LOG,
                "marker_sha256": REVIEWED_MARKER,
                "accepted_ids": sorted(accepted),
                "accepted_sha256": REVIEWED_ACCEPTED,
                "excluded_prefixes": prefixes,
                "historical_denial_ids": sorted(denied),
                "remaining_count": len(remaining),
                "remaining_ids_sha256": text_digest("\n".join(remaining)),
            }
        reviewed_log_offset(run, result)
        if file.exists() and json.loads(file.read_text()) != result:
            raise ValueError(
                "Article transport checkpoint manifest conflicts with its immutable cache row"
            )
        if not prior:
            db.execute(
                "INSERT INTO article_transport_checkpoint VALUES (1,?)",
                (json.dumps(result, sort_keys=True),),
            )
        db.commit()
        if not file.exists():
            write_rows(file, [result])
    return result


def old_failure(run):
    marker = json.loads((run / MARKER).read_text())
    log = run / LOG
    if (
        marker.get("lane"),
        marker.get("action"),
        marker.get("http_status"),
        marker.get("source_log"),
    ) != ("articles", "generate", 403, str(log)):
        raise ValueError("Original article denial marker is inconsistent")
    lines = log.read_text().splitlines()
    transport = [line for line in lines if line.startswith("Transport markers:")]
    keys = [
        line.removeprefix("While generating a reflection for ")
        for line in lines
        if line.startswith("While generating a reflection for ")
    ]
    if (
        transport != ["Transport markers: ['status', '403', 'forbidden']"]
        or len(keys) != 1
        or not re.fullmatch(r"(en|fr):<urn:uuid:[a-f0-9-]{36}>", keys[0])
        or lines[-1] != "While generating a reflection for " + keys[0]
        or not any(
            line.startswith("spp_mvp.codex_teacher.CodexAuthError:") for line in lines
        )
    ):
        raise ValueError(
            "Cannot attribute one unresolved legacy 403 to exactly one article"
        )
    return keys[0]


def seal(run):
    run = Path(run).resolve()
    key = old_failure(run)
    corpus = run / "corpus.jsonl"
    checksum = digest(corpus)
    if (
        json.loads((run / "corpus.metadata.json").read_text())["corpus_sha256"]
        != checksum
    ):
        raise ValueError("Corpus changed")
    docs = {
        r["doc_id"]: r
        for r in read_rows(corpus)
        if r["annotated"] and r["split"] == "train"
    }
    audit_path = run / AUDIT
    with (
        (run / "reflections/.bilingual.lock").open("a") as lock,
        closing(sqlite3.connect(run / CACHE)) as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS article_quarantine(id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)"
        )
        existing = db.execute(
            "SELECT payload FROM article_quarantine WHERE id=1"
        ).fetchone()
        accepted = dict(db.execute("SELECT doc_id,payload FROM reflections"))
        refused = {row[0] for row in db.execute("SELECT doc_id FROM refusals")}
        settings = json.loads(db.execute("SELECT payload FROM settings").fetchone()[0])
        if (
            settings.get("corpus_sha256") != checksum
            or settings.get("backend") != "codex"
            or set(settings.get("constitution_sha256_by_language", {})) != {"en", "fr"}
        ):
            raise ValueError("Expected the original bilingual Codex reflection cache")
        if existing:
            audit = json.loads(existing[0])
            if (
                audit["excluded_id"] != key
                or key not in refused
                or key in accepted
                or audit["marker_sha256"] != digest(run / MARKER)
                or audit["log_sha256"] != digest(run / LOG)
                or audit["corpus_sha256"] != checksum
            ):
                raise ValueError("The original sealed evidence has changed")
        else:
            checkpoint = set(accepted) | refused | {key}
            ordered = list(docs)
            if (
                key in accepted
                or key in refused
                or set(accepted) & refused
                or key not in docs
                or set(ordered[: len(checkpoint)]) != checkpoint
                or len(checkpoint) >= len(docs)
            ):
                raise ValueError(
                    "Cache does not show a complete contiguous dispatch prefix with one uncommitted article"
                )
            fingerprint = prefix_hash(docs[key])
            if sum(prefix_hash(doc) == fingerprint for doc in docs.values()) != 1:
                raise ValueError(
                    "Multiple selected articles share the unresolved article's input"
                )
            audit = {
                "recorded_at": datetime.now(UTC).isoformat(),
                "excluded_id": key,
                "reason": "Original HTTP 403 unresolved; this input is permanently excluded.",
                "excluded_prefix_sha256": fingerprint,
                "marker_sha256": digest(run / MARKER),
                "log_sha256": digest(run / LOG),
                "corpus_sha256": checksum,
                "accepted_ids": sorted(accepted),
                "accepted_sha256": cache_hash(accepted, accepted),
                "prior_refused_ids": sorted(refused),
                "remaining_count": len(docs) - len(checkpoint),
                "remaining_ids_sha256": text_digest(
                    "\n".join(ordered[len(checkpoint) :])
                ),
            }
            db.execute(
                "INSERT INTO article_quarantine VALUES (1, ?)",
                (json.dumps(audit, sort_keys=True),),
            )
            db.execute("INSERT INTO refusals VALUES (?)", (key,))
            refused.add(key)
        if audit_path.exists() and json.loads(audit_path.read_text()) != audit:
            raise ValueError(
                "Existing article quarantine manifest conflicts with this cache"
            )
        db.commit()
        if not audit_path.exists():
            write_rows(audit_path, [audit])
        write_rows(
            run / "reflections/bilingual.refusals.jsonl",
            ({"doc_id": k, "language": docs[k]["language"]} for k in sorted(refused)),
        )
    return audit


def remaining_scope(run, folder, docs, db, corpus_sha, accepted, refused):
    """Called under the reflection writer lock immediately before dispatch."""
    from spp_mvp import codex_teacher, reflection_transport

    installed = digest(Path(codex_teacher.__file__))
    next_parser = getattr(reflection_transport, "STRUCTURED_NATIVE_RECOVERY", None)
    corroborated = getattr(reflection_transport, "CORROBORATED_WEBSOCKET_TRACE", None)
    prewarm = getattr(reflection_transport, "NATIVE_PREWARM_AND_RATE_LIMIT", None)
    catalog = getattr(reflection_transport, "ANCILLARY_CATALOG_DISCARD", None)
    native_discard = getattr(reflection_transport, "NATIVE_WARNING_DISCARD", None)
    if installed not in (
        reflection_transport.NATIVE_RECOVERY,
        next_parser,
        corroborated,
        prewarm,
        catalog,
        native_discard,
    ):
        raise ValueError(
            "Article continuation requires the verified native recovery transport"
        )
    run, folder = run.resolve(), folder.resolve()
    audit = json.loads((run / AUDIT).read_text())
    saved = db.execute("SELECT payload FROM article_quarantine WHERE id=1").fetchone()
    if (
        saved is None
        or json.loads(saved[0]) != audit
        or audit["marker_sha256"] != digest(run / MARKER)
        or audit["log_sha256"] != digest(run / LOG)
    ):
        raise ValueError("Original article 403 evidence changed")
    terminal = {k for (k,) in db.execute("SELECT doc_id FROM article_access_denials")}
    known_terminal = set()
    protected = set(audit["accepted_ids"])
    banned = {audit["excluded_id"], *audit["prior_refused_ids"]}
    blocked_prefixes = {audit["excluded_prefix_sha256"]}
    scope = audit
    if (run / CHECKPOINT).exists():
        from spp_mvp.production_run import contains_403, wide_restriction

        scope = json.loads((run / CHECKPOINT).read_text())
        stored = db.execute(
            "SELECT payload FROM article_transport_checkpoint WHERE id=1"
        ).fetchone()
        if (
            not stored
            or json.loads(stored[0]) != scope
            or installed
            not in (next_parser, corroborated, prewarm, catalog, native_discard)
        ):
            raise ValueError(
                "Article transport checkpoint or corrected classifier mismatch"
            )
        scope = incident_scope(run, scope, db=db)
        if "sequence" in scope and installed not in (
            corroborated,
            prewarm,
            catalog,
            native_discard,
        ):
            raise ValueError(
                "The sealed article incident requires the corrected WebSocket trace classifier"
            )
        if "rate_limited_input_inferred" in scope and installed not in (
            prewarm,
            catalog,
            native_discard,
        ):
            raise ValueError(
                "Historical mixed incident requires the corrected prewarm and rate-limit classifier"
            )
        if scope.get("source_parser_sha256") == catalog and installed != native_discard:
            raise ValueError(
                "Completed native warning receipt requires the scoped discard classifier"
            )
        boundary = scope["log_bytes"]
        check_article_quota(run, boundary, db)
        if contains_403(
            run / CHECKPOINT_LOG, action="generate", offset=boundary
        ) or wide_restriction(run):
            raise ValueError(
                "A subsequent article denial or broader provider restriction requires review"
            )
        known_terminal = set(scope["historical_denial_ids"])
        protected = set(scope["accepted_ids"])
        banned = set(scope["excluded_prefixes"])
        blocked_prefixes = set(scope["excluded_prefixes"].values())
    if terminal != known_terminal:
        raise ValueError(
            "Article continuation encountered a further terminal access denial"
        )
    if (
        not protected <= accepted.keys()
        or cache_hash(accepted, protected) != scope["accepted_sha256"]
    ):
        raise ValueError("Historical accepted article reflections changed")
    pending = docs.keys() - accepted.keys() - refused
    ancillary = {}
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='article_ancillary_exclusions'"
    ).fetchone():
        # Each historical catalog receipt was created before dispatch journaling
        # and binds the exact stderr segment and the retained cache's initial rows.
        with (run / CHECKPOINT_LOG).open("rb") as stream:
            for key, prefix, start, length, log_sha, n, retained_sha in db.execute(
                "SELECT doc_id,prefix_sha256,log_start,log_bytes,log_segment_sha256,accepted_count,accepted_sha256 FROM article_ancillary_exclusions"
            ):
                stream.seek(start)
                retained = dict(
                    db.execute(
                        "SELECT doc_id,payload FROM reflections ORDER BY rowid LIMIT ?",
                        (n,),
                    )
                )
                if (
                    len(retained) != n
                    or cache_hash(retained, retained) != retained_sha
                    or hashlib.sha256(stream.read(length)).hexdigest() != log_sha
                ):
                    raise ValueError(
                        "Historical ancillary exclusion evidence or retained payloads changed"
                    )
                ancillary[key] = prefix
        recorded = {
            k
            for (k,) in db.execute(
                "SELECT doc_id FROM article_exclusions WHERE reason='unverified_model_catalog_warning'"
            )
        }
        if not ancillary.keys() <= recorded:
            raise ValueError("Missing historical article exclusion reasons")
        blocked_prefixes.update(ancillary.values())
    if folder == run:
        if (
            corpus_sha != scope["corpus_sha256"]
            or not (banned | ancillary.keys()) <= refused
        ):
            raise ValueError("Original article corpus or quarantine changed")
        untouched = [key for key in docs if key not in banned and key not in protected]
        if (
            len(untouched) != scope["remaining_count"]
            or text_digest("\n".join(untouched)) != scope["remaining_ids_sha256"]
        ):
            raise ValueError("Remaining article IDs changed")
        allowed = set(untouched)
    else:
        if folder.parent != run / "article-rounds" or not re.fullmatch(
            r"round-\d{4}", folder.name
        ):
            raise ValueError("Unexpected article replacement directory")
        history = folder / "reflections/bilingual.substitutions.jsonl"
        meta = json.loads((folder / "corpus.metadata.json").read_text())
        if (
            digest(history) != meta.get("substitutions_sha256")
            or meta.get("corpus_sha256") != corpus_sha
        ):
            raise ValueError("Replacement article audit changed")
        entries = list(read_rows(history))
        allowed = {r["replacement_id"] for r in entries}
        replaced = {r["refused_id"] for r in entries}
        if not (banned | ancillary.keys()) <= replaced:
            raise ValueError(
                "Historical exclusions are missing from the replacement audit"
            )
        banned |= replaced
        if (
            audit["excluded_id"] not in {r["refused_id"] for r in entries}
            or banned & docs.keys()
        ):
            raise ValueError(
                "Original rejected article missing from replacement audit or still selected"
            )
    if (
        not pending <= allowed
        or pending & banned
        or any(prefix_hash(docs[k]) in blocked_prefixes for k in pending)
    ):
        raise ValueError("Pending article is outside the independent sealed scope")
    return pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--seal-transport-checkpoint", action="store_true")
    modes.add_argument("--seal-completed-turn-incident", action="store_true")
    args = parser.parse_args()
    if args.seal_completed_turn_incident:
        audit = seal_completed_turn_incident(args.run_dir)
    elif args.seal_transport_checkpoint:
        audit = seal_transport_checkpoint(args.run_dir)
    else:
        audit = seal(args.run_dir)
    print(
        f"Preserved {len(audit['accepted_ids'])} accepted articles; {audit['remaining_count']} initially untouched IDs."
    )
