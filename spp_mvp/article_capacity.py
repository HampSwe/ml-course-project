"""Durable request-rate cooldowns for article inputs with uncertain outputs."""

import hashlib
import math
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


class ArticleRateCooldown(RuntimeError):
    def __init__(self, until):
        self.until = until
        super().__init__(
            f"Article request-rate cooldown until {datetime.fromtimestamp(until, UTC).isoformat()}"
        )


@dataclass(frozen=True)
class RateLimitedInput:
    retry_after: float | None


def has_table(db, name):
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
    )


def rates(db):
    if not has_table(db, "article_rate_limits"):
        return []
    return db.execute(
        "SELECT doc_id,resume_at,workers_after,level FROM article_rate_limits ORDER BY occurred_at,doc_id"
    ).fetchall()


def record_rate_limit(
    db, key, prefix, workers, evidence, *, retry_after=None, stopped=None
):
    db.execute("""CREATE TABLE IF NOT EXISTS article_rate_limits(
        doc_id TEXT PRIMARY KEY, prefix_sha256 TEXT NOT NULL, occurred_at REAL NOT NULL, resume_at REAL NOT NULL,
        workers_after INTEGER NOT NULL, level INTEGER NOT NULL, retry_after REAL, evidence TEXT NOT NULL)""")
    saved = rates(db)
    for k, end, ceiling, _ in saved:
        if k == key:
            return end, ceiling
    when = time.time() if stopped is None else stopped
    if retry_after is not None and (not math.isfinite(retry_after) or retry_after <= 0):
        raise ValueError("Invalid provider Retry-After")
    if saved and when < max(row[1] for row in saved):
        # Concurrent failures from the same dispatch batch share a single backoff.
        end = max(max(row[1] for row in saved), when + (retry_after or 0))
        ceiling = min(row[2] for row in saved)
        level = max(row[3] for row in saved)
    else:
        level = min(5, 1 + max((row[3] for row in saved), default=0))
        default = min(3600, 300 * 2 ** (level - 1))
        jitter = (
            int.from_bytes(hashlib.sha256(f"{key}|{when}".encode()).digest()[:4], "big")
            / 2**32
        )
        end = when + (
            retry_after if retry_after is not None else default * (1 + 0.20 * jitter)
        )
        ceiling = max(1, min([workers, *(r[2] for r in saved)]) // 2)
    db.execute(
        "INSERT INTO article_rate_limits VALUES (?,?,?,?,?,?,?,?)",
        (key, prefix, when, end, ceiling, level, retry_after, evidence),
    )
    return end, ceiling


def effective_workers(db, requested):
    saved = rates(db)
    if saved and (end := max(r[1] for r in saved)) > time.time():
        raise ArticleRateCooldown(end)
    return min([requested, *(r[2] for r in saved)])


def record_legacy_rate_limit(run):
    """Identify the one missing dispatch in the reviewed mixed worker run; never clear its 403."""
    import fcntl
    import json
    import re

    from spp_mvp.article_quarantine import (
        CACHE,
        CHECKPOINT_LOG,
        incident_marker,
        incident_rows,
        prefix_hash,
    )
    from spp_mvp.data import digest, read_rows, write_rows

    run = Path(run).resolve()
    previous = incident_rows(run)[-1]
    log = run / CHECKPOINT_LOG
    marker = incident_marker(run, previous["sequence"] + 1)
    stop = json.loads(marker.read_text())
    if (
        stop.get("source_log") != str(log)
        or stop.get("lane") != "articles-remaining"
        or stop.get("action") != "generate"
        or stop.get("http_status") != 403
    ):
        raise ValueError("Unrecognized mixed incident marker")
    docs = {
        x["doc_id"]: x
        for x in read_rows(run / "corpus.jsonl")
        if x["annotated"] and x["split"] == "train"
    }
    with (
        (run / "reflections/.bilingual.lock").open("a") as lock,
        closing(sqlite3.connect(run / CACHE)) as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("BEGIN IMMEDIATE")
        label = "legacy_unique_gap:" + digest(marker) + ":" + digest(log)
        if has_table(db, "article_rate_limits"):
            existing = db.execute(
                "SELECT doc_id,resume_at,workers_after FROM article_rate_limits WHERE evidence=?",
                (label,),
            ).fetchone()
            if existing:
                return existing
        with log.open("rb") as stream:
            stream.seek(previous["log_bytes"])
            segment = stream.read().decode().splitlines()
        quota = [s for s in segment if s.startswith("Codex diagnostic category=quota ")]
        if (
            len(quota) != 1
            or not quota[0].startswith(
                "Codex diagnostic category=quota http=429 signatures=too many requests,model provider_restriction=quota "
            )
            or "schema_valid=True" not in quota[0]
            or "turn_completed=True turn_failed=False" not in quota[0]
        ):
            raise ValueError(
                "Cannot identify one rate-limited historical completed response"
            )
        commands = [
            s for s in segment if "] uv run " in s and "spp_mvp.data generate --" in s
        ]
        concurrency = (
            re.search(r"--concurrency (\d+)\b", commands[0])
            if len(commands) == 1
            else None
        )
        if not concurrency:
            raise ValueError("Cannot verify the previous worker concurrency")
        accepted = {k for (k,) in db.execute("SELECT doc_id FROM reflections")}
        refused = {k for (k,) in db.execute("SELECT doc_id FROM refusals")}
        done = accepted | refused
        ordered = list(docs)
        frontier = max(i for i, k in enumerate(ordered) if k in done)
        gaps = [k for k in ordered[: frontier + 1] if k not in done]
        if (
            len(gaps) != 1
            or accepted & refused
            or not set(previous["accepted_ids"]) <= accepted
            or not set(previous["excluded_prefixes"]) <= refused
        ):
            raise ValueError(
                "The observed dispatch prefix has no unique uncommitted input"
            )
        key = gaps[0]
        actual = datetime.fromisoformat(stop["detected_at"]).timestamp()
        end, ceiling = record_rate_limit(
            db,
            key,
            prefix_hash(docs[key]),
            int(concurrency.group(1)),
            label,
            stopped=actual,
        )
        db.execute(
            "INSERT INTO article_exclusions VALUES (?,'unverified_after_rate_limit')",
            (key,),
        )
        db.execute("INSERT INTO refusals VALUES (?)", (key,))
        db.commit()
        refused.add(key)
        reasons = dict(db.execute("SELECT doc_id,reason FROM article_exclusions"))
        write_rows(
            run / "reflections/bilingual.refusals.jsonl",
            (
                {
                    "doc_id": k,
                    "language": docs[k]["language"],
                    **({"reason": reasons[k]} if k in reasons else {}),
                }
                for k in sorted(refused)
            ),
        )
    return key, end, ceiling
