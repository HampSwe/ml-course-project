"""Retire the single audited English safety-reply stop from 2026-12-03."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from spp_mvp import codex_teacher, reflection_transport
from spp_mvp.data import digest, read_rows, text_digest, write_file, write_rows
from spp_mvp.wildchat_pairs import read_metadata, stage_lock

# Two completed CLI turns each logged four reconnects and a native WebSocket
# fallback. Their final messages were discarded by the old client. These hashes
# bind this one-time operation to those exact diagnostics and that exact marker.
LOG_SHA = "0602c9f4a01f464b4a06ebdc6cdb734d9719e71475aef7d9202030e9ba7bf199"
STOP_SHA = "ceebf0f85c21e19ad5df72d0db0b56ecced042b6a4aa1beb1099270e53bcbdd6"
ENGLISH_SHA = "653f4d39b4b4d9d9277684c1db752a740d2cc8b31fec861c3d529a99acf125cd"
EXCLUDED = (
    "safety:wildguardmix:57291",
    "safety:wildjailbreak:wjb-adversarial_harmful-71390",
)


def recover(run):
    folder = run / "wildchat"
    stop = folder / "safety-generation-stop.json"
    archive = folder / "provisional" / "recovered-20261203"
    with stage_lock(folder, "generate-safety"):
        helper = digest(Path(codex_teacher.__file__))
        if helper != getattr(reflection_transport, "NATIVE_RECOVERY", None):
            raise ValueError("The verified native recovery helper is required")
        log = run / "logs/en-safety-replies.log"
        en = folder / "provisional/safety-en-originals.jsonl"
        archived_stop = archive / stop.name
        archived_log = archive / log.name
        marker = stop if stop.is_file() else archived_stop
        if digest(marker) != STOP_SHA or digest(en) != ENGLISH_SHA:
            raise ValueError(
                "The original English stop or input no longer matches the reviewed incident"
            )
        if archived_stop.is_file() and stop.exists():
            raise ValueError("Another English stop exists after the reviewed incident")
        evidence = archived_log if archived_log.is_file() else log
        if digest(evidence) != LOG_SHA:
            raise ValueError(
                "English diagnostic evidence differs from the reviewed completed-turn log"
            )
        meta = read_metadata(en)
        with closing(
            sqlite3.connect(
                (folder / "safety-progress.sqlite3").resolve().as_uri() + "?mode=rw",
                uri=True,
            )
        ) as db:
            db.execute("BEGIN IMMEDIATE")
            cfg = json.loads(
                db.execute("SELECT value FROM config WHERE id=2").fetchone()[0]
            )
            if (
                cfg["source_sha256"] != ENGLISH_SHA
                or cfg["selection_sha256"] != meta["selection_sha256"]
                or (cfg["model"], cfg["reasoning_effort"])
                != ("gpt-6.1-terra", "medium")
            ):
                raise ValueError(
                    "The saved English ledger does not match the reviewed inputs and teacher"
                )
            saved = dict(db.execute("SELECT id,status FROM replies"))
            if archived_stop.is_file():
                if not all(
                    saved.get(key) == "discarded_recovered_turn" for key in EXCLUDED
                ):
                    raise ValueError(
                        "Previously archived incident has lost its source exclusions"
                    )
                return
            order = sorted((r["id"] for r in read_rows(en)), key=text_digest)
            # Started with zero saved. The final progress line is 54 successes
            # and two failures, and pending work is submitted in digest order.
            prior = {key: "ok" for key in order[:54]}
            excluded = {key: "discarded_recovered_turn" for key in EXCLUDED}
            if tuple(order[54:56]) != EXCLUDED or saved not in (
                prior,
                prior | excluded,
            ):
                raise ValueError(
                    "The reviewed attempts cannot be reconciled to the English ledger"
                )
            # Record the evidence and both exclusions before moving the active
            # marker. An interruption before rename leaves the original stop active.
            if not archived_log.is_file():
                write_file(archived_log, [log.read_text()])
            if digest(archived_log) != LOG_SHA:
                raise ValueError("Archived English diagnostic evidence does not match")
            write_rows(
                archive / "audit.json",
                [
                    {
                        "operation": "English safety replies",
                        "stop_sha256": STOP_SHA,
                        "diagnostics_sha256": LOG_SHA,
                        "teacher_sha256": helper,
                        "source_sha256": ENGLISH_SHA,
                        "selection_sha256": cfg["selection_sha256"],
                        "retained_ok": 54,
                        "discarded_recovered_turns": list(EXCLUDED),
                        "reason": "Both CLI turns exited successfully with a final message and native transport fallback; their discarded results remain excluded.",
                    }
                ],
            )
            db.executemany(
                "INSERT OR IGNORE INTO replies VALUES (?, 'discarded_recovered_turn', NULL, NULL)",
                ((key,) for key in EXCLUDED),
            )
            db.commit()
            stop.rename(archived_stop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    recover(parser.parse_args().run_dir)
