import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from spp_mvp import codex_teacher, recover_english_safety as recovery
from spp_mvp.data import digest, text_digest
from spp_mvp.wildchat_pairs import save_pool


class CompletedTurnMigrationTest(TestCase):
    def test_requires_exact_evidence_quarantines_both_and_preserves_new_stop(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "wildchat"
            en = folder / "provisional/safety-en-originals.jsonl"
            ordered = sorted((str(i) for i in range(58)), key=text_digest)
            save_pool(
                en, ({"id": key} for key in ordered), {"selection_sha256": "selection"}
            )
            log = run / "logs/en-safety-replies.log"
            log.parent.mkdir()
            log.write_text("exact previously audited diagnostics")
            stop = folder / "safety-generation-stop.json"
            stop.write_text("exact original marker")
            config = {
                "source_sha256": digest(en),
                "selection_sha256": "selection",
                "model": "gpt-6.1-terra",
                "reasoning_effort": "medium",
            }
            with closing(sqlite3.connect(folder / "safety-progress.sqlite3")) as db:
                db.execute("CREATE TABLE config (id INTEGER PRIMARY KEY, value TEXT)")
                db.execute("INSERT INTO config VALUES(2,?)", (json.dumps(config),))
                db.execute(
                    "CREATE TABLE replies(id TEXT PRIMARY KEY, status TEXT, text TEXT, usage TEXT)"
                )
                db.executemany(
                    "INSERT INTO replies VALUES (?,'ok','output',NULL)",
                    ((key,) for key in ordered[:54]),
                )
                db.commit()
                with (
                    patch.multiple(
                        recovery,
                        LOG_SHA=digest(log),
                        STOP_SHA=digest(stop),
                        ENGLISH_SHA=digest(en),
                        EXCLUDED=tuple(ordered[54:56]),
                    ),
                    patch.object(
                        recovery.reflection_transport,
                        "NATIVE_RECOVERY",
                        digest(Path(codex_teacher.__file__)),
                        create=True,
                    ),
                ):
                    with (
                        patch.object(
                            recovery.reflection_transport,
                            "NATIVE_RECOVERY",
                            "different",
                        ),
                        self.assertRaisesRegex(
                            ValueError, "verified native recovery helper"
                        ),
                    ):
                        recovery.recover(run)
                    reviewed = log.read_text()
                    log.write_text("different or terminal 403")
                    with self.assertRaisesRegex(ValueError, "diagnostic evidence"):
                        recovery.recover(run)
                    self.assertTrue(stop.exists())
                    self.assertEqual(
                        db.execute("SELECT COUNT(*) FROM replies").fetchone()[0], 54
                    )
                    log.write_text(reviewed)
                    recovery.recover(run)
                    recovery.recover(run)
                    self.assertFalse(stop.exists())
                    archive = en.parent / "recovered-20261203"
                    self.assertEqual(digest(archive / stop.name), recovery.STOP_SHA)
                    self.assertEqual(digest(archive / log.name), recovery.LOG_SHA)
                    self.assertEqual(
                        set(
                            db.execute(
                                "SELECT id,text FROM replies WHERE status='discarded_recovered_turn'"
                            )
                        ),
                        {(key, None) for key in ordered[54:56]},
                    )
                    stop.write_text("new terminal 403")
                    with self.assertRaisesRegex(ValueError, "stop or input"):
                        recovery.recover(run)
                    self.assertEqual(stop.read_text(), "new terminal 403")
