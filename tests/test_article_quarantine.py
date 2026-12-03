import json
import sqlite3
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

from spp_mvp.article_quarantine import (
    AUDIT,
    CACHE,
    CHECKPOINT,
    CHECKPOINT_LOG,
    CHECKPOINT_MARKER,
    COMPLETED_STDERR_EVENT,
    INCIDENTS,
    LATER_DENIAL,
    LEGACY_ACCESS_EXCEPTION,
    LOG,
    MARKER,
    cache_hash,
    check_article_quota,
    incident_marker,
    incident_scope,
    prefix_hash,
    remaining_scope,
    seal,
    seal_completed_turn_incident,
    seal_transport_checkpoint,
)
from spp_mvp.data import (
    _ARTICLE_ACCESS_DENIED,
    _ARTICLE_INVALID_OUTPUT,
    _ARTICLE_QUOTA_STOP,
    codex_reflections,
    digest,
    text_digest,
    write_rows,
)
from spp_mvp.production_run import (
    ARTICLES_REMAINING,
    DATA,
    AccessDenied,
    ArticleTransientError,
    Runner,
    contains_403,
    run_all,
)


class ArticleQuarantineTests(unittest.TestCase):
    def prepare(self, run, size=6):
        keys = [f"en:<urn:uuid:{UUID(int=i)}>" for i in range(size)]
        docs = {
            k: {
                "doc_id": k,
                "language": "en",
                "split": "train",
                "annotated": True,
                "text": f"Article {i} text",
                "reflection_position": 10,
            }
            for i, k in enumerate(keys)
        }
        corpus = run / "corpus.jsonl"
        write_rows(corpus, docs.values())
        checksum = digest(corpus)
        write_rows(run / "corpus.metadata.json", [{"corpus_sha256": checksum}])
        log = run / LOG
        log.parent.mkdir()
        log.write_text(
            "Transport markers: ['status', '403', 'forbidden']\n"
            "spp_mvp.codex_teacher.CodexAuthError: access issue\n"
            f"While generating a reflection for {keys[1]}\n"
        )
        write_rows(
            run / MARKER,
            [
                {
                    "lane": "articles",
                    "action": "generate",
                    "http_status": 403,
                    "source_log": str(log),
                }
            ],
        )
        (run / CACHE).parent.mkdir()
        with closing(sqlite3.connect(run / CACHE)) as db:
            db.executescript(
                "CREATE TABLE settings(payload); CREATE TABLE reflections(doc_id PRIMARY KEY,payload);"
                "CREATE TABLE refusals(doc_id PRIMARY KEY); CREATE TABLE article_access_denials(doc_id PRIMARY KEY);"
            )
            db.execute(
                "INSERT INTO settings VALUES (?)",
                (
                    json.dumps(
                        {
                            "backend": "codex",
                            "corpus_sha256": checksum,
                            "constitution_sha256_by_language": {
                                "en": "sha",
                                "fr": "sha",
                            },
                        }
                    ),
                ),
            )
            db.executemany(
                "INSERT INTO reflections VALUES (?,?)", [(keys[0], "a"), (keys[2], "b")]
            )
            db.execute("INSERT INTO refusals VALUES (?)", (keys[3],))
            db.commit()
        return keys, docs, checksum

    def test_discarded_completed_turns_append_only_a_verified_incident(self):
        from spp_mvp import reflection_transport
        from spp_mvp.production_run import forbidden_evidence

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            run = Path(tmp)
            keys, docs, checksum = self.prepare(run, size=8)
            seal(run)
            log = run / CHECKPOINT_LOG
            log.write_text("previous verified operation\n")
            old_marker = run / CHECKPOINT_MARKER
            old_marker.touch()
            stack.enter_context(
                patch("spp_mvp.article_quarantine.REVIEWED_LOG", digest(log))
            )
            stack.enter_context(
                patch("spp_mvp.article_quarantine.REVIEWED_MARKER", digest(old_marker))
            )
            baseline = {
                "corpus_sha256": checksum,
                "marker_sha256": digest(old_marker),
                "log_bytes": log.stat().st_size,
                "log_sha256": digest(log),
                "historical_denial_ids": [],
                "excluded_prefixes": {
                    k: prefix_hash(docs[k]) for k in (keys[1], keys[3])
                },
                "accepted_ids": [keys[0], keys[2]],
                "accepted_sha256": cache_hash(
                    {keys[0]: "a", keys[2]: "b"}, [keys[0], keys[2]]
                ),
            }
            write_rows(run / CHECKPOINT, [baseline])
            with closing(sqlite3.connect(run / CACHE)) as db:
                db.executescript(
                    "CREATE TABLE article_transport_checkpoint(id PRIMARY KEY,payload);"
                    "CREATE TABLE article_exclusions(doc_id PRIMARY KEY,reason);"
                )
                db.execute(
                    "INSERT INTO article_transport_checkpoint VALUES (1,?)",
                    (json.dumps(baseline),),
                )
                config = json.loads(
                    db.execute("SELECT payload FROM settings").fetchone()[0]
                )
                db.execute(
                    "UPDATE settings SET payload=?",
                    (
                        json.dumps(
                            {
                                **config,
                                "teacher_sha256": reflection_transport.STRUCTURED_NATIVE_RECOVERY,
                            }
                        ),
                    ),
                )
                db.execute("INSERT INTO article_access_denials VALUES (?)", (keys[4],))
                db.execute(
                    "INSERT INTO article_exclusions VALUES (?, 'access_denied')",
                    (keys[4],),
                )
                db.execute("INSERT INTO refusals VALUES (?)", (keys[4],))
                db.execute("INSERT INTO reflections VALUES (?,?)", (keys[5], "new"))
                db.commit()
            stop = {
                "lane": "articles-remaining",
                "action": "generate",
                "http_status": 403,
                "source_log": str(log),
            }
            write_rows(incident_marker(run, 1), [stop])
            head = f"[time] uv run --no-sync python -u -m {DATA} generate --run-dir {run} --article-quarantine-root {run} --arm bilingual --backend codex --model gpt-6.1-terra\n"
            body = (
                COMPLETED_STDERR_EVENT
                + "\n"
                + LEGACY_ACCESS_EXCEPTION
                + "\nWhile generating a reflection for "
                + keys[4]
                + "\n"
            )
            with log.open("a") as out:
                out.write(head + body)
            for bad in (
                body.replace("turn_failed=False", "turn_failed=True"),
                body.replace(
                    "provider_restriction=unspecified",
                    "provider_restriction=workspace_policy",
                ),
                body.replace("schema_valid=True", "schema_valid=False"),
                "HTTP 429 too many requests\n" + body,
            ):
                from spp_mvp.article_quarantine import validate_discarded_turns

                with self.assertRaises(ValueError):
                    validate_discarded_turns((head + bad).encode(), {keys[4]}, run)
            event = seal_completed_turn_incident(run)
            self.assertEqual(event, seal_completed_turn_incident(run))
            self.assertEqual(event["discarded_this_incident"], [keys[4]])
            self.assertEqual(event["remaining_count"], 2)
            with closing(sqlite3.connect(run / CACHE)) as db:
                self.assertEqual(incident_scope(run, baseline, db=db), event)
            runner = Runner(
                SimpleNamespace(run_dir=run, wait_active=True, workers=1),
                ARTICLES_REMAINING,
            )
            args = ("generate", "--run-dir", run, "--article-quarantine-root", run)
            self.assertTrue(
                runner.articles_after_checkpoint(DATA, args, incident_marker(run, 1))
            )
            with log.open("a") as out:
                out.write("HTTP 403 Forbidden\n")
            with self.assertRaises(AccessDenied):
                runner.articles_after_checkpoint(DATA, args, incident_marker(run, 1))
            self.assertEqual(
                forbidden_evidence(run, ARTICLES_REMAINING, "generate"),
                incident_marker(run, 2),
            )
            self.assertFalse(
                runner.articles_after_checkpoint(DATA, args, incident_marker(run, 2))
            )
            with self.assertRaises(ValueError):
                incident_scope(run, baseline)
            self.assertEqual(len((run / INCIDENTS).read_text().splitlines()), 1)

    def test_reviewed_transport_checkpoint_protects_every_payload_prefix_and_future_denial(
        self,
    ):
        from spp_mvp import codex_teacher, reflection_transport

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            run = Path(tmp)
            keys, docs, checksum = self.prepare(run, size=12)
            seal(run)
            log = run / CHECKPOINT_LOG
            log.write_text(
                f"[time] uv run --no-sync python -u -m {DATA} generate --run-dir {run}\nHTTP 403 Forbidden\n"
            )
            marker = run / CHECKPOINT_MARKER
            marker.write_text(json.dumps({"source_log": str(log)}))
            with closing(sqlite3.connect(run / CACHE)) as db:
                config = json.loads(
                    db.execute("SELECT payload FROM settings").fetchone()[0]
                )
                db.execute(
                    "UPDATE settings SET payload=?",
                    (
                        json.dumps(
                            {
                                **config,
                                "teacher_sha256": reflection_transport.NATIVE_RECOVERY,
                            }
                        ),
                    ),
                )
                db.executemany(
                    "INSERT INTO article_access_denials VALUES (?)",
                    [(k,) for k in keys[4:8]],
                )
                db.executemany(
                    "INSERT INTO refusals VALUES (?)", [(k,) for k in keys[4:8]]
                )
                db.executemany(
                    "INSERT INTO reflections VALUES (?,?)",
                    [(keys[8], "x"), (keys[9], "y")],
                )
                db.commit()
                accepted = dict(db.execute("SELECT doc_id,payload FROM reflections"))
                refused = {k for (k,) in db.execute("SELECT doc_id FROM refusals")}
            for name, value in [
                ("REVIEWED_LOG", digest(log)),
                ("REVIEWED_MARKER", digest(marker)),
                ("REVIEWED_ACCEPTED", cache_hash(accepted, accepted)),
                ("REVIEWED_DENIALS", text_digest("\n".join(sorted(keys[4:8])))),
            ]:
                stack.enter_context(patch("spp_mvp.article_quarantine." + name, value))
            stack.enter_context(
                patch.object(
                    reflection_transport,
                    "STRUCTURED_NATIVE_RECOVERY",
                    digest(Path(codex_teacher.__file__)),
                    create=True,
                )
            )
            result = seal_transport_checkpoint(run)
            self.assertEqual(result, seal_transport_checkpoint(run))
            self.assertEqual(set(result["excluded_prefixes"]), refused)
            with closing(sqlite3.connect(run / CACHE)) as db:
                self.assertEqual(
                    remaining_scope(run, run, docs, db, checksum, accepted, refused),
                    set(keys[-2:]),
                )
                with self.assertRaisesRegex(ValueError, "Historical accepted"):
                    remaining_scope(
                        run,
                        run,
                        docs,
                        db,
                        checksum,
                        {**accepted, keys[8]: "edited"},
                        refused,
                    )
                with self.assertRaisesRegex(ValueError, "outside"):
                    remaining_scope(
                        run,
                        run,
                        {**docs, keys[-1]: docs[keys[4]]},
                        db,
                        checksum,
                        accepted,
                        refused,
                    )
                db.execute("INSERT INTO article_access_denials VALUES (?)", (keys[-1],))
                with self.assertRaisesRegex(ValueError, "further terminal"):
                    remaining_scope(run, run, docs, db, checksum, accepted, refused)
            runner = Runner(
                SimpleNamespace(run_dir=run, wait_active=True, workers=1),
                ARTICLES_REMAINING,
            )
            args = ("generate", "--run-dir", run, "--article-quarantine-root", run)
            self.assertTrue(runner.articles_after_checkpoint(DATA, args, marker))
            with log.open("a") as out:
                print("HTTP 403 Forbidden", file=out)
            with self.assertRaises(AccessDenied):
                runner.articles_after_checkpoint(DATA, args, marker)
            self.assertTrue((run / LATER_DENIAL).exists())

    def test_scoped_exhausted_quality_attempts_are_excluded_and_ordinary_refusals_have_no_retry(
        self,
    ):
        from spp_mvp.codex_teacher import TeacherRefusal

        args = SimpleNamespace(
            model="m",
            reasoning_effort="medium",
            codex_timeout=10,
            concurrency=1,
            article_quarantine_root=Path("/example"),
            attempts=2,
        )
        docs = [
            {"doc_id": k, "language": "en", "text": "Example", "reflection_position": 4}
            for k in ("bad", "refusal", "good")
        ]
        with (
            patch("spp_mvp.codex_teacher.CodexTeacher") as teacher,
            patch("spp_mvp.data.article_ids", return_value=["1.2"]),
        ):
            teacher.return_value.generate.side_effect = [
                "Bad [99.9]",
                "Bad [99.9]",
                TeacherRefusal("declined"),
                "Acceptable [1.2].",
            ]
            teacher.return_value.last_usage = {}
            progress = SimpleNamespace(record_tokens=lambda *_: None)
            self.assertEqual(
                list(codex_reflections(args, docs, {"en": "prompt"}, progress)),
                [
                    ("bad", _ARTICLE_INVALID_OUTPUT),
                    ("refusal", None),
                    ("good", "Acceptable [1.2]."),
                ],
            )
            self.assertEqual(teacher.return_value.generate.call_count, 4)

    def test_only_scoped_transient_failures_get_the_retryable_status(self):
        import subprocess

        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            runner = Runner(
                SimpleNamespace(run_dir=run, wait_active=False, workers=1),
                ARTICLES_REMAINING,
            )
            for line, expected in [
                (
                    "spp_mvp.codex_teacher._TransientCodexError: exhausted retry",
                    ArticleTransientError,
                ),
                (
                    "spp_mvp.codex_teacher.CodexTeacherError: Codex annotation timed out.",
                    ArticleTransientError,
                ),
                (
                    "spp_mvp.codex_teacher.CodexTeacherError: unknown status",
                    subprocess.CalledProcessError,
                ),
                ("spp_mvp.codex_teacher.CodexQuotaError: usage limit", RuntimeError),
            ]:

                def worker(*_, event=line, **kw):
                    print(event, file=kw["stdout"], flush=True)
                    return SimpleNamespace(returncode=1)

                with (
                    self.subTest(line=line),
                    patch("spp_mvp.production_run.active_processes", return_value=[]),
                    patch("spp_mvp.production_run.subprocess.run", side_effect=worker),
                    self.assertRaises(expected) as error,
                ):
                    runner.step(DATA, "generate", "--article-quarantine-root", run)
                self.assertIs(type(error.exception), expected)

    def test_direct_and_supervised_restart_remain_paused_after_fresh_quota(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            log = run / CHECKPOINT_LOG
            log.parent.mkdir()
            log.write_text(
                f"[time] uv run --no-sync python -u -m {DATA} generate --run-dir {run}\n"
            )
            prior = log.stat().st_size
            with log.open("a") as out:
                print(
                    "spp_mvp.codex_teacher.CodexQuotaError: Codex usage or rate limit reached.",
                    file=out,
                )
            with self.assertRaisesRegex(ValueError, "provider capacity reset"):
                check_article_quota(run, prior)
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute("CREATE TABLE article_quota_stops(doc_id,stopped_at)")
                db.execute("INSERT INTO article_quota_stops VALUES ('input','now')")
                with self.assertRaisesRegex(ValueError, "provider capacity reset"):
                    check_article_quota(run, log.stat().st_size, db)

    def test_native_receipt_requires_all_expected_plain_handshake_reports(self):
        from spp_mvp.article_quarantine import validate_discarded_turns

        run = Path("/tmp/frozen")
        head = f"[time] uv run --no-sync python -u -m {DATA} generate --run-dir {run} --arm bilingual --backend codex --model gpt-6.1-terra --article-quarantine-root {run}\n"
        event = (
            " provider_restriction=unspecified cli_exit=0 turn_completed=True turn_failed=False "
            "final_message_present=True schema_valid=True diagnostic_shapes=fallback.other_status,retry.generic_status "
            "late_diagnostic=False after_completion=False unknown_event=False tool_attempt=False stderr_alert=True "
            "stderr_shapes=uncorroborated_websocket stderr_trace_meta=responses_websocket.error.http403_True.ws_spine_True.generic "
            "stderr_alert_lines=2 stderr_additional_alert=True\n"
        )
        unknown = (
            "Codex diagnostic category=unknown http=none signatures=falling back from websocket,websocket,http"
            + event
        )
        auth = (
            "Codex diagnostic category=auth http=403 signatures=forbidden,websocket,http"
            + event
        )
        tail = LEGACY_ACCESS_EXCEPTION + "\nWhile generating a reflection for row\n"
        clean = head + unknown + auth * 2 + tail
        validate_discarded_turns(clean.encode(), {"row"}, run, native_fallback=True)
        for bad in (
            head + unknown + auth + tail,
            clean.replace("schema_valid=True", "schema_valid=False"),
            clean.replace("unspecified", "account"),
            clean.replace(".generic ", ".extra_detail "),
            clean.replace(
                "diagnostic_shapes=fallback.other_status",
                "diagnostic_shapes=fallback.provider_detail",
            ),
            clean.replace(auth, "Codex diagnostic category=quota http=429 " + event, 1),
        ):
            with self.assertRaises(ValueError):
                validate_discarded_turns(
                    bad.encode(), {"row"}, run, native_fallback=True
                )

    def test_seal_is_idempotent_and_limits_resume_to_untouched_articles(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            keys, docs, checksum = self.prepare(run)
            audit = seal(run)
            self.assertEqual(audit, seal(run))
            self.assertEqual(audit["excluded_id"], keys[1])
            self.assertEqual(audit["remaining_count"], 2)
            self.assertEqual(json.loads((run / AUDIT).read_text()), audit)
            with closing(sqlite3.connect(run / CACHE)) as db:
                accepted = dict(db.execute("SELECT * FROM reflections"))
                refused = {key for (key,) in db.execute("SELECT * FROM refusals")}
                self.assertEqual(refused, {keys[1], keys[3]})
                self.assertEqual(
                    remaining_scope(run, run, docs, db, checksum, accepted, refused),
                    set(keys[4:]),
                )
                accepted[keys[4]] = "new"
                self.assertEqual(
                    remaining_scope(run, run, docs, db, checksum, accepted, refused),
                    {keys[5]},
                )
                with self.assertRaises(ValueError):
                    remaining_scope(
                        run, run, docs, db, checksum, accepted, refused - {keys[1]}
                    )
                with self.assertRaises(ValueError):
                    remaining_scope(
                        run,
                        run,
                        docs,
                        db,
                        checksum,
                        {**accepted, keys[0]: "changed"},
                        refused,
                    )
                db.execute("INSERT INTO article_access_denials VALUES (?)", (keys[4],))
                with self.assertRaisesRegex(ValueError, "further terminal"):
                    remaining_scope(run, run, docs, db, checksum, accepted, refused)
            with (run / LOG).open("a") as stream:
                stream.write("another event\n")
            with self.assertRaises(ValueError):
                seal(run)

    def test_replacement_round_dispatches_only_audited_substitutions(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            keys, docs, _ = self.prepare(run)
            seal(run)
            folder = run / "article-rounds/round-0001"
            history = folder / "reflections/bilingual.substitutions.jsonl"
            write_rows(
                history,
                [
                    {"refused_id": keys[1], "replacement_id": "replacement-one"},
                    {"refused_id": keys[3], "replacement_id": "replacement-two"},
                ],
            )
            write_rows(
                folder / "corpus.metadata.json",
                [{"corpus_sha256": "new", "substitutions_sha256": digest(history)}],
            )
            selected = {k: v for k, v in docs.items() if k not in (keys[1], keys[3])}
            selected.update(
                {
                    k: {"text": k, "reflection_position": len(k)}
                    for k in ("replacement-one", "replacement-two")
                }
            )
            with closing(sqlite3.connect(run / CACHE)) as db:
                accepted = {keys[0]: "a", keys[2]: "b", keys[4]: "c", keys[5]: "d"}
                self.assertEqual(
                    remaining_scope(run, folder, selected, db, "new", accepted, set()),
                    {"replacement-one", "replacement-two"},
                )
                del accepted[keys[4]]
                with self.assertRaisesRegex(ValueError, "outside"):
                    remaining_scope(run, folder, selected, db, "new", accepted, set())

    def test_uncertain_checkpoint_and_wide_restrictions_fail_closed(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            keys, _, _ = self.prepare(run)
            with closing(sqlite3.connect(run / CACHE)) as db:
                db.execute("DELETE FROM reflections WHERE doc_id=?", (keys[0],))
                db.commit()
            with self.assertRaises(ValueError):
                seal(run)
            self.assertFalse((run / AUDIT).exists())
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.prepare(run)
            seal(run)
            runner = Runner(
                SimpleNamespace(run_dir=run, workers=1, wait_active=False),
                ARTICLES_REMAINING,
            )
            runner.check_remaining_articles()
            with (run / "logs/other.log").open("w") as out:
                print(
                    "Codex diagnostic category=auth http=403 provider_restriction=workspace_policy",
                    file=out,
                )
            with self.assertRaises(AccessDenied):
                runner.check_remaining_articles()

    def test_only_recovery_marker_is_ignored_and_finish_routes_sealed_articles(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.prepare(run)
            seal(run)
            log = run / "logs/production-articles-remaining.log"
            log.write_text(
                "Codex transport_recovered native_websocket_reconnect schema_valid=True\n"
            )
            self.assertFalse(contains_403(log))
            with log.open("a") as stream:
                print(
                    "Codex diagnostic category=auth http=403 turn_completed=True final_message_present=True",
                    file=stream,
                )
            self.assertTrue(contains_403(log))
            with patch.object(Runner, "execute", autospec=True) as execute:
                run_all(
                    SimpleNamespace(
                        stage="finish", run_dir=run, workers=1, wait_active=False
                    )
                )
            self.assertIn(
                ARTICLES_REMAINING, [c.args[0].lane for c in execute.call_args_list]
            )
            self.assertNotIn(
                "articles", [c.args[0].lane for c in execute.call_args_list]
            )

    def test_terminal_denial_is_persistable_before_exception_and_unsent_rows_stay_unsent(
        self,
    ):
        from spp_mvp.codex_teacher import (
            CodexAuthError,
            CodexQuotaError,
            TeacherRefusal,
        )

        args = SimpleNamespace(
            model="m",
            reasoning_effort="medium",
            codex_timeout=10,
            concurrency=1,
            article_quarantine_root=Path("/example"),
        )
        docs = [
            {
                "doc_id": key,
                "language": "en",
                "text": "example",
                "reflection_position": 4,
            }
            for key in ("one", "two")
        ]
        for denial in (CodexAuthError, TeacherRefusal, CodexQuotaError):
            with (
                self.subTest(denial=denial),
                patch("spp_mvp.codex_teacher.CodexTeacher") as teacher,
                patch("spp_mvp.data.article_ids", return_value=[]),
            ):
                teacher.return_value.generate.side_effect = denial("HTTP=403.")
                results = codex_reflections(args, docs, {"en": "prompt"}, None)
                outcome = (
                    _ARTICLE_QUOTA_STOP
                    if denial is CodexQuotaError
                    else _ARTICLE_ACCESS_DENIED
                )
                self.assertEqual(next(results), ("one", outcome))
                with self.assertRaises(denial):
                    next(results)
                self.assertEqual(teacher.return_value.generate.call_count, 1)
