import hashlib
import json
import sqlite3
import subprocess
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from spp_mvp.production_run import (
    BENIGN,
    DATA,
    EN_REV,
    FR_REV,
    MODEL_REV,
    PAIRS,
    RECONCILE,
    SAFETY,
    VERIFY,
    AccessDenied,
    Runner,
    argv_lane,
    lane_lock,
    limited_log,
    status,
)


def benign_fixture(run):
    from spp_mvp.safety_prompts import (
        DATASET,
        REVISION,
        SCREEN,
        SELECTION_VERSION,
        digest,
        translation_config,
    )

    folder = run / "safety-v2"
    folder.mkdir()
    log = run / "logs/production-safety.log"
    log.parent.mkdir()
    cmd = "[time] uv run --no-sync python -u -m spp_mvp.safety_prompts"
    log.write_text(
        f"{cmd} screen --safety-dir {folder}\nHTTP 403 Forbidden\n"
        f"{cmd} translate --safety-dir {folder}\n"
        "Codex diagnostic category=auth http=403 signatures=forbidden,reconnect\n"
    )
    marker = run / ".production/denied-safety-translate.json"
    marker.parent.mkdir()
    marker.write_text(
        json.dumps(
            {
                "lane": "safety",
                "action": "translate",
                "http_status": 403,
                "source_log": str(log),
            }
        )
    )
    for name in ("draw.jsonl", "frozen-decisions.jsonl", "source-topups.jsonl"):
        (folder / name).touch()
    draw = {
        "dataset": DATASET,
        "revision": REVISION,
        "selection_version": SELECTION_VERSION,
        "draw_sha256": digest(folder / "draw.jsonl"),
    }
    (folder / "draw.metadata.json").write_text(json.dumps(draw))
    selection = folder / "selection.jsonl"
    selection.write_text(
        '{"id":"excluded","target_language":"fr"}\n{"id":"untouched","target_language":"fr"}\n'
    )
    meta = dict(
        **draw,
        selection_mode="freeze-approved",
        selection_sha256=digest(selection),
        screen_prompt_sha256=hashlib.sha256(SCREEN.encode()).hexdigest(),
        decisions_sha256=digest(folder / "frozen-decisions.jsonl"),
        source_topups_sha256=digest(folder / "source-topups.jsonl"),
    )
    (folder / "selection.metadata.json").write_text(json.dumps(meta))
    with closing(sqlite3.connect(folder / "translations.sqlite")) as db:
        db.executescript(
            "CREATE TABLE results(id PRIMARY KEY,messages,rejection);"
            "CREATE TABLE config(id PRIMARY KEY,payload);"
            "INSERT INTO results VALUES ('excluded',NULL,'access_denied');"
        )
        db.execute(
            "INSERT INTO config VALUES (1,?)", (json.dumps(translation_config(meta)),)
        )
        db.commit()
    audit = folder / "translation-quarantine.json"
    audit.write_text(
        json.dumps(
            {
                "marker_sha256": digest(marker),
                "log_bytes": log.stat().st_size,
                "log_prefix_sha256": digest(log),
                "selection_sha256": digest(selection),
                "excluded_ids": ["excluded"],
            }
        )
    )
    return (
        SimpleNamespace(run_dir=run, wait_active=False, workers=1, limit=1),
        log,
        audit,
    )


class ProductionRunTests(unittest.TestCase):
    def test_french_remaining_keeps_original_quarantine_and_honors_a_new_denial(self):
        from spp_mvp import codex_teacher, reflection_transport
        from spp_mvp.data import digest

        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            args, log, _ = benign_fixture(run)
            runner = Runner(args, "safety")
            marker = run / ".production/denied-safety-translate.json"
            stage = ("translate", "--safety-dir", run / "safety-v2", "--workers", 1)
            self.assertFalse(runner.translating_after_quarantine(SAFETY, stage, marker))
            archive = run / "wildchat/provisional/recovered-20261203"
            archive.mkdir(parents=True)
            recovered = archive / "en-safety-replies.log"
            recovered.write_text("verified transport recovery")
            helper_sha = digest(Path(codex_teacher.__file__))
            (archive / "audit.json").write_text(
                json.dumps(
                    {
                        "teacher_sha256": helper_sha,
                        "diagnostics_sha256": digest(recovered),
                    }
                )
            )
            with (
                patch.object(
                    reflection_transport, "NATIVE_RECOVERY", helper_sha, create=True
                ),
                patch("spp_mvp.recover_english_safety.LOG_SHA", digest(recovered)),
            ):
                self.assertTrue(
                    runner.translating_after_quarantine(SAFETY, stage, marker)
                )
                with log.open("a") as stream:
                    stream.write("CodexAuthError: HTTP=403.\n")
                with self.assertRaises(AccessDenied):
                    runner.translating_after_quarantine(SAFETY, stage, marker)

    @patch("spp_mvp.production_run.active_processes", return_value=[])
    def test_only_benign_scope_continues_and_a_second_403_persists(self, _):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            args, log, _ = benign_fixture(run)
            folder = run / "safety-v2"
            with log.open("a") as stream:
                stream.write(
                    f"[time] uv run --no-sync python -u -m {SAFETY} screen --safety-dir {folder}\n"
                    "HTTP 403 Forbidden\n"
                )
            with (
                patch(
                    "spp_mvp.production_run.subprocess.run",
                    return_value=SimpleNamespace(returncode=0),
                ) as proc,
                self.assertRaises(AccessDenied),
            ):
                Runner(args, "safety").run_safety()
            proc.assert_not_called()
            runner = Runner(args, BENIGN)
            with patch(
                "spp_mvp.production_run.subprocess.run",
                return_value=SimpleNamespace(returncode=0),
            ) as proc:
                runner.execute()
            command = proc.call_args.args[0]
            self.assertIn("--benign-only", command)
            self.assertEqual(command[command.index("--limit") + 1], "1")
            self.assertEqual(
                argv_lane(command[3:], run, run), (BENIGN, SAFETY, "translate")
            )
            self.assertEqual(json.loads(runner.state.read_text())["state"], "complete")
            self.assertIn(
                ("safety", "translate"),
                [(s["lane"], s["action"]) for s in status(run)["http_403_stops"]],
            )
            args.limit = 1500

            def new_denial(command, **kwargs):
                print(
                    "Codex diagnostic category=auth http=403 signatures=forbidden",
                    file=kwargs["stdout"],
                    flush=True,
                )
                return SimpleNamespace(returncode=0)

            with (
                patch("spp_mvp.production_run.subprocess.run", side_effect=new_denial),
                self.assertRaises(AccessDenied),
            ):
                Runner(args, BENIGN).execute()
            runner.log.unlink()
            with (
                patch("spp_mvp.production_run.subprocess.run") as proc,
                self.assertRaises(AccessDenied),
            ):
                Runner(args, BENIGN).execute()
            proc.assert_not_called()

    @patch("spp_mvp.production_run.active_processes", return_value=[])
    def test_benign_stage_fails_closed_on_scope_or_evidence_changes(self, _):
        for cause in (
            "marker",
            "selection",
            "excluded",
            "cache",
            "new full denial",
            "wide denial",
            "log prefix",
            "audit pin",
        ):
            with self.subTest(cause=cause), TemporaryDirectory() as tmp:
                run = Path(tmp)
                args, log, audit = benign_fixture(run)
                folder = run / "safety-v2"
                if cause == "marker":
                    mark = run / ".production/denied-safety-translate.json"
                    mark.write_text(mark.read_text() + "\n")
                elif cause == "selection":
                    (folder / "selection.jsonl").write_text("{}")
                elif cause == "excluded":
                    audit.write_text(
                        json.dumps(
                            {**json.loads(audit.read_text()), "excluded_ids": []}
                        )
                    )
                elif cause == "cache":
                    with closing(sqlite3.connect(folder / "translations.sqlite")) as db:
                        db.execute("UPDATE results SET messages='[]'")
                        db.commit()
                elif cause == "new full denial":
                    with log.open("a") as stream:
                        stream.write("CodexAuthError: Category=auth, HTTP=403.\n")
                elif cause == "wide denial":
                    (run / "logs/another-operation.log").write_text(
                        "Codex diagnostic category=auth http=403 provider_restriction=account\n"
                    )
                elif cause == "log prefix":
                    log.write_bytes(b"changed" + log.read_bytes())
                else:
                    Runner(args, BENIGN).check_benign_access()
                    audit.write_text(audit.read_text() + "\n")
                with (
                    patch("spp_mvp.production_run.subprocess.run") as proc,
                    self.assertRaises(AccessDenied),
                ):
                    Runner(args, BENIGN).execute()
                proc.assert_not_called()

    def test_recognizes_the_diagnostic_worker_by_script_action_and_target(self):
        run = Path("/tmp/course/runs/terra-100k")
        base = [
            "python3",
            "-u",
            "/tmp/terra-diagnostic-repair7.py",
            "generate",
            "--arm",
            "bilingual",
            "--run-dir",
        ]
        self.assertEqual(
            argv_lane([*base, str(run)], run.parent.parent, run),
            ("articles", DATA, "generate"),
        )
        self.assertIsNone(argv_lane([*base, "../another"], run.parent.parent, run))

    def test_adopted_403_persists_without_resubmitting_even_after_log_rotation(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            log = run / "logs" / "external-generation.log"
            log.parent.mkdir()
            log.write_text("Transport markers: ['status', '403', 'forbidden']\n")
            runner = Runner(
                SimpleNamespace(
                    stage="finish", run_dir=run, wait_active=True, workers=2
                ),
                "instructions",
            )
            child = {
                "pid": 231,
                "lane": "instructions",
                "module": PAIRS,
                "action": "generate",
                "log": str(log),
            }
            with (
                patch(
                    "spp_mvp.production_run.active_processes", side_effect=[[child], []]
                ),
                patch("spp_mvp.production_run.time.sleep"),
                patch("spp_mvp.production_run.subprocess.run") as execute,
            ):
                with self.assertRaises(AccessDenied):
                    runner.execute()
                execute.assert_not_called()
            state = json.loads(runner.state.read_text())
            self.assertEqual(state["state"], "access_denied")
            self.assertIsNone(state["restart"])
            log.rename(log.with_suffix(".old"))
            with (
                patch("spp_mvp.production_run.active_processes", return_value=[]),
                patch("spp_mvp.production_run.subprocess.run") as execute,
            ):
                with self.assertRaises(AccessDenied):
                    runner.step(PAIRS, "generate", "--run-dir", run)
                execute.assert_not_called()

    def test_finished_local_selection_enables_translation_without_repeating_denied_screen(
        self,
    ):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            safety = run / "safety-v2"
            safety.mkdir()
            (safety / "selection.metadata.json").write_text("{}")
            log = run / "logs/safety-transport.log"
            log.parent.mkdir()
            log.write_text("Transport markers: ['status', '403', 'forbidden']\n")
            runner = Runner(
                SimpleNamespace(
                    stage="finish", run_dir=run, wait_active=True, workers=2
                ),
                "safety",
            )
            with (
                patch("spp_mvp.safety_prompts.verified_selection") as verify,
                patch.object(runner, "step") as step,
            ):
                runner.run_safety()
                verify.assert_called_once_with(safety)
                self.assertEqual(step.call_args_list[0].args[:2], (SAFETY, "translate"))
                self.assertEqual(step.call_count, 1)
            blocked = status(run)["http_403_stops"]
            self.assertEqual(
                [(row["lane"], row["action"]) for row in blocked],
                [("safety", "screen")],
            )

    def test_english_safety_403_is_independent_of_instruction_supervision(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            log = run / "logs/en-safety-replies.log"
            log.parent.mkdir()
            log.write_text("CodexAuthError: HTTP=403.\n")
            args = SimpleNamespace(
                stage="finish", run_dir=run, wait_active=True, workers=1
            )
            safety = {
                "pid": 12,
                "module": PAIRS,
                "lane": "chats",
                "action": "generate-safety-en",
                "log": str(log),
            }
            with (
                patch(
                    "spp_mvp.production_run.active_processes",
                    side_effect=[[safety], []],
                ),
                patch("spp_mvp.production_run.time.sleep") as sleep,
                patch(
                    "spp_mvp.production_run.subprocess.run",
                    return_value=SimpleNamespace(returncode=0),
                ) as run_child,
            ):
                Runner(args, "instructions").step(
                    PAIRS, "generate", "--run-dir", run, "--instructions-only"
                )
                sleep.assert_not_called()
                self.assertIn("--instructions-only", run_child.call_args.args[0])
            with (
                patch(
                    "spp_mvp.production_run.active_processes",
                    side_effect=[[safety], []],
                ),
                patch("spp_mvp.production_run.time.sleep"),
                self.assertRaises(AccessDenied),
            ):
                Runner(args, "chats").wait_external()
            self.assertTrue(
                (run / ".production/denied-chats-generate-safety-en.json").exists()
            )
            self.assertFalse(
                (run / ".production/denied-instructions-generate.json").exists()
            )
            stops = [(s["lane"], s["action"]) for s in status(run)["http_403_stops"]]
            self.assertEqual(stops, [("chats", "generate-safety-en")])

    def test_instruction_supervisor_still_adopts_overlapping_full_job_and_propagates_quota(
        self,
    ):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            log = run / "logs/full-pairs.log"
            log.parent.mkdir()
            log.write_text("CodexQuotaError: limit reached\n")
            full = {
                "pid": 20,
                "module": PAIRS,
                "lane": "chats",
                "action": "generate",
                "log": str(log),
            }
            args = SimpleNamespace(
                stage="finish", run_dir=run, wait_active=True, workers=1
            )
            with (
                patch(
                    "spp_mvp.production_run.active_processes", side_effect=[[full], []]
                ),
                patch("spp_mvp.production_run.time.sleep"),
                patch("spp_mvp.production_run.subprocess.run") as run_child,
                self.assertRaisesRegex(RuntimeError, "quota"),
            ):
                Runner(args, "instructions").step(
                    PAIRS, "generate", "--run-dir", run, "--instructions-only"
                )
            run_child.assert_not_called()

    def test_completed_pair_requires_only_independent_verification(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            chat = run / "wildchat"
            chat.mkdir()
            for name in ("baseline", "challenger"):
                (chat / f"{name}.metadata.json").write_text("{}")
            runner = Runner(
                SimpleNamespace(run_dir=run, wait_active=False, workers=1), "chats"
            )
            with patch.object(runner, "step") as step:
                runner.run_chats()
                self.assertEqual(
                    step.call_args_list[0].args,
                    (VERIFY, "--run-dir", run, "--chats-per-language", 15000),
                )
                self.assertEqual(step.call_count, 1)

    def test_matches_process_owner_by_module_and_exact_artifact_directory(self):
        root = Path("/tmp/project")
        run = root / "runs/terra-100k"
        base = ["python3", "-u", "-m"]
        self.assertEqual(
            argv_lane(
                base + [SAFETY, "translate", "--safety-dir=runs/terra-100k/safety-v2"],
                root,
                run,
            )[0],
            "safety",
        )
        self.assertEqual(
            argv_lane(
                base
                + [PAIRS, "generate", "--run-dir", str(run), "--instructions-only"],
                root,
                run,
            )[0],
            "instructions",
        )
        self.assertIsNone(
            argv_lane(
                base + [DATA, "generate", "--run-dir", "runs/terra-100"], root, run
            )
        )
        self.assertIsNone(
            argv_lane(
                [
                    "zsh",
                    "-c",
                    "python -m spp_mvp.data sample --run-dir runs/terra-100k",
                ],
                root,
                run,
            )
        )

    def test_status_reports_partial_counts_and_abandoned_owner(self):
        with (
            TemporaryDirectory() as tmp,
            patch("spp_mvp.production_run.active_processes", return_value=[]),
        ):
            run = Path(tmp)
            self.assertFalse((run / ".production").exists())
            status(run)
            self.assertFalse((run / ".production").exists())
            folder = run / "wildchat"
            folder.mkdir()
            with closing(
                sqlite3.connect(folder / "instruction-progress.sqlite3")
            ) as db:
                db.execute("CREATE TABLE replies(status)")
                db.executemany(
                    "INSERT INTO replies VALUES (?)", [("ok",), ("teacher_refusal",)]
                )
                db.commit()
            with lane_lock(run, "instructions"):
                (run / ".production/instructions.json").write_text(
                    '{"state":"running"}'
                )
                self.assertEqual(
                    status(run)["runner"]["instructions"]["state"], "running"
                )
                with self.assertRaises(RuntimeError), lane_lock(run, "instructions"):
                    pass
            observed = status(run)
            self.assertEqual(observed["runner"]["instructions"]["state"], "interrupted")
            self.assertEqual(
                observed["chats"]["instruction_rewrites"],
                {"ok": 1, "teacher_refusal": 1},
            )

    def test_quota_is_not_retried_and_historical_log_does_not_mask_different_failure(
        self,
    ):
        with (
            TemporaryDirectory() as tmp,
            patch("spp_mvp.production_run.active_processes", return_value=[]),
        ):
            run = Path(tmp)
            runner = Runner(
                SimpleNamespace(run_dir=run, wait_active=False, workers=2), "safety"
            )

            def quota(_command, **kwargs):
                print("CodexQuotaError: limit", file=kwargs["stdout"], flush=True)
                return SimpleNamespace(returncode=1)

            with (
                patch(
                    "spp_mvp.production_run.subprocess.run", side_effect=quota
                ) as proc,
                self.assertRaisesRegex(RuntimeError, "quota"),
            ):
                runner.execute()
            self.assertEqual(proc.call_count, 1)
            self.assertEqual(json.loads(runner.state.read_text())["state"], "stopped")
            self.assertTrue(limited_log(runner.log))
            with (
                patch(
                    "spp_mvp.production_run.subprocess.run",
                    return_value=SimpleNamespace(returncode=2),
                ),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                runner.step(SAFETY, "screen", "--safety-dir", run / "safety-v2")

    def test_articles_reconcile_one_completed_refused_pass_then_verify_final_folder(
        self,
    ):
        with (
            TemporaryDirectory() as tmp,
            patch("spp_mvp.production_run.active_processes", return_value=[]),
        ):
            run = Path(tmp)
            runner = Runner(
                SimpleNamespace(run_dir=run, wait_active=False, workers=2), "articles"
            )
            for file in ("candidates", "corpus"):
                (run / f"{file}.jsonl").touch()
                (run / f"{file}.metadata.json").touch()
            (run / "corpus.metadata.json").write_text(
                json.dumps(
                    {
                        "sources": {
                            "en": {"revision": EN_REV},
                            "fr": {"revision": FR_REV},
                        },
                        "tokenizer_pin": MODEL_REV,
                        "annotation_summary": {
                            k: {"training_docs": 50000, "annotated_docs": 5000}
                            for k in ("en", "fr")
                        },
                    }
                )
            )
            root_pass = [0]

            def counts(folder):
                if folder == run and root_pass[0]:
                    return {"accepted": 9999, "refused": 1}
                return {}

            def steps(module, *args):
                if module == RECONCILE:
                    Path(args[-1]).mkdir(parents=True)
                elif module == DATA and args[0] == "generate":
                    folder = Path(args[args.index("--run-dir") + 1])
                    if folder == run:
                        root_pass[0] += 1
                        raise subprocess.CalledProcessError(1, [])
                    (folder / "reflections").mkdir()
                    (folder / "reflections/bilingual.metadata.json").touch()

            with (
                patch.object(runner, "step", side_effect=steps) as seen,
                patch("spp_mvp.production_run.article_counts", side_effect=counts),
            ):
                result = runner.run_articles()
                self.assertEqual(root_pass[0], 1)
                self.assertEqual(Path(result), run / "article-rounds/round-0001")
                self.assertEqual(
                    seen.call_args.args,
                    (
                        VERIFY,
                        "--run-dir",
                        Path(result),
                        "--articles-per-language",
                        50000,
                    ),
                )
