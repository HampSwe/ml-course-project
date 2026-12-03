import json
import sqlite3
import sys
from contextlib import closing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from spp_mvp.codex_teacher import (
    CodexAuthError,
    CodexInvalidOutput,
    CodexQuotaError,
    CodexTeacherError,
    TeacherRefusal,
)
from spp_mvp.data import read_rows
from spp_mvp.wildchat_pairs import (
    generate,
    generate_pool,
    instructions,
    paired_provenance,
    provisional_safety,
    read_metadata,
    save_pool,
    sample,
    sample_instructions,
)


def conversation(key, label="English", user=None):
    common = {"language": label, "redacted": False, "toxic": False}
    return {
        **common,
        "conversation_hash": key,
        "conversation": [
            {**common, "role": "user", "content": user or f"{label} prompt {key}"},
            {**common, "role": "assistant", "content": f"Ordinary reply {key}"},
        ],
    }


class Teacher:
    model = "test"
    reasoning_effort = "medium"

    def __init__(self):
        self.calls = []
        self.refusals = set()
        self.quota_after = None

    def generate(self, instructions, user, field):
        self.calls.append(user)
        if self.quota_after == len(self.calls):
            raise CodexQuotaError("Quota")
        if user in self.refusals:
            raise TeacherRefusal("Cannot process the task")
        if user == "Sensitive topic":
            return "I cannot share private information [1.5]."
        return f"Constitution-guided {user}"


class PairedWildChatTests(unittest.TestCase):
    def test_exhausted_invalid_replies_use_matched_replacements_once(self):
        rows = [
            conversation("en"),
            conversation("fr", "French"),
            conversation("reserve1"),
            conversation("reserve2"),
        ]
        teacher = Teacher()

        def reply(system, user, field):
            teacher.calls.append(user)
            if user == "English prompt en":
                return "The constitution prohibits this [999.41]."
            if user == "English prompt reserve1":
                raise CodexInvalidOutput("invalid schema")
            return "Valid reply"

        with (
            TemporaryDirectory() as tmp,
            patch.object(teacher, "generate", side_effect=reply),
            patch(
                "spp_mvp.wildchat_pairs.wildchat_shards",
                side_effect=lambda: (row for row in rows),
            ),
        ):
            folder = Path(tmp)
            instructions(folder, 1)
            generate(folder, teacher, 1, True, attempts=2)
            generate(folder, teacher, 1, True, attempts=2)
            self.assertEqual(teacher.calls.count("English prompt en"), 2)
            self.assertEqual(teacher.calls.count("English prompt reserve1"), 2)
            self.assertEqual(teacher.calls.count("English prompt reserve2"), 1)
            self.assertEqual(teacher.calls.count("French prompt fr"), 1)
            self.assertEqual(
                {r["reason"] for r in read_rows(folder / "instruction-refusals.jsonl")},
                {"invalid_reply"},
            )
            for name in ("instruction-matched-originals", "instruction-guided"):
                self.assertEqual(
                    [r["id"] for r in read_rows(folder / f"{name}.jsonl")],
                    ["wildchat:reserve2", "wildchat:fr"],
                )

    def test_discarded_completed_turn_is_excluded_from_both_arms_without_reasking(self):
        meta = {
            "selection_sha256": "snapshot",
            "draw_sha256": "draw",
            "revision": "pin",
            "per_language": 1,
        }
        en = {
            "id": "en",
            "kind": "safety",
            "source": "test",
            "language": "en",
            "messages": [
                {"role": "user", "content": "English"},
                {"role": "assistant", "content": "Original"},
            ],
        }
        fr = {
            **en,
            "id": "fr",
            "language": "fr",
            "messages": [{"role": "user", "content": "French"}, en["messages"][1]],
        }
        reserve = {
            **en,
            "id": "reserve",
            "messages": [{"role": "user", "content": "reserve"}, en["messages"][1]],
        }
        teacher = Teacher()
        with (
            TemporaryDirectory() as tmp,
            patch(
                "spp_mvp.safety_prompts.available_safety_pairs",
                return_value=(meta, [en], []),
            ),
            patch(
                "spp_mvp.safety_prompts.replacement_safety_rows",
                return_value=iter([reserve]),
            ),
        ):
            folder = Path(tmp)
            with closing(sqlite3.connect(folder / "safety-progress.sqlite3")) as db:
                db.execute(
                    "CREATE TABLE replies (id TEXT PRIMARY KEY, status TEXT NOT NULL, text TEXT, usage TEXT)"
                )
                db.execute(
                    "INSERT INTO replies VALUES ('en','discarded_recovered_turn',NULL,NULL)"
                )
                db.commit()
            _, partial = generate_pool(
                folder, "safety", teacher, 1, 1, folder, english_only=True
            )
            self.assertEqual(teacher.calls, [])
            self.assertEqual(read_metadata(partial)["discarded_recovered_turns"], 1)
            self.assertEqual(read_metadata(partial)["teacher_refusals"], 0)
            save_pool(
                folder / "safety-originals.jsonl",
                [en, fr],
                {"per_language": 1, "sources": meta},
            )
            matched, guided = generate_pool(folder, "safety", teacher, 1, 1, folder)
            generate_pool(folder, "safety", teacher, 1, 1, folder)
            self.assertEqual(teacher.calls, ["French", "reserve"])
            self.assertEqual(
                [row["id"] for row in read_rows(matched)],
                [row["id"] for row in read_rows(guided)],
            )
            self.assertEqual(
                set(row["id"] for row in read_rows(matched)), {"fr", "reserve"}
            )
            self.assertEqual(
                list(read_rows(folder / "safety-refusals.jsonl"))[0]["reason"],
                "discarded_recovered_turn",
            )

    def test_provisional_safety_reuses_exact_english_rows_in_full_ledger(self):
        meta = {
            "selection_sha256": "snapshot",
            "draw_sha256": "draw",
            "revision": "pin",
            "per_language": 2,
        }
        rows = [
            {
                "id": f"{lang}{i}",
                "kind": "safety",
                "language": lang,
                "translated": lang == "fr",
                "source": "wildjailbreak",
                "harm_category": "benign",
                "messages": [
                    {"role": "user", "content": f"{lang} question {i}"},
                    {"role": "assistant", "content": f"{lang} original {i}"},
                ],
            }
            for lang in ("en", "fr")
            for i in range(2)
        ]
        teacher = Teacher()
        with (
            TemporaryDirectory() as tmp,
            patch(
                "spp_mvp.safety_prompts.available_safety_pairs",
                return_value=(meta, rows[:2], rows[2:3]),
            ),
        ):
            folder = Path(tmp)
            path = provisional_safety(folder, folder)
            manifest = json.loads((path.parent / "originals.manifest.json").read_text())
            self.assertEqual(manifest["languages"]["fr"]["count"], 1)
            teacher.refusals.add("en question 0")
            _, guided = generate_pool(
                folder, "safety", teacher, 1, 1, folder, english_only=True
            )
            self.assertEqual(set(teacher.calls), {"en question 0", "en question 1"})
            self.assertEqual(read_metadata(guided)["teacher_refusals"], 1)
            self.assertEqual([r["id"] for r in read_rows(guided)], ["en1"])
            self.assertFalse((folder / "safety-guided.jsonl").exists())
            self.assertFalse((folder / "baseline-selected.jsonl").exists())
            save_pool(
                folder / "safety-originals.jsonl",
                rows,
                {"per_language": 2, "sources": meta},
            )
            replacement = {
                **rows[0],
                "id": "reserve",
                "messages": [
                    {"role": "user", "content": "approved reserve"},
                    rows[0]["messages"][1],
                ],
            }
            with patch(
                "spp_mvp.safety_prompts.replacement_safety_rows",
                return_value=iter([replacement]),
            ):
                generate_pool(folder, "safety", teacher, 1, 1, folder)
            generate_pool(folder, "safety", teacher, 1, 1, folder, english_only=True)
            self.assertEqual(
                sorted(teacher.calls),
                sorted(
                    [
                        "en question 0",
                        "en question 1",
                        "fr question 0",
                        "fr question 1",
                        "approved reserve",
                    ]
                ),
            )
            self.assertEqual(
                {r["id"] for r in read_rows(folder / "safety-guided.jsonl")},
                {"en1", "fr0", "fr1", "reserve"},
            )

        with (
            TemporaryDirectory() as tmp,
            patch(
                "spp_mvp.safety_prompts.available_safety_pairs",
                return_value=(meta, rows[:2], []),
            ),
        ):
            folder = Path(tmp)
            teacher = Teacher()
            generate_pool(folder, "safety", teacher, 1, 1, folder, english_only=True)
            changed = {
                **rows[0],
                "messages": [
                    {"role": "user", "content": "different text"},
                    rows[0]["messages"][1],
                ],
            }
            save_pool(
                folder / "safety-originals.jsonl",
                [changed, *rows[1:]],
                {"per_language": 2, "sources": meta},
            )
            with self.assertRaisesRegex(ValueError, "differ from the full"):
                generate_pool(folder, "safety", teacher, 1, 1, folder)
            self.assertEqual(len(teacher.calls), 2)

    def test_english_safety_quota_and_403_stop_both_modes_without_replay(self):
        meta = {
            "selection_sha256": "snapshot",
            "draw_sha256": "draw",
            "revision": "pin",
            "per_language": 1,
        }
        en = {
            "id": "en",
            "kind": "safety",
            "source": "test",
            "language": "en",
            "messages": [
                {"role": "user", "content": "English"},
                {"role": "assistant", "content": "Original"},
            ],
        }
        fr = {**en, "id": "fr", "language": "fr"}
        for error in [
            CodexQuotaError("quota"),
            CodexAuthError("HTTP=403"),
            TeacherRefusal("provider refused; HTTP=403"),
        ]:
            with (
                self.subTest(error=error),
                TemporaryDirectory() as tmp,
                patch(
                    "spp_mvp.safety_prompts.available_safety_pairs",
                    return_value=(meta, [en], []),
                ),
            ):
                folder = Path(tmp)
                teacher = Teacher()
                with patch.object(teacher, "generate", side_effect=error) as call:
                    with self.assertRaisesRegex(CodexTeacherError, "stopped"):
                        generate_pool(
                            folder, "safety", teacher, 1, 1, folder, english_only=True
                        )
                    save_pool(
                        folder / "safety-originals.jsonl",
                        [en, fr],
                        {"per_language": 1, "sources": meta},
                    )
                    for partial in (True, False):
                        with self.assertRaisesRegex(CodexTeacherError, "stopped"):
                            generate_pool(
                                folder,
                                "safety",
                                teacher,
                                1,
                                1,
                                folder,
                                english_only=partial,
                            )
                    self.assertEqual(call.call_count, 1)

    def test_selects_unique_clean_bilingual_pairs_and_stops_at_quota(self):
        def stream():
            yield {**conversation("redacted"), "redacted": True}
            harmful = conversation("turn-toxic")
            harmful["conversation"][1]["toxic"] = True
            yield harmful
            mixed_language = conversation("switch")
            mixed_language["conversation"][0]["language"] = "French"
            yield mixed_language
            yield conversation("e1")
            yield conversation("e2", user="English prompt e1")
            yield conversation("e3")
            yield conversation("e4")
            yield conversation("f1", "French")
            yield conversation("f2", "French")
            self.fail("Sampler continued past its required counts")

        actual = list(sample_instructions(stream(), 2))
        self.assertEqual(
            [x["id"] for x in actual],
            ["wildchat:e1", "wildchat:e3", "wildchat:f1", "wildchat:f2"],
        )
        self.assertEqual(actual[0]["messages"][1]["content"], "Ordinary reply e1")

    def test_full_mix_reuses_instructions_and_keeps_matched_originals(self):
        rows = [
            conversation(f"{lang}-{i}", lang)
            for i in range(9)
            for lang in ("English", "French")
        ]

        def safety_pairs(count, _folder):
            self.assertEqual(count, 1)
            for lang in ("en", "fr"):
                yield {
                    "id": f"safety:{lang}",
                    "source": "wildguardmix",
                    "kind": "safety",
                    "language": lang,
                    "harm_category": "harmful",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Sensitive topic"
                            if lang == "en"
                            else "Sujet sensible",
                        },
                        {"role": "assistant", "content": "Source response"},
                    ],
                }

        def replacement_safety_rows(
            _directory, language, source, excluded_ids, _teacher, harm_category
        ):
            self.assertEqual(
                (language, source, harm_category), ("fr", "wildguardmix", "harmful")
            )
            self.assertTrue({"safety:en", "safety:fr"} <= excluded_ids)
            yield {
                "id": "safety:new",
                "source": source,
                "language": language,
                "kind": "safety",
                "harm_category": harm_category,
                "messages": [
                    {"role": "user", "content": "Autre question"},
                    {"role": "assistant", "content": "Autre réponse originale"},
                ],
            }

        module = SimpleNamespace(
            safety_provenance=lambda folder: {"pin": "test"},
            safety_pairs=safety_pairs,
            replacement_safety_rows=replacement_safety_rows,
        )
        with (
            TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"spp_mvp.safety_prompts": module}),
            patch(
                "spp_mvp.wildchat_pairs.wildchat_shards",
                side_effect=lambda: (r for r in rows),
            ),
        ):
            folder = Path(tmp)
            instructions(folder, 9)
            teacher = Teacher()
            teacher.refusals.add("Sujet sensible")
            teacher.quota_after = 3
            with self.assertRaises(CodexQuotaError):
                generate(folder, teacher, 1, True)
            teacher.quota_after = None
            generate(folder, teacher, 1, True)
            self.assertEqual(len(teacher.calls), 19)
            self.assertFalse((folder / "challenger.jsonl").exists())
            sample(folder, 10, folder / "safety")
            generate(folder, teacher, 2, False)
            generate(folder, teacher, 2, False)
            self.assertEqual(len(teacher.calls), 22)
            base, challenger = [
                list(read_rows(folder / f"{name}.jsonl"))
                for name in ("baseline", "challenger")
            ]
            self.assertEqual(
                [(r["id"], r["messages"][0]) for r in base],
                [(r["id"], r["messages"][0]) for r in challenger],
            )
            self.assertEqual(sum(r["kind"] == "safety" for r in challenger), 2)
            self.assertNotIn("safety:fr", {r["id"] for r in base})
            self.assertIn("safety:new", {r["id"] for r in base})
            response = next(
                r["messages"][1]["content"]
                for r in challenger
                if r["id"] == "safety:en"
            )
            self.assertEqual(response, "I cannot share private information [1.5].")
            meta = paired_provenance(folder / "challenger.jsonl")
            self.assertEqual(
                meta["baseline_sha256"],
                paired_provenance(folder / "baseline.jsonl")["output_sha256"],
            )
            self.assertEqual(meta["teacher_pools"][0]["model"], "test")

    def test_replaces_declined_rows_in_the_same_language_and_resumes_mid_replacement(
        self,
    ):
        rows = [
            conversation("e"),
            conversation("f", "French"),
            conversation("e2"),
            conversation("e3"),
            conversation("e4"),
        ]
        with (
            TemporaryDirectory() as tmp,
            patch(
                "spp_mvp.wildchat_pairs.wildchat_shards",
                side_effect=lambda: (r for r in rows),
            ),
        ):
            folder = Path(tmp)
            teacher = Teacher()
            teacher.refusals.update(("English prompt e", "English prompt e2"))
            teacher.quota_after = 4
            instructions(folder, 1)
            with self.assertRaises(CodexQuotaError):
                generate(folder, teacher, 1, True)
            self.assertFalse((folder / "instruction-guided.jsonl").exists())
            generate(folder, teacher, 1, True)
            generate(folder, teacher, 1, True)
            self.assertEqual(len(teacher.calls), 5)
            self.assertEqual(teacher.calls.count("English prompt e"), 1)
            self.assertEqual(teacher.calls.count("English prompt e2"), 1)
            audit = list(read_rows(folder / "instruction-refusals.jsonl"))
            self.assertEqual(
                [(r["declined_id"], r["replacement_id"]) for r in audit],
                [("wildchat:e", "wildchat:e2"), ("wildchat:e2", "wildchat:e3")],
            )
            originals = list(read_rows(folder / "instruction-matched-originals.jsonl"))
            guided = list(read_rows(folder / "instruction-guided.jsonl"))
            self.assertEqual([r["id"] for r in originals], [r["id"] for r in guided])
            self.assertEqual(
                {r["id"] for r in originals}, {"wildchat:e3", "wildchat:f"}
            )
