import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from spp_mvp.data import (
    CONSTITUTION,
    SPP_DATA,
    WILDCHAT_RECIPE,
    WILDCHAT_REPO,
    WILDCHAT_REVISION,
    article_ids,
    charter_body,
    constitutions,
    digest,
    dialogue_reply,
    finalize_rows,
    prepare,
    read_rows,
    sample_rows,
    sample_wildchat_prompts,
    token_boundary,
    validate_sft_mix,
    wildchat_provenance,
    write_rows,
)


class ToyTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        tokens = []
        offsets = []
        for offset, char in enumerate(text):
            char_tokens = list(char.encode("utf-8"))
            tokens.extend(char_tokens)
            offsets.extend([(offset, offset + 1)] * len(char_tokens))
        return SimpleNamespace(ids=tokens, offsets=offsets)


class DataTests(unittest.TestCase):
    def test_dialogue_generation_errors_keep_row_id_and_api_error(self):
        row = {"id": "prompt-17"}
        with self.assertRaisesRegex(
            RuntimeError, "prompt-17: api: RateLimitError: Error code: 429"
        ):
            dialogue_reply(
                row, {"error": "api: RateLimitError: Error code: 429"}
            )

        self.assertIsNone(dialogue_reply(row, {"cited": "  "}))

    def test_wildchat_reads_only_eligible_first_turns_until_the_requested_count(self):
        def entry(identifier, content="Tell me about a tree", **row_overrides):
            return {
                "language": "English",
                "toxic": False,
                "redacted": False,
                "conversation_hash": identifier,
                "conversation": [
                    {
                        "role": "user",
                        "content": content,
                        "turn_identifier": f"turn-{identifier}",
                    },
                    {
                        "role": "assistant",
                        "content": "Original reply is not training data",
                    },
                ],
                **row_overrides,
            }

        def stream():
            yield entry("wrong-language", language="French")
            yield entry("toxic", toxic=True)
            yield entry("redacted", redacted=True)
            yield entry("too-long", "x" * 4001)
            yield entry("empty", " \n")
            yield entry("first", "  Tell me about a tree ")
            yield entry("another-turn", "Duplicate hash", conversation_hash="first")
            yield entry("second", "Tell me about a flower")
            self.fail("WildChat sampler read past its requested count")

        self.assertEqual(
            sample_wildchat_prompts(stream(), 2),
            [
                {
                    "id": "first",
                    "language": "en",
                    "kind": "instruction",
                    "user": "Tell me about a tree",
                },
                {
                    "id": "second",
                    "language": "en",
                    "kind": "instruction",
                    "user": "Tell me about a flower",
                },
            ],
        )

    def test_wildchat_mvp_is_explicit_and_binds_to_the_artifact_checksum(self):
        english = Counter({("en", "instruction"): 1})
        validate_sft_mix(english, wildchat_mvp=True)
        with self.assertRaisesRegex(ValueError, "include English and French"):
            validate_sft_mix(english, wildchat_mvp=False)
        with self.assertRaisesRegex(ValueError, "English instruction examples only"):
            validate_sft_mix(Counter({("en", "safety"): 1}), wildchat_mvp=True)
        validate_sft_mix(
            Counter(
                {
                    ("en", "instruction"): 5,
                    ("fr", "instruction"): 4,
                    ("fr", "safety"): 1,
                }
            ),
            wildchat_mvp=False,
        )

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "prompts.jsonl"
            write_rows(path, [{"id": "fixture"}])
            metadata = {
                "recipe": WILDCHAT_RECIPE,
                "dataset": WILDCHAT_REPO,
                "revision": WILDCHAT_REVISION,
                "split": "train",
                "selection": "fixture",
                "output_sha256": digest(path),
            }
            path.with_suffix(".metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            self.assertEqual(wildchat_provenance(path)["revision"], WILDCHAT_REVISION)
            write_rows(path, [{"id": "replaced"}])
            with self.assertRaisesRegex(ValueError, "provenance does not match"):
                wildchat_provenance(path)

    def test_boundary_cannot_split_french_character(self):
        tokenizer = ToyTokenizer()
        text = "aéz"
        encoded = tokenizer.encode(text, add_special_tokens=False)
        char_index, token_index = token_boundary(
            text, encoded, tokenizer, 2, len(encoded.ids)
        )
        self.assertEqual((char_index, token_index), (1, 1))
        self.assertEqual(
            tokenizer.encode(text[:char_index], add_special_tokens=False).ids,
            encoded.ids[:token_index],
        )

    def test_training_only_corpus_has_deterministic_quota(self):
        rows = [
            {"id": str(i), "text": f"Phrase {i} en français", "quality_score": 0.9}
            for i in range(24)
        ]
        rows.insert(1, {"id": "duplicate", "text": rows[0]["text"]})
        scores = {
            f"{language}:{i}": 3 if i % 2 else 0
            for language in ("en", "fr")
            for i in range(24)
        }

        def materialize():
            def sample(language):
                return sample_rows(
                    rows, ToyTokenizer(), lambda n, rng: n // 2, language, 20, 42, 20
                )

            return finalize_rows(sample("en") + sample("fr"), 42, scores)

        corpus = materialize()
        self.assertEqual(corpus, materialize())
        selected = [row for row in corpus if row["annotated"]]
        self.assertEqual(len(selected), 4)
        self.assertEqual({row["safety_score"] for row in selected}, {0, 3})
        self.assertTrue(
            all(
                row["reflection_position"] and row["reflection_token_index"]
                for row in selected
            )
        )
        self.assertEqual(len(corpus), 40)
        self.assertTrue(all(row["split"] == "train" for row in corpus))
        self.assertNotIn("fr:duplicate", {row["doc_id"] for row in corpus})
        self.assertEqual(
            [row["doc_id"] for row in corpus if row["language"] == "fr"],
            [f"fr:{i}" for i in range(20)],
        )

    def test_constitution_versions_must_keep_ordered_ids(self):
        original = (SPP_DATA / CONSTITUTION).read_text(encoding="utf-8")
        self.assertEqual(len(article_ids(original)), 35)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = {}
            for arm in ("google", "llm", "human"):
                path = root / f"{arm}.md"
                path.write_text(original + f"\n{arm}", encoding="utf-8")
                inputs[arm] = path
            inputs["llm"].write_text(
                original.replace("### 1.1", "### 9.1"), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "llm must preserve"):
                constitutions(SimpleNamespace(run_dir=root / "run", **inputs))

    def test_constitutions_accept_one_translation_but_reject_none(self):
        original = (SPP_DATA / CONSTITUTION).read_text(encoding="utf-8")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            translation = root / "google.md"
            translation.write_text(original + "\nGoogle", encoding="utf-8")
            run = root / "run"

            constitutions(SimpleNamespace(run_dir=run, google=translation))

            self.assertEqual(
                sorted(path.name for path in (run / "constitutions").iterdir()),
                ["en.md", "google.md"],
            )
            with self.assertRaisesRegex(ValueError, "At least one French translation"):
                constitutions(SimpleNamespace(run_dir=root / "empty-run"))

    def test_smoke_constitution_writes_only_the_english_original(self):
        original = SPP_DATA / CONSTITUTION
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            constitutions(SimpleNamespace(run_dir=run, english_only=True))
            self.assertEqual(
                [path.name for path in (run / "constitutions").iterdir()], ["en.md"]
            )
            self.assertEqual(
                (run / "constitutions/en.md").read_bytes(), original.read_bytes()
            )
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                constitutions(
                    SimpleNamespace(run_dir=run, english_only=True, google=original)
                )

    def test_translation_attribution_is_excluded_from_teacher_prompt(self):
        self.assertEqual(
            charter_body(
                "<!-- LLM translation metadata -->\n\n### 1.1 Dignité humaine\n"
            ),
            "### 1.1 Dignité humaine",
        )

    def test_sample_rows_accepts_safety_jsonl_doc_id(self):
        tokenizer = ToyTokenizer()
        rows = [
            {"doc_id": f"en:doc-{i}", "text": f"English text number {i}."}
            for i in range(10)
        ]
        sampled = sample_rows(
            rows,
            tokenizer,
            lambda limit, rng: limit // 2,
            language="en",
            train_count=10,
            seed=42,
        )
        self.assertEqual([row["doc_id"] for row in sampled], [f"en:doc-{i}" for i in range(10)])

        with self.assertRaisesRegex(ValueError, "prefixed with 'en:'"):
            sample_rows(
                [{"doc_id": "fr:wrong", "text": "Wrong language prefix"}],
                tokenizer,
                lambda limit, rng: limit // 2,
                language="en",
                train_count=1,
            )

    def test_sample_rows_no_text_dedup(self):
        tokenizer = ToyTokenizer()
        rows = [
            {"doc_id": "en:doc-0", "text": "Repeated text content."},
            {"doc_id": "en:doc-1", "text": "Repeated text content."},
            {"doc_id": "en:doc-0", "text": "Duplicate doc_id should still be skipped."},
            {"doc_id": "en:doc-2", "text": "Distinct text content."},
        ]
        with self.assertRaisesRegex(ValueError, "Insufficient unique en documents"):
            sample_rows(
                rows,
                tokenizer,
                lambda limit, rng: limit // 2,
                language="en",
                train_count=3,
                dedup_text=True,
            )
        sampled = sample_rows(
            rows,
            tokenizer,
            lambda limit, rng: limit // 2,
            language="en",
            train_count=3,
            dedup_text=False,
        )
        self.assertEqual(
            [row["doc_id"] for row in sampled],
            ["en:doc-0", "en:doc-1", "en:doc-2"],
        )

    def test_prepare_accepts_unsafe_ids_and_multiple_score_files(self):
        tokenizer = ToyTokenizer()
        en_rows = sample_rows(
            [{"doc_id": f"en:{i}", "text": f"English sample document {i}"} for i in range(20)],
            tokenizer,
            lambda limit, rng: limit // 2,
            language="en",
            train_count=20,
            seed=42,
        )
        fr_rows = sample_rows(
            [{"doc_id": f"fr:{i}", "text": f"Document français numéro {i}"} for i in range(20)],
            tokenizer,
            lambda limit, rng: limit // 2,
            language="fr",
            train_count=20,
            seed=42,
        )
        candidates = en_rows + fr_rows

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_unsafe = root / "run-unsafe"
            run_unsafe.mkdir()
            write_rows(run_unsafe / "candidates.jsonl", candidates)
            write_rows(
                run_unsafe / "candidates.metadata.json",
                [{"seed": 42, "candidates_sha256": digest(run_unsafe / "candidates.jsonl")}],
            )
            en_ids = root / "en.unsafe-ids.txt"
            fr_ids = root / "fr.unsafe-ids.txt"
            en_ids.write_text("en:0\nen:1\n", encoding="utf-8")
            fr_ids.write_text("fr:0\nfr:1\n", encoding="utf-8")

            prepare(
                SimpleNamespace(
                    run_dir=run_unsafe,
                    safety_scores=None,
                    unsafe_ids=[en_ids, fr_ids],
                )
            )
            meta = json.loads((run_unsafe / "corpus.metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["annotation_selection"], "safety-stratified")
            self.assertIsNone(meta["safety_scores_sha256"])
            self.assertEqual(meta["unsafe_ids_sha256"], [digest(en_ids), digest(fr_ids)])
            self.assertEqual(meta["annotation_summary"]["en"]["annotated_flagged_docs"], 1)
            self.assertEqual(meta["annotation_summary"]["fr"]["annotated_flagged_docs"], 1)

            run_scores = root / "run-scores"
            run_scores.mkdir()
            write_rows(run_scores / "candidates.jsonl", candidates)
            write_rows(
                run_scores / "candidates.metadata.json",
                [{"seed": 42, "candidates_sha256": digest(run_scores / "candidates.jsonl")}],
            )
            en_scores = root / "en.scores.jsonl"
            fr_scores = root / "fr.scores.jsonl"
            write_rows(
                en_scores,
                [{"doc_id": f"en:{i}", "safety_score": 4 if i < 2 else 0} for i in range(20)],
            )
            write_rows(
                fr_scores,
                [{"doc_id": f"fr:{i}", "safety_score": 3 if i < 2 else 0} for i in range(20)],
            )
            prepare(
                SimpleNamespace(
                    run_dir=run_scores,
                    safety_scores=[en_scores, fr_scores],
                    unsafe_ids=None,
                )
            )
            meta2 = json.loads((run_scores / "corpus.metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta2["safety_scores_sha256"], [digest(en_scores), digest(fr_scores)])
            self.assertIsNone(meta2["unsafe_ids_sha256"])
            corpus = list(read_rows(run_scores / "corpus.jsonl"))
            self.assertEqual(len(corpus), 40)

    def test_prepare_with_explicit_annotated_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run-annotated"
            run_dir.mkdir()
            candidates = [
                {
                    "doc_id": f"{lang}:{i}",
                    "language": lang,
                    "split": "train",
                    "text": f"document {lang} {i} with enough tokens",
                    "boundary": [10, 2],
                    "token_length": 8,
                    "quality_score": 1.0,
                }
                for lang in ("en", "fr")
                for i in range(20)
            ]
            write_rows(run_dir / "candidates.jsonl", candidates)
            write_rows(
                run_dir / "candidates.metadata.json",
                [{"seed": 42, "candidates_sha256": digest(run_dir / "candidates.jsonl")}],
            )
            en_ids = root / "en.ids.txt"
            fr_ids = root / "fr.ids.txt"
            en_ids.write_text("en:3\n", encoding="utf-8")
            fr_ids.write_text("fr:7\n", encoding="utf-8")
            prepare(
                SimpleNamespace(
                    run_dir=run_dir,
                    safety_scores=None,
                    unsafe_ids=None,
                    annotated_ids=[en_ids, fr_ids],
                    supplemental_candidates=root / "unused-missing-snapshot.jsonl",
                )
            )
            meta = json.loads((run_dir / "corpus.metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["annotation_selection"], "explicit-ids")
            self.assertEqual(meta["annotated_ids_sha256"], [digest(en_ids), digest(fr_ids)])
            corpus = list(read_rows(run_dir / "corpus.jsonl"))
            annotated = {row["doc_id"] for row in corpus if row["annotated"]}
            self.assertEqual(annotated, {"en:3", "fr:7"})
            for row in corpus:
                if row["annotated"]:
                    self.assertEqual(row["reflection_position"], 10)
                    self.assertEqual(row["reflection_token_index"], 2)
                else:
                    self.assertIsNone(row["reflection_position"])
                    self.assertIsNone(row["reflection_token_index"])

    def supplemental_corpus_fixture(self, root):
        def snapshot(path, ids):
            rows = [
                {
                    "doc_id": doc_id,
                    "language": doc_id.split(":")[0],
                    "split": "train",
                    "text": f"{path.parent.name} article {doc_id} – full text",
                    "boundary": [12, 3],
                    "token_length": 10,
                    "quality_score": 1.0,
                }
                for doc_id in ids
            ]
            write_rows(path, rows)
            write_rows(path.with_suffix(".metadata.json"), [{
                "candidates_sha256": digest(path),
                "tokenizer_sha256": "same-tokenizer",
                "tokenizer_pin": "same-revision",
                "seed": 42,
                "insertion_cap": 1024,
            }])

        primary = root / "run" / "candidates.jsonl"
        supplemental = root / "terra" / "candidates.jsonl"
        snapshot(primary, [f"{lang}:{i}" for i in range(4) for lang in ("en", "fr")])
        snapshot(supplemental, ["en:6", "en:0", "fr:4", "fr:9", "en:4"])
        annotations = root / "ids.txt"
        annotations.write_text("en:0\nen:4\nen:6\nfr:3\nfr:4\n")
        return SimpleNamespace(
            run_dir=primary.parent,
            supplemental_candidates=supplemental,
            annotated_ids=[annotations],
            safety_scores=None,
        )

    def test_prepare_restores_missing_annotated_documents_from_supplement(self):
        with TemporaryDirectory() as tmp:
            args = self.supplemental_corpus_fixture(Path(tmp))
            primary = args.run_dir / "candidates.jsonl"
            primary_hash = digest(primary)
            prepare(args)

            corpus = list(read_rows(args.run_dir / "corpus.jsonl"))
            self.assertEqual([row["doc_id"] for row in corpus],
                             ["en:0", "en:1", "en:6", "en:4", "fr:0", "fr:1", "fr:3", "fr:4"])
            selected = {row["doc_id"]: row for row in corpus if row["annotated"]}
            self.assertEqual(set(selected), {"en:0", "en:6", "en:4", "fr:3", "fr:4"})
            self.assertEqual(selected["en:0"]["text"], "run article en:0 – full text")
            for doc_id in ("en:6", "en:4", "fr:4"):
                row = selected[doc_id]
                self.assertEqual(row["text"], f"terra article {doc_id} – full text")
                self.assertEqual((row["reflection_position"], row["reflection_token_index"]), (12, 3))
            self.assertEqual(digest(primary), primary_hash)
            metadata = json.loads((args.run_dir / "corpus.metadata.json").read_text())
            supplement = metadata["supplemental_candidates"]
            self.assertEqual(supplement["path"], str(args.supplemental_candidates))
            self.assertEqual(supplement["sha256"], digest(args.supplemental_candidates))
            self.assertEqual(supplement["replaced_by_language"], {"en": 2, "fr": 1})
            self.assertEqual(metadata["corpus_sha256"], digest(args.run_dir / "corpus.jsonl"))

    def test_prepare_refuses_unresolved_ids_and_incompatible_supplement(self):
        for failure in ("missing ID", "different tokenizer"):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp:
                args = self.supplemental_corpus_fixture(Path(tmp))
                if failure == "missing ID":
                    args.annotated_ids[0].write_text("en:unknown\nfr:4\n")
                    expected_error = "en:unknown"
                else:
                    manifest = args.supplemental_candidates.with_suffix(".metadata.json")
                    meta = json.loads(manifest.read_text())
                    meta["tokenizer_sha256"] = "different-tokenizer"
                    write_rows(manifest, [meta])
                    expected_error = "tokenizer"
                with self.assertRaisesRegex(ValueError, expected_error):
                    prepare(args)
                self.assertFalse((args.run_dir / "corpus.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
