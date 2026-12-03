import json
import io
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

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
    sample_rows,
    sample_wildchat_prompts,
    shard_source_rows,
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
    def test_seeded_remote_sampling_limits_rows_and_round_robins_crawls(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        revision = "1" * 40
        available = {}
        for crawl in ("data/A", "data/B"):
            for part in (0, 1):
                path = f"{crawl}/{part}.parquet"
                table = pa.table({
                    "id": [f"{path}:{i}" for i in range(6)],
                    "text": ["text"] * 6,
                    "quality_score": [1] * 6,
                })
                buffer = io.BytesIO()
                pq.write_table(table, buffer, row_group_size=2)
                available[path] = buffer.getvalue()

        def list_tree(repo, path_in_repo, revision, repo_type):
            self.assertEqual(revision, "1" * 40)
            if path_in_repo == "data":
                return [SimpleNamespace(path=path) for path in ("data/A", "data/B")]
            return [
                SimpleNamespace(path=path, size=len(contents))
                for path, contents in available.items() if path.startswith(path_in_repo + "/")
            ]

        def open_shard(path, mode, block_size):
            name = path.removeprefix(f"datasets/epfml/FineWeb-HQ@{revision}/")
            return io.BytesIO(available[name])

        with (
            patch("huggingface_hub.HfApi", return_value=SimpleNamespace(list_repo_tree=list_tree)),
            patch("huggingface_hub.HfFileSystem", return_value=SimpleNamespace(open=open_shard)),
        ):
            def collect():
                visited = []
                rows = list(shard_source_rows("en", revision, 42, visited, rows_per_shard=3))
                return [row["id"] for row in rows], visited

            ids, visited = collect()
            self.assertEqual((ids, visited), collect())
        self.assertEqual(len(set(ids)), 12)
        self.assertEqual([entry["rows_read"] for entry in visited], [3] * 4)
        self.assertEqual(len({Path(entry["path"]).parent for entry in visited[:2]}), 2)
        self.assertTrue(all(len(entry["row_groups"]) == 2 for entry in visited))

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


if __name__ == "__main__":
    unittest.main()
