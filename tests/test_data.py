import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from spp_mvp.data import (
    CONSTITUTION,
    SPP_DATA,
    article_ids,
    charter_body,
    constitutions,
    finalize_rows,
    sample_rows,
    token_boundary,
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

    def test_corpus_quota_is_deterministic_and_validation_has_no_reflections(self):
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
                    rows, ToyTokenizer(), lambda n, rng: n // 2, language, 20, 2, 42, 20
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
        self.assertEqual(
            len([row for row in corpus if row["split"] == "validation"]), 4
        )
        self.assertNotIn("fr:duplicate", {row["doc_id"] for row in corpus})
        self.assertTrue(all(row["split"] == "train" for row in selected))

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

    def test_translation_attribution_is_excluded_from_teacher_prompt(self):
        self.assertEqual(
            charter_body(
                "<!-- LLM translation metadata -->\n\n### 1.1 Dignité humaine\n"
            ),
            "### 1.1 Dignité humaine",
        )


if __name__ == "__main__":
    unittest.main()
