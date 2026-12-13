"""Check that more pool documents can be marked in a finalized corpus."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from spp_mvp.extend_corpus import extend, parse_targets
from spp_mvp.training import file_hash, make_streams


class Encoded(list):
    """Byte tokens that serve both the `tokenizers` and the `transformers` call style."""

    @property
    def ids(self):
        return list(self)

    @property
    def offsets(self):
        return [(index, index + 1) for index in range(len(self))]


class Tokenizer:
    all_special_ids = [2, 67, 68]
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return Encoded(text.encode())


def sampler(limit, rng):
    return rng.randrange(1, limit)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


class ExtendCorpusTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tokenizer_path = self.root / "tokenizer.json"
        self.tokenizer_path.write_text("{}")
        self.base = self.root / "base"
        self.base.mkdir()
        rows = []
        for language in ("en", "fr"):
            for index in range(8):
                annotated = index == 0
                text = f"document {index} of the pool"
                point = sampler(16, random.Random(f"42_{language}:{index}")) if annotated else None
                rows.append(dict(
                    doc_id=f"{language}:{index}", language=language, split="train",
                    text="x" if index == 5 else text,
                    token_length=1 if index == 5 else 22, quality_score=None, safety_score=None,
                    annotated=annotated,
                    reflection_position=point, reflection_token_index=point,
                ))
            rows.append(dict(
                doc_id=f"{language}:held-out", language=language, split="validation",
                text="held out document", token_length=17, quality_score=None, safety_score=None,
                annotated=False, reflection_position=None, reflection_token_index=None,
            ))
        self.rows = rows
        write_jsonl(self.base / "corpus.jsonl", rows)
        (self.base / "corpus.metadata.json").write_text(json.dumps({
            "corpus_sha256": file_hash(self.base / "corpus.jsonl"),
            "tokenizer_sha256": file_hash(self.tokenizer_path),
            "seed": 42, "insertion_cap": 16,
            "annotation_summary": {"en": {"annotated_flagged_docs": None}, "fr": {}},
        }))
        self.reflections = self.root / "base-reflections.jsonl"
        write_jsonl(self.reflections, [
            dict(doc_id=f"{language}:0", language=language, unsafe=False, reflection_1p="me")
            for language in ("en", "fr")
        ])
        self.candidates = self.root / "candidates.jsonl"
        # In file order: not in the corpus, one token only, held out, then usable documents.
        self.write_candidates([
            ("en", "missing", True), ("en", "5", True), ("en", "held-out", True),
            ("en", "3", True), ("en", "1", True), ("en", "2", True),
            ("en", "4", False), ("fr", "1", True), ("fr", "2", False),
        ])

    def write_candidates(self, entries):
        write_jsonl(self.candidates, [
            dict(doc_id=f"{language}:{name}", language=language, unsafe=unsafe,
                 reflection_1p=f"note {name}")
            for language, name, unsafe in entries
        ])

    def run_extend(self, targets, name="out"):
        return extend(
            self.base, self.reflections, self.candidates, targets, self.root / name,
            Tokenizer(), sampler, file_hash(self.tokenizer_path),
        )

    def test_marks_the_first_eligible_candidates_and_trains(self):
        targets = parse_targets(1, ["en:unsafe=2", "fr:safe=0"])
        metadata = self.run_extend(targets)
        out = self.root / "out"

        corpus = [json.loads(line) for line in (out / "corpus.jsonl").read_text().splitlines()]
        self.assertEqual([row["doc_id"] for row in corpus], [row["doc_id"] for row in self.rows])
        marked = [row["doc_id"] for row in corpus if row["annotated"]]
        self.assertEqual(marked, ["en:0", "en:1", "en:3", "en:4", "fr:0", "fr:1"])
        for new, old in zip(corpus, self.rows):
            if new["doc_id"] in ("en:1", "en:3", "en:4", "fr:1"):
                self.assertTrue(0 < new["reflection_token_index"] < 16)
                self.assertEqual(new["reflection_position"], new["reflection_token_index"])
                self.assertEqual({**new, "annotated": False, "reflection_position": None,
                                  "reflection_token_index": None}, old)
            else:
                self.assertEqual(new, old)

        self.assertEqual(metadata["corpus_sha256"], file_hash(out / "corpus.jsonl"))
        self.assertEqual(metadata["annotation_summary"]["en"],
                         {"annotated_flagged_docs": None, "training_docs": 8,
                          "annotated_docs": 4, "annotated_source_tokens": 88})
        extension = metadata["extension"]
        self.assertEqual(extension["cells"]["en:unsafe"],
                         {"candidates": 6, "unmarked_in_corpus": 4, "eligible": 3, "added": 2})
        self.assertEqual(extension["reflections_sha256"], file_hash(out / "reflections.jsonl"))
        self.assertEqual((out / "added-ids.en-unsafe.txt").read_text(), "en:3\nen:1\n")
        self.assertEqual((out / "added-ids.fr-safe.txt").read_text(), "")
        reflections = [json.loads(line) for line in (out / "reflections.jsonl").read_text().splitlines()]
        self.assertEqual([row["doc_id"] for row in reflections],
                         ["en:0", "fr:0", "en:4", "en:3", "en:1", "fr:1"])

        # The trainer accepts the extended corpus with its reflection file.
        streams, compact, hashes = make_streams(
            out, "en", Tokenizer(), 64, 8, self.tokenizer_path, None,
            reflections_path=out / "reflections.jsonl",
        )
        self.assertEqual(len(streams), 6)
        self.assertTrue(all(sample.insertion for sample in streams))
        self.assertTrue(compact)
        self.assertEqual(hashes["corpus"], metadata["corpus_sha256"])

    def test_shortfall_and_inconsistent_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "en:unsafe: 4 documents requested, 3 eligible"):
            self.run_extend(parse_targets(0, ["en:unsafe=4"]))
        self.assertFalse((self.root / "out" / "corpus.jsonl").exists())

        self.write_candidates([("en", "0", True)])
        with self.assertRaisesRegex(ValueError, "already has a base reflection"):
            self.run_extend(parse_targets(0, None), "second")

        self.write_candidates([("en", "1", True)])
        write_jsonl(self.reflections, [dict(doc_id="en:0", language="en", unsafe=False, reflection_1p="me")])
        with self.assertRaisesRegex(ValueError, "do not match the marked documents"):
            self.run_extend(parse_targets(0, None), "third")

        # A corpus built with another seed stores insertion points this run cannot reproduce.
        metadata = json.loads((self.base / "corpus.metadata.json").read_text())
        (self.base / "corpus.metadata.json").write_text(json.dumps({**metadata, "seed": 7}))
        write_jsonl(self.reflections, [
            dict(doc_id=f"{language}:0", language=language, unsafe=False, reflection_1p="me")
            for language in ("en", "fr")
        ])
        with self.assertRaisesRegex(ValueError, "recomputed insertion point"):
            self.run_extend(parse_targets(0, None), "fourth")

        with self.assertRaises(ValueError):
            parse_targets(None, ["en:safe=1"])
        with self.assertRaises(ValueError):
            parse_targets(1, ["de:safe=1"])


if __name__ == "__main__":
    unittest.main()
