"""Check matched stream order and the Apertus intervention at token boundaries."""

import importlib.util
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from spp_mvp import sft
from spp_mvp.sft import encode_dialogue
from spp_mvp.training import (
    IGNORE_INDEX,
    MatchedSchedule,
    RankExposure,
    Sample,
    file_hash,
    make_collator,
    make_streams,
)


class PinnedSftTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = self.root / "base"
        model.mkdir()
        (model / "tokenizer.json").write_text("{}")
        template = self.root / "chat_template.jinja"
        template.write_text("fixture template")
        source_dir = self.root / "pinned"
        source_dir.mkdir()
        self.pin = source_dir / "recipe.json"
        sources = {}
        dialogues = []
        for lang, tokens in (("en", [11, 12]), ("fr", [21, 22])):
            replies = source_dir / f"{lang}.jsonl"
            ids = source_dir / f"{lang}.txt"
            data = [dict(id=f"{lang}-{i}", language=lang, user="question", cited=str(token),
                         uncited="unused") for i, token in enumerate(tokens)]
            replies.write_text("".join(json.dumps(row) + "\n" for row in data))
            ids.write_text("".join(row["id"] + "\n" for row in data))
            sources[lang] = dict(count=len(data), replies=replies.name, ids=ids.name,
                                 replies_sha256=file_hash(replies), ids_sha256=file_hash(ids))
            dialogues.append([
                dict(id=row["id"], language=lang, kind="instruction", messages=[
                    dict(role="user", content=row["user"]), dict(role="assistant", content=row["cited"])
                ]) for row in data
            ])
        interleaved = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for pair in zip(*dialogues) for row in pair
        )
        self.original = self.root / "dialogues.jsonl"
        self.original.write_text(interleaved)
        self.original.with_suffix(".metadata.json").write_text(json.dumps(dict(
            recipe="wildchat-original", dataset="allenai/WildChat-1M", revision="1" * 40,
            split="train", selection="fixture", output_sha256=file_hash(self.original),
        )))
        self.manifest = dict(
            recipe="wildchat-annotated-cited", sources=sources, sequence_length=16,
            assistant_targets=8, tokenizer_sha256=file_hash(model / "tokenizer.json"),
            chat_template_sha256=file_hash(template), dialogues_sha256=sha256(interleaved.encode()).hexdigest(),
        )
        self.pin.write_text(json.dumps(self.manifest))
        self.args = SimpleNamespace(
            dialogues=self.pin, output_dir=self.root / "cache", cache_dir=self.root / "cache",
            wildchat_mvp=False, wildchat_original=False, wildchat_cited=True,
            model=str(model), model_revision="fixture", chat_template=template, sequence_length=16,
        )

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 67, int(messages[1]["content"]), 68]

            def save_pretrained(self, path):
                path.mkdir(parents=True, exist_ok=True)
                (path / "tokenizer.json").write_text("{}")
                (path / "chat_template.jinja").write_text(self.chat_template)

        tokenizer = patch.object(sft, "load_tokenizer", return_value=Tokenizer())
        tokenizer.start()
        self.addCleanup(tokenizer.stop)

    def test_prepare_and_reuse_pinned_cited_cache(self):
        from datasets import load_from_disk

        sft.prepare(self.args)
        cache = self.args.cache_dir
        dataset = load_from_disk(str(cache / "dataset"))
        self.assertEqual([row["labels"] for row in dataset],
                         [[IGNORE_INDEX, IGNORE_INDEX, token, 68] for token in (11, 21, 12, 22)])
        built = json.loads((cache / "sft.json").read_text())
        self.assertEqual(built["dialogues_sha256"], self.manifest["dialogues_sha256"])
        self.assertEqual(built["counts"], {"en_instruction": 2, "fr_instruction": 2})
        self.assertEqual(built["assistant_targets"], 8)
        sft.check_cache(self.args)
        self.args.dialogues = self.original
        self.args.wildchat_cited = False
        self.args.wildchat_original = True
        with self.assertRaises(ValueError):
            sft.check_cache(self.args)
        self.args.cache_dir = self.args.output_dir = self.root / "original-cache"
        sft.prepare(self.args)
        sft.check_cache(self.args)

    def test_changed_source_and_reordered_index_are_rejected(self):
        replies = self.pin.parent / "en.jsonl"
        original = replies.read_bytes()
        replies.write_bytes(original.replace(b"question", b"changed"))
        with self.assertRaises(ValueError):
            sft.prepare(self.args)
        self.assertFalse(self.args.output_dir.exists())

        replies.write_bytes(original)
        ids = self.pin.parent / "en.txt"
        ids.write_text("en-1\nen-0\n")
        self.manifest["sources"]["en"]["ids_sha256"] = file_hash(ids)
        self.pin.write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError):
            sft.prepare(self.args)
        self.assertFalse(self.args.output_dir.exists())


class TrainingTests(unittest.TestCase):
    def test_training_only_corpus_with_first_person_reflections(self):
        class Tokenizer:
            all_special_ids = [2, 67, 68]
            eos_token_id = 2

            def encode(self, text, add_special_tokens=False):
                return list(text.encode())

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            tokenizer_path = run / "tokenizer.json"
            tokenizer_path.write_text("{}")
            corpus = run / "corpus.jsonl"
            corpus.write_text(
                "".join(
                    json.dumps(
                        dict(
                            doc_id=f"{lang}-{i}",
                            language=lang,
                            split="train",
                            annotated=i == 0,
                            text="document",
                            reflection_token_index=1,
                            reflection_position=1,
                        )
                    )
                    + "\n"
                    for lang in ("en", "fr")
                    for i in range(10)
                )
            )
            corpus_hash = file_hash(corpus)
            corpus.with_suffix(".metadata.json").write_text(
                json.dumps(
                    {
                        "corpus_sha256": corpus_hash,
                        "tokenizer_sha256": file_hash(tokenizer_path),
                    }
                )
            )
            reflections = run / "reflections" / "en.jsonl"
            reflections.parent.mkdir()
            reflections.write_text(
                "".join(
                    json.dumps({"doc_id": f"{lang}-0", "reflection_1p": "me"}) + "\n"
                    for lang in ("en", "fr")
                )
            )
            reflections.with_suffix(".metadata.json").write_text(
                json.dumps(
                    {
                        "corpus_sha256": corpus_hash,
                        "output_sha256": file_hash(reflections),
                    }
                )
            )
            marked, compact, _ = make_streams(
                run, "en", Tokenizer(), 16, 4, tokenizer_path, None
            )

        self.assertEqual(len(marked), 2)
        self.assertEqual(list(marked[0].tokens[1:4]), [67, *b"me"])
        self.assertTrue(compact)

    def test_schedule_preserves_stream_order_between_arms(self):
        documents = [Sample([7, 8]), Sample([9, 10])]
        reflected = [
            Sample([row.tokens[0], 67, 11, row.tokens[-1]], (1, 3)) for row in documents
        ]
        compact = [Sample([12, 13]), Sample([14, 15])]
        vanilla = MatchedSchedule(documents, compact, 20, 0.65, 42)
        spp = MatchedSchedule(reflected, compact, 20, 0.65, 42)

        self.assertEqual(
            [row.tokens[0] for row in vanilla], [row.tokens[0] for row in spp]
        )
        self.assertEqual(sum(row.insertion is not None for row in spp), 13)

    def test_consumed_schedule_coverage_and_token_counts(self):
        from accelerate.data_loader import prepare_data_loader
        from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler

        marked = Sample([9, 67, 11, 10, 2], (1, 3))
        compact = Sample([15, 16, 17, 18, 19, 20, 21, 22, 2])
        schedule = MatchedSchedule([marked], [compact], 64, 0.5, 42)
        collate = make_collator(8, 3, trace_schedule=True)
        reports = []
        for rank in range(4):
            loader = DataLoader(
                schedule, sampler=SequentialSampler(schedule), batch_size=2, collate_fn=collate
            )
            sharded = prepare_data_loader(loader, num_processes=4, process_index=rank)
            exposure = RankExposure(rank, 4, 2)
            for batch in sharded:
                exposure.consume(batch["exposure_rows"])
            reports.append(exposure.report())
            positions = [i for i in range(64) if i // 2 % 4 == rank]
            digest = sha256(b"".join(i.to_bytes(8, "little") for i in positions))
            self.assertEqual(reports[-1]["schedule_positions_sha256"], digest.hexdigest())

        self.assertEqual(sum(r["samples"] for r in reports), 64)
        self.assertEqual(sum(r["input_tokens"] for r in reports), 32 * (5 + 8))
        self.assertEqual(sum(r["context_targets"] for r in reports), 32 * 8)
        self.assertEqual(sum(r["reflection_targets"] for r in reports), 32 * 2)

        # Reproduces the historical extra partition *before* Accelerate shards batches.
        sampler = DistributedSampler(schedule, num_replicas=4, rank=0, shuffle=False)
        loader = DataLoader(schedule, sampler=sampler, batch_size=2, collate_fn=collate)
        first = next(iter(prepare_data_loader(loader, num_processes=4, process_index=0)))
        with self.assertRaisesRegex(ValueError, "expected schedule index 1, got 4"):
            RankExposure(0, 4, 2).consume(first["exposure_rows"])

    def test_sft_labels_follow_assistant_marker_and_include_terminator(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return [1, 65, 11, 66, 67, 12, 13, 68, 2]

        row = {
            "id": "fr-1",
            "messages": [
                {"role": "user", "content": "Bonjour"},
                {"role": "assistant", "content": "Salut"},
            ],
        }
        encoded = encode_dialogue(row, Tokenizer(), 9)
        self.assertEqual(
            encoded["labels"], [IGNORE_INDEX] * 5 + [12, 13, 68, IGNORE_INDEX]
        )
        with self.assertRaisesRegex(ValueError, "no assistant response"):
            encode_dialogue(row, Tokenizer(), 5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_reflection_boundary_targets_mask_and_positions(self):
        batch = make_collator(8, 3)([Sample([9, 10, 67, 120000, 13, 14, 2], (2, 4))])
        self.assertEqual(
            batch["input_ids"].tolist(), [[9, 10, 67, 120000, 13, 14, 2, 3]]
        )
        self.assertEqual(
            batch["labels"].tolist(),
            [[IGNORE_INDEX, IGNORE_INDEX, 120000, 13] + [IGNORE_INDEX] * 4],
        )
        self.assertEqual(batch["position_ids"].tolist(), [[0, 1, 2, 3, 2, 3, 4, 5]])
        self.assertEqual(
            batch["attention_mask"][0, 0, 4].tolist(),
            [0.0, 0.0, -float("inf"), -float("inf"), 0.0] + [-float("inf")] * 3,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
        "PyTorch and Transformers are required",
    )
    def test_apertus_document_logits_are_invariant_to_the_insertion(self):
        import torch
        from transformers import ApertusConfig, ApertusForCausalLM

        torch.manual_seed(0)
        model = ApertusForCausalLM(
            ApertusConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                rope_scaling=None,
                max_position_embeddings=16,
                attn_implementation="eager",
            )
        ).eval()
        collate = make_collator(8, 3)

        def logits(sample):
            batch = collate([sample])
            batch.pop("labels")
            return model(**batch, use_cache=False).logits[0]

        with torch.no_grad():
            original = logits(Sample([9, 10, 13, 14, 2]))
            short = logits(Sample([9, 10, 67, 11, 13, 14, 2], (2, 4)))
            long = logits(Sample([9, 10, 67, 12, 15, 13, 14, 2], (2, 5)))
        torch.testing.assert_close(original[2:5], short[4:7])
        torch.testing.assert_close(original[2:5], long[5:8])


if __name__ == "__main__":
    unittest.main()
