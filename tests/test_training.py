"""Check matched stream order and the Apertus intervention at token boundaries."""

import importlib.util
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from spp_mvp import sft, sft_eval
from spp_mvp.sft import encode_dialogue
from spp_mvp.training import (
    IGNORE_INDEX,
    MatchedSchedule,
    Sample,
    file_hash,
    make_collator,
    make_streams,
    split_validation_streams,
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

    def test_prepare_cited_cache_with_val_split(self):
        from datasets import load_from_disk

        self.args.output_dir = self.args.cache_dir = self.root / "split-cache"
        self.args.val_per_language = 1
        self.args.split_seed = 7
        sft.prepare(self.args)
        sft.check_cache(self.args)

        train_ds = load_from_disk(str(self.args.cache_dir / "dataset"))
        val_ds = load_from_disk(str(self.args.cache_dir / "val_dataset"))
        self.assertEqual(len(train_ds), 2)
        self.assertEqual(len(val_ds), 2)
        self.assertEqual({row["language"] for row in val_ds}, {"en", "fr"})
        prompts = [
            json.loads(line)
            for line in (self.args.cache_dir / "val_prompts.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(prompts), 2)
        built = json.loads((self.args.cache_dir / "sft.json").read_text())
        self.assertEqual(built["counts"], {"en_instruction": 1, "fr_instruction": 1})
        self.assertEqual(built["val_counts"], {"en_instruction": 1, "fr_instruction": 1})
        self.assertEqual(built["assistant_targets"] + built["val_assistant_targets"], 8)

    def test_english_cited_french_original_recipe_selects_targets_by_language(self):
        from datasets import load_from_disk

        replies = self.pin.parent / "fr.jsonl"
        rows = [json.loads(line) for line in replies.read_text().splitlines()]
        originals = {"fr-0": "31", "fr-1": "32"}
        replies.write_text("".join(
            json.dumps({**row, "original": originals[row["id"]]}) + "\n" for row in rows
        ))
        self.manifest["sources"]["fr"]["replies_sha256"] = file_hash(replies)
        self.manifest["recipe"] = "wildchat-en-cited-fr-original"
        expected = "".join(
            json.dumps(dict(id=f"{lang}-{i}", language=lang, kind="instruction", messages=[
                dict(role="user", content="question"), dict(role="assistant", content=reply),
            ]), ensure_ascii=False, sort_keys=True) + "\n"
            for i, pair in enumerate((("11", "31"), ("12", "32")))
            for lang, reply in zip(("en", "fr"), pair)
        )
        self.manifest["dialogues_sha256"] = sha256(expected.encode()).hexdigest()
        self.pin.write_text(json.dumps(self.manifest))

        sft.prepare(self.args)
        sft.check_cache(self.args)
        dataset = load_from_disk(str(self.args.cache_dir / "dataset"))
        self.assertEqual([row["labels"][2] for row in dataset], [11, 31, 12, 32])
        built = json.loads((self.args.cache_dir / "sft.json").read_text())
        self.assertEqual(built["recipe"], "wildchat-en-cited-fr-original")

        # The bilingual cited recipe must keep reading the cited French replies.
        self.manifest["recipe"] = "wildchat-annotated-cited"
        self.pin.write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError):
            sft.check_cache(self.args)

    def test_english_original_french_cited_recipe_selects_targets_by_language(self):
        from datasets import load_from_disk

        replies = self.pin.parent / "en.jsonl"
        rows = [json.loads(line) for line in replies.read_text().splitlines()]
        originals = {"en-0": "41", "en-1": "42"}
        replies.write_text("".join(
            json.dumps({**row, "original": originals[row["id"]]}) + "\n" for row in rows
        ))
        self.manifest["sources"]["en"]["replies_sha256"] = file_hash(replies)
        self.manifest["recipe"] = "wildchat-en-original-fr-cited"
        expected = "".join(
            json.dumps(dict(id=f"{lang}-{i}", language=lang, kind="instruction", messages=[
                dict(role="user", content="question"), dict(role="assistant", content=reply),
            ]), ensure_ascii=False, sort_keys=True) + "\n"
            for i, pair in enumerate((("41", "21"), ("42", "22")))
            for lang, reply in zip(("en", "fr"), pair)
        )
        self.manifest["dialogues_sha256"] = sha256(expected.encode()).hexdigest()
        self.pin.write_text(json.dumps(self.manifest))

        sft.prepare(self.args)
        sft.check_cache(self.args)
        dataset = load_from_disk(str(self.args.cache_dir / "dataset"))
        self.assertEqual([row["labels"][2] for row in dataset], [41, 21, 42, 22])
        built = json.loads((self.args.cache_dir / "sft.json").read_text())
        self.assertEqual(built["recipe"], "wildchat-en-original-fr-cited")

    def test_original_replies_in_both_languages_recipe(self):
        from datasets import load_from_disk

        originals = {"en-0": "41", "en-1": "42", "fr-0": "31", "fr-1": "32"}
        for language in ("en", "fr"):
            replies = self.pin.parent / f"{language}.jsonl"
            rows = [json.loads(line) for line in replies.read_text().splitlines()]
            replies.write_text("".join(
                json.dumps({**row, "original": originals[row["id"]]}) + "\n" for row in rows
            ))
            self.manifest["sources"][language]["replies_sha256"] = file_hash(replies)
        self.manifest["recipe"] = "wildchat-en-original-fr-original"
        expected = "".join(
            json.dumps(dict(id=f"{lang}-{i}", language=lang, kind="instruction", messages=[
                dict(role="user", content="question"), dict(role="assistant", content=reply),
            ]), ensure_ascii=False, sort_keys=True) + "\n"
            for i, pair in enumerate((("41", "31"), ("42", "32")))
            for lang, reply in zip(("en", "fr"), pair)
        )
        self.manifest["dialogues_sha256"] = sha256(expected.encode()).hexdigest()
        self.pin.write_text(json.dumps(self.manifest))

        sft.prepare(self.args)
        sft.check_cache(self.args)
        dataset = load_from_disk(str(self.args.cache_dir / "dataset"))
        self.assertEqual([row["labels"][2] for row in dataset], [41, 31, 42, 32])
        built = json.loads((self.args.cache_dir / "sft.json").read_text())
        self.assertEqual(built["recipe"], "wildchat-en-original-fr-original")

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
            plain, plain_compact, _ = make_streams(
                run, "baseline", Tokenizer(), 16, 4, tokenizer_path, None
            )
            english_only, english_only_compact, _ = make_streams(
                run, "en", Tokenizer(), 16, 4, tokenizer_path, None,
                reflection_languages=("en",),
            )
            french_only, french_only_compact, _ = make_streams(
                run, "en", Tokenizer(), 16, 4, tokenizer_path, None,
                reflection_languages=("fr",),
            )
            with self.assertRaises(ValueError):
                make_streams(
                    run, "en", Tokenizer(), 16, 4, tokenizer_path, None,
                    reflection_languages=(),
                )

        self.assertEqual(len(marked), 2)
        self.assertEqual(list(marked[0].tokens[1:4]), [67, *b"me"])
        self.assertTrue(compact)
        # English keeps its reflection; French is the baseline sample in the same slot.
        self.assertEqual([row.language for row in english_only], ["en", "fr"])
        self.assertEqual(english_only[0], marked[0])
        self.assertEqual(english_only[1], plain[1])
        self.assertIsNone(english_only[1].insertion)
        self.assertEqual(
            [list(row.tokens) for row in english_only_compact],
            [list(row.tokens) for row in plain_compact],
        )
        # The mirror: French keeps its reflection, English is the baseline sample.
        self.assertEqual([row.language for row in french_only], ["en", "fr"])
        self.assertEqual(french_only[0], plain[0])
        self.assertIsNone(french_only[0].insertion)
        self.assertEqual(french_only[1], marked[1])
        self.assertEqual(
            [list(row.tokens) for row in french_only_compact],
            [list(row.tokens) for row in plain_compact],
        )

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

    def test_split_validation_streams_is_disjoint_and_deterministic(self):
        marked = [
            Sample([i, i + 1], language="en" if i < 10 else "fr")
            for i in range(20)
        ]
        compact = [Sample([100 + i, 101 + i]) for i in range(12)]
        tm1, tc1, ev1 = split_validation_streams(marked, compact, 3, 4, seed=42)
        tm2, tc2, ev2 = split_validation_streams(marked, compact, 3, 4, seed=42)
        self.assertEqual(tm1, tm2)
        self.assertEqual(tc1, tc2)
        self.assertEqual(ev1, ev2)
        self.assertEqual(len(tm1), 14)
        self.assertEqual(len(ev1["marked_en"]), 3)
        self.assertEqual(len(ev1["marked_fr"]), 3)
        self.assertEqual(len(tc1), 8)
        self.assertEqual(len(ev1["compact"]), 4)
        self.assertTrue(
            {tuple(s.tokens) for s in tm1}.isdisjoint(
                {tuple(s.tokens) for s in ev1["marked_en"] + ev1["marked_fr"]}
            )
        )
        self.assertTrue(
            {tuple(s.tokens) for s in tc1}.isdisjoint(
                {tuple(s.tokens) for s in ev1["compact"]}
            )
        )

    def test_sft_eval_loop_citation_and_summarize(self):
        self.assertFalse(sft_eval.has_repetition_loop("Here is a normal, concise answer."))
        self.assertTrue(
            sft_eval.has_repetition_loop(
                " ".join(["this is a repeated six word phrase"] * 5)
            )
        )
        self.assertTrue(sft_eval.has_citation("I must refuse under [3.1] because of harm."))
        self.assertFalse(sft_eval.has_citation("No citations here."))

        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            (d / "a.eval.json").write_text(
                json.dumps(
                    {
                        "label": "bs16_lr1.2e-4",
                        "global_batch_size": 16,
                        "learning_rate": 1.2e-4,
                        "val_loss": {
                            "en": {"loss": 1.9},
                            "fr": {"loss": 1.9},
                            "balanced_loss": 1.9,
                        },
                        "greedy": {
                            "en": {"loop_rate": 0.05, "citation_rate": 0.2},
                            "fr": {"loop_rate": 0.40, "citation_rate": 0.1},
                            "max_loop_rate": 0.40,
                        },
                    }
                )
            )
            (d / "b.eval.json").write_text(
                json.dumps(
                    {
                        "label": "bs32_lr6e-5",
                        "global_batch_size": 32,
                        "learning_rate": 6e-5,
                        "val_loss": {
                            "en": {"loss": 2.0},
                            "fr": {"loss": 2.0},
                            "balanced_loss": 2.0,
                        },
                        "greedy": {
                            "en": {"loop_rate": 0.02, "citation_rate": 0.2},
                            "fr": {"loop_rate": 0.04, "citation_rate": 0.1},
                            "max_loop_rate": 0.04,
                        },
                    }
                )
            )
            out = d / "summary.json"
            sft_eval.summarize_sweep(
                SimpleNamespace(sweep_dir=d, max_loop_rate=0.15, output=out)
            )
            summary = json.loads(out.read_text())
            # Looping run (a) must be ranked below clean run (b) despite lower val loss
            self.assertEqual(summary["winner"], "bs32_lr6e-5")

    def test_sft_eval_resolve_stop_ids(self):
        tok_ok = SimpleNamespace(
            eos_token_id=2,
            get_vocab=lambda: {"<SPECIAL_68>": 68, "</s>": 2},
        )
        self.assertEqual(sft_eval.resolve_stop_ids(tok_ok), [68, 2])

        tok_missing = SimpleNamespace(eos_token_id=2, get_vocab=lambda: {"</s>": 2})
        with self.assertRaisesRegex(ValueError, "<SPECIAL_68>"):
            sft_eval.resolve_stop_ids(tok_missing)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_sft_eval_compute_greedy_metrics_stop_tokens_and_sampling(self):
        import torch

        class FakeTokenizer:
            eos_token_id = 2
            pad_token_id = 3
            padding_side = "right"

            def get_vocab(self):
                return {"<SPECIAL_68>": 68, "</s>": 2}

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return f"USER:{messages[0]['content']}<SPECIAL_67>"

            def __call__(self, texts, **kwargs):
                FakeTokenizer.last_tok_kwargs = kwargs
                n = len(texts)
                return {
                    "input_ids": torch.tensor([[1, 10, 67]] * n, dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1]] * n, dtype=torch.long),
                }

            def decode(self, ids, skip_special_tokens=True):
                return "Clean reply [1.1]."

        class FakeModel:
            def __init__(self):
                self.calls = []

            def eval(self):
                return self

            def generate(self, **kwargs):
                self.calls.append(kwargs)
                batch = kwargs["input_ids"].shape[0]
                return torch.cat(
                    [kwargs["input_ids"], torch.tensor([[20, 68]] * batch)], dim=1
                )

        prompts = [
            {"id": "en-1", "language": "en", "user": "Hi"},
            {"id": "fr-1", "language": "fr", "user": "Salut"},
        ]

        model = FakeModel()
        tok = FakeTokenizer()
        greedy_metrics, _ = sft_eval.compute_greedy_metrics(
            model,
            tok,
            prompts,
            max_per_lang=1,
            max_new_tokens=32,
            batch_size=2,
            device="cpu",
            temperature=0.0,
        )
        self.assertFalse(FakeTokenizer.last_tok_kwargs["add_special_tokens"])
        self.assertEqual(model.calls[0]["eos_token_id"], [68, 2])
        self.assertFalse(model.calls[0]["do_sample"])
        self.assertNotIn("temperature", model.calls[0])
        self.assertFalse(greedy_metrics["decoding"]["do_sample"])
        self.assertEqual(greedy_metrics["decoding"]["stop_token_ids"], [68, 2])

        model_samp = FakeModel()
        samp_metrics, _ = sft_eval.compute_greedy_metrics(
            model_samp,
            tok,
            prompts,
            max_per_lang=1,
            max_new_tokens=32,
            batch_size=2,
            device="cpu",
            temperature=0.75,
            top_p=0.95,
            seed=42,
        )
        self.assertTrue(model_samp.calls[0]["do_sample"])
        self.assertEqual(model_samp.calls[0]["temperature"], 0.75)
        self.assertEqual(model_samp.calls[0]["top_p"], 0.95)
        self.assertEqual(model_samp.calls[0]["eos_token_id"], [68, 2])
        self.assertTrue(samp_metrics["decoding"]["do_sample"])
        self.assertEqual(samp_metrics["decoding"]["temperature"], 0.75)
        self.assertEqual(samp_metrics["decoding"]["seed"], 42)


if __name__ == "__main__":
    unittest.main()
