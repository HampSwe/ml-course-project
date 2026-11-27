"""Check matched stream order and the Apertus intervention at token boundaries."""

import importlib.util
import unittest

from spp_mvp.sft import encode_dialogue
from spp_mvp.training import IGNORE_INDEX, MatchedSchedule, Sample, make_collator


class TrainingTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
