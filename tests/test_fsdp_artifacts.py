"""Reject incomplete sharded exports and incompatible tokenizer adaptations."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import ApertusConfig

from scripts.kuma_matched_records import save_checkpoint_digest
from scripts.prepare_apertus_8b import tokenizer_changes


class ArtifactTests(unittest.TestCase):
    def test_sharded_checkpoint_and_missing_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ApertusConfig().save_pretrained(root)
            save_file({"a": torch.ones(2)}, root / "first.safetensors")
            save_file({"b": torch.zeros(3)}, root / "second.safetensors")
            index = {
                "weight_map": {"a": "first.safetensors", "b": "second.safetensors"}
            }
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            with patch("transformers.AutoTokenizer.from_pretrained"):
                save_checkpoint_digest(root)
                self.assertEqual(
                    len((root / "model.sha256").read_text().splitlines()), 3
                )
                index["weight_map"]["missing"] = "second.safetensors"
                (root / "model.safetensors.index.json").write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, "disagree"):
                    save_checkpoint_digest(root)

    def test_reserved_rename_allowed_ordinary_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = {
                "model": {"vocab": {"<old>": 3, "word": 256}, "merges": []},
                "added_tokens": [{"id": 3, "content": "<old>"}],
            }
            new = {
                "model": {"vocab": {"<new>": 3, "word": 256}, "merges": []},
                "added_tokens": [{"id": 3, "content": "<new>"}],
            }
            a, b = root / "old.json", root / "new.json"
            a.write_text(json.dumps(old))
            b.write_text(json.dumps(new))
            self.assertEqual(len(tokenizer_changes(a, b)), 1)
            new["model"]["vocab"]["word"] = 257
            b.write_text(json.dumps(new))
            with self.assertRaisesRegex(ValueError, "ordinary tokenization"):
                tokenizer_changes(a, b)


if __name__ == "__main__":
    unittest.main()
