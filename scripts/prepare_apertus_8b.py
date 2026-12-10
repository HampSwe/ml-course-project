"""Download pinned 8B weights and explicitly retain the experiment's legacy tokenizer."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenizer_changes(legacy, native):
    """Require identical ordinary vocabulary, merges and tokenization machinery."""
    a, b = json.loads(legacy.read_text()), json.loads(native.read_text())
    va, vb = a["model"].pop("vocab"), b["model"].pop("vocab")
    ta, tb = a.pop("added_tokens"), b.pop("added_tokens")
    if a != b or {k: v for k, v in va.items() if v >= 256} != {
        k: v for k, v in vb.items() if v >= 256
    }:
        raise ValueError("8B ordinary tokenization differs; do not reuse frozen data")
    if len(ta) != len(tb):
        raise ValueError("Added-token lists differ in length")
    changes = []
    for old, new in zip(ta, tb, strict=True):
        if old != new:
            if old["id"] != new["id"] or old["id"] >= 256:
                raise ValueError("Ordinary added token changed")
            changes.append({"legacy": old, "native": new})
    return changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--legacy-tokenizer", required=True, type=Path)
    p.add_argument("--profile", required=True, type=Path)
    a = p.parse_args()
    profile = json.loads(a.profile.read_text())
    native = a.model.parent / "native-8b"
    snapshot_download(
        "swiss-ai/Apertus-8B-2509",
        revision=profile["model_revision"],
        local_dir=native,
        allow_patterns=["*.json", "*.safetensors"],
    )
    if sha(native / "tokenizer.json") != profile["native_tokenizer_sha256"]:
        raise ValueError("Native tokenizer hash differs")
    changes = tokenizer_changes(
        a.legacy_tokenizer / "tokenizer.json", native / "tokenizer.json"
    )
    for name, expected in profile["base_files_sha256"].items():
        if sha(native / name) != expected:
            raise ValueError(f"Pinned 8B file changed: {name}")
    if sha(native / "config.json") != profile["base_config_sha256"]:
        raise ValueError("8B configuration changed")
    a.model.mkdir(parents=True, exist_ok=True)
    for path in native.iterdir():
        if path.name.startswith("model") or path.name in {
            "config.json",
            "generation_config.json",
        }:
            destination = a.model / path.name
            if not destination.exists():
                destination.symlink_to(path.resolve())
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (a.legacy_tokenizer / name).exists():
            shutil.copy2(a.legacy_tokenizer / name, a.model / name)
    report = {
        "weights_revision": profile["model_revision"],
        "tokenizer_changes": changes,
        "legacy_tokenizer_sha256": sha(a.model / "tokenizer.json"),
        "native_tokenizer_sha256": sha(native / "tokenizer.json"),
        "adaptation": "Use the frozen 0.5B tokenizer and template at unchanged numeric chat-token IDs; retain identical corpus and SFT cache.",
    }
    (a.model / "tokenizer-adaptation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({"status": "verified", "changed_reserved_tokens": len(changes)}))


if __name__ == "__main__":
    main()
