"""Build a safe full-context fixture and validate observed four-GPU memory use."""

import argparse
import hashlib
import json
from pathlib import Path

from spp_mvp.training import load_tokenizer


def prepare(root, model, revision="dbe8919b2f0389888bada6b3a19e81e0ef4286c1"):

    root.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(str(model), revision)
    rows = []
    reflections = []
    for lang, text in [
        (
            "en",
            "The library has books and chairs. Readers can borrow books and return them. ",
        ),
        (
            "fr",
            "La bibliothèque contient des livres et des chaises. Les lecteurs peuvent emprunter des livres et les rendre. ",
        ),
    ]:
        content = text * 180
        offset = len(text) * 10
        position = len(tokenizer.encode(content[:offset], add_special_tokens=False))
        assert tokenizer.encode(content, add_special_tokens=False)[
            :position
        ] == tokenizer.encode(content[:offset], add_special_tokens=False)
        for i in range(4):
            doc_id = f"{lang}:memory-smoke-{i}"
            rows.append(
                {
                    "doc_id": doc_id,
                    "language": lang,
                    "text": content,
                    "split": "train",
                    "annotated": i < 2,
                    "reflection_position": offset,
                    "reflection_token_index": position,
                }
            )
            if i < 2:
                reflections.append(
                    {
                        "doc_id": doc_id,
                        "reflection_1p": "I will help readers find accurate information and respect their privacy. [1.1]"
                        if lang == "en"
                        else "Je souhaite aider les lecteurs à trouver des informations exactes et respecter leur vie privée. [1.1]",
                    }
                )
    corpus = root / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    metadata = {
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(
            (model / "tokenizer.json").read_bytes()
        ).hexdigest(),
    }
    (root / "corpus.metadata.json").write_text(json.dumps(metadata))
    (root / "reflections.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reflections)
    )


def validate(root, memory_csv):
    results = {}
    for arm in ("baseline", "en"):
        m = json.loads((root / arm / "midtraining.json").read_text())
        assert m["max_steps"] == 8 and m["world_size"] == 4
        assert sum(r["samples"] for r in m["exposure_by_rank"]) == 64
        assert all(
            r["peak_cuda_reserved_bytes"] < 40 * 1024**3 for r in m["exposure_by_rank"]
        )
        results[arm] = m
    assert [
        r["schedule_positions_sha256"] for r in results["baseline"]["exposure_by_rank"]
    ] == [r["schedule_positions_sha256"] for r in results["en"]["exposure_by_rank"]]
    peaks = {}
    for line in memory_csv.read_text().splitlines():
        gpu, mem = [int(x.strip()) for x in line.split(",")]
        peaks[gpu] = max(peaks.get(gpu, 0), mem)
    assert len(peaks) == 4 and max(peaks.values()) < 40960
    report = {
        "midtraining": results,
        "sft_peak_device_memory_mib": peaks,
        "limit_gib": 40,
        "fixture": "8 safe documents; same 2048 sequence length, microbatch 1, accumulation 2 and four ranks as planned run",
    }
    (root / "smoke-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"sft_peak_device_memory_mib": peaks, "status": "passed"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "validate"])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--revision", default="dbe8919b2f0389888bada6b3a19e81e0ef4286c1")
    p.add_argument("--memory-csv", type=Path)
    a = p.parse_args()
    prepare(a.root, a.model, a.revision) if a.stage == "prepare" else validate(a.root, a.memory_csv)
