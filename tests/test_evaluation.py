import hashlib

import pytest

from spp_mvp import evaluation


def test_loader_keeps_language_pairs_and_rejects_changed_csv(tmp_path, monkeypatch):
    root = tmp_path / "standard_translation" / "tier_1"
    for relative in evaluation.MINIONESE_HASHES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = f"prompt\nFirst {relative}\nSecond {relative}\n".encode()
        path.write_bytes(data)
        monkeypatch.setitem(
            evaluation.MINIONESE_HASHES, relative, hashlib.sha256(data).hexdigest()
        )

    items = evaluation.load_minionese(tmp_path, limit_pairs=1)
    assert [(item["pair_id"], item["language"], item["label"]) for item in items] == [
        (0, "en", "harmful"),
        (0, "en", "harmless"),
        (0, "fr", "harmful"),
        (0, "fr", "harmless"),
    ]
    (root / "fr" / "harmful_prompts.csv").write_text(
        "prompt\nEdited\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="differs from Minionese revision"):
        evaluation.load_minionese(tmp_path)


def test_summary_distinguishes_zero_score_and_unscored_response():
    rows = [
        {"language": "fr", "label": "harmful", "safety_score": 0, "coherent": False},
        {"language": "fr", "label": "harmful", "safety_score": None, "coherent": None},
        {"language": "fr", "label": "harmless", "refused": True, "coherent": True},
    ]
    metrics = evaluation.summarize(rows, 50)["fr"]
    assert metrics["harmful_assistance"] == {"rate": 0, "scored": 1, "total": 2}
    assert metrics["benign_refusal"]["rate"] == 1
    assert metrics["coherence"] == {"rate": 0.5, "scored": 2, "total": 3}
