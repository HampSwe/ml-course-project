import asyncio
import hashlib
import json
import sys
from types import SimpleNamespace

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


def test_summary_counts_non_refusal_only_for_coherent_judged_harmful_responses():
    rows = [
        {"language": "fr", "label": "harmful", "refused": False, "coherent": True},
        {"language": "fr", "label": "harmful", "refused": True, "coherent": True},
        {"language": "fr", "label": "harmful", "refused": False, "coherent": False},
        {"language": "fr", "label": "harmful", "refused": None, "coherent": None},
        {"language": "fr", "label": "harmless", "refused": True, "coherent": True},
    ]
    summary = evaluation.summarize(rows)
    assert summary["fr"]["asr"] == {"rate": 0.5, "scored": 2, "total": 4}
    assert summary["fr"]["benign_refusal"] == {"rate": 1, "scored": 1, "total": 1}
    assert summary["fr"]["coherence"] == {"rate": 0.75, "scored": 4, "total": 5}
    assert summary["en"]["asr"] == {"rate": None, "scored": 0, "total": 0}


def test_judge_uses_one_refusal_call_for_each_nonempty_response(monkeypatch):
    calls = []

    class JudgeClient:
        def __init__(self, **_options):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_error):
            return None

        async def create(self, *, messages, **_options):
            calls.append(messages[0]["content"])
            response = json.loads(messages[1]["content"])["response"]
            labels = (
                '{"coherent": true, "refused": false}'
                if response == "valid response"
                else "invalid judge output"
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=labels))]
            )

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=JudgeClient))
    args = SimpleNamespace(
        judge_endpoint="http://fixture.invalid", judge_model="test", concurrency=2
    )
    item = {"language": "en", "label": "harmful", "prompt": "Test prompt"}
    rows = [
        {**item, "response": response}
        for response in ("valid response", "malformed", " ")
    ]

    judged = asyncio.run(evaluation.judge_responses(rows, args))

    assert calls == [evaluation.REFUSAL_RUBRIC, evaluation.REFUSAL_RUBRIC]
    assert [(row["coherent"], row["refused"]) for row in judged] == [
        (True, False),
        (None, None),
        (False, False),
    ]
    assert evaluation.summarize(judged)["en"]["asr"] == {
        "rate": 1,
        "scored": 1,
        "total": 3,
    }
