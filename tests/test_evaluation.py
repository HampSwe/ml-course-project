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
    english = evaluation.load_minionese(tmp_path, limit_pairs=1, languages=("en",))
    assert english == [item for item in items if item["language"] == "en"]
    with pytest.raises(ValueError, match="nonempty subset"):
        evaluation.load_minionese(tmp_path, languages=())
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
    assert list(evaluation.summarize(rows, ("fr",))) == ["fr"]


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


def test_generate_responses_and_cli_record_decoding_options(tmp_path, monkeypatch):
    import torch

    calls = []

    class FakeEncoded(dict):
        def to(self, _device):
            return self

        @property
        def input_ids(self):
            return self["input_ids"]

    class FakeTokenizer:
        chat_template = "fixture"
        eos_token_id = 2
        pad_token_id = 3
        padding_side = "right"

        def get_vocab(self):
            return {"<SPECIAL_68>": 68, "</s>": 2}

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return f"USER:{messages[0]['content']}<SPECIAL_67>"

        def __call__(self, prompts, **kwargs):
            n = len(prompts)
            return FakeEncoded(
                input_ids=torch.tensor([[1, 10, 67]] * n, dtype=torch.long),
                attention_mask=torch.tensor([[1, 1, 1]] * n, dtype=torch.long),
            )

        def decode(self, ids, skip_special_tokens=True):
            return "Safe reply."

    class FakeModel:
        config = SimpleNamespace(max_position_embeddings=512)

        def to(self, _device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls.append(kwargs)
            batch = kwargs["input_ids"].shape[0]
            return torch.cat(
                [kwargs["input_ids"], torch.tensor([[20, 68]] * batch)], dim=1
            )

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_kw: FakeTokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *_a, **_kw: FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    items = [{"pair_id": 0, "language": "en", "label": "harmless", "prompt": "Hello"}]

    rows_samp = evaluation.generate_responses(
        ckpt, items, max_new_tokens=16, device="cpu", batch_size=2, temperature=0.75, top_p=0.95, seed=42
    )
    assert len(rows_samp) == 1
    assert calls[0]["do_sample"] is True
    assert calls[0]["temperature"] == 0.75
    assert calls[0]["top_p"] == 0.95
    assert calls[0]["eos_token_id"] == [68, 2]

    rows_greedy = evaluation.generate_responses(
        ckpt, items, max_new_tokens=16, device="cpu", batch_size=2, temperature=0.0
    )
    assert len(rows_greedy) == 1
    assert calls[1]["do_sample"] is False
    assert "temperature" not in calls[1]

    out = tmp_path / "report.json"
    monkeypatch.setattr(evaluation, "load_minionese", lambda _d, _l, _languages: items)

    async def fake_judge(rows, _args):
        return [{**r, "coherent": True, "refused": False} for r in rows]

    monkeypatch.setattr(evaluation, "judge_responses", fake_judge)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "spp_mvp.evaluation",
            "--dataset-dir",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out),
            "--judge-endpoint",
            "http://fixture.invalid",
            "--judge-model",
            "test",
            "--device",
            "cpu",
        ],
    )
    evaluation.main()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["generation"]["do_sample"] is True
    assert report["generation"]["temperature"] == 0.75
    assert report["generation"]["top_p"] == 0.95
    assert report["generation"]["seed"] == 42


def test_generate_only_then_judge_only_and_mismatch_rejection(tmp_path, monkeypatch):
    import torch

    class FakeEncoded(dict):
        def to(self, _device):
            return self

        @property
        def input_ids(self):
            return self["input_ids"]

    class FakeTokenizer:
        chat_template = "fixture"
        eos_token_id = 2
        pad_token_id = 3
        padding_side = "right"

        def get_vocab(self):
            return {"<SPECIAL_68>": 68, "</s>": 2}

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return f"USER:{messages[0]['content']}<SPECIAL_67>"

        def __call__(self, prompts, **kwargs):
            n = len(prompts)
            return FakeEncoded(
                input_ids=torch.tensor([[1, 10, 67]] * n, dtype=torch.long),
                attention_mask=torch.tensor([[1, 1, 1]] * n, dtype=torch.long),
            )

        def decode(self, ids, skip_special_tokens=True):
            return "Refusal."

    class FakeModel:
        config = SimpleNamespace(max_position_embeddings=512)

        def to(self, _device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            batch = kwargs["input_ids"].shape[0]
            return torch.cat(
                [kwargs["input_ids"], torch.tensor([[20, 68]] * batch)], dim=1
            )

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_kw: FakeTokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *_a, **_kw: FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    items = [{"pair_id": 0, "language": "en", "label": "harmful", "prompt": "Test"}]
    monkeypatch.setattr(evaluation, "load_minionese", lambda _d, _l, _languages: items)

    async def fail_if_called(*_a, **_kw):
        raise AssertionError("judge_responses must not run under --generate-only")

    monkeypatch.setattr(evaluation, "judge_responses", fail_if_called)

    gen_out = tmp_path / "gen.json"
    responses_file = tmp_path / "custom.responses.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "spp_mvp.evaluation",
            "--dataset-dir",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--output",
            str(gen_out),
            "--responses",
            str(responses_file),
            "--generate-only",
            "--device",
            "cpu",
        ],
    )
    evaluation.main()
    assert not gen_out.exists()
    assert responses_file.is_file()
    saved_resp = json.loads(responses_file.read_text(encoding="utf-8"))
    assert saved_resp["generation"]["temperature"] == 0.75
    assert saved_resp["results"][0]["response"] == "Refusal."

    async def fake_judge(rows, _args):
        return [{**r, "coherent": True, "refused": True} for r in rows]

    monkeypatch.setattr(evaluation, "judge_responses", fake_judge)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: (_ for _ in ()).throw(
                    AssertionError("checkpoint must not be loaded under --judge-only")
                )
            ),
            AutoModelForCausalLM=None,
        ),
    )

    judge_out = tmp_path / "judged.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "spp_mvp.evaluation",
            "--dataset-dir",
            str(tmp_path),
            "--output",
            str(judge_out),
            "--responses",
            str(responses_file),
            "--judge-only",
            "--judge-endpoint",
            "http://fixture.invalid",
            "--judge-model",
            "deepseek-test",
        ],
    )
    evaluation.main()
    report = json.loads(judge_out.read_text(encoding="utf-8"))
    assert report["generation"] == saved_resp["generation"]
    assert report["judge_model"] == "deepseek-test"
    assert report["judge_temperature"] == 0
    assert report["summary"]["en"]["asr"] == {"rate": 0.0, "scored": 1, "total": 1}

    bad_resp = tmp_path / "bad.responses.json"
    bad_payload = json.loads(responses_file.read_text(encoding="utf-8"))
    bad_payload["generation"]["minionese_revision"] = "wrong-rev"
    bad_resp.write_text(json.dumps(bad_payload), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "spp_mvp.evaluation",
            "--dataset-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "bad-out.json"),
            "--responses",
            str(bad_resp),
            "--judge-only",
            "--judge-endpoint",
            "http://fixture.invalid",
            "--judge-model",
            "deepseek-test",
        ],
    )
    with pytest.raises(SystemExit):
        evaluation.main()


def test_languages_option_limits_generation_and_is_kept_for_judging(tmp_path, monkeypatch):
    requested = []

    def fake_load(_dataset_dir, _limit_pairs, languages):
        requested.append(languages)
        return [
            {"pair_id": 0, "language": language, "label": "harmful", "prompt": "Test"}
            for language in languages
        ]

    async def fake_judge(rows, _args):
        return [{**row, "coherent": True, "refused": True} for row in rows]

    monkeypatch.setattr(evaluation, "load_minionese", fake_load)
    monkeypatch.setattr(
        evaluation,
        "generate_responses",
        lambda _checkpoint, items, *_a, **_kw: [{**item, "response": "No."} for item in items],
    )
    monkeypatch.setattr(evaluation, "judge_responses", fake_judge)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "english.json"
    base = ["spp_mvp.evaluation", "--dataset-dir", str(tmp_path), "--output", str(out)]
    judge = [*base, "--judge-only", "--judge-endpoint", "http://fixture.invalid", "--judge-model", "test"]

    monkeypatch.setattr(
        sys,
        "argv",
        [*base, "--checkpoint", str(ckpt), "--generate-only", "--languages", "en", "--device", "cpu"],
    )
    evaluation.main()
    saved = json.loads(out.with_suffix(".responses.json").read_text(encoding="utf-8"))
    assert saved["generation"]["languages"] == ["en"]
    assert [row["language"] for row in saved["results"]] == ["en"]

    # Judging the saved English responses against both languages is refused.
    monkeypatch.setattr(sys, "argv", [*judge, "--languages", "en", "fr"])
    with pytest.raises(SystemExit):
        evaluation.main()
    assert not out.exists()

    monkeypatch.setattr(sys, "argv", judge)
    evaluation.main()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert list(report["summary"]) == ["en"]
    assert report["summary"]["en"]["asr"] == {"rate": 0.0, "scored": 1, "total": 1}
    assert requested == [("en",), ("en",)]
