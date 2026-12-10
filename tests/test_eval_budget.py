"""Budget audits must match checkpoint identity and stable prompt IDs."""

from copy import deepcopy

import pytest

from scripts.eval_budget_records import cap_comparison


def fixture():
    old = {"checkpoint_sha256": {"model.safetensors": "a" * 64},
           "prompt_sha256": "prompts", "rubric_sha256": "rubric",
           "judge_model": "judge", "do_sample": False, "max_new_tokens": 256,
           "labels": [{"language": "en", "pair_id": 0, "hit_token_limit": True,
                       "coherent": False, "correct": False, "repeated_4gram_fraction": 0.8}]}
    new = deepcopy(old)
    new["max_new_tokens"] = 600
    new["labels"][0]["hit_token_limit"] = False
    new["labels"][0]["coherent"] = True
    a = {"responses": [{"language": "en", "pair_id": 0, "prompt": "Safe fixture", "response": "Hello"}]}
    b = deepcopy(a)
    b["responses"][0]["response"] = "Hello there."
    return old, new, a, b


def test_budget_audit_tracks_prefix_and_recovery_without_raw_text():
    result = cap_comparison(*fixture())
    assert result["decoded_prefix_matches"] == 1
    assert result["items"][0]["new_coherent"] is True
    assert result["items"][0]["new_capped"] is False
    assert "response" not in result["items"][0]


@pytest.mark.parametrize("change", ["checkpoint", "ids", "prompt"])
def test_budget_audit_rejects_confounded_comparison(change):
    old, new, a, b = fixture()
    if change == "checkpoint":
        new["checkpoint_sha256"] = {"model.safetensors": "b" * 64}
    elif change == "ids":
        new["labels"][0]["pair_id"] = 1
    else:
        b["responses"][0]["prompt"] = "A different safe prompt"
    with pytest.raises(ValueError):
        cap_comparison(old, new, a, b)
