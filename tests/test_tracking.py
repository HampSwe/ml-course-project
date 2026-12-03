import os

import pytest

from spp_mvp.tracking import configure_wandb


def test_wandb_defaults_to_offline_and_only_tracks_training(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("WANDB_PROJECT", "pilot")
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setenv("WANDB_LOG_MODEL", "checkpoint")
    monkeypatch.setenv("WANDB_WATCH", "all")

    assert configure_wandb("midtrain-en") == "pilot"
    assert os.environ["WANDB_NAME"] == "midtrain-en"
    assert os.environ["WANDB_MODE"] == "offline"
    assert os.environ["WANDB_LOG_MODEL"] == "false"
    assert os.environ["WANDB_WATCH"] == "false"


def test_wandb_requires_a_project_and_preserves_explicit_mode(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    with pytest.raises(ValueError, match="WANDB_PROJECT"):
        configure_wandb("trial")

    monkeypatch.setenv("WANDB_PROJECT", "pilot")
    monkeypatch.setenv("WANDB_MODE", "online")
    configure_wandb("trial")
    assert os.environ["WANDB_MODE"] == "online"
