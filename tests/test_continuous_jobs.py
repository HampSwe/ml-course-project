"""Dependent stages must share an allocation and stop after a failed stage."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import kuma_continuous as jobs


def test_matched_stages_run_in_order_and_last_arm_compares(tmp_path, monkeypatch):
    manifest = {"root": str(tmp_path), "code_sha": "fixture"}
    seen = []
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setattr(
        jobs,
        "stage",
        lambda _m, task, name, command, log: seen.append((task, name, command)),
    )
    jobs.matched(manifest, "baseline")
    assert [row[1] for row in seen] == ["midtrain", "sft", "eval"]
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    jobs.matched(manifest, "annotated")
    assert [row[1] for row in seen] == [
        "midtrain",
        "sft",
        "eval",
        "midtrain",
        "sft",
        "eval",
        "compare",
    ]
    assert all(row[2][0] == "bash" for row in seen)
    assert (
        json.loads((tmp_path / "stages/baseline-done.json").read_text())["job"] == "100"
    )
    assert (
        json.loads((tmp_path / "stages/annotated-done.json").read_text())["job"]
        == "101"
    )


def test_failed_sft_prevents_evaluation_and_pair_completion(tmp_path, monkeypatch):
    manifest = {"root": str(tmp_path), "code_sha": "fixture"}
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    actual = jobs.stage

    def execute(manifest, task, name, _command, log):
        code = "raise SystemExit(7)" if name == "sft" else "print('ok')"
        actual(manifest, task, name, [sys.executable, "-c", code], log)

    monkeypatch.setattr(jobs, "stage", execute)
    with pytest.raises(subprocess.CalledProcessError):
        jobs.matched(manifest, "baseline")
    record = json.loads((tmp_path / "stages/baseline-sft.json").read_text())
    assert record["status"] == "failed" and record["exit_code"] == 7
    assert not (tmp_path / "stages/baseline-eval.json").exists()
    assert not (tmp_path / "stages/baseline-done.json").exists()


def test_child_stages_inherit_same_allocation_and_record_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    manifest = {"root": str(tmp_path), "code_sha": "fixture"}
    for name in ("first", "second"):
        log = tmp_path / f"{name}.out"
        jobs.stage(
            manifest,
            "control",
            name,
            [sys.executable, "-c", "import os; print(os.environ['SLURM_JOB_ID'])"],
            log,
        )
        assert log.read_text().strip() == "123"
        record = json.loads((tmp_path / "stages" / f"control-{name}.json").read_text())
        assert record["slurm_job_id"] == "123" and record["status"] == "completed"


def test_submit_is_one_job_per_pipeline_and_idempotent(tmp_path, monkeypatch):
    root = tmp_path / "run"
    for directory in ("control-0p5b", "matched-1p5b"):
        key = root / directory / ".judge-key"
        key.parent.mkdir(parents=True)
        key.write_text("test-fixture")
        key.chmod(0o600)
    manifest = {
        "root": str(root),
        "code_sha": "fixture",
        "corpus": "/corpus",
        "cache": "/cache",
        "benchmark": "/benchmark",
        "matched_base": "/base1p5",
        "control_base": "/base0p5",
        "venv": "/venv",
        "uv_bin": "/uv",
        "profile": "experiments/2026-12-11-single-gpu-alternatives/1p5b-profile.json",
    }
    monkeypatch.setattr(jobs, "verify", lambda _: None)
    monkeypatch.setattr(jobs.subprocess, "run", lambda *_a, **_k: None)
    calls = []

    def accept(command, **_kwargs):
        calls.append(command)
        return str(100 + len(calls))

    monkeypatch.setattr(jobs.subprocess, "check_output", accept)
    jobs.submit(manifest, tmp_path / "manifest.json")
    jobs.submit(manifest, tmp_path / "manifest.json")
    assert len(calls) == 3
    assert all("--gres=gpu:1" in command for command in calls)
    assert all(
        not any(arg.startswith("--dependency") for arg in command) for command in calls
    )


def test_control_trains_then_checks_both_caps_without_requeue(tmp_path, monkeypatch):
    from scripts import eval_budget_records

    manifest = {
        "root": str(tmp_path),
        "code_sha": "fixture",
        "uv_bin": "/uv",
        "cache": "/cache",
        "control_base": "/base",
    }
    key = tmp_path / "control-0p5b/.judge-key"
    key.parent.mkdir()
    key.write_text("test-fixture")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(eval_budget_records, "cap_comparison", lambda *_: {"total": 40})
    commands = []

    def simulate(_m, task, name, command, log):
        commands.append((name, command))
        if name.startswith("diagnostics-"):
            config = json.loads(Path(command[-1]).read_text())
            out = Path(config["run"])
            (out / "sft_only.json").write_text("{}")
            (out / "sft_only.responses.private.json").write_text("{}")

    monkeypatch.setattr(jobs, "stage", simulate)
    jobs.control(manifest)
    assert [name for name, _ in commands] == [
        "sft",
        "checkpoint",
        "diagnostics-256",
        "diagnostics-600",
    ]
    train = commands[0][1]
    assert "--nproc_per_node=1" in train
    assert train[train.index("--gradient-accumulation-steps") + 1] == "8"
    assert not key.exists()
    assert (
        json.loads((tmp_path / "stages/control-done.json").read_text())["job"] == "123"
    )
