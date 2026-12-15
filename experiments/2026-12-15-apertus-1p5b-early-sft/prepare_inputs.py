"""Select and freeze each arm's best available mid-training checkpoint."""

import argparse
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess

from scripts.kuma_matched_1p5b import (
    ARMS,
    cache_command,
    check_prepared,
    continuous,
    environment_for,
    records,
    validate_config,
)

LOSS_KEYS = ("eval_plain_en_loss", "eval_plain_fr_loss", "eval_compact_loss")
MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def best_checkpoint(arm_dir):
    candidates = []
    for report_path in (arm_dir / "eval").glob("step-*.json"):
        report = records.read_json(report_path)
        step = report["step"]
        checkpoint = arm_dir / f"checkpoint-{step}"
        if not all(
            (checkpoint / name).is_file() for name in (*MODEL_FILES, "checkpoint.json")
        ):
            continue
        losses = {key: report["metrics"][key] for key in LOSS_KEYS}
        if not all(math.isfinite(loss) for loss in losses.values()):
            continue
        candidates.append(
            {
                "step": step,
                "mean_validation_loss": fmean(losses.values()),
                "validation_losses": losses,
                "validation_sha256": records.digest(report_path),
                "validation_split_sha256": report["identity"]["validation_split_sha256"],
                "model_sha256": report["identity"]["weights_sha256"]["model.safetensors"],
            }
        )
    if not candidates:
        raise ValueError(f"No saved checkpoint with comparable validation loss in {arm_dir}")
    return min(candidates, key=lambda row: (row["mean_validation_loss"], row["step"]))


def snapshot(train, run, arm, source):
    step = source["step"]
    arm_dir = train / "midtrain" / arm
    checkpoint = arm_dir / f"checkpoint-{step}"
    records.verify(arm_dir / "eval" / f"step-{step}.json", source["validation_sha256"])
    receipt = records.read_json(checkpoint / "checkpoint.json")
    if (
        receipt["step"] != step
        or receipt["files"]["model.safetensors"]["sha256"] != source["model_sha256"]
    ):
        raise ValueError(f"Validation and checkpoint weight hashes disagree for {arm}")
    destination = run / "midtrain" / arm
    destination.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        target = destination / name
        if not target.exists():
            os.link(checkpoint / name, target)
        records.verify(target, receipt["files"][name]["sha256"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_run", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    train, run = args.training_run.resolve(), args.run.resolve()
    manifest = records.read_json(train / "manifest.json")
    manifest.update(root=str(run), time_limit="20:00:00")
    continuous.verify(manifest)
    validate_config(manifest)
    run.mkdir(mode=0o700, exist_ok=True)
    if run == train or run.stat().st_mode & 0o077:
        raise ValueError("Expected a separate private run directory")
    selection_path = run / "source.json"
    with (run / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = selection_path.exists()
        if frozen:
            selection = records.read_json(selection_path)
        else:
            selection = {arm: best_checkpoint(train / "midtrain" / arm) for arm in ARMS}
        if set(selection) != set(ARMS):
            raise ValueError("Expected a selected checkpoint for each arm")
        if len({row["validation_split_sha256"] for row in selection.values()}) != 1:
            raise ValueError("The selected checkpoints must share the validation split")
        if not frozen:
            continuous.save(selection_path, selection)
        for arm in ARMS:
            snapshot(train, run, arm, selection[arm])
        for name in ("cache", ".judge-key"):
            link = run / name
            if not link.is_symlink():
                link.symlink_to(train / name, target_is_directory=name == "cache")
            if link.resolve() != (train / name).resolve():
                raise ValueError(f"Unexpected source for {name}")
        continuous.save(run / "manifest.json", manifest)
        continuous.save(run / "prepared.json", records.read_json(train / "prepared.json"))
        check_prepared(manifest)
        subprocess.run(cache_command(manifest), check=True, env=environment_for(manifest))
        for arm, source in selection.items():
            print(arm, source, flush=True)


if __name__ == "__main__":
    main()
