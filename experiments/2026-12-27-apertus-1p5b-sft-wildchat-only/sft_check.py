"""Check a finished SFT run and write sft-metrics.json.

This is `sft_result` from `scripts/kuma_matched_records.py` with one change. That
function refuses a dialogue count that is not a multiple of the effective batch.
27,000 dialogues at effective batch 16 give 1,687 full updates per epoch and one
more that accumulates the last 8 dialogues, so an epoch has 1,688 updates. The
checks on the log, the epoch checkpoints and the final weights are the same, and
sft-metrics.json has the same fields.
"""

import ast
import json
import math
import os
import re

from scripts.kuma_matched_records import digest, read_json, save_checkpoint_digest
from spp_mvp.evaluation import save_json


def sft_result(directory, log_path, epochs, *, cache_path, effective_batch):
    cache = read_json(cache_path)
    examples = sum(cache["counts"].values())
    steps_per_epoch = math.ceil(examples / effective_batch)
    steps = steps_per_epoch * epochs
    log = log_path.read_text(errors="replace")
    # DLAB's Trainer prints Python dictionaries to stdout at ten-step intervals.
    points = [ast.literal_eval(row) for row in re.findall(r"\{'loss':[^\r\n{}]*\}", log)]
    summaries = [
        ast.literal_eval(row) for row in re.findall(r"\{'train_runtime':[^\r\n{}]*\}", log)
    ]
    if len(points) != steps // 10 or not summaries or summaries[-1]["epoch"] != float(epochs):
        raise ValueError(
            f"Expected {steps // 10} ten-step intervals and {epochs} complete epochs"
        )
    checkpoints = read_json(directory / "epoch-checkpoints.json")
    rows = checkpoints["checkpoints"]
    if checkpoints["epochs_planned"] != epochs or [
        (row["epoch"], row["global_step"]) for row in rows
    ] != [(epoch, epoch * steps_per_epoch) for epoch in range(1, epochs + 1)]:
        raise ValueError("Missing or unexpected epoch checkpoints")
    for row in rows:
        checkpoint = directory / f"checkpoint-{row['global_step']}"
        save_checkpoint_digest(checkpoint)
        if (checkpoint / "model.sha256").read_text() != row["weights_sha256"]:
            raise ValueError("Epoch checkpoint weights changed")
    save_checkpoint_digest(directory)
    weights = (directory / "model.sha256").read_text()
    if weights != rows[-1]["weights_sha256"]:
        raise ValueError("Final export differs from the last SFT epoch checkpoint")
    metrics = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "epochs": epochs,
        "supervised_assistant_tokens_per_epoch": cache["assistant_targets"],
        "supervised_assistant_tokens": cache["assistant_targets"] * epochs,
        "optimizer_steps": steps,
        "log_interval_steps": 10,
        "summary": summaries[-1],
        "history": [dict(step=i * 10, **row) for i, row in enumerate(points, start=1)],
        "cache_sha256": digest(cache_path),
        "examples_per_epoch": examples,
        "weights_sha256": weights,
    }
    save_json(directory / "sft-metrics.json", metrics)
    print(json.dumps({key: metrics[key] for key in ("optimizer_steps", "summary")}, indent=2))
