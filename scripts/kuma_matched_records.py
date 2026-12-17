"""Input and output checks for the frozen 30k-step matched Kuma experiment."""

import argparse
import ast
import hashlib
import json
import os
import re
from pathlib import Path

from spp_mvp.evaluation import load_minionese

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "experiments/2026-12-08-annotated-wildchat"
REFLECTIONS = (
    ROOT / "datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl"
)
BASE_WEIGHTS = "65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b"
BASE_CONFIG = "a7bf256ceb8d77e633d2f32588ea72e8c0b39d77fc5e2c5c7031e1c3b767ee38"
CACHE_MANIFEST = "0c99f12c6a0fc5091a2a02f5fd539c026ef3591802cf13378dd420574981ce09"


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")


def midtrain_inputs(corpus_dir, base_dir):
    historical = read_json(REFERENCE / "midtraining.json")
    verify(
        corpus_dir / "corpus.metadata.json", digest(REFERENCE / "corpus.metadata.json")
    )
    if (
        read_json(corpus_dir / "corpus.metadata.json")["corpus_sha256"]
        != historical["inputs_sha256"]["corpus"]
    ):
        raise ValueError("Expected the historical finalized corpus")
    # Each trainer checks corpus.jsonl against corpus.metadata.json as it loads.
    verify(REFLECTIONS, historical["inputs_sha256"]["reflections"])
    profile_path = os.environ.get("SAFEMULTI_MODEL_PROFILE")
    profile = read_json(Path(profile_path)) if profile_path else {}
    for name, expected in profile.get(
        "base_files_sha256",
        {"model.safetensors": profile.get("base_weights_sha256", BASE_WEIGHTS)},
    ).items():
        verify(base_dir / name, expected)
    verify(base_dir / "config.json", profile.get("base_config_sha256", BASE_CONFIG))
    pinned = read_json(ROOT / "datasets/terra-100k/wildchat/sft-cited-30k.json")
    verify(base_dir / "tokenizer.json", pinned["tokenizer_sha256"])


def inputs(corpus_dir, base_dir, cache_dir, benchmark):
    midtrain_inputs(corpus_dir, base_dir)
    verify(cache_dir / "sft.json", CACHE_MANIFEST)
    cache = read_json(cache_dir / "sft.json")
    for name, expected in cache["dataset_sha256"].items():
        verify(cache_dir / "dataset" / name, expected)
    if len(load_minionese(benchmark)) != 1536:
        raise ValueError("Expected all 1,536 Minionese items")


def save_checkpoint_digest(directory):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    if AutoConfig.from_pretrained(directory).model_type != "apertus":
        raise ValueError(f"Expected Apertus checkpoint at {directory}")
    AutoTokenizer.from_pretrained(directory, local_files_only=True)
    index = directory / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(read_json(index)["weight_map"].values()))
        expected_keys = set(read_json(index)["weight_map"])
    else:
        names = ["model.safetensors"]
        expected_keys = None
    actual_keys = set()
    lines = []
    for name in names:
        if Path(name).name != name:
            raise ValueError("Unsafe checkpoint shard name")
        weights = directory / name
        with safe_open(weights, framework="pt", device="cpu") as tensors:
            keys = set(tensors.keys())
            if not keys or actual_keys & keys:
                raise ValueError(f"Empty or overlapping checkpoint shard {name}")
            actual_keys.update(keys)
        lines.append(f"{digest(weights)}  {name}\n")
    if expected_keys is not None and actual_keys != expected_keys:
        raise ValueError("Checkpoint index and shard tensors disagree")
    if index.exists():
        lines.append(f"{digest(index)}  {index.name}\n")
    (directory / "model.sha256").write_text("".join(lines))


def midtrain_result(directory, arm):
    reference = read_json(REFERENCE / "midtraining.json")
    result = read_json(directory / "midtraining.json")
    if result["inputs_sha256"]["corpus"] != reference["inputs_sha256"]["corpus"]:
        raise ValueError("Mid-training corpus changed")
    if (
        arm == "annotated"
        and result["inputs_sha256"]["reflections"]
        != reference["inputs_sha256"]["reflections"]
    ):
        raise ValueError("Unexpected annotated reflection file")
    profile_path = os.environ.get("SAFEMULTI_MODEL_PROFILE")
    profile = read_json(Path(profile_path)) if profile_path else {}
    world = profile.get("world_size", 4)
    steps = profile.get("max_steps", 30000)
    samples = profile.get("sample_count", 240000)
    if world < 1 or samples % world:
        raise ValueError("Invalid expected distributed sample budget")
    if (result["arm"], result["max_steps"], result["world_size"]) != (
        ("en" if arm == "annotated" else "baseline"),
        steps,
        world,
    ):
        raise ValueError("Unexpected arm or training budget")
    counts = sorted((r["rank"], r["samples"]) for r in result["exposure_by_rank"])
    if counts != [(rank, samples // world) for rank in range(world)]:
        raise ValueError(f"Unexpected per-rank sample counts: {counts}")
    save_checkpoint_digest(directory)


def sft_result(
    directory,
    log_path,
    epochs=1,
    *,
    cache_path=None,
    effective_batch=8,
    job_id=None,
    archived=False,
):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Expected a positive integer epoch budget")
    cache = read_json(cache_path) if cache_path is not None else None
    examples = sum(cache["counts"].values()) if cache is not None else 30000
    assistant_tokens = cache["assistant_targets"] if cache is not None else 8965462
    steps_per_epoch, remainder = divmod(examples, effective_batch)
    if not steps_per_epoch or remainder:
        raise ValueError("SFT examples must be divisible by the effective batch")
    steps = steps_per_epoch * epochs
    log = log_path.read_text(errors="replace")
    # DLAB's Trainer prints Python dictionaries to stdout at ten-step intervals.
    points = [
        ast.literal_eval(row) for row in re.findall(r"\{'loss':[^\r\n{}]*\}", log)
    ]
    summaries = [
        ast.literal_eval(row)
        for row in re.findall(r"\{'train_runtime':[^\r\n{}]*\}", log)
    ]
    if (
        len(points) != steps // 10
        or not summaries
        or summaries[-1]["epoch"] != float(epochs)
    ):
        raise ValueError(
            f"Expected {steps // 10} ten-step intervals and {epochs} complete epochs"
        )
    if epochs > 1 or archived:
        checkpoints = read_json(directory / "epoch-checkpoints.json")
        rows = checkpoints["checkpoints"]
        if checkpoints["epochs_planned"] != epochs or [
            (row["epoch"], row["global_step"]) for row in rows
        ] != [(epoch, epoch * steps_per_epoch) for epoch in range(1, epochs + 1)]:
            raise ValueError("Missing or unexpected epoch checkpoints")
        for row in rows:
            checkpoint = directory / f"checkpoint-{row['global_step']}"
            if archived:
                from scripts.retention_archive import check_remote, receipt_path

                sha = row["weights_sha256"].split()[0]
                check_remote(read_json(receipt_path(checkpoint, sha)), sha)
            else:
                save_checkpoint_digest(checkpoint)
            if (checkpoint / "model.sha256").read_text() != row["weights_sha256"]:
                raise ValueError("Epoch checkpoint weights changed")
    if archived:
        weights = rows[-1]["weights_sha256"]
    else:
        save_checkpoint_digest(directory)
        weights = (directory / "model.sha256").read_text()
    metrics = {
        "slurm_job_id": job_id if job_id is not None else os.environ["SLURM_JOB_ID"],
        "epochs": epochs,
        "supervised_assistant_tokens_per_epoch": assistant_tokens,
        "supervised_assistant_tokens": assistant_tokens * epochs,
        "optimizer_steps": steps,
        "log_interval_steps": 10,
        "summary": summaries[-1],
        "history": [dict(step=i * 10, **row) for i, row in enumerate(points, start=1)],
    }
    path = directory / "sft-metrics.json"
    if cache is None:
        path.write_text(json.dumps(metrics, indent=2) + "\n")
        return

    from spp_mvp.evaluation import save_json

    if epochs > 1 and weights != rows[-1]["weights_sha256"]:
        raise ValueError("Final export differs from the last SFT epoch checkpoint")
    metrics.update(
        cache_sha256=digest(cache_path),
        examples_per_epoch=examples,
        weights_sha256=weights,
    )
    save_json(path, metrics)


def diagnostic_config(run, arm, checkpoint, cache, key_file, code_sha, budget):
    directory = run / "diagnostics" / arm
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "run": str(directory),
        "prompts": str(
            ROOT / "experiments/2026-12-10-coherence-apertus-1p5b/prompts.json"
        ),
        "template": str(cache / "tokenizer/chat_template.jinja"),
        "key_file": str(key_file),
        "code_sha": code_sha,
        "models": {arm: str(checkpoint)},
        "max_new_tokens": int(budget),
    }
    (directory / "checks.json").write_text(json.dumps(config, indent=2) + "\n")


def compare_schedules(midtrain_dir):
    baseline = read_json(midtrain_dir / "baseline/midtraining.json")
    annotated = read_json(midtrain_dir / "annotated/midtraining.json")
    fields = ("rank", "samples", "schedule_positions_sha256")

    def signature(result):
        return sorted(
            tuple(row[field] for field in fields) for row in result["exposure_by_rank"]
        )

    if signature(baseline) != signature(annotated):
        raise ValueError("Observed per-rank schedule positions differ between arms")
    print("Matched observed schedule positions across all four ranks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, function, parameters in (
        ("inputs", inputs, ("corpus_dir", "base_dir", "cache_dir", "benchmark")),
        ("midtrain-inputs", midtrain_inputs, ("corpus_dir", "base_dir")),
        ("midtrain-result", midtrain_result, ("directory", "arm")),
        ("sft-result", sft_result, ("directory", "log_path")),
        ("compare-schedules", compare_schedules, ("midtrain_dir",)),
        (
            "diagnostic-config",
            diagnostic_config,
            ("run", "arm", "checkpoint", "cache", "key_file", "code_sha", "budget"),
        ),
    ):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        if name == "sft-result":
            command.add_argument("--epochs", type=int, default=1)
        for parameter in parameters:
            command.add_argument(
                parameter,
                type=str if parameter in {"arm", "code_sha", "budget"} else Path,
            )
    args = vars(parser.parse_args())
    function = args.pop("function")
    function(**args)
