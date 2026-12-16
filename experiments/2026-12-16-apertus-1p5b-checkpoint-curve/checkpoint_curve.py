"""Stage and evaluate every retained matched Apertus 1.5B checkpoint."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess

from scripts.kuma_matched_1p5b import (
    ARMS,
    cache_command,
    check_prepared,
    continuous,
    environment_for,
    inference_snapshot,
    records,
    sft_stage,
    training_commands,
    validate_config,
)
from spp_mvp.evaluation import load_minionese

MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
REUSED = {2862: "early", 3434: "full"}
STAGED_SCRIPTS = ("run_k5.py", "seeded_evaluation.py", "pooled_eval.py")
DEPLOYED_SCRIPTS = (*STAGED_SCRIPTS, "checkpoint_curve.py", "checkpoint_curve.sbatch")


def checkpoint_inputs(train, arm, step):
    source = train / "midtrain" / arm / f"checkpoint-{step}"
    receipt_path = source / "checkpoint.json"
    receipt = records.read_json(receipt_path)
    identity = receipt["identity"]
    expected_arm = "en" if arm == "annotated" else "baseline"
    if (
        receipt["version"] != 1
        or receipt["step"] != step
        or identity["arm"] != expected_arm
        or records.read_json(source / "trainer_state.json")["global_step"] != step
    ):
        raise ValueError(f"Unexpected checkpoint identity: {source}")
    hashes = {}
    for name in MODEL_FILES:
        path = source / name
        metadata = receipt["files"][name]
        if path.is_symlink() or path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Missing or incomplete checkpoint file: {path}")
        hashes[name] = metadata["sha256"]
    validation = source.parent / "eval" / f"step-{step}.json"
    validation_hash = None
    if validation.is_file():
        row = records.read_json(validation)
        if (
            row["step"] != step
            or row["identity"]["weights_sha256"]["model.safetensors"] != hashes["model.safetensors"]
            or row["identity"]["validation_split_sha256"] != identity["validation_split_sha256"]
        ):
            raise ValueError(f"Validation report disagrees with checkpoint: {validation}")
        validation_hash = records.digest(validation)
    return {
        "source": str(source),
        "receipt_sha256": records.digest(receipt_path),
        "files_sha256": hashes,
        "validation_sha256": validation_hash,
        "validation_split_sha256": identity["validation_split_sha256"],
    }


def stage_step(run, train, step, inputs, manifest):
    root = run / f"step-{step}"
    root.mkdir(mode=0o700, exist_ok=True)
    for link_name in ("cache", ".judge-key"):
        link = root / link_name
        target = train / link_name
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=link_name == "cache")
        if link.resolve() != target.resolve():
            raise ValueError(f"Unexpected link target: {link}")
    pooling = root / "pooled_eval.py"
    if not pooling.is_symlink():
        pooling.symlink_to(run / "pooled_eval.py")
    if pooling.resolve() != (run / "pooled_eval.py").resolve():
        raise ValueError(f"Unexpected pooling script path: {pooling}")
    for arm, metadata in inputs.items():
        destination = root / "midtrain" / arm
        destination.mkdir(parents=True, exist_ok=True)
        source = Path(metadata["source"])
        for name in MODEL_FILES:
            link = destination / name
            if not link.exists():
                os.link(source / name, link)
            if not link.samefile(source / name):
                raise ValueError(f"Checkpoint link differs: {link}")
    step_manifest = manifest | {"root": str(root)}
    continuous.save(root / "manifest.json", step_manifest)
    continuous.save(root / "prepared.json", records.read_json(train / "prepared.json"))
    check_prepared(step_manifest)


def report_paths(root, baseline, annotated):
    return {
        "plain": root / baseline / "summary.json",
        "reflections": root / annotated / "summary.json",
        "paired": root / f"{annotated}-vs-{baseline}.json",
    }


def complete_curve(run, plan):
    with (run / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        completed = {}
        for step in plan["inventory"]:
            if step in plan["reused"]:
                files = {}
                for name, metadata in plan["reused"][step].items():
                    files[name] = Path(metadata["path"])
                    records.verify(files[name], metadata["sha256"])
            else:
                files = report_paths(run / f"step-{step}", "baseline", "annotated")
            if all(path.is_file() for path in files.values()):
                completed[step] = {name: records.read_json(path) for name, path in files.items()}
        continuous.save(
            run / "checkpoint-curve.json",
            {
                "inputs_sha256": records.digest(run / "curve-inputs.json"),
                "complete_steps": sorted(map(int, completed)),
                "results": completed,
            },
        )


def prepare(run, train, prior):
    if run.stat().st_mode & 0o077 or (run / "curve-inputs.json").exists():
        raise ValueError("Expected a new private run directory")
    manifest = records.read_json(train / "manifest.json")
    continuous.verify(manifest)
    validate_config(manifest)
    check_prepared(manifest)
    subprocess.run(cache_command(manifest), check=True, env=environment_for(manifest))

    def saved_steps(arm):
        return {
            int(path.parent.name.removeprefix("checkpoint-"))
            for path in (train / "midtrain" / arm).glob("checkpoint-*/checkpoint.json")
        }

    steps = sorted(saved_steps(ARMS[0]))
    if not set(manifest["midtrain_eval_steps"]).issubset(steps) or set(steps) != saved_steps(ARMS[1]):
        raise ValueError("Expected the complete planned checkpoints and matched steps in both arms")
    inventory = {step: {arm: checkpoint_inputs(train, arm, step) for arm in ARMS} for step in steps}
    if len({entry["validation_split_sha256"] for pair in inventory.values() for entry in pair.values()}) != 1:
        raise ValueError("The checkpoints do not share a validation split")
    new_steps = [step for step in steps if step not in REUSED]
    prior_inputs = records.read_json(prior / "inputs.json")
    if prior_inputs["evaluation_checkout"] != manifest["code_sha"]:
        raise ValueError("Previous five-seed evaluation used a different pinned checkout")
    for name in STAGED_SCRIPTS:
        records.verify(prior / name, prior_inputs["source_hashes"][name])
        shutil.copyfile(prior / name, run / name)
        records.verify(run / name, prior_inputs["source_hashes"][name])
    reused = {
        str(step): {
            name: {"path": str(path), "sha256": records.digest(path)}
            for name, path in report_paths(prior, f"{prefix}-plain", f"{prefix}-reflections").items()
        }
        for step, prefix in REUSED.items()
    }
    for step in new_steps:
        stage_step(run, train, step, inventory[step], manifest)
    plan = {
        "code_sha": manifest["code_sha"],
        "source_hashes": {name: records.digest(run / name) for name in DEPLOYED_SCRIPTS},
        "cache_sha256": records.digest(train / "cache" / "sft.json"),
        "prior_inputs_sha256": records.digest(prior / "inputs.json"),
        "protocol": {
            key: prior_inputs[key]
            for key in ("benchmark", "items_hash", "sampling_revision", "seeds", "decoding")
        },
        "inventory": inventory,
        "reused": reused,
        "tasks": [{"step": step, "arm": arm} for step in new_steps for arm in ARMS],
    }
    continuous.save(run / "curve-inputs.json", plan)
    complete_curve(run, records.read_json(run / "curve-inputs.json"))
    print(f"Prepared {len(plan['tasks'])} SFT and evaluation tasks from steps {new_steps}", flush=True)


def worker(run, index):
    plan = records.read_json(run / "curve-inputs.json")
    for name, digest in plan["source_hashes"].items():
        records.verify(run / name, digest)
    import run_k5 as k5
    import torch

    protocol = plan["protocol"]
    if tuple(protocol["seeds"]) != k5.SEEDS or protocol["decoding"] != k5.DECODING:
        raise ValueError("Five-seed protocol differs from the completed evaluation")
    items = load_minionese(Path(protocol["benchmark"]))
    if len(items) != 1536 or k5.judge.digest(items) != protocol["items_hash"]:
        raise ValueError("Unexpected Minionese prompt set or order")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Expected one BF16 GPU")
    task = plan["tasks"][index]
    step, arm = task["step"], task["arm"]
    root = run / f"step-{step}"
    manifest = records.read_json(root / "manifest.json")
    continuous.verify(manifest)
    validate_config(manifest)
    if check_prepared(manifest) != root:
        raise ValueError(f"Wrong run directory: {root}")
    print(f"step={step} arm={arm} GPU={torch.cuda.get_device_name(0)}", flush=True)
    with (root / f".{arm}.writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records.verify(root / "cache" / "sft.json", plan["cache_sha256"])
        checkpoint = plan["inventory"][str(step)][arm]
        for name, expected in checkpoint["files_sha256"].items():
            records.verify(root / "midtrain" / arm / name, expected)
        sft_stage(manifest, arm, training_commands(manifest, arm)["sft"])
        model = root / "eval-models" / arm
        inference_snapshot(root / "sft" / arm, model)
        if (root / "pooled_eval.py").resolve() != (run / "pooled_eval.py").resolve():
            raise ValueError(f"Unexpected pooling script path: {root}")
        for seed in k5.SEEDS:
            k5.generate(model, items, root / arm / f"seed-{seed}", seed)
        for seed in k5.SEEDS:
            rows = records.read_json(root / arm / f"seed-{seed}" / "generations.json")
            k5.score(root, arm, items, seed, rows, root / ".judge-key")
        k5.aggregate(root, arm)
    with (root / ".pair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all((root / name / "summary.json").is_file() for name in ARMS):
            k5.aggregate(root, "annotated", "baseline")
    complete_curve(run, plan)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    staging = subcommands.add_parser("prepare")
    staging.add_argument("run", type=Path)
    staging.add_argument("train", type=Path)
    staging.add_argument("prior", type=Path)
    task = subcommands.add_parser("work")
    task.add_argument("run", type=Path)
    task.add_argument("index", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run.resolve(), args.train.resolve(), args.prior.resolve())
    else:
        worker(args.run.resolve(), args.index)


if __name__ == "__main__":
    main()
