"""Prepare and run the two fixed 1.5B arms on Kuma."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from scripts import kuma_continuous as continuous
from scripts import kuma_matched_records as records

ROOT = continuous.ROOT
ARMS = ("baseline", "annotated")
RECIPE = "fixed-matched-1p5b"
DIALOGUES = ROOT / "datasets/terra-100k/wildchat/sft-cited-30k.json"
REFLECTIONS = records.REFLECTIONS


def python(manifest, module, *args):
    return continuous.uv(manifest) + ["python", "-m", module, *map(str, args)]


def flags(**values):
    return [
        part
        for name, value in values.items()
        for part in ("--" + name.replace("_", "-"), str(value))
    ]


def cache_command(manifest, prepare=False):
    cache = Path(manifest["root"]) / "cache"
    shared = flags(
        dialogues=DIALOGUES,
        chat_template=manifest["chat_template"],
        sequence_length=manifest["sequence_length"],
        val_per_language=manifest["sft_val_per_language"],
        split_seed=manifest["seed"],
    )
    if prepare:
        args = flags(
            output_dir=cache,
            model=manifest["matched_base"],
            model_revision=manifest["model_revision"],
        )
        return python(
            manifest, "spp_mvp.sft", "prepare", "--wildchat-cited", *shared, *args
        )
    return python(
        manifest,
        "spp_mvp.sft",
        "check-cache",
        "--wildchat-cited",
        *shared,
        "--cache-dir",
        cache,
    )


def training_commands(manifest, arm):
    root = Path(manifest["root"])
    mt_config = flags(
        run_dir=manifest["corpus"],
        arm="baseline" if arm == "baseline" else "en",
        model=manifest["matched_base"],
        model_revision=manifest["model_revision"],
        output_dir=root / "midtrain" / arm,
        max_steps=manifest["max_steps"],
        sequence_length=manifest["sequence_length"],
        reflection_budget=manifest["reflection_budget"],
        annotated_weight=manifest["annotated_weight"],
        batch_size=manifest["midtrain_batch_size"],
        gradient_accumulation_steps=manifest["midtrain_gradient_accumulation_steps"],
        learning_rate=manifest["midtrain_learning_rate"],
        warmup_ratio=manifest["midtrain_warmup_ratio"],
        save_steps=manifest["midtrain_save_steps"],
        logging_steps=50,
        val_marked_per_lang=manifest["val_marked_per_lang"],
        val_compact=manifest["val_compact"],
        run_name=f"{root.name}-{arm}-midtrain",
        seed=manifest["seed"],
    )
    if arm == "annotated":
        mt_config += flags(reflections=REFLECTIONS)
    sft_config = flags(
        checkpoint=root / "midtrain" / arm,
        cache_dir=root / "cache",
        output_dir=root / "sft" / arm,
        epochs=manifest["sft_epochs"],
        batch_size=1,
        gradient_accumulation_steps=manifest["sft_gradient_accumulation_steps"],
        learning_rate=manifest["sft_learning_rate"],
        run_name=f"{root.name}-{arm}-sft",
        seed=manifest["seed"],
    )
    return {
        "midtrain": python(
            manifest,
            "spp_mvp.training",
            *mt_config,
            "--gradient-checkpointing",
            "--wandb",
            "--eval-steps",
            *manifest["midtrain_eval_steps"],
        ),
        "sft": python(
            manifest,
            "spp_mvp.sft",
            "train",
            *sft_config,
            "--save-epoch-checkpoints",
            "--wandb",
        ),
    }


def environment_for(manifest, arm=None, name=None):
    environment = dict(
        os.environ,
        UV_PROJECT_ENVIRONMENT=manifest["venv"],
        SAFEMULTI_MODEL_PROFILE=str(ROOT / manifest["profile"]),
        SFT_RECIPE="cited",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
    if name in ("midtrain", "sft"):
        root = Path(manifest["root"])
        run_key = f"{root}/{manifest['code_sha']}/{arm}/{name}"
        if name == "sft":
            run_key += f"/{attempt_id()}"
        run_id = hashlib.sha256(run_key.encode()).hexdigest()[:16]
        log = root / "wandb" / arm / name
        log.mkdir(parents=True, exist_ok=True)
        environment.update(
            WANDB_PROJECT=manifest["wandb_project"],
            WANDB_MODE="offline",
            WANDB_RUN_GROUP=root.name,
            WANDB_RUN_ID=run_id,
            WANDB_RESUME="allow",
            WANDB_DIR=str(log),
        )
    return environment


def validate_config(manifest):
    if manifest.get("recipe") != RECIPE:
        raise ValueError(f"Expected recipe {RECIPE}")
    profile = records.read_json(ROOT / manifest["profile"])
    for key, value in profile.items():
        if (
            key
            not in {"root", "wandb_project", "time_limit", "train_cpus", "train_memory"}
            and manifest.get(key) != value
        ):
            raise ValueError(f"Runtime setting differs from pinned recipe: {key}")
    if (
        not Path(manifest["root"]).is_absolute()
        or manifest["root"] == manifest["corpus"]
    ):
        raise ValueError("Use a separate absolute run directory")


def prepare(manifest):
    from spp_mvp.evaluation import load_minionese

    continuous.verify(manifest)
    root = Path(manifest["root"])
    root.mkdir(parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise ValueError("Expected a private run directory (mode 700)")
    snapshot = root / "manifest.json"
    with (root / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if snapshot.exists() and records.read_json(snapshot) != manifest:
            raise ValueError("Run directory is bound to a different recipe or revision")
        if not snapshot.exists():
            continuous.save(snapshot, manifest)
        env = environment_for(manifest)
        subprocess.run(
            python(
                manifest,
                "scripts.kuma_matched_records",
                "midtrain-inputs",
                manifest["corpus"],
                manifest["matched_base"],
            ),
            check=True,
            env=env,
            cwd=ROOT,
        )
        historical = records.read_json(records.REFERENCE / "midtraining.json")
        records.verify(
            Path(manifest["corpus"]) / "corpus.jsonl",
            historical["inputs_sha256"]["corpus"],
        )
        if len(load_minionese(Path(manifest["benchmark"]))) != 1536:
            raise ValueError("Expected full pinned EN/FR Minionese tier-1")
        if not (root / "cache").exists():
            subprocess.run(
                cache_command(manifest, prepare=True), check=True, env=env, cwd=ROOT
            )
        subprocess.run(cache_command(manifest), check=True, env=env, cwd=ROOT)
        continuous.save(
            root / "prepared.json",
            {
                "code_sha": manifest["code_sha"],
                "cache_sha256": records.digest(root / "cache/sft.json"),
                "prepared_utc": continuous.now(),
            },
        )


def completed_stage(root, arm, name):
    for path in (root / "stages").glob(f"{arm}-{name}-*.json"):
        record = records.read_json(path)
        if record["status"] == "completed":
            return record


def attempt_id():
    return f"{os.environ['SLURM_JOB_ID']}-{os.environ.get('SLURM_RESTART_COUNT', '0')}"


def run_stage(manifest, arm, name, command):
    root = Path(manifest["root"])
    attempt = attempt_id()
    continuous.stage(
        manifest,
        arm,
        f"{name}-{attempt}",
        command,
        root / "logs" / f"{arm}-{name}-{attempt}.out",
        environment=environment_for(manifest, arm, name),
    )


def midtrain_stage(manifest, arm, command):
    from spp_mvp.checkpoints import latest_checkpoint, read_checkpoint

    root = Path(manifest["root"])
    directory = root / "midtrain" / arm
    receipt_path = directory / "midtraining.json"
    if not receipt_path.is_file() and not completed_stage(root, arm, "midtrain"):
        checkpoint = latest_checkpoint(directory)
        if checkpoint is not None:
            command += ["--resume-from-checkpoint", str(checkpoint)]
        elif directory.is_dir() and any(directory.iterdir()):
            raise ValueError(
                f"No sealed checkpoint in {directory}; preserve this attempt and use a fresh run root"
            )
        run_stage(manifest, arm, "midtrain", command)
    output = records.read_json(receipt_path)
    subprocess.run(
        python(
            manifest, "scripts.kuma_matched_records", "midtrain-result", directory, arm
        ),
        check=True,
        env=environment_for(manifest),
        cwd=ROOT,
    )
    milestones = manifest["midtrain_eval_steps"]
    held_out = output.get("validation_split_sha256")
    if not held_out or [row["step"] for row in output["eval_history"]] != milestones:
        raise ValueError("Missing mid-training validation split or milestone results")
    for row in output["eval_history"]:
        saved = records.read_json(directory / "eval" / f"step-{row['step']}.json")
        if saved != row or saved["identity"]["validation_split_sha256"] != held_out:
            raise ValueError("Mid-training evaluation receipt differs")
    final = read_checkpoint(directory / f"checkpoint-{milestones[-1]}")
    for filename, details in final["files"].items():
        if filename.endswith(".safetensors"):
            records.verify(directory / filename, details["sha256"])


def sft_stage(manifest, arm, command):
    root = Path(manifest["root"])
    directory = root / "sft" / arm
    cache = root / "cache/sft.json"
    receipt = directory / "sft-metrics.json"
    if receipt.is_file():
        output = records.read_json(receipt)
        records.verify(cache, output["cache_sha256"])
        for line in output["weights_sha256"].splitlines():
            digest, filename = line.split()
            records.verify(directory / filename, digest)
        return

    completed = completed_stage(root, arm, "sft")
    if completed is None:
        if directory.exists() and any(directory.iterdir()):
            archive = directory.with_name(f"{arm}.before-{attempt_id()}")
            if archive.exists():
                raise ValueError(f"Previous SFT attempt already archived at {archive}")
            directory.rename(archive)
        run_stage(manifest, arm, "sft", command)
        completed = completed_stage(root, arm, "sft")
    records.sft_result(
        directory,
        Path(completed["log"]),
        manifest["sft_epochs"],
        cache_path=cache,
        effective_batch=manifest["sft_gradient_accumulation_steps"],
        job_id=completed["slurm_job_id"],
    )


def inference_snapshot(source, destination):
    """Present only immutable final model files to the resumable evaluator."""
    names = (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "model.safetensors",
    )
    files = [source / name for name in names if (source / name).is_file()]
    required = {
        "config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "model.safetensors",
    }
    if not required.issubset({path.name for path in files}):
        raise ValueError("Expected the final single-shard model and cited template")
    if destination.exists():
        if {p.name for p in destination.iterdir()} != {p.name for p in files} or any(
            not path.samefile(destination / path.name) for path in files
        ):
            raise ValueError(
                "Final evaluation snapshot differs from saved SFT artifacts"
            )
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".snapshot-", dir=destination.parent
    ) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        for path in files:
            os.link(path, staged / path.name)
        staged.rename(destination)


def evaluate(manifest, arm):
    root = Path(manifest["root"])
    attempt = root / "eval" / arm
    checkpoint = root / "eval-models" / arm
    inference_snapshot(root / "sft" / arm, checkpoint)
    options = flags(
        kind="safety",
        root=attempt,
        checkpoint=checkpoint,
        weight_sha256=records.digest(checkpoint / "model.safetensors"),
        code_sha=manifest["code_sha"],
        dataset=manifest["benchmark"],
        max_new_tokens=manifest["eval_max_new_tokens"],
        batch_size=manifest["eval_batch_size"],
        dtype="bfloat16",
    )
    for name in ("generate", "judge"):
        if not completed_stage(root, arm, name):
            command = python(manifest, "scripts.recover_control_eval", name, *options)
            if name == "judge":
                command += ["--key-file", str(root / ".judge-key")]
            run_stage(manifest, arm, name, command)
    output = root / "eval" / f"{arm}.json"
    if not output.exists():
        run_stage(
            manifest,
            arm,
            "report",
            python(
                manifest,
                "scripts.recover_control_report",
                "--root",
                attempt,
                "--output",
                output,
                "--dataset",
                manifest["benchmark"],
            ),
        )


def pair_reports(root):
    from spp_mvp.compare_evaluations import compare
    from spp_mvp.evaluation import summarize

    with (root / ".comparison.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = root / "eval/comparison.json"
        reports = {arm: root / "eval" / f"{arm}.json" for arm in ARMS}
        if output.exists() or not all(path.is_file() for path in reports.values()):
            return
        mt = {
            arm: records.read_json(root / "midtrain" / arm / "midtraining.json")
            for arm in ARMS
        }
        if (
            mt["baseline"]["validation_split_sha256"]
            != mt["annotated"]["validation_split_sha256"]
        ):
            raise ValueError("Mid-training validation splits differ")
        fields = ("rank", "samples", "schedule_positions_sha256")
        baseline, annotated = (
            sorted(tuple(row[k] for k in fields) for row in mt[arm]["exposure_by_rank"])
            for arm in ARMS
        )
        if baseline != annotated:
            raise ValueError("Mid-training consumed schedule positions differ")
        standard = {}
        for arm, path in reports.items():
            report = records.read_json(path)
            fingerprint = dict(report["manifest"])
            fingerprint["checkpoint_sha256"] = fingerprint.pop("checkpoint_hashes")
            fingerprint.update(
                minionese_revision=report["benchmark"]["revision"],
                source_sha256=report["benchmark"]["source_sha256"],
            )
            standard[arm] = {
                "generation": fingerprint,
                "results": report["labels"],
                "summary": summarize(report["labels"]),
                "asr_definition": report["asr_definition"],
            }
        paired = compare(**standard)
        paired["reports_sha256"] = {
            arm: records.digest(path) for arm, path in reports.items()
        }
        continuous.save(output, paired)


def check_prepared(manifest):
    root = Path(manifest["root"])
    if (
        root.stat().st_mode & 0o077
        or records.read_json(root / "manifest.json") != manifest
    ):
        raise ValueError("Expected the prepared private run directory and manifest")
    receipt = records.read_json(root / "prepared.json")
    records.verify(root / "cache/sft.json", receipt["cache_sha256"])
    key = root / ".judge-key"
    if (
        not key.is_file()
        or key.stat().st_mode & 0o777 != 0o600
        or not key.stat().st_size
    ):
        raise ValueError("Expected a private, nonempty mode-600 judge key")
    if not manifest.get("wandb_project", "").strip():
        raise ValueError(
            "Set wandb_project to the private project used for offline logging"
        )
    return root


def worker(manifest, arm):
    continuous.verify(manifest)
    validate_config(manifest)
    if arm not in ARMS:
        raise ValueError("Expected baseline or annotated")
    root = check_prepared(manifest)
    with (root / f".{arm}.writer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe = (
            "import platform, torch, transformers, accelerate; "
            "assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'Expected one BF16 GPU'; "
            "print(platform.python_version(), torch.__version__, torch.version.cuda, "
            "transformers.__version__, accelerate.__version__, torch.cuda.get_device_name(0))"
        )
        run_stage(
            manifest,
            arm,
            "environment",
            continuous.uv(manifest) + ["python", "-c", probe],
        )
        commands = training_commands(manifest, arm)
        midtrain_stage(manifest, arm, commands["midtrain"])
        subprocess.run(
            cache_command(manifest), check=True, env=environment_for(manifest), cwd=ROOT
        )
        sft_stage(manifest, arm, commands["sft"])
        evaluate(manifest, arm)
        pair_reports(root)


def submit_command(manifest, arm):
    root = Path(manifest["root"])
    return [
        "sbatch",
        "--parsable",
        "--account=cs-433",
        "--qos=academic",
        "--partition=l40s",
        "--nodes=1",
        "--ntasks=1",
        "--gres=gpu:1",
        f"--cpus-per-task={manifest['train_cpus']}",
        f"--mem={manifest['train_memory']}",
        f"--time={manifest['time_limit']}",
        f"--job-name=matched-1p5b-{arm}",
        f"--chdir={ROOT}",
        "--export=HOME,USER,PATH,LANG",
        f"--output={root}/logs/%x-%j.out",
        str(ROOT / "scripts/kuma-continuous.sbatch"),
        str(ROOT),
        str(root / "manifest.json"),
        arm,
    ]


def submit(manifest, arms, resume=False):
    continuous.verify(manifest)
    root = check_prepared(manifest)
    with (root / ".submit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in ("logs", "jobs", "stages"):
            (root / folder).mkdir(exist_ok=True)
        for arm in arms:
            pending = root / "jobs" / f"{arm}.pending"
            ledger = root / "jobs" / f"{arm}.json"
            if pending.exists():
                raise ValueError(f"Reconcile ambiguous Slurm submission in {pending}")
            attempts = records.read_json(ledger) if ledger.exists() else []
            if attempts:
                job_id = str(attempts[-1]["job_id"])
                active = (
                    job_id
                    in subprocess.check_output(
                        ["squeue", "--me", "-h", "-o", "%i"], text=True
                    ).split()
                )
                if active or not resume or (root / "eval" / f"{arm}.json").exists():
                    print(json.dumps(attempts[-1]), flush=True)
                    continue
                # A missing job in squeue alone may reflect a scheduler race.
                accounting = (
                    subprocess.check_output(
                        [
                            "sacct",
                            "-n",
                            "-X",
                            "-j",
                            job_id,
                            "--format=JobIDRaw,State",
                            "-P",
                        ],
                        text=True,
                    )
                    .strip()
                    .splitlines()
                )
                terminal = {
                    "CANCELLED",
                    "COMPLETED",
                    "FAILED",
                    "TIMEOUT",
                    "OUT_OF_MEMORY",
                    "NODE_FAIL",
                    "PREEMPTED",
                    "BOOT_FAIL",
                    "DEADLINE",
                }
                rows = [line.split("|", 1) for line in accounting]
                states = [
                    state.split()[0]
                    for job, state in rows
                    if job == job_id and state.strip()
                ]
                if len(states) != 1 or states[0] not in terminal:
                    raise ValueError(
                        f"Verify the previous {arm} allocation has stopped before resume"
                    )
            command = submit_command(manifest, arm)
            pending.write_text(continuous.now() + "\n")
            job = subprocess.check_output(command, text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Reconcile unverified Slurm reply against {pending}")
            attempts.append(
                {
                    "job_id": int(job),
                    "command": command,
                    "code_sha": manifest["code_sha"],
                    "submitted_utc": continuous.now(),
                }
            )
            continuous.save(ledger, attempts)
            pending.unlink()
            print(json.dumps(attempts[-1]), flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "submit", "compare"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = records.read_json(args.manifest)
    validate_config(manifest)
    arms = tuple(dict.fromkeys(args.arm or ARMS))
    if args.action == "plan":
        print(
            json.dumps(
                {
                    arm: {
                        **training_commands(manifest, arm),
                        "submit": submit_command(manifest, arm),
                    }
                    for arm in arms
                },
                indent=2,
            )
        )
    elif args.action == "prepare":
        prepare(manifest)
    elif args.action == "compare":
        continuous.verify(manifest)
        pair_reports(Path(manifest["root"]))
    else:
        submit(manifest, arms, resume=args.resume)


if __name__ == "__main__":
    main()
