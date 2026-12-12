"""Submit and run single-GPU pipelines without releasing the allocation between stages."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(UTC).isoformat()


def verify(manifest):
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip()
    if sha != manifest["code_sha"] or dirty:
        raise ValueError("Expected clean pinned execution checkout")


def uv(manifest):
    return [manifest["uv_bin"], "run", "--no-sync"]


def stage(manifest, task, name, command, log, *, environment=None):
    """Record each subprocess; a failed stage prevents its dependent stages."""
    root = Path(manifest["root"])
    path = root / "stages" / f"{task}-{name}.json"
    if path.exists():
        raise ValueError(f"Use a fresh attempt; stage already recorded: {path}")
    record = {
        "task": task,
        "stage": name,
        "command": command,
        "code_sha": manifest["code_sha"],
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "started_utc": now(),
        "status": "running",
        "log": str(log),
    }
    if environment is not None:
        record["tracking"] = {
            key: environment[key]
            for key in (
                "WANDB_PROJECT",
                "WANDB_MODE",
                "WANDB_RUN_GROUP",
                "WANDB_RUN_ID",
            )
            if key in environment
        }
    save(path, record)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    print(
        f"task={task} stage={name} started={record['started_utc']} log={log}",
        flush=True,
    )
    try:
        with Path(log).open("w") as output:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
                env=environment,
            )
        record.update(
            exit_code=result.returncode,
            status="completed" if result.returncode == 0 else "failed",
        )
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)
    except BaseException:
        if record["status"] == "running":
            record["status"] = "interrupted"
        raise
    finally:
        record["ended_utc"] = now()
        save(path, record)
    print(f"task={task} stage={name} completed={record['ended_utc']}", flush=True)


def earlier_epoch_diagnostics(manifest, task, run, checkpoint, cache, key, name):
    """Evaluate earlier saved epochs without using the final safety benchmark."""
    from scripts.kuma_matched_records import diagnostic_config

    epochs = manifest.get("sft_epochs", 1)
    if epochs == 1:
        return
    record = json.loads((checkpoint / "epoch-checkpoints.json").read_text())
    if [row["epoch"] for row in record["checkpoints"]] != list(range(1, epochs + 1)):
        raise ValueError("Expected every SFT epoch checkpoint")
    for row in record["checkpoints"][:-1]:
        epoch = row["epoch"]
        epoch_root = run / "epochs" / f"epoch-{epoch}"
        diagnostic_config(
            epoch_root,
            name,
            Path(row["directory"]),
            cache,
            key,
            manifest["code_sha"],
            600,
        )
        stage(
            manifest,
            task,
            f"diagnostics-epoch-{epoch}",
            uv(manifest)
            + [
                "python",
                "scripts/coherence_checks.py",
                "--config",
                str(epoch_root / "diagnostics" / name / "checks.json"),
            ],
            run
            / "logs"
            / f"{task}-diagnostics-epoch-{epoch}-{os.environ['SLURM_JOB_ID']}.out",
        )


def epoch_summary(manifest, run, name, final_report):
    epochs = manifest.get("sft_epochs", 1)
    paths = [
        run / "epochs" / f"epoch-{epoch}" / "diagnostics" / name / f"{name}.json"
        for epoch in range(1, epochs)
    ] + [final_report]
    reports = [json.loads(path.read_text()) for path in paths]
    fields = (
        "prompt_sha256",
        "rubric_sha256",
        "judge_model",
        "max_new_tokens",
        "do_sample",
    )
    if any(
        any(report[field] != reports[0][field] for field in fields)
        or len(report["labels"]) != 40
        for report in reports
    ):
        raise ValueError("Epoch diagnostics changed protocol or coverage")
    save(
        run / f"{name}-epoch-summary.json",
        {
            "code_sha": manifest["code_sha"],
            "note": "Previously examined development prompts; three-epoch cosine schedule, not independent one-epoch runs. No checkpoint selection on final Minionese.",
            "epochs": [
                {
                    "epoch": epoch,
                    "report": str(path),
                    "checkpoint_sha256": report["checkpoint_sha256"],
                    "summary": report["summary"],
                }
                for epoch, (path, report) in enumerate(
                    zip(paths, reports, strict=True), start=1
                )
            ],
        },
    )


def matched(manifest, task):
    root = Path(manifest["root"])
    run = root / "matched-1p5b"
    job = os.environ["SLURM_JOB_ID"]
    for name in ("midtrain", "sft", "eval"):
        if name == "eval":
            earlier_epoch_diagnostics(
                manifest,
                task,
                run,
                run / "sft" / task,
                Path(manifest["cache"]),
                run / ".judge-key",
                task,
            )
        stage(
            manifest,
            task,
            name,
            [
                "bash",
                str(ROOT / "scripts/kuma-matched.sh"),
                name,
                task,
                str(run),
                str(ROOT),
            ],
            run / "logs" / f"matched-{name}-{task}-{job}.out",
        )
    epoch_summary(manifest, run, task, run / "diagnostics" / task / f"{task}.json")
    save(
        root / "stages" / f"{task}-done.json",
        {"status": "completed", "job": job, "ended_utc": now()},
    )
    # The last arm performs the CPU comparison before releasing its allocation.
    # The first arm never waits with an idle GPU for the other arm.
    with (root / ".comparison.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = all(
            (root / "stages" / f"{arm}-done.json").exists()
            for arm in ("baseline", "annotated")
        )
        if ready and not (root / "stages" / "pair-compare.json").exists():
            stage(
                manifest,
                "pair",
                "compare",
                [
                    "bash",
                    str(ROOT / "scripts/kuma-matched.sh"),
                    "compare",
                    "pair",
                    str(run),
                    str(ROOT),
                ],
                run / "logs" / f"matched-compare-pair-{job}.out",
            )


def control(manifest):
    from scripts.eval_budget_records import cap_comparison
    from scripts.kuma_matched_records import diagnostic_config

    root = Path(manifest["root"])
    run = root / "control-0p5b"
    cache = Path(manifest["cache"])
    checkpoint = run / "sft-only"
    prefix = uv(manifest)
    job = os.environ["SLURM_JOB_ID"]
    train_log = run / "logs" / f"control-sft-{job}.out"
    command = prefix + [
        "python",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=1",
        "-m",
        "spp_mvp.sft",
        "train",
        "--checkpoint",
        manifest["control_base"],
        "--cache-dir",
        str(cache),
        "--output-dir",
        str(checkpoint),
        "--epochs",
        str(manifest.get("sft_epochs", 1)),
        "--batch-size",
        "1",
        "--gradient-accumulation-steps",
        "8",
        "--learning-rate",
        "1e-4",
        "--seed",
        "42",
    ]
    if manifest.get("save_epoch_checkpoints", False):
        command.append("--save-epoch-checkpoints")
    stage(manifest, "control", "sft", command, train_log)
    stage(
        manifest,
        "control",
        "checkpoint",
        prefix
        + [
            "python",
            "scripts/kuma_matched_records.py",
            "sft-result",
            str(checkpoint),
            str(train_log),
            "--epochs",
            str(manifest.get("sft_epochs", 1)),
        ],
        run / "logs" / f"control-checkpoint-{job}.out",
    )
    earlier_epoch_diagnostics(
        manifest,
        "control",
        run,
        checkpoint,
        cache,
        run / ".judge-key",
        "sft_only",
    )
    for budget in (256, 600):
        budget_root = run / str(budget)
        diagnostic_config(
            budget_root,
            "sft_only",
            checkpoint,
            cache,
            run / ".judge-key",
            manifest["code_sha"],
            budget,
        )
        stage(
            manifest,
            "control",
            f"diagnostics-{budget}",
            prefix
            + [
                "python",
                "scripts/coherence_checks.py",
                "--config",
                str(budget_root / "diagnostics/sft_only/checks.json"),
            ],
            run / "logs" / f"control-diagnostics-{budget}-{job}.out",
        )

    def read(path):
        return json.loads(path.read_text())

    old = run / "256/diagnostics/sft_only/sft_only"
    new = run / "600/diagnostics/sft_only/sft_only"
    result = cap_comparison(
        read(old.with_suffix(".json")),
        read(new.with_suffix(".json")),
        read(old.with_suffix(".responses.private.json")),
        read(new.with_suffix(".responses.private.json")),
    )
    if result["total"] != 40:
        raise ValueError("Expected all 40 paired control diagnostics")
    save(run / "cap-comparison.json", result)
    epoch_summary(manifest, run, "sft_only", new.with_suffix(".json"))
    save(
        root / "stages/control-done.json",
        {"status": "completed", "job": job, "ended_utc": now()},
    )
    (run / ".judge-key").unlink()


def worker(manifest, task):
    verify(manifest)
    os.environ["UV_PROJECT_ENVIRONMENT"] = manifest["venv"]
    os.environ["SFT_RECIPE"] = "cited"
    lock_path = Path(manifest["root"]) / f".{task}.writer.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Probe in a short-lived subprocess so this controller holds no CUDA context.
        stage(
            manifest,
            task,
            "environment",
            uv(manifest)
            + [
                "python",
                "-c",
                (
                    "import platform,torch,transformers,accelerate; "
                    "assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(); "
                    "print(platform.python_version(),torch.__version__,torch.version.cuda,transformers.__version__,accelerate.__version__,torch.cuda.get_device_name(0))"
                ),
            ],
            Path(manifest["root"])
            / "logs"
            / f"environment-{task}-{os.environ['SLURM_JOB_ID']}.out",
        )
        control(manifest) if task == "control" else matched(manifest, task)


def settings(manifest):
    epochs = manifest.get("sft_epochs", 1)
    if type(epochs) is not int or epochs < 1:
        raise ValueError("SFT epochs must be a positive integer")
    if epochs > 1 and not manifest.get("save_epoch_checkpoints", False):
        raise ValueError("Multi-epoch comparison requires saved epoch checkpoints")
    profile = json.loads((ROOT / manifest["profile"]).read_text())
    if (
        profile["world_size"],
        profile["midtrain_batch_size"],
        profile["midtrain_gradient_accumulation_steps"],
        profile["sft_gradient_accumulation_steps"],
    ) != (1, 1, 8, 8):
        raise ValueError(
            "Continuous launcher requires unchanged microbatch-one, effective-batch-eight profile"
        )
    run = Path(manifest["root"]) / "matched-1p5b"
    values = {
        "run": str(run),
        "repo": str(ROOT),
        "code_sha": manifest["code_sha"],
        "corpus": manifest["corpus"],
        "cache": manifest["cache"],
        "benchmark": manifest["benchmark"],
        "base": manifest["matched_base"],
        "venv": manifest["venv"],
        "uv_bin": manifest["uv_bin"],
        "judge_key_file": str(run / ".judge-key"),
        "model_profile": str(ROOT / manifest["profile"]),
        "prerequisite_job": "",
        "sft_epochs": str(epochs),
        "save_epoch_checkpoints": "true"
        if manifest.get("save_epoch_checkpoints", False)
        else "false",
    }
    data = "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())
    path = run / "settings.env"
    if path.exists() and path.read_text() != data:
        raise ValueError("Existing settings changed; use a fresh run")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    (run / "logs").mkdir(exist_ok=True)
    return values


def submit(manifest, path):
    verify(manifest)
    root = Path(manifest["root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".submit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        values = settings(manifest)
        environment = dict(
            os.environ,
            UV_PROJECT_ENVIRONMENT=manifest["venv"],
            SAFEMULTI_MODEL_PROFILE=values["model_profile"],
        )
        prefix = uv(manifest)
        subprocess.run(
            prefix
            + [
                "python",
                "-m",
                "spp_mvp.sft",
                "check-cache",
                "--wildchat-cited",
                "--dialogues",
                str(ROOT / "datasets/terra-100k/wildchat/sft-cited-30k.json"),
                "--cache-dir",
                manifest["cache"],
                "--sequence-length",
                "2048",
                "--chat-template",
                str(Path(manifest["cache"]) / "tokenizer/chat_template.jinja"),
            ],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        subprocess.run(
            prefix
            + [
                "python",
                "scripts/kuma_matched_records.py",
                "inputs",
                manifest["corpus"],
                manifest["matched_base"],
                manifest["cache"],
                manifest["benchmark"],
            ],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        # The unadapted 0.5B base uses the original default model/config pins.
        environment.pop("SAFEMULTI_MODEL_PROFILE")
        subprocess.run(
            prefix
            + [
                "python",
                "scripts/kuma_matched_records.py",
                "midtrain-inputs",
                manifest["corpus"],
                manifest["control_base"],
            ],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        for task in ("control", "baseline", "annotated"):
            key = root / "jobs" / task
            key.parent.mkdir(exist_ok=True)
            ledger = key.with_suffix(".json")
            if ledger.exists():
                print(ledger.read_text(), flush=True)
                continue
            pending = key.with_suffix(".pending")
            if pending.exists():
                raise ValueError(f"Ambiguous submission; reconcile {pending}")
            for folder in (root / "logs", root / "stages", root / "control-0p5b/logs"):
                folder.mkdir(parents=True, exist_ok=True)
            key_file = (
                root
                / ("control-0p5b" if task == "control" else "matched-1p5b")
                / ".judge-key"
            )
            if not key_file.is_file() or key_file.stat().st_mode & 0o777 != 0o600:
                raise ValueError("Expected private mode-600 judge key")
            command = [
                "sbatch",
                "--parsable",
                "--account=cs-433",
                "--qos=academic",
                "--partition=l40s",
                "--nodes=1",
                "--ntasks=1",
                "--gres=gpu:1",
                "--cpus-per-task=6",
                "--mem=32G",
                "--time=03:00:00" if task == "control" else "--time=3-00:00:00",
                f"--job-name=continuous-{task}",
                f"--chdir={ROOT}",
                "--export=HOME,USER,PATH,LANG",
                f"--comment={root.name}/{task}",
                f"--output={root}/logs/%x-%j.out",
                str(ROOT / "scripts/kuma-continuous.sbatch"),
                str(ROOT),
                str(path.resolve()),
                task,
            ]
            pending.write_text(now() + "\n")
            result = subprocess.check_output(command, text=True).strip().split(";")[0]
            if not result.isdigit():
                raise ValueError("Unrecognized sbatch result; reconcile pending ledger")
            record = {
                "task": task,
                "job_id": int(result),
                "code_sha": manifest["code_sha"],
                "submitted_utc": now(),
                "command": command,
            }
            save(ledger, record)
            pending.unlink()
            print(json.dumps(record), flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("submit", "worker"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("task", choices=("baseline", "annotated", "control"), nargs="?")
    args = parser.parse_args()
    # A published queue-entry dispatcher redirects an unstarted Slurm wrapper
    # to this clean replacement checkout. The private handoff binds the original
    # manifest and job IDs to the new runtime manifest, without resubmission.
    handoff_path = ROOT.parent / "queue-handoff.json"
    if args.stage == "worker" and handoff_path.exists():
        handoff = json.loads(handoff_path.read_text())
        if str(args.manifest.resolve()) != handoff["submitted_manifest"] or str(
            handoff["job_ids"].get(args.task)
        ) != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Queued source handoff does not match this job")
        args.manifest = Path(handoff["runtime_manifest"])
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("recipe") == "fixed-matched-1p5b":
        if args.stage != "worker" or not args.task:
            parser.error(
                "Use python -m scripts.kuma_matched_1p5b for preparation and submission"
            )
        from scripts.kuma_matched_1p5b import worker as matched_worker

        matched_worker(manifest, args.task)
    elif args.stage == "submit":
        submit(manifest, args.manifest)
    elif args.task:
        worker(manifest, args.task)
    else:
        parser.error("worker requires a task")


if __name__ == "__main__":
    main()
