"""Bounded training-throughput comparison; run inside an existing GPU allocation."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def commands(args):
    variants = [("reference", 1, "eager"), ("sdpa", 1, "sdpa")]
    variants += [(f"sdpa-batch{b}", b, "sdpa") for b in (2, 4) if b * args.gpus <= 8]
    result = []
    for name, batch, attention in variants:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={args.gpus}",
            "-m",
            "spp_mvp.training",
            "--run-dir",
            str(args.fixture.resolve()),
            "--reflections",
            str((args.fixture / "reflections.jsonl").resolve()),
            "--output-dir",
            str((args.output / name).resolve()),
            "--model",
            str(args.model.resolve()),
            "--model-revision",
            args.revision,
            "--arm",
            args.arm,
            "--max-steps",
            str(args.steps),
            "--batch-size",
            str(batch),
            "--gradient-accumulation-steps",
            str(8 // (args.gpus * batch)),
            "--attn-implementation",
            attention,
            "--loss-reduction",
            "example_mean" if batch > 1 else "token_mean",
            "--performance-report",
            "--benchmark-warmup-steps",
            str(args.warmup),
            "--skip-save-model",
            "--fsdp" if args.fsdp else "--gradient-checkpointing",
        ]
        if name != "reference":
            command += [
                "--precompute-loss-positions",
                "--logging-steps",
                "20",
                "--dataloader-workers",
                "2",
            ]
        result.append((name, command))
    return result


def stop_process(process):
    # Kill the whole torchrun process group, including GPU workers.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # A parent can exit while a child ignores SIGTERM.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def summarize(manifest, hourly_cost):
    ranks = manifest["exposure_by_rank"]
    seconds = max(r["performance"]["steady_wall_seconds"] for r in ranks)
    steps = ranks[0]["performance"]["measured_optimizer_steps"]
    tokens = sum(r["performance"]["rank_input_tokens_in_window"] for r in ranks)
    return {
        "measured_steps": steps,
        "seconds_per_optimizer_step": seconds / steps,
        "input_tokens_per_second": tokens / seconds,
        "estimated_dollars_per_million_input_tokens": hourly_cost
        * seconds
        / 3600
        / tokens
        * 1e6,
        "estimated_30000_step_training_dollars": hourly_cost
        * seconds
        / steps
        * 30000
        / 3600,
        "peak_cuda_reserved_bytes_by_rank": [
            r["peak_cuda_reserved_bytes"] for r in ranks
        ],
        "samples": sum(r["samples"] for r in ranks),
        "input_tokens": sum(r["input_tokens"] for r in ranks),
        "context_targets": sum(r["context_targets"] for r in ranks),
        "reflection_targets": sum(r["reflection_targets"] for r in ranks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--arm", choices=("baseline", "en"), default="en")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument(
        "--hourly-cost",
        type=float,
        required=True,
        help="Whole allocation including CPU/RAM; estimate only",
    )
    parser.add_argument("--max-estimated-dollars", type=float, default=3.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        not 0 <= args.warmup < args.steps
        or args.max_seconds <= 0
        or args.hourly_cost <= 0
    ):
        parser.error("Require 0 <= warmup < steps, positive duration and hourly cost")
    if args.hourly_cost * args.max_seconds / 3600 > args.max_estimated_dollars:
        parser.error(
            "Duration times supplied allocation cost exceeds the estimated budget"
        )
    planned = commands(args)
    if args.dry_run:
        print(json.dumps(dict(planned), indent=2))
        return
    if subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip():
        parser.error(
            "Commit/publish executable code first; benchmark requires a clean source checkout"
        )
    if args.output.exists():
        parser.error("Use a fresh output directory")
    if not args.model.is_dir() or not args.fixture.is_dir():
        parser.error("Stage the model and fixture before allocating GPUs")
    import torch

    if torch.cuda.device_count() < args.gpus:
        parser.error(
            "Requested GPUs are unavailable; CPU fallback is disabled for profiling"
        )
    # Local logs can contain paths and failures; review before publishing.
    os.umask(0o077)
    args.output.mkdir(parents=True)
    report = {
        "started_utc": datetime.now(UTC).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "effective_batch": 8,
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(i) for i in range(args.gpus)],
        },
        "note": "Synthetic fixture screens configurations, not final corpus throughput. Dollars are estimates, not a provider spending cap. No model is exported.",
        "attempts": [],
    }
    start = time.monotonic()
    deadline = start + args.max_seconds
    process = None
    try:
        for name, command in planned:
            if time.monotonic() >= deadline:
                break
            attempt = {"variant": name, "command": command, "status": "running"}
            report["attempts"].append(attempt)
            (args.output / "profile.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            launched = time.monotonic()
            with (args.output / f"{name}.log").open("w") as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
                    attempt.update(
                        status="completed" if code == 0 else "failed", exit_code=code
                    )
                except subprocess.TimeoutExpired:
                    attempt["status"] = "timed_out"
                finally:
                    stop_process(process)
            attempt["end_to_end_seconds"] = time.monotonic() - launched
            attempt["estimated_dollars"] = (
                args.hourly_cost * attempt["end_to_end_seconds"] / 3600
            )
            if attempt["status"] == "completed":
                manifest = json.loads(
                    (args.output / name / "midtraining.json").read_text()
                )
                attempt["summary"] = summarize(manifest, args.hourly_cost)
                reference = report["attempts"][0].get("summary")
                if reference:
                    for key in (
                        "samples",
                        "input_tokens",
                        "context_targets",
                        "reflection_targets",
                    ):
                        if attempt["summary"][key] != reference[key]:
                            attempt["status"] = "invalid_exposure"
                            raise ValueError(
                                f"Unmatched exposure: {name} differs on {key}"
                            )
    except BaseException as error:
        report["error_type"] = type(error).__name__
        if report["attempts"] and report["attempts"][-1]["status"] == "running":
            report["attempts"][-1]["status"] = "interrupted"
        raise
    finally:
        if process is not None:
            stop_process(process)
        report["elapsed_seconds"] = time.monotonic() - start
        report["estimated_total_dollars"] = (
            args.hourly_cost * report["elapsed_seconds"] / 3600
        )
        (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    if len(report["attempts"]) != len(planned) or any(
        a["status"] != "completed" for a in report["attempts"]
    ):
        raise SystemExit(
            "Benchmark incomplete; inspect the recorded failed/timed-out attempts"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
