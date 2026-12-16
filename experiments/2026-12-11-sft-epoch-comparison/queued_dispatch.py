"""Published queue-entry shim; installed atomically before these jobs start."""

import json
import os
import sys
from pathlib import Path


def main():
    checkout = Path(__file__).resolve().parents[1]
    handoff = json.loads((checkout.parent / "queued-sft-epochs.json").read_text())
    if (
        len(sys.argv) != 4
        or sys.argv[1] != "worker"
        or str(Path(sys.argv[2]).resolve()) != handoff["submitted_manifest"]
        or str(handoff["job_ids"].get(sys.argv[3])) != os.environ.get("SLURM_JOB_ID")
    ):
        raise ValueError(
            "Queue dispatcher requires the exact accepted manifest/task/job"
        )
    repo = Path(handoff["checkout"])
    os.chdir(repo)
    environment = dict(
        os.environ, PYTHONPATH=str(repo), UV_PROJECT_ENVIRONMENT=handoff["venv"]
    )
    command = [
        handoff["uv_bin"],
        "run",
        "--no-sync",
        "python",
        str(repo / "scripts/kuma_continuous.py"),
        *sys.argv[1:],
    ]
    print(
        f"Queued job {os.environ['SLURM_JOB_ID']} dispatching to published source {handoff['code_sha']}",
        flush=True,
    )
    os.execve(command[0], command, environment)


if __name__ == "__main__":
    main()
