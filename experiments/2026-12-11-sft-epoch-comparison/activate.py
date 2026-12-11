"""Activate the published epoch revision for the three still-pending Kuma jobs.

Run only from the prepared immutable replacement checkout on Kuma. No scheduler
mutation is issued. All runtime files are prepared before one atomic path swap.
"""

import ctypes
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts import kuma_continuous as controller
from scripts import kuma_matched_records as records

ROOT = Path(__file__).resolve().parents[2]
SUBMITTED = Path("/scratch/dejean/continuous-single-gpu-2026-12-11/checkout")
ARCHIVE = SUBMITTED.with_name("checkout-before-sft-3epochs")
ORIGINAL_MANIFEST = Path(
    "/scratch/dejean/runs/2026-12-11-continuous-single-gpu/manifest.json"
)
OLD_SHA = "f7d79e008f0e26832b604f01a96f8186deb9247f"
JOBS = {"control": 5280074, "baseline": 5280075, "annotated": 5280076}
FIELDS = (
    "JobId",
    "JobState",
    "SubmitTime",
    "EligibleTime",
    "AccrueTime",
    "TimeLimit",
    "NumCPUs",
    "MinMemoryNode",
    "TresPerNode",
    "Account",
    "QOS",
    "Partition",
)


def snapshot():
    result = {}
    for task, job in JOBS.items():
        line = subprocess.check_output(
            ["scontrol", "show", "job", "-o", str(job)], text=True
        )
        fields = {}
        for field in FIELDS:
            match = re.search(r"(?:^|\s)" + re.escape(field) + r"=(\S+)", line)
            if not match:
                raise ValueError(f"Missing scheduler field {field}")
            fields[field] = match.group(1)
        if fields["JobState"] != "PENDING":
            raise ValueError(
                f"Abort pending-only revision: {job} is {fields['JobState']}"
            )
        result[task] = fields
    return result


def exchange(first, second):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(first), -100, os.fsencode(second), 2):
        raise OSError(ctypes.get_errno(), "Atomic RENAME_EXCHANGE failed")


def main():
    os.umask(0o077)
    if ROOT == SUBMITTED or SUBMITTED.is_symlink() or ARCHIVE.exists():
        raise ValueError(
            "Expected a separate replacement and the original queued checkout"
        )
    before = snapshot()
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=SUBMITTED, text=True
        ).strip()
        != OLD_SHA
    ):
        raise ValueError("Original executable changed")
    if subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=SUBMITTED, text=True
    ).strip():
        raise ValueError("Original checkout is dirty")
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    manifest = json.loads(
        (ROOT / "experiments/2026-12-11-continuous-single-gpu/config.json").read_text()
    )
    original = json.loads(ORIGINAL_MANIFEST.read_text())
    for key, value in manifest.items():
        if (
            key not in {"root", "sft_epochs", "save_epoch_checkpoints"}
            and original[key] != value
        ):
            raise ValueError(f"Unexpected input change: {key}")
    if manifest["sft_epochs"] != 3 or manifest["save_epoch_checkpoints"] is not True:
        raise ValueError("Expected the declared three-epoch recipe")
    manifest["code_sha"] = source
    controller.verify(manifest)
    old_root = Path(original["root"])
    if list((old_root / "stages").glob("*.json")) or list(
        (old_root / "logs").glob("*")
    ):
        raise ValueError(
            "Original run has execution evidence; investigate before editing"
        )
    new_root = Path(manifest["root"])
    if list((new_root / "stages").glob("*.json")):
        raise ValueError("Replacement run already has execution records")
    new_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    values = controller.settings(manifest)
    os.environ["SAFEMULTI_MODEL_PROFILE"] = values["model_profile"]
    records.inputs(
        Path(manifest["corpus"]),
        Path(manifest["matched_base"]),
        Path(manifest["cache"]),
        Path(manifest["benchmark"]),
    )
    # The control base uses the published 0.5B pin, not the 1.5B profile.
    del os.environ["SAFEMULTI_MODEL_PROFILE"]
    records.midtrain_inputs(Path(manifest["corpus"]), Path(manifest["control_base"]))
    environment = dict(os.environ, UV_PROJECT_ENVIRONMENT=manifest["venv"])
    subprocess.run(
        controller.uv(manifest)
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
    for relative in ("logs", "stages", "jobs", "control-0p5b/logs"):
        (new_root / relative).mkdir(mode=0o700, parents=True, exist_ok=True)
    for group in ("control-0p5b", "matched-1p5b"):
        key = new_root / group / ".judge-key"
        if key.exists():
            if key.read_bytes() != (old_root / group / ".judge-key").read_bytes():
                raise ValueError("Replacement key differs from original")
        else:
            shutil.copyfile(old_root / group / ".judge-key", key)
        key.chmod(0o600)
    runtime = new_root / "manifest.json"
    controller.save(runtime, manifest)
    for task in JOBS:
        row = json.loads((old_root / "jobs" / f"{task}.json").read_text())
        row.update(
            execution_revision=source,
            original_code_sha=OLD_SHA,
            runtime_manifest=str(runtime),
            revised_utc=controller.now(),
        )
        controller.save(new_root / "jobs" / f"{task}.json", row)
    controller.save(
        ROOT.parent / "queue-handoff.json",
        {
            "submitted_manifest": str(ORIGINAL_MANIFEST),
            "runtime_manifest": str(runtime),
            "job_ids": JOBS,
        },
    )
    for directory, _, files in os.walk(new_root):
        Path(directory).chmod(0o2700)
        for name in files:
            (Path(directory) / name).chmod(0o600)
    # Verify atomic exchange on the same filesystem before touching queued paths.
    with tempfile.TemporaryDirectory(
        prefix=".exchange-probe-", dir=SUBMITTED.parent
    ) as temporary:
        a, b = Path(temporary) / "a", Path(temporary) / "b"
        a.mkdir()
        b.symlink_to(ROOT, target_is_directory=True)
        exchange(a, b)
        if not a.is_symlink() or not b.is_dir() or b.is_symlink():
            raise ValueError("Atomic path exchange probe failed")
    if snapshot() != before:
        raise ValueError("Scheduler state/age/resources changed during preparation")
    evidence = {
        "executable_sha": source,
        "original_executable_sha": OLD_SHA,
        "original_checkout": str(SUBMITTED),
        "replacement_checkout": str(ROOT),
        "archived_checkout": str(ARCHIVE),
        "runtime_root": str(new_root),
        "runtime_manifest_sha256": records.digest(runtime),
        "before": before,
        "activated_utc": controller.now(),
        "method": "renameat2 RENAME_EXCHANGE; no Slurm mutations",
    }
    controller.save(new_root / "activation-prepared.json", evidence)
    ARCHIVE.symlink_to(ROOT, target_is_directory=True)
    try:
        exchange(SUBMITTED, ARCHIVE)
    except BaseException:
        ARCHIVE.unlink()
        raise
    if (
        SUBMITTED.resolve() != ROOT
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ARCHIVE, text=True
        ).strip()
        != OLD_SHA
    ):
        raise ValueError("Unexpected activated or archived checkout")
    after = snapshot()
    if before != after:
        raise ValueError(
            "Scheduler state/age/resources changed at activation; inspect both run roots"
        )
    controller.verify(manifest)
    evidence.update(
        after=after, verified_utc=controller.now(), queue_age_preserved=True
    )
    controller.save(new_root / "activation.json", evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
