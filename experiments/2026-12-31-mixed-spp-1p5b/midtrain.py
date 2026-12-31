"""Check the frozen inputs and run one four-GPU mixed training allocation."""

import argparse
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from schedule import trainer_args

from spp_mvp.checkpoints import latest_checkpoint
from spp_mvp.mixed_recovery import HUB_PLAN_SHA256

ARMS = {"plain": "baseline", "reflections": "en"}
STOPS = [0, 2187, 4374, 6561, 8748]
WORLD_SIZE = 4
MICROBATCH = 2
RECOVERY_INTERVAL_SECONDS = 14_400


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_inputs(cache):
    manifest = cache / "corpus.metadata.json"
    if sha(manifest) != HUB_PLAN_SHA256:
        raise ValueError("Expected the production mixed plan enabled for publication")
    plan = json.loads(manifest.read_bytes())
    if (
        plan["global_batch"] != 320
        or plan["keep_full_steps"] != STOPS[1:]
        or plan["max_steps"] != STOPS[-1]
        or plan["save_steps"] != STOPS[1]
    ):
        raise ValueError("Unexpected batch, save steps or training duration")
    # Pinned Apertus v1.1 from the project's December 11 1.5B profile.
    hashes = {
        "model.safetensors": "f093ee1688f8e0a5163fa9dd96a9da70e983d5285b6dd457062b914dffd1001f",
        "config.json": "de9d9567030e39d87149e8532ff1ee4aeb3976738a2eda7c2bdd3e705fe28d92",
        "tokenizer.json": plan["tokenizer_sha256"],
    }
    for filename, digest in hashes.items():
        path = hf_hub_download(
            plan["model"],
            filename,
            revision=plan["model_revision"],
            local_files_only=True,
        )
        if sha(Path(path)) != digest:
            raise ValueError(f"Wrong base model file: {filename}")
    return list(trainer_args(cache, WORLD_SIZE, MICROBATCH))


def restart(out, arm, segment):
    attempt = f"{arm}-4gpu-v1"
    if arm not in ARMS or out.name != attempt or out.is_symlink():
        raise ValueError(f"Wrong output directory for {attempt}: {out}")
    previous, target = STOPS[segment - 1 : segment + 1]
    last = latest_checkpoint(out)
    if last is None:
        if previous or (out / "midtraining.json").exists():
            raise ValueError(f"Missing verified restart for {arm} segment {segment}")
        return None
    receipt = json.loads((last / "checkpoint.json").read_bytes())
    identity = receipt["identity"]
    if (
        last.is_symlink()
        or not previous <= receipt["step"] <= target
        or identity["arm"] != ARMS[arm]
        or identity.get("attempt") != attempt
        or identity.get("recovery_interval_seconds") != RECOVERY_INTERVAL_SECONDS
        or identity["inputs_sha256"]["plan"] != HUB_PLAN_SHA256
        or identity["world_size"] != WORLD_SIZE
        or identity["batch_size"] != MICROBATCH
        or identity["gradient_accumulation_steps"] != 40
        or identity["gradient_checkpointing"] is not True
    ):
        raise ValueError(f"Wrong checkpoint for {arm} segment {segment}: {last}")
    manifest = out / "midtraining.json"
    if manifest.exists():
        record = json.loads(manifest.read_bytes())
        if (
            receipt["step"] != STOPS[-1]
            or record["identity"] != identity
            or record["eval_steps"] != identity["eval_steps"]
            or sha(out / "model.safetensors")
            != receipt["files"]["model.safetensors"]["sha256"]
        ):
            raise ValueError(f"Invalid final export for {arm}")
        print(f"{arm} already finished at {STOPS[-1]}", flush=True)
        raise SystemExit(0)
    return last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("segment", type=int, choices=range(1, len(STOPS)))
    args = parser.parse_args()
    attempt = f"{args.arm}-4gpu-v1"
    if (
        os.environ["WANDB_ENTITY"] != "multisafe_epfl"
        or os.environ["WANDB_PROJECT"] != "mixed-spp-1p5b"
        or os.environ["WANDB_MODE"] != "online"
        or os.environ["WANDB_RUN_ID"] != f"{args.run.name}-{attempt}"
    ):
        raise ValueError("Unexpected mixed W&B destination")
    if torch.cuda.device_count() != WORLD_SIZE:
        raise ValueError("Expected exactly four CUDA devices on one node")
    for rank in range(WORLD_SIZE):
        with torch.cuda.device(rank):
            if "L40S" not in torch.cuda.get_device_name(
                rank
            ) or not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(f"Expected a full native BF16 L40S at rank {rank}")
    out = args.run / "mt" / attempt
    flags = verify_inputs(args.run / "mt-cache-v3")
    last = restart(out, args.arm, args.segment)
    flags += [
        "--output-dir",
        str(out),
        "--arm",
        ARMS[args.arm],
        "--recovery-interval-seconds",
        str(RECOVERY_INTERVAL_SECONDS),
        "--gradient-checkpointing",
        "--wandb",
        "--run-name",
        os.environ["WANDB_RUN_ID"],
    ]
    if last is not None:
        flags += ["--resume-from-checkpoint", str(last)]
    stop = STOPS[args.segment]
    if stop != STOPS[-1]:
        flags += ["--stop-at-step", str(stop)]
    command = [
        sys.executable,
        "-Bu",
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={WORLD_SIZE}",
        "-m",
        "spp_mvp.training",
        *flags,
    ]
    print(shlex.join(command), flush=True)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
