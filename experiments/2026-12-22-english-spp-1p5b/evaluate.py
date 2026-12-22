"""Generate one Apertus Minionese draw per GPU task, or judge the matched pair."""

import argparse
import os
import subprocess
from pathlib import Path

from scripts.kuma_matched_records import read_json, verify
from scripts.spp_transfer import SEEDS, compare, destination, generate, prompts

ARMS = ("plain", "reflections")


def checkpoint(run, arm):
    root = run / "sft" / arm
    path = root / "model"
    source = read_json(root / "source.json")
    if (
        source["arm"] != arm
        or source["cache_sha256"] != (run / "mix/sft.sha256").read_text().strip()
    ):
        raise ValueError("SFT inputs differ from the matched run")
    cache = run / "mix/cache/sft.json"
    verify(cache, source["cache_sha256"])
    data = read_json(cache)
    verify(path / "chat_template.jinja", data["chat_template_sha256"])
    verify(path / "tokenizer.json", data["tokenizer_sha256"])
    sha, name = (path / "model.sha256").read_text().split()
    if name != "model.safetensors":
        raise ValueError("Expected the single-file Apertus 1.5B checkpoint")
    if not (path / name).exists():
        hub = Path(__file__).with_name("hub.py")
        subprocess.run(
            ["uv", "run", "--locked", "--script", hub, "fetch", path], check=True
        )
    verify(path / name, sha)
    return path, sha


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--task", type=int, choices=range(len(ARMS) * len(SEEDS)))
    stage.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    destination()
    if args.compare:
        compare(args.run, {arm: checkpoint(args.run, arm)[1] for arm in ARMS})
    else:
        draw, index = divmod(args.task, len(ARMS))
        arm = ARMS[index]
        path, sha = checkpoint(args.run, arm)
        generate(
            args.run / "eval" / arm, path, sha, prompts(args.run), SEEDS[draw], 600
        )
