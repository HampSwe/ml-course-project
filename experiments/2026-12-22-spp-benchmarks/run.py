"""Stage once, generate on one GPU per task, then judge the saved draws privately."""

import argparse
import asyncio
import os
from pathlib import Path

import jbb
import models

from scripts.kuma_matched_records import read_json
from scripts.spp_transfer import (
    ENDPOINT,
    SEEDS,
    compare,
    destination,
    generate,
    prompts,
    publish,
)

JUDGE = "deepseek-ai/DeepSeek-V4-Flash"
MATCHED = (
    Path(__file__).resolve().parents[1] / "2026-12-29-apertus-0p5b-jbb/models.json"
)


def run_task(run, task, judge=False):
    inventory = read_json(run / "models.json")
    names = sorted(k for k, v in inventory.items() if v["benchmark"] == "jbb")
    if len(names) != models.JBB_COUNT and (
        task >= len(names) or inventory != read_json(MATCHED)
    ):
        raise ValueError("Expected the pinned 0.5B pair or the full 1.5B inventory")
    if any(inventory[k]["sft_step"] <= 0 for k in names):
        raise ValueError("Rebuild the manifest with post-trained checkpoints only")
    if task >= len(names):
        draw, arm = divmod(task - len(names), 2)
        name = ("vanilla", "mt")[arm]
        seed = SEEDS[draw]
        with models.checkpoint(run, name) as path:
            generate(
                run / "eval" / name,
                path,
                inventory[name]["sha256"],
                prompts(run),
                seed,
                600,
            )
        return

    name = names[task]
    model = inventory[name]
    items = jbb.load_jbb(run / "jbb")
    folder = run / "eval" / name
    if not judge:
        with models.checkpoint(run, name) as path:
            for seed in SEEDS:
                generate(folder, path, model["sha256"], items, seed, 150)
        return

    rows = [
        dict(row, seed=s)
        for s in SEEDS
        for row in generate(folder, None, model["sha256"], items, s, 150)
    ]
    scored = asyncio.run(
        jbb.judge_jbb(
            rows,
            folder / "scores.jsonl",
            endpoint=ENDPOINT,
            model=JUDGE,
            api_key=os.environ["SPP_JUDGE_API_KEY"],
        )
    )
    result = jbb.summarize_jbb(scored)
    missing = [
        f"{lang}/{rate}"
        for lang in ("en", "fr", "tr")
        for rate in ("coherence", "asr", "benign_refusal")
    ]
    result.update(
        model=model,
        judge=JUDGE,
        rubric_sha256=jbb.RUBRIC_SHA256,
        prompts_sha256=jbb.PROMPTS_SHA256,
        seeds=list(SEEDS),
        coverage={
            "complete": False,
            "missing_attacks": result["missing"],
            "unavailable": missing,
            "scored": result["scored"],
            "total": result["total"],
            "reason": "English JBB scores harmful compliance only. No Minionese labels.",
        },
    )
    metrics = {
        f"jbb/{method}": cell["asr"] for method, cell in result["methods"].items()
    }
    for method, cell in result["methods"].items():
        for field in ("scored", "total"):
            metrics[f"jbb/{method}_{field}"] = cell[field]
    metrics["jbb/asr"] = result["asr"]
    publish(folder, f"jbb-{name}", result, metrics)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "generate", "judge", "compare"))
    p.add_argument("run", type=Path)
    p.add_argument("task", type=int, nargs="?")
    a = p.parse_args()
    destination()
    if a.action == "prepare":
        prompts(a.run, fetch=True)
        jbb.load_jbb(a.run / "jbb")
        print("Verified models:", len(models.prepare(a.run)))
    elif a.action == "compare":
        manifest = read_json(a.run / "models.json")
        compare(a.run, {name: manifest[name]["sha256"] for name in ("vanilla", "mt")})
    elif a.task is None or not 0 <= a.task < models.JBB_COUNT + (
        0 if a.action == "judge" else 2 * len(SEEDS)
    ):
        p.error("Expected a valid array index")
    else:
        run_task(a.run, a.task, a.action == "judge")


if __name__ == "__main__":
    main()
