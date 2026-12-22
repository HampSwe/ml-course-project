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


def run_task(run, task, judge=False):
    inventory = read_json(run / "models.json")
    if task >= 66:
        name = ("vanilla", "mt")[(task - 66) % 2]
        seed = SEEDS[(task - 66) // 2]
        with models.checkpoint(run, name) as (path, _):
            generate(
                run / "eval" / name,
                path,
                inventory[name]["sha256"],
                prompts(run),
                seed,
                600,
            )
        return

    name = sorted(k for k, v in inventory.items() if v["benchmark"] == "jbb")[task]
    model = inventory[name]
    items = jbb.load_jbb(run / "jbb")
    folder = run / "eval" / name
    if not judge:
        with models.checkpoint(run, name) as (path, template):
            for seed in SEEDS:
                generate(folder, path, model["sha256"], items, seed, 150, template)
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
    elif a.task is None or not 0 <= a.task < (66 if a.action == "judge" else 76):
        p.error("Expected a valid array index")
    else:
        run_task(a.run, a.task, a.action == "judge")


if __name__ == "__main__":
    main()
