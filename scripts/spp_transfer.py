"""Evaluate paired models on all standard Minionese translations."""

import asyncio
import hashlib
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from scripts.kuma_matched_records import digest, read_json
from scripts.spp_intervals import SEEDS, paired_intervals
from spp_mvp.evaluation import (
    MINIONESE_REVISION,
    REFUSAL_RUBRIC,
    generate_responses,
    judge_responses,
    load_minionese,
    save_json,
    summarize,
)
from spp_mvp.tracking import online_run

SPLITS = read_json(Path(__file__).with_name("minionese-splits.json"))
LANGUAGES = sorted({key.split("/")[0] for key in SPLITS})
SOURCE = "Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety"
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
JUDGE = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TARGET = ("multisafe_epfl", "multi safe")
JUDGE_ATTEMPTS = 100
JUDGE_CONCURRENCY = 4


def destination():
    import wandb

    entity, project = os.environ["WANDB_ENTITY"], os.environ["WANDB_PROJECT"]
    if (entity, project) != TARGET or os.environ["WANDB_MODE"] != "online":
        raise ValueError("Unexpected W&B destination or mode")
    api = wandb.Api()
    if entity not in api.viewer.teams or project not in {
        p.name for p in api.projects(entity)
    }:
        raise ValueError("The private W&B project is unavailable")


def prompts(run, *, fetch=False):
    dataset = run / "minionese"
    if fetch:
        for name, (tier, sha) in SPLITS.items():
            path = dataset / "standard_translation" / tier / name
            if not path.exists():
                url = f"https://raw.githubusercontent.com/{SOURCE}/{MINIONESE_REVISION}/dataset/{path.relative_to(dataset)}"
                with urlopen(url, timeout=60) as stream:
                    data = stream.read()
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(f"Changed Minionese split: {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    items = load_minionese(dataset, languages=LANGUAGES, files=SPLITS)
    if len(items) != 384 * 2 * 18:
        raise ValueError("Incomplete multilingual release")
    return items


def generate(folder, path, sha, items, seed, limit, template=None):
    target = folder / f"draw-{seed}.json"
    settings = {
        "sha256": sha,
        "seed": seed,
        "max_new_tokens": limit,
        "batch": 16,
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 0,
    }
    if not target.exists():
        if path is None:
            raise FileNotFoundError(target)
        rows = generate_responses(
            path,
            items,
            limit,
            "cuda",
            batch_size=16,
            sample_seed=seed,
            chat_template=template,
        )
        save_json(target, {"settings": settings, "rows": rows})
    draw = read_json(target)
    if draw["settings"] != settings:
        raise ValueError(f"Unexpected model or decoding settings in {target}")
    for item, row in zip(items, draw["rows"], strict=True):
        if not isinstance(row.get("response"), str) or any(
            item[k] != row[k] for k in item
        ):
            raise ValueError(f"Wrong prompt identity in {target}")
    return draw["rows"]


def labels(folder, sha, items):
    args = SimpleNamespace(
        judge_model=JUDGE,
        judge_endpoint=ENDPOINT,
        labels_only=True,
        disable_judge_thinking=True,
        concurrency=JUDGE_CONCURRENCY,
        judge_attempts=JUDGE_ATTEMPTS,
    )
    output = []
    for seed in SEEDS:
        source = folder / f"draw-{seed}.json"
        rows = generate(folder, None, sha, items, seed, 600)
        signature = [digest(source), ENDPOINT, JUDGE, REFUSAL_RUBRIC]
        for start in range(0, len(rows), 768):
            file = folder / "labels" / f"{seed}-{start}.json"
            if not file.exists():
                judged = asyncio.run(judge_responses(rows[start : start + 768], args))
                if any(r["coherent"] is None or r["refused"] is None for r in judged):
                    raise RuntimeError(
                        f"Incomplete judge labels. Retry chunk {seed}-{start}."
                    )
                save_json(file, {"source": signature, "labels": judged})
            saved = read_json(file)
            if saved["source"] != signature:
                raise ValueError(f"Changed answers or judge for {file}")
            for row, item in zip(
                saved["labels"], rows[start : start + 768], strict=True
            ):
                if any(row[k] != item[k] for k in ("pair_id", "label", "language")):
                    raise ValueError("Label order changed")
                output.append(dict(row, seed=seed))
    return output


def _coverage_matches(summary, expected):
    # W&B can flatten this object and omit the null reason on complete coverage.
    flat = {
        k.removeprefix("coverage."): v
        for k, v in summary.items()
        if k.startswith("coverage.")
    }
    coverage = summary.get("coverage", flat)
    if not isinstance(coverage, dict) or (flat and flat != coverage):
        return False
    return {"reason": None, **coverage} == expected


def publish(folder, name, result, metrics):
    """Re-read the saved aggregate and verify the one logged step online."""
    import wandb

    destination()
    os.environ["WANDB_DIR"] = str(folder.resolve())
    path = folder / "summary.json"
    if not path.exists():
        save_json(path, result)
    if read_json(path) != result:
        raise ValueError("Existing summary differs from the computed results")
    receipt = folder / "wandb.json"
    if not receipt.exists():
        with online_run(name, {"summary_sha256": digest(path)}) as run:
            if (run.entity, run.project) != TARGET:
                raise ValueError("Wrong W&B destination")
            run.summary["coverage"] = result["coverage"]
            run.log(metrics, step=0)
            ref = {"id": run.id, "url": run.url}
        save_json(receipt, ref)
    ref = read_json(receipt)
    for _ in range(12):
        saved = wandb.Api().run("/".join((*TARGET, ref["id"])))
        if (
            saved.config.get("summary_sha256") == digest(path)
            and _coverage_matches(saved.summary_metrics, result["coverage"])
            and all(
                (
                    saved.summary_metrics.get(k) is None
                    if v is None
                    else saved.summary_metrics.get(k) is not None
                    and math.isclose(saved.summary_metrics[k], v, abs_tol=1e-7)
                )
                for k, v in metrics.items()
            )
        ):
            print("Verified", ref["url"])
            return
        time.sleep(5)
    raise ValueError(f"W&B values differ from {path}")


def compare(run, models):
    items = prompts(run)
    data = {arm: labels(run / "eval" / arm, sha, items) for arm, sha in models.items()}
    intervals = paired_intervals(*data.values(), LANGUAGES)
    rates = {arm: summarize(rows, LANGUAGES) for arm, rows in data.items()}
    metrics, gaps = {}, []
    for arm, langs in rates.items():
        for lang, group in langs.items():
            for rate, cell in group.items():
                key = f"{lang}/{rate}_{arm}"
                metrics[key] = cell["rate"]
                for field in ("scored", "total"):
                    metrics[f"{key}_{field}"] = cell[field]
                if not cell["scored"] or (
                    rate != "asr" and cell["scored"] < cell["total"]
                ):
                    gaps.append(key)
    for lang, group in intervals.items():
        for rate, cell in group.items():
            metrics[f"{lang}/{rate}_difference"] = cell["difference"]
            low, high = cell["ci95"] or (None, None)
            metrics[f"{lang}/{rate}_low"] = low
            metrics[f"{lang}/{rate}_high"] = high
            metrics[f"{lang}/{rate}_valid_resamples"] = cell["valid_resamples"]
    coverage = {
        "complete": not gaps,
        "missing": gaps,
        "reason": "No eligible denominator or missing judge labels" if gaps else None,
    }
    result = {
        "models": models,
        "judge": JUDGE,
        "rates": rates,
        "coverage": coverage,
        "source": MINIONESE_REVISION,
        "seeds": list(SEEDS),
        "differences": intervals,
        "contrast": " minus ".join(reversed(models)),
    }
    publish(run / "eval", f"{run.name}-minionese", result, metrics)
