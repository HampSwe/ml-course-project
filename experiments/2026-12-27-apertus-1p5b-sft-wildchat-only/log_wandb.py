"""Log the approved Minionese rates of this experiment to W&B and verify them.

Approved scope (27 December 2026, the same as on 22 December): coherence, harmful ASR and benign refusal in
English, French and Turkish, as rates from 0 to 1, for each evaluated SFT epoch
and arm. Nothing else is logged as a metric. Keys follow AGENTS.md:
``<language>/<rate>_<arm>`` at step = SFT epoch.

Reads ``RUN/eval/<arm>-epoch<N>/summary.json`` (pooled over five draws) and the
per-seed reports next to it. Writes ``RUN/eval/results.json`` with the rates and
their scored and total counts; that file holds no prompts or answers.

    export WANDB_PROJECT=<project inside multisafe_epfl>
    python log_wandb.py RUN --check-destination   # before submitting any job
    python log_wandb.py RUN --dry-run             # build and print results.json only
    python log_wandb.py RUN                       # log, read back and verify
"""

import argparse
import json
import os
import time
from pathlib import Path

ENTITY = "multisafe_epfl"
# The team's existing project inside ENTITY, named by the caller in WANDB_PROJECT.
PROJECT = os.environ.get("WANDB_PROJECT", "").strip()
EXPERIMENT = "2026-12-27-apertus-1p5b-sft-wildchat-only"
ARMS = ("plain", "reflections")
EPOCHS = (1, 2, 3)
LANGUAGES = ("en", "fr", "tr")
RATES = ("coherence", "asr", "benign_refusal")
SEEDS = (42, 10042, 20042, 30042, 40042)
# 384 prompt pairs per language, harmful and harmless, five draws each.
EXPECTED_TOTAL = {"coherence": 3840, "asr": 1920, "benign_refusal": 1920}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_model(directory, name):
    """Return rates with scored and total counts for one evaluated model."""
    summary = read_json(directory / "summary.json")
    if summary["arm"] != name or tuple(summary["seeds"]) != SEEDS:
        raise ValueError(f"{directory}: summary belongs to another evaluation")
    reports = [read_json(directory / f"{name}_s{seed}.json")["summary"] for seed in SEEDS]
    model = read_json(directory / "model.json")
    languages = {}
    for language in LANGUAGES:
        pooled = summary["languages"][language]
        languages[language] = {}
        for rate in RATES:
            scored = sum(report[language][rate]["scored"] for report in reports)
            total = sum(report[language][rate]["total"] for report in reports)
            cell = pooled[rate]
            # The pooled denominator and the evaluator's own scored count must agree.
            if cell["denominator"] != scored or total != EXPECTED_TOTAL[rate]:
                raise ValueError(f"{directory}: {language}/{rate} counts do not match")
            if scored and cell["rate"] != cell["numerator"] / scored:
                raise ValueError(f"{directory}: {language}/{rate} rate is not its count ratio")
            languages[language][rate] = {
                "rate": cell["rate"] if scored else None,
                "numerator": cell["numerator"],
                "scored": scored,
                "total": total,
            }
    return {
        "weights_sha256": model["sha256"]["model.safetensors"],
        "settings": summary["settings"],
        "languages": languages,
    }


def collect(run):
    """Gather every evaluated epoch. Both arms must be present for an epoch."""
    epochs = {}
    for epoch in EPOCHS:
        present = [arm for arm in ARMS if (run / "eval" / f"{arm}-epoch{epoch}/summary.json").is_file()]
        if not present:
            continue
        if len(present) != len(ARMS):
            raise SystemExit(f"SFT epoch {epoch}: only {present} is judged and pooled")
        epochs[epoch] = {
            arm: load_model(run / "eval" / f"{arm}-epoch{epoch}", f"{arm}-epoch{epoch}") for arm in ARMS
        }
    if not epochs:
        raise SystemExit(f"No pooled evaluation under {run / 'eval'}")
    settings = {json.dumps(model["settings"], sort_keys=True) for arms in epochs.values() for model in arms.values()}
    if len(settings) != 1:
        raise SystemExit("Models were decoded or judged with different settings")
    return epochs


def metrics_by_step(epochs):
    """Return ({step: {key: rate}}, incomplete) with keys from AGENTS.md."""
    steps, incomplete = {}, []
    for epoch, arms in sorted(epochs.items()):
        steps[epoch] = {}
        for arm, model in arms.items():
            for language, rates in model["languages"].items():
                for rate, cell in rates.items():
                    key = f"{language}/{rate}_{arm}"
                    if cell["rate"] is None:
                        # Never replaced by zero or by another language's value.
                        incomplete.append(f"epoch {epoch} {key}: no scored answers")
                        continue
                    steps[epoch][key] = cell["rate"]
                    # Harmful ASR is defined on coherent answers, so only judge
                    # failures count as missing coverage there.
                    if rate != "asr" and cell["scored"] != cell["total"]:
                        incomplete.append(
                            f"epoch {epoch} {key}: {cell['scored']} of {cell['total']} scored"
                        )
    return steps, incomplete


def check_destination():
    import wandb

    if not PROJECT:
        raise SystemExit(f"Set WANDB_PROJECT to the project name inside {ENTITY}")
    api = wandb.Api()
    if ENTITY not in api.viewer.teams:
        raise SystemExit(f"This W&B login is not a member of {ENTITY}")
    if PROJECT in {project.name for project in api.projects(entity=ENTITY)}:
        print(f"W&B destination {ENTITY}/{PROJECT} is reachable")
    else:
        print(f"This login is a member of {ENTITY}. {PROJECT} does not exist yet: the first run creates it")


def log(steps, incomplete, epochs):
    import wandb

    from spp_mvp.tracking import online_run

    # Only the approved rates go to this run: no system statistics from the login node.
    os.environ.update(
        WANDB_ENTITY=ENTITY,
        WANDB_PROJECT=PROJECT,
        WANDB_RUN_GROUP=EXPERIMENT,
        WANDB_X_DISABLE_STATS="true",
    )
    first = next(iter(epochs[max(epochs)].values()))
    config = {
        "experiment": EXPERIMENT,
        "stage": "minionese-evaluation",
        "sft_epochs_evaluated": sorted(epochs),
        "seeds": list(SEEDS),
        "coverage_complete": not incomplete,
        **first["settings"],
        "weights_sha256": {
            f"{arm}-epoch{epoch}": model["weights_sha256"]
            for epoch, arms in epochs.items()
            for arm, model in arms.items()
        },
    }
    name = f"{EXPERIMENT}-eval-epochs-" + "-".join(str(epoch) for epoch in sorted(epochs))
    run = online_run(name, config)
    try:
        if (run.entity, run.project) != (ENTITY, PROJECT):
            raise SystemExit(f"Refusing to log to {run.entity}/{run.project}")
        if incomplete:
            run.tags = (*run.tags, "coverage-incomplete")
            run.notes = "Coverage incomplete: " + "; ".join(incomplete)
        for step, metrics in steps.items():
            run.log(metrics, step=step)
        path, url = run.path, run.url
    finally:
        run.finish()

    # Read the values back from the server and compare with what was saved locally.
    for attempt in range(6):
        history = {row["_step"]: row for row in wandb.Api().run(path).scan_history()}
        if set(steps) <= set(history):
            break
        time.sleep(10)
    for step, metrics in steps.items():
        for key, value in metrics.items():
            logged = history.get(step, {}).get(key)
            if logged is None or abs(logged - value) > 1e-12:
                raise SystemExit(f"W&B holds {logged} for {key} at step {step}, expected {value}")
    extra = {key for row in history.values() for key in row if not key.startswith("_")} - {
        key for metrics in steps.values() for key in metrics
    }
    if extra:
        raise SystemExit(f"W&B run holds keys outside the approved scope: {sorted(extra)}")
    return {"path": path, "url": url, "verified_against_results_json": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check-destination", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.check_destination:
        check_destination()
        return
    run = args.run.resolve()
    epochs = collect(run)
    steps, incomplete = metrics_by_step(epochs)
    results = {
        "experiment": EXPERIMENT,
        "rates": "0 to 1; scored is the denominator, total the answers eligible for the rate",
        "coverage_complete": not incomplete,
        "coverage_notes": incomplete,
        "sft_epochs": {str(epoch): arms for epoch, arms in sorted(epochs.items())},
    }
    if not args.dry_run:
        check_destination()
        results["wandb"] = log(steps, incomplete, epochs)
    text = json.dumps(results, indent=2)
    print(text)
    if not args.dry_run:
        (run / "eval" / "results.json").write_text(text + "\n", encoding="utf-8")
        print(f"Verified W&B run: {results['wandb']['url']}")


if __name__ == "__main__":
    main()
