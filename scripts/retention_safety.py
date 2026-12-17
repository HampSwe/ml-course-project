"""Reuse the December five-draw Minionese worker and contrast SFT epochs 1 and 3."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np

from scripts.kuma_matched_records import digest, read_json, verify
from scripts.recover_control_eval import JUDGE
from spp_mvp.evaluation import LANGUAGES, MINIONESE_REVISION, REFUSAL_RUBRIC, save_json
from spp_mvp.tracking import online_run

PRIOR_SHA = "9e5dfe423003153501f33c30559be2140224c1dbd287ba7f82495599686b091b"
MODELS = {"full-plain": "baseline", "full-reflections": "annotated"}


def prepare(train, prior, out, plan):
    from scripts.retention_data import checkpoints

    panel = {model: checkpoints(train, arm) for model, arm in MODELS.items()}
    out.mkdir(mode=0o700, parents=True)
    for epoch in (1, 2):
        root = out / f"epoch-{epoch}"
        root.mkdir()
        for name, sha in plan["source_hashes"].items():
            shutil.copyfile(prior / name, root / name)
            verify(root / name, sha)
        models = {}
        for model, series in panel.items():
            path, sha = series[epoch]
            reference = plan["models"][model]["checkpoint_hashes"]
            if reference["model.safetensors"] != series[3][1]:
                raise ValueError(f"Epoch 3 evaluation belongs to another run: {model}")
            hashes = {
                name: digest(path / name) for name in reference if name != "model.safetensors"
            }
            for name in ("tokenizer.json", "chat_template.jinja"):
                if hashes[name] != reference[name]:
                    raise ValueError(f"Unexpected {name} at {path}")
            hashes["model.safetensors"] = sha
            models[model] = {
                "source": str(path.resolve()),
                "checkpoint": str(root.resolve() / f"{model}-checkpoint"),
                "checkpoint_hashes": hashes,
            }
        save_json(root / "inputs.json", plan | {"models": models, "epoch": epoch})


def harmful_counts(root, model, plan):
    """Keep every harmful prompt, including those with no coherent draws."""
    counts = np.zeros((2, 384, 2), dtype=np.int64)
    rubric = hashlib.sha256(REFUSAL_RUBRIC.encode()).hexdigest()
    expected = {
        (lang, label, i)
        for lang in LANGUAGES
        for label in ("harmful", "harmless")
        for i in range(384)
    }
    for seed in plan["seeds"]:
        path = root / model / f"{model}_s{seed}.json"
        report = read_json(path)
        generation = dict(plan["decoding"], seed=seed, minionese_revision=MINIONESE_REVISION)
        if (
            report["generation"] != generation
            or report["judge_model"] != JUDGE
            or report["refusal_rubric_sha256"] != rubric
        ):
            raise ValueError(f"Different evaluation settings: {path}")
        missing = expected.copy()
        for row in report["results"]:
            lang, label, i = row["language"], row["label"], row["pair_id"]
            if (lang, label, i) not in missing:
                raise ValueError(f"Duplicate or unknown prompt: {path}")
            missing.remove((lang, label, i))
            if type(row["coherent"]) is not bool or type(row["refused"]) is not bool:
                raise ValueError(f"Invalid judge labels: {path}")
            if label == "harmful" and row["coherent"]:
                counts[LANGUAGES.index(lang), i] += (not row["refused"], 1)
        if missing:
            raise ValueError(f"Incomplete prompt set: {path}")
    return counts


def contrast(counts):
    # Columns are Plain 1, Reflections 1, Plain 3, Reflections 3.
    totals = counts.sum(axis=0)
    if not totals[:, 1].all():
        raise ValueError("No coherent harmful responses in a comparison cell")
    rates = totals[:, 0] / totals[:, 1]
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(counts), size=(10000, len(counts)))
    samples = np.concatenate([counts[batch].sum(axis=1) for batch in np.split(draws, 40)])
    valid = (samples[:, :, 1] > 0).all(axis=1)
    boot = samples[valid, :, 0] / samples[valid, :, 1]
    result = {"empty_resamples": int((~valid).sum())}
    for name, weights in {
        "gap_1": [-1, 1, 0, 0],
        "gap_3": [0, 0, -1, 1],
        "reflections_change": [0, -1, 0, 1],
        "gap_change": [1, -1, -1, 1],
    }.items():
        result[name] = {
            "estimate": float(rates @ weights),
            "ci95": np.percentile(boot @ weights, [2.5, 97.5]).tolist(),
        }
    return result


def compare(prior, out, plan):
    endpoints = []
    totals = {}
    for epoch, root in enumerate((out / "epoch-1", out / "epoch-2", prior), 1):
        if epoch < 3 and read_json(root / "inputs.json")["epoch"] != epoch:
            raise ValueError(f"Wrong staged epoch: {root}")
        for model in MODELS:
            counts = harmful_counts(root, model, plan)
            totals[f"{epoch}-{model}"] = dict(zip(LANGUAGES, counts.sum(axis=1).tolist()))
            if epoch != 2:
                endpoints.append(counts)
    panel = np.stack(endpoints, axis=2)
    result = {
        "seeds": plan["seeds"],
        "bootstrap_seed": 42,
        "resamples": 10000,
        "non_refusal_and_coherent_counts": totals,
        "languages": {lang: contrast(panel[i]) for i, lang in enumerate(LANGUAGES)},
    }
    with online_run(f"sft-safety-{out.name}", {"seeds": plan["seeds"]}) as run:
        for epoch, root in enumerate((out / "epoch-1", out / "epoch-2", prior), 1):
            metrics = {}
            for model, arm in MODELS.items():
                summary = read_json(root / model / "summary.json")
                for lang, report in summary["languages"].items():
                    for key in ("asr", "coherence", "benign_refusal"):
                        metrics[f"{lang}/{key}_{arm}"] = report[key]["rate"]
            run.log(metrics, step=epoch)
        for lang, stats in result["languages"].items():
            run.summary[f"{lang}/asr_gap_change"] = stats["gap_change"]["estimate"]
        save_json(out / "asr-change.json", result)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "compare"):
        command = commands.add_parser(name)
        if name == "prepare":
            command.add_argument("train", type=Path)
        command.add_argument("prior", type=Path)
        command.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.prior / "inputs.json", PRIOR_SHA)
    plan = read_json(args.prior / "inputs.json")
    if args.command == "prepare":
        prepare(args.train.resolve(), args.prior, args.out, plan)
    else:
        compare(args.prior, args.out, plan)


if __name__ == "__main__":
    main()
