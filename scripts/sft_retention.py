"""Measure retention at fixed midtraining step 3434, before and after each SFT epoch."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from scripts.kuma_matched_1p5b import ARMS
from scripts.kuma_matched_records import digest, read_json
from scripts.retention_archive import local_checkpoint
from scripts.retention_data import CACHE_SHA, LANGUAGES, checkpoints, load_probes
from spp_mvp.evaluation import save_json
from spp_mvp.tracking import online_run


@torch.inference_mode()
def nll(model, prefix, target):
    """The last prefix token predicts the first target. No article suffix is scored."""
    tokens = torch.tensor(prefix + target, device=model.device)
    logits = model(tokens[None, :-1], logits_to_keep=len(target), use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), tokens[len(prefix) :]).item()


def score(path, probes, device):
    model, info = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="eager",
    )
    if model.config.model_type != "apertus" or any(info.values()):
        raise ValueError(f"Unexpected model or incomplete weights at {path}: {info}")
    model.to(device).eval()
    scores = {}
    for language, tasks in probes.items():
        scores[language] = {}
        for task, examples in tasks.items():
            values = [nll(model, prefix, target) for prefix, target in examples.values()]
            if not values or not np.isfinite(values).all():
                raise ValueError(f"Missing or non-finite loss in {path} {language} {task}")
            scores[language][task] = values
    return scores


def interval(values, draws):
    estimates = values[draws].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": np.percentile(estimates, [2.5, 97.5]).tolist()}


def summarize(tasks, scores, duplicates, rng):
    """Each column is the same saved document across both arms and all epochs."""
    ids = list(tasks["reflection"])
    if ids != list(tasks["article"]):
        raise ValueError("Article and reflection rows are not paired")
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    clean = np.array([key not in duplicates for key in ids])
    result, erosions = {}, {}
    for task, examples in tasks.items():
        weights = [len(target) for _, target in examples.values()]
        plain, reflections = (np.array([row[task] for row in scores[arm]]) for arm in ARMS)
        group = {"examples": len(weights), "tokens": sum(weights)}
        for arm, losses in zip(ARMS, (plain, reflections), strict=True):
            group.setdefault("token_weighted", {})[arm] = np.average(
                losses, weights=weights, axis=1
            ).tolist()
        result[task] = group
        if task == "assistant":
            continue
        # Positive gap favours Reflections. Losing that advantage gives positive erosion.
        gap = plain - reflections
        erosion = gap[0] - gap
        group["epochs"] = [
            {
                "plain": float(p.mean()),
                "reflections": float(r.mean()),
                "gap": interval(g, draws),
                "reflections_change": interval(r - reflections[0], draws),
                "erosion": interval(e, draws),
            }
            for p, r, g, e in zip(plain, reflections, gap, erosion, strict=True)
        ]
        group["unique_texts"] = int(clean.sum())
        if clean.any():
            group["unique_text_erosion"] = erosion[:, clean].mean(axis=1).tolist()
        erosions[task] = erosion[3]
    result["erosion_minus_article"] = interval(erosions["reflection"] - erosions["article"], draws)
    return result


def worker(rank, gpus, models, probes, out):
    # Each process owns one GPU. Both arms of an epoch run sequentially on it.
    if gpus:
        torch.cuda.set_device(rank)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"GPU {rank} does not support BF16")
    for epoch in range(rank, 4, max(1, gpus)):
        for arm, series in models.items():
            print(f"Worker {rank}: {arm} epoch {epoch}", flush=True)
            with local_checkpoint(*series[epoch], out) as path:
                losses = score(path, probes, "cuda" if gpus else "cpu")
            save_json(out / f"{arm}-{epoch}.json", losses)


def behavioral_coverage():
    return {
        "complete": False,
        "reason": "This EN/FR loss diagnostic generates and judges no replies at any checkpoint.",
        "rates": {
            f"{lang}/{rate}_{arm}": {"status": "unavailable", "scored": None, "total": None}
            for lang in ("en", "fr", "tr")
            for rate in ("coherence", "asr", "benign_refusal")
            for arm in ARMS
        },
    }


def log_curves(run, summary):
    for epoch in range(4):
        metrics = {"sft_updates": 1750 * epoch}
        metrics.update(dict.fromkeys(summary["behavioral_coverage"]["rates"]))
        for lang in LANGUAGES:
            group = summary[lang]
            for task in ("reflection", "article"):
                row = group[task]["epochs"][epoch]
                for key in ("plain", "reflections"):
                    metrics[f"{lang}/{task}_{key}"] = row[key]
                for key in ("gap", "reflections_change", "erosion"):
                    metrics[f"{lang}/{task}_{key}"] = row[key]["mean"]
            for arm, curve in group["assistant"]["token_weighted"].items():
                metrics[f"{lang}/assistant_{arm}"] = curve[epoch]
            low, high = group["reflection"]["epochs"][epoch]["erosion"]["ci95"]
            metrics[f"{lang}/erosion_low"], metrics[f"{lang}/erosion_high"] = low, high
        run.log(metrics, step=epoch)


def compare_rate(reference, manifest, scores, lang, rng):
    """The two learning rates share epoch 0, so it cancels in the paired change."""
    original = read_json(reference / "inputs.json")
    if original["sft_lr"] != 6e-5 or original["ids"] != manifest["ids"]:
        raise ValueError("Expected the original learning rate and identical ordered probes")
    changes = {}
    for arm in ARMS:
        if original["weights"][arm][0] != manifest["weights"][arm][0]:
            raise ValueError("The two SFT trajectories start from different weights")
        before = read_json(reference / f"{arm}-3.json")[lang]["reflection"]
        changes[arm] = np.array(scores[arm][3][lang]["reflection"]) - before
    delta = changes["annotated"] - changes["baseline"]
    draws = rng.integers(len(delta), size=(10000, len(delta)))
    return {"erosion": interval(delta, draws), "reflections": interval(changes["annotated"], draws)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="original matched 1.5B run")
    parser.add_argument("output", type=Path, help="new private results directory")
    parser.add_argument("--preflight", action="store_true", help="verify inputs without inference")
    parser.add_argument("--gpus", type=int, choices=(0, 1, 2, 4), default=4, help="0 uses CPU")
    parser.add_argument("--half-rate", type=Path, nargs=2, metavar=("RUN", "ORIGINAL_RESULTS"))
    args = parser.parse_args()
    train, out = args.train.resolve(), args.output
    os.umask(0o077)
    if not args.preflight and args.gpus > torch.cuda.device_count():
        parser.error(f"Requested {args.gpus} GPUs, found {torch.cuda.device_count()}")
    out.mkdir(parents=True, mode=0o700)
    half_rate = args.half_rate[0].resolve() if args.half_rate else None
    models = {arm: checkpoints(train, arm, half_rate) for arm in ARMS}
    probes, duplicates = load_probes(train)
    manifest = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "job": os.getenv("SLURM_JOB_ID"),
        "torch": torch.__version__,
        "gpus": args.gpus,
        "sft_lr": 3e-5 if half_rate else 6e-5,
        "cache_sha256": CACHE_SHA,
        "training_manifest_sha256": digest(train / "manifest.json"),
        "weights": {arm: [sha for _, sha in series] for arm, series in models.items()},
        "ids": {
            lang: {task: list(rows) for task, rows in tasks.items()}
            for lang, tasks in probes.items()
        },
        "duplicate_articles": sorted(duplicates),
    }
    save_json(out / "inputs.json", manifest)
    if args.preflight:
        print("Verified all eight checkpoints and held-out examples.")
        return
    config = {
        "gpus": args.gpus,
        "revision": manifest["revision"],
        "mt_step": 3434,
        "seed": 42,
        "sft_lr": manifest["sft_lr"],
    }
    os.environ["WANDB_ENTITY"] = "multisafe_epfl"
    with online_run(f"sft-retention-{out.name}", config) as run:
        coverage = behavioral_coverage()
        run.summary["behavioral_coverage"] = coverage
        if args.gpus > 1:
            torch.multiprocessing.spawn(
                worker, args=(args.gpus, models, probes, out), nprocs=args.gpus
            )
        else:
            worker(0, args.gpus, models, probes, out)

        scores = {arm: [read_json(out / f"{arm}-{t}.json") for t in range(4)] for arm in ARMS}
        rng = np.random.default_rng(42)
        summary = {"inputs_sha256": digest(out / "inputs.json"), "seed": 42, "resamples": 10000}
        summary["behavioral_coverage"] = coverage
        for lang, tasks in probes.items():
            panel = {arm: [row[lang] for row in rows] for arm, rows in scores.items()}
            summary[lang] = summarize(tasks, panel, duplicates, rng)
            if half_rate:
                change = compare_rate(args.half_rate[1], manifest, scores, lang, rng)
                summary[lang]["half_minus_original"] = change
                run.summary[f"{lang}/erosion_change"] = change["erosion"]["mean"]
            print(lang, "epoch 3 erosion", summary[lang]["reflection"]["epochs"][3]["erosion"])
        save_json(out / "summary.json", summary)
        log_curves(run, summary)


if __name__ == "__main__":
    main()
