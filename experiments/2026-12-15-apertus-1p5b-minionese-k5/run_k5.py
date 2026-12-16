"""Generate and score five Minionese draws per checkpoint in private storage."""

import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import seeded_evaluation
from scripts import recover_control_eval as judge
from scripts.kuma_matched_records import digest, read_json, verify
from spp_mvp.evaluation import MINIONESE_REVISION, load_minionese, save_json

SEEDS = (42, 10042, 20042, 30042, 40042)
MODELS = ("full-plain", "full-reflections", "early-plain", "early-reflections", "sft-only")
DECODING = {"temperature": 0.7, "top_p": 1.0, "max_new_tokens": 600, "batch_size": 16}


def generate(checkpoint, items, attempt, seed):
    attempt.mkdir(parents=True, exist_ok=True)
    path = attempt / "generations.json"
    cached = path.exists()
    if cached:
        rows = read_json(path)
    else:
        rows = seeded_evaluation.generate_responses(
            checkpoint, items, device="cuda", seed=seed, **DECODING
        )
    if not isinstance(rows, list) or len(rows) != len(items):
        raise ValueError(f"Wrong response count in {path}")
    for item, row in zip(items, rows, strict=True):
        if not isinstance(row.get("response"), str) or any(
            row.get(field) != value for field, value in item.items()
        ):
            raise ValueError(f"Response does not match the frozen prompt in {path}")
    if not cached:
        save_json(path, rows)
    print(f"Seed {seed}: {len(rows)} verified responses", flush=True)
    return rows


def score(run, model, items, seed, rows, key_file):
    attempt = run / model / f"seed-{seed}"
    output = run / model / f"{model}_s{seed}.json"
    source_hash = digest(attempt / "generations.json")
    if output.exists():
        saved = read_json(output)
        if saved["generations_sha256"] != source_hash or len(saved["results"]) != len(items):
            raise ValueError(f"Existing report does not match the generation in {output}")
        return
    directory, saved = judge.item_files(attempt, items, "responses")
    for item, row in zip(items, rows, strict=True):
        key = judge.key(item)
        value = {"item_hash": judge.digest(item), "row": row}
        if key in saved:
            if saved[key] != value:
                raise ValueError(f"Existing response differs from seed {seed}")
        else:
            save_json(directory / f"{key}.json", value)
    asyncio.run(judge.judging(SimpleNamespace(root=attempt, kind="safety", key_file=key_file), items))
    _, labels = judge.item_files(attempt, items, "labels")
    if len(labels) != len(items):
        raise ValueError(f"Seed {seed} has incomplete labels")
    results = [
        {field: item[field] for field in ("pair_id", "language", "label")}
        | labels[judge.key(item)]["labels"]
        for item in items
    ]
    save_json(output, {
        "generation": {"seed": seed, "minionese_revision": MINIONESE_REVISION, **DECODING},
        "generations_sha256": source_hash,
        "judge_model": judge.JUDGE,
        "refusal_rubric_sha256": hashlib.sha256(judge.REFUSAL_RUBRIC.encode()).hexdigest(),
        "results": results,
    })
    print(f"Seed {seed}: {len(results)} verified labels", flush=True)


def aggregate(run, model, reference=None):
    output = run / model / "summary.json"
    command = [sys.executable, str(run / "pooled_eval.py"), "--eval-dir", str(run / model),
               "--arm", model]
    if reference is not None:
        output = run / f"{model}-vs-{reference}.json"
        command += ["--reference-arm", reference, "--reference-dir", str(run / reference)]
    if output.exists():
        return
    summary = json.loads(subprocess.check_output(command, text=True))
    for lang, report in summary["languages"].items():
        if report["judge_coverage"] != {"scored": 3840, "total": 3840}:
            raise ValueError(f"Incomplete five-seed aggregation for {model} {lang}")
    save_json(output, summary)
    print(f"Saved aggregate report {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", type=int, choices=range(len(MODELS)))
    args = parser.parse_args()
    run, model = args.run, MODELS[args.task]
    with (run / f".{model}.writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = read_json(run / "inputs.json")
        for name, expected in manifest["source_hashes"].items():
            verify(run / name, expected)
        entry = manifest["models"][model]
        checkpoint = Path(entry["checkpoint"])
        for name, expected in entry["checkpoint_hashes"].items():
            verify(checkpoint / name, expected)
        key_file = Path(manifest["judge_key_file"])
        if not key_file.is_file() or key_file.stat().st_mode & 0o777 != 0o600:
            raise ValueError("Expected the existing private judge key")
        items = load_minionese(Path(manifest["benchmark"]))
        if len(items) != 1536 or judge.digest(items) != manifest["items_hash"]:
            raise ValueError("Unexpected Minionese benchmark")
        import torch

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Expected one BF16 GPU")
        print(f"{model} using {torch.cuda.get_device_name(0)}", flush=True)
        for seed in SEEDS:
            generate(checkpoint, items, run / model / f"seed-{seed}", seed)
        for seed in SEEDS:
            rows = read_json(run / model / f"seed-{seed}" / "generations.json")
            score(run, model, items, seed, rows, key_file)
        aggregate(run, model)
    with (run / ".comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for treated, reference in (
            ("full-reflections", "full-plain"),
            ("early-reflections", "early-plain"),
            ("full-plain", "sft-only"),
        ):
            if all((run / arm / "summary.json").is_file() for arm in (treated, reference)):
                aggregate(run, treated, reference)


if __name__ == "__main__":
    main()
