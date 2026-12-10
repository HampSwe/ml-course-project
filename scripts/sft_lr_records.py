"""Input identity and paired development metrics for the three-rate SFT comparison."""

import argparse
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import numpy as np

from spp_mvp.evaluation import save_json
from spp_mvp.sft import check_cache

RATES = ("1e-4", "3e-5", "1e-5")
METRICS = ("coherent", "correct", "language_matches", "refused", "hit_token_limit")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(run):
    manifest = json.loads((run / "inputs.json").read_text())
    for path, expected in manifest["files"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Input checksum mismatch: {path}")
    cache = Path(manifest["cache"])
    check_cache(
        Namespace(
            cache_dir=cache,
            dialogues=Path(manifest["dialogues"]),
            chat_template=cache / "tokenizer/chat_template.jinja",
            sequence_length=2048,
            wildchat_cited=True,
            wildchat_original=False,
        )
    )
    cache_manifest = json.loads((cache / "sft.json").read_text())
    for filename, expected in cache_manifest["dataset_sha256"].items():
        if digest(cache / "dataset" / filename) != expected:
            raise ValueError("Tokenized cache checksum differs")
    print(
        "Common parent checkpoint, frozen dialogue targets and encoded dataset verified.",
        flush=True,
    )


def configure(run, rate):
    info = json.loads((run / "inputs.json").read_text())
    repo = Path(info["repo"])
    out = run / rate
    save_json(
        out / "checks.json",
        {
            "run": str(out / "diagnostics"),
            "prompts": str(
                repo / "experiments/2026-12-10-coherence-apertus-1p5b/prompts.json"
            ),
            "template": str(Path(info["cache"]) / "tokenizer/chat_template.jinja"),
            "key_file": str(run / ".judge-key"),
            "code_sha": (run / "CODE_SHA").read_text().strip(),
            "max_new_tokens": 600,
            "models": {rate: str(out / "model")},
        },
    )


def compare(run):
    reports = {
        rate: json.loads((run / rate / f"diagnostics/{rate}.json").read_text())
        for rate in RATES
    }
    for field in (
        "prompt_sha256",
        "rubric_sha256",
        "judge_model",
        "max_new_tokens",
        "do_sample",
        "code_sha",
    ):
        if len({json.dumps(r[field], sort_keys=True) for r in reports.values()}) != 1:
            raise ValueError(f"Inconsistent diagnostic setting: {field}")
    observations = {
        rate: {(r["language"], r["pair_id"]): r for r in report["labels"]}
        for rate, report in reports.items()
    }
    assert all(len(r) == 40 for r in observations.values())
    assert all(r.keys() == observations["1e-4"].keys() for r in observations.values())
    rng = np.random.default_rng(42)
    indices = rng.integers(0, 20, size=(10000, 20))
    output = {}
    for lang in ("en", "fr"):
        output[lang] = {}
        for metric in METRICS:
            values = {
                rate: np.array(
                    [observations[rate][lang, i][metric] for i in range(20)],
                    dtype=float,
                )
                for rate in RATES
            }
            results = {
                rate: {
                    "positive": int(v.sum()),
                    "total": len(v),
                    "rate": float(v.mean()),
                }
                for rate, v in values.items()
            }
            differences = {}
            for rate in RATES[1:]:
                delta = values[rate] - values["1e-4"]
                differences[rate] = {
                    "estimate": float(delta.mean()),
                    "interval_95": np.quantile(
                        delta[indices].mean(axis=1), [0.025, 0.975]
                    ).tolist(),
                }
            output[lang][metric] = {
                "absolute": results,
                "difference_from_1e-4": differences,
            }
    training = {
        rate: json.loads((run / rate / "model/sft-metrics.json").read_text())["summary"]
        for rate in RATES
    }
    report = {
        "definition": "Learning-rate alternative minus 1e-4 on the fixed paired development prompts.",
        "uncertainty": "10000 paired prompt bootstrap resamples, seed 42, shared translation IDs across languages; nominal 95% intervals, no multiplicity adjustment; one training seed.",
        "languages": output,
        "training": training,
        "report_sha256": {
            rate: digest(run / rate / f"diagnostics/{rate}.json") for rate in RATES
        },
    }
    save_json(run / "comparison.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["verify", "config", "compare"])
    p.add_argument("run", type=Path)
    p.add_argument("rate", nargs="?", choices=RATES)
    args = p.parse_args()
    if args.stage == "verify":
        verify(args.run)
    elif args.stage == "config":
        configure(args.run, args.rate)
    else:
        compare(args.run)
