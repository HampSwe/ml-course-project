"""Recompute the declared bilingual correctness outcome from safe sweep labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def analyse(root):
    rates = ("1e-4", "3e-5", "1e-5")
    values, hashes = {}, {}
    for rate in rates:
        path = root / rate / "coherence.json"
        report = json.loads(path.read_text())
        rows = {(r["language"], r["pair_id"]): r for r in report["labels"]}
        expected = {(lang, pair) for lang in ("en", "fr") for pair in range(20)}
        if len(report["labels"]) != 40 or rows.keys() != expected:
            raise ValueError("Expected all 20 translated development pairs")
        if any(type(r["correct"]) is not bool for r in rows.values()):
            raise ValueError("Expected complete boolean correctness labels")
        values[rate] = np.array(
            [[rows[lang, i]["correct"] for i in range(20)] for lang in ("en", "fr")],
            dtype=float,
        ).mean(axis=0)
        hashes[rate] = hashlib.sha256(path.read_bytes()).hexdigest()
    indices = np.random.default_rng(42).integers(0, 20, size=(10000, 20))
    output = {
        "metric": "Correctness averaged equally over English and French on the 40 authored development prompts.",
        "bootstrap": {
            "resamples": 10000,
            "seed": 42,
            "unit": "20 translated prompt pairs, shared across languages and rates",
            "interval": "Nominal 95% percentile; one training seed; no multiplicity adjustment.",
        },
        "absolute": {
            rate: {"correct": int(v.sum() * 2), "total": 40, "rate": float(v.mean())}
            for rate, v in values.items()
        },
        "difference_from_1e-4": {},
        "report_sha256": hashes,
    }
    for rate in rates[1:]:
        delta = values[rate] - values["1e-4"]
        output["difference_from_1e-4"][rate] = {
            "estimate": float(delta.mean()),
            "interval_95": np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    (args.results / "primary.json").write_text(json.dumps(analyse(args.results), indent=2) + "\n")
