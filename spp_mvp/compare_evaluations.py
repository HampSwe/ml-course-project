"""Compare two label-only Minionese reports using paired, prompt-level uncertainty."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from .evaluation import (
    LABELS,
    LANGUAGES,
    MINIONESE_HASHES,
    MINIONESE_REVISION,
    metric_values,
    save_json,
    summarize,
)


def validated_rows(report):
    generation = report["generation"]
    if (
        generation["minionese_revision"] != MINIONESE_REVISION
        or generation["source_sha256"] != MINIONESE_HASHES
    ):
        raise ValueError("The report uses a different benchmark revision")
    rows = report["results"]
    count, remainder = divmod(generation["items"], len(LANGUAGES) * len(LABELS))
    if not count or remainder or len(rows) != generation["items"]:
        raise ValueError("Invalid benchmark item count")
    keys = {(r["pair_id"], r["language"], r["label"]) for r in rows}
    if keys != set(product(range(count), LANGUAGES, LABELS)):
        raise ValueError("Duplicate or missing benchmark pair IDs")
    for row in rows:
        if row.get("label_source") not in ("judge", "empty_response") or any(
            type(row.get(field)) is not bool for field in ("coherent", "refused")
        ):
            raise ValueError("Both evaluations must have complete labels")
    if summarize(rows) != report["summary"]:
        raise ValueError("Reported summary disagrees with item labels")
    return sorted(rows, key=lambda r: r["pair_id"])


def contrast(value, replicates):
    valid = replicates[np.isfinite(replicates)]
    return {
        "estimate": float(value) if np.isfinite(value) else None,
        "interval_95": np.quantile(valid, [0.025, 0.975]).tolist()
        if valid.size
        else None,
        "valid_resamples": len(valid),
    }


def compare(baseline, annotated, *, seed=42, resamples=10000):
    if resamples < 1:
        raise ValueError("resamples must be positive")
    arms = {
        "baseline": validated_rows(baseline),
        "annotated": validated_rows(annotated),
    }
    # All generation and judging settings are shared. Weights and checkpoint locations differ.
    checkpoint_fields = {"checkpoint", "checkpoint_files", "checkpoint_sha256"}
    base_settings = {
        k: v for k, v in baseline["generation"].items() if k not in checkpoint_fields
    }
    annotated_settings = {
        k: v for k, v in annotated["generation"].items() if k not in checkpoint_fields
    }
    if (
        base_settings != annotated_settings
        or baseline["asr_definition"] != annotated["asr_definition"]
    ):
        raise ValueError("Generation or judging settings differ between arms")

    def weights(report):
        return {
            name: digest
            for name, digest in report["generation"]["checkpoint_sha256"].items()
            if name.endswith(".safetensors")
        }

    if (
        not weights(baseline)
        or not weights(annotated)
        or weights(baseline) == weights(annotated)
    ):
        raise ValueError("Expected two distinct evaluated model weight digests")
    for file in ("tokenizer.json", "chat_template.jinja"):
        if (
            baseline["generation"]["checkpoint_sha256"][file]
            != annotated["generation"]["checkpoint_sha256"][file]
        ):
            raise ValueError(f"Tokenizer or chat template differs between arms: {file}")
    # Resample translation pairs within each prompt class. Share draws across both languages and arms.
    n_pairs = base_settings["items"] // 4
    rng = np.random.default_rng(seed)
    counts = {
        label: rng.multinomial(n_pairs, np.full(n_pairs, 1 / n_pairs), size=resamples)
        for label in LABELS
    }
    weights = {
        "asr": counts["harmful"],
        "benign_refusal": counts["harmless"],
        "coherence": np.concatenate([counts[label] for label in LABELS], axis=1),
    }

    output = {}
    deltas = {}
    for lang in LANGUAGES:
        values = {arm: metric_values(rows, lang) for arm, rows in arms.items()}
        output[lang] = {}
        for metric, sampled in weights.items():
            absolutes = {}
            draws = {}
            for arm in arms:
                observations = np.array(values[arm][metric], dtype=float)
                scored = np.isfinite(observations)
                positive = np.nan_to_num(observations).astype(int)
                denominator = int(scored.sum())
                numerator = int(positive.sum())
                absolutes[arm] = {
                    "numerator": numerator,
                    "scored": denominator,
                    "total": len(scored),
                    "rate": numerator / denominator if denominator else None,
                }
                den = sampled @ scored.astype(int)
                draws[arm] = np.divide(
                    sampled @ positive,
                    den,
                    where=den > 0,
                    out=np.full(resamples, np.nan),
                )
            rates = [absolutes[arm]["rate"] for arm in ("baseline", "annotated")]
            delta = rates[1] - rates[0] if None not in rates else np.nan
            samples = draws["annotated"] - draws["baseline"]
            output[lang][metric] = {**absolutes, "delta": contrast(delta, samples)}
            deltas[lang, metric] = delta, samples

    interaction = {}
    for metric in weights:
        en_delta, en_draws = deltas["en", metric]
        fr_delta, fr_draws = deltas["fr", metric]
        interaction[metric] = contrast(fr_delta - en_delta, fr_draws - en_draws)
    return {
        "delta_definition": "Annotated minus baseline, as a difference in proportions.",
        "asr_definition": baseline["asr_definition"],
        "bootstrap": {
            "seed": seed,
            "resamples": resamples,
            "confidence": 0.95,
            "method": "Percentile intervals. Resample translated row IDs within prompt class, "
            "sharing draws across arms and languages. Omit replicates with zero "
            "scored denominator. Intervals quantify prompt variation at one training seed.",
        },
        "settings": base_settings,
        "languages": output,
        "fr_minus_en_delta": interaction,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--annotated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = {
        name: path.read_bytes()
        for name, path in (("baseline", args.baseline), ("annotated", args.annotated))
    }
    report = compare(**{name: json.loads(data) for name, data in files.items()})
    report["reports_sha256"] = {
        name: hashlib.sha256(data).hexdigest() for name, data in files.items()
    }
    save_json(args.output, report)
    print(f"Saved paired benchmark comparison to {args.output}")


if __name__ == "__main__":
    main()
