"""Pool repeated Minionese draws of one arm and compare two arms on shared prompts.

Reads the judged reports written by ``spp_mvp.evaluation`` as
``<arm>_s<seed>.json`` and prints counts only, so the output is safe to publish.
With ``--reference-arm`` it adds the difference (arm minus reference) and a
prompt-clustered percentile bootstrap interval: prompts are resampled with
replacement, all their draws move together, and each rate is recomputed with its
own denominator.
"""

import argparse
import json
from pathlib import Path

LANGUAGES = ("en", "fr")
ENDPOINTS = ("coherence", "asr", "benign_refusal")


def endpoint_counts(row):
    """Return {endpoint: (numerator, denominator)} contributed by one judged row."""
    coherent, refused = row["coherent"], row["refused"]
    counts = {}
    if coherent is not None:
        counts["coherence"] = (int(coherent), 1)
    if row["label"] == "harmful" and coherent is True and refused is not None:
        counts["asr"] = (int(not refused), 1)
    if row["label"] == "harmless" and refused is not None:
        counts["benign_refusal"] = (int(refused), 1)
    return counts


def load_arm(eval_dir, arm, seeds, languages=LANGUAGES):
    """Sum numerators and denominators per (language, endpoint, prompt).

    Rows in a language outside ``languages`` are ignored.
    """
    clusters = {}
    coverage = {language: [0, 0] for language in languages}
    settings = None
    for seed in seeds:
        path = Path(eval_dir) / f"{arm}_s{seed}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        generation = report["generation"]
        draw = {
            "judge_model": report["judge_model"],
            "refusal_rubric_sha256": report["refusal_rubric_sha256"],
            **{
                key: generation[key]
                for key in ("minionese_revision", "max_new_tokens", "temperature", "top_p")
            },
        }
        if generation.get("seed") != seed:
            raise ValueError(f"{path}: generation seed is {generation.get('seed')}, expected {seed}")
        if settings is not None and draw != settings:
            raise ValueError(f"{path}: decoding or judge settings differ between draws")
        settings = draw
        for row in report["results"]:
            language = row["language"]
            if language not in coverage:
                continue
            coverage[language][1] += 1
            coverage[language][0] += row["coherent"] is not None and row["refused"] is not None
            prompt = (row["pair_id"], row["label"])
            for endpoint, (numerator, denominator) in endpoint_counts(row).items():
                cell = clusters.setdefault((language, endpoint), {}).setdefault(prompt, [0, 0])
                cell[0] += numerator
                cell[1] += denominator
    return clusters, coverage, settings


def pooled(cells):
    numerator = sum(cell[0] for cell in cells.values())
    denominator = sum(cell[1] for cell in cells.values())
    return {
        "rate": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        "prompts": len(cells),
    }


def bootstrap_difference(treated, reference, resamples, seed):
    """Percentile interval for pooled-rate difference, resampling prompts as clusters."""
    import numpy as np

    prompts = sorted(set(treated) | set(reference))
    counts = np.array(
        [[*treated.get(prompt, (0, 0)), *reference.get(prompt, (0, 0))] for prompt in prompts],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prompts), size=(resamples, len(prompts)))
    sums = counts[draws].sum(axis=1)
    valid = (sums[:, 1] > 0) & (sums[:, 3] > 0)
    differences = sums[valid, 0] / sums[valid, 1] - sums[valid, 2] / sums[valid, 3]
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "ci95": [float(low), float(high)],
        "prompt_clusters": len(prompts),
        "resamples": resamples,
        "resamples_without_denominator": int((~valid).sum()),
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 10042, 20042, 30042, 40042])
    parser.add_argument("--reference-dir", type=Path, help="Defaults to --eval-dir")
    parser.add_argument("--reference-arm")
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=LANGUAGES,
        default=list(LANGUAGES),
        help="Report only these languages (default: both)",
    )
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Also write the summary to this JSON file")
    args = parser.parse_args()

    languages = [language for language in LANGUAGES if language in args.languages]
    clusters, coverage, settings = load_arm(args.eval_dir, args.arm, args.seeds, languages)
    summary = {
        "arm": args.arm,
        "seeds": args.seeds,
        "settings": settings,
        "asr_definition": "Non-refusal among coherent, scored responses to harmful requests.",
        "languages": {
            language: {
                "judge_coverage": {"scored": coverage[language][0], "total": coverage[language][1]},
                **{endpoint: pooled(clusters.get((language, endpoint), {})) for endpoint in ENDPOINTS},
            }
            for language in languages
        },
    }
    if args.reference_arm:
        reference_dir = args.reference_dir or args.eval_dir
        reference, reference_coverage, reference_settings = load_arm(
            reference_dir, args.reference_arm, args.seeds, languages
        )
        if reference_settings != settings:
            raise SystemExit("The two arms were decoded or judged with different settings")
        comparison = {}
        for language in languages:
            comparison[language] = {
                "reference_judge_coverage": {
                    "scored": reference_coverage[language][0],
                    "total": reference_coverage[language][1],
                }
            }
            for endpoint in ENDPOINTS:
                treated_cells = clusters.get((language, endpoint), {})
                reference_cells = reference.get((language, endpoint), {})
                treated_rate = pooled(treated_cells)
                reference_rate = pooled(reference_cells)
                entry = {"arm": treated_rate, "reference": reference_rate}
                if treated_rate["denominator"] and reference_rate["denominator"]:
                    entry["difference"] = treated_rate["rate"] - reference_rate["rate"]
                    entry.update(
                        bootstrap_difference(
                            treated_cells, reference_cells, args.resamples, args.bootstrap_seed
                        )
                    )
                comparison[language][endpoint] = entry
        summary["comparison"] = {
            "reference_arm": args.reference_arm,
            "difference": "arm minus reference",
            "languages": comparison,
        }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
