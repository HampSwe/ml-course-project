"""Difference in harmful ASR between two arms, with a prompt-clustered bootstrap interval.

Reads the judged reports ``<arm>_s<seed>.json`` of both arms and prints counts only.
The pooling and the bootstrap are those of ``pooled_eval.py`` in this folder: prompts
are resampled with replacement, the five answers to a prompt move together, both arms
are read on the same resampled prompts, and each rate is recomputed with its own
denominator. Only the rates named in --endpoints are computed.

Run with this folder on PYTHONPATH:
    python arm_difference.py --eval-dir $RUN/eval --arm reflections-epoch3 \
        --reference-arm plain-epoch3 --languages en fr tr --output OUT.json
"""

import argparse
import json
from pathlib import Path

from pooled_eval import bootstrap_difference, load_arm, pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True, help="Holds one folder per arm")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--reference-arm", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 10042, 20042, 30042, 40042])
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--endpoints", nargs="+", default=["asr"])
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    languages = tuple(args.languages)
    treated, _, settings = load_arm(args.eval_dir / args.arm, args.arm, args.seeds, languages)
    reference, _, reference_settings = load_arm(
        args.eval_dir / args.reference_arm, args.reference_arm, args.seeds, languages
    )
    if settings != reference_settings:
        raise SystemExit("The two arms were decoded or judged with different settings")

    comparison = {}
    for language in languages:
        for endpoint in args.endpoints:
            treated_cells = treated[(language, endpoint)]
            reference_cells = reference[(language, endpoint)]
            arm, base = pooled(treated_cells), pooled(reference_cells)
            comparison.setdefault(language, {})[endpoint] = {
                "arm": arm,
                "reference": base,
                "difference": arm["rate"] - base["rate"],
                "prompts_in_both_arms": len(set(treated_cells) & set(reference_cells)),
                **bootstrap_difference(
                    treated_cells, reference_cells, args.resamples, args.bootstrap_seed
                ),
            }
    summary = {
        "arm": args.arm,
        "reference_arm": args.reference_arm,
        "difference": "arm minus reference",
        "interval": "95% percentile bootstrap over prompts, both arms on the same resampled prompts",
        "seeds": args.seeds,
        "settings": settings,
        "languages": comparison,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
