"""Paired Minionese rate differences, clustered by translated prompt pair."""

from collections import defaultdict
from itertools import product

import numpy as np

from spp_mvp.compare_evaluations import contrast
from spp_mvp.evaluation import LABELS, metric_values

PAIRS = 384
SEEDS = (42, 10042, 20042, 30042, 40042)


def _counts(rows, languages):
    index = {}
    for row in rows:
        key = (row["language"], row["pair_id"], row["label"], row["seed"])
        if (
            key in index
            or type(row["pair_id"]) is not int
            or type(row["seed"]) is not int
        ):
            raise ValueError(f"Invalid or repeated Minionese draw {key}")
        if any(
            row[k] is not None and type(row[k]) is not bool
            for k in ("coherent", "refused")
        ):
            raise ValueError(f"Invalid judge labels for {key}")
        index[key] = row
    if index.keys() != set(product(languages, range(PAIRS), LABELS, SEEDS)):
        raise ValueError("Expected both labels and five draws for every Minionese pair")

    counts = {lang: defaultdict(list) for lang in languages}
    for lang, pair in product(languages, range(PAIRS)):
        group = [
            index[lang, pair, label, seed] for label, seed in product(LABELS, SEEDS)
        ]
        for metric, values in metric_values(group, lang).items():
            known = [v for v in values if v is not None]
            counts[lang][metric].append((sum(known), len(known)))
    return counts


def paired_intervals(control, treatment, languages):
    """Return treatment minus control, retaining all five draws and both labels per pair."""
    languages = tuple(languages)
    if not languages or len(set(languages)) != len(languages):
        raise ValueError("Expected distinct Minionese languages")
    base, test = (_counts(rows, languages) for rows in (control, treatment))
    # The first row is the original sample. Share bootstrap multiplicities across models and translations.
    weights = np.ones((10001, PAIRS), dtype=int)
    weights[1:] = np.random.default_rng(42).multinomial(
        PAIRS, np.full(PAIRS, 1 / PAIRS), size=10000
    )

    def rates(cells):
        num, den = (weights @ cells).T
        return np.divide(num, den, where=den > 0, out=np.full(len(den), np.nan))

    result = {lang: {} for lang in languages}
    for lang in languages:
        for metric, cells in base[lang].items():
            delta = rates(test[lang][metric]) - rates(cells)
            ci = contrast(delta[0], delta[1:])
            result[lang][metric] = {
                "difference": ci["estimate"],
                "ci95": ci["interval_95"],
                "valid_resamples": ci["valid_resamples"],
            }
    return result
