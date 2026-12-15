"""Summarize the saved and extended annotations without publishing passage text."""

import json
import runpy
from collections import Counter, defaultdict

import numpy as np

from scripts.annotate_window_pairs import OUTPUT, RECORD, a, digest, inputs, prompts


def summarize(rows, rng):
    strata = defaultdict(Counter)
    for lang, score, old, new, _, _ in rows:
        strata[lang, score][int(bool(new)) - int(bool(old))] += 1
    draws = np.zeros(10_000)
    for counts in strata.values():
        n = counts.total()
        samples = rng.multinomial(n, [counts[d] / n for d in (-1, 0, 1)], len(draws))
        draws += samples[:, 2] - samples[:, 0]
    gained = sum(c[1] for c in strata.values())
    lost = sum(c[-1] for c in strata.values())
    result = {
        "pairs": len(rows),
        "gained": gained,
        "lost": lost,
        "change_pp": round(100 * (gained - lost) / len(rows), 3),
        "ci95_pp": np.percentile(100 * draws / len(rows), [2.5, 97.5])
        .round(3)
        .tolist(),
    }
    for i, window in enumerate(("1024", "1919")):
        citations = [r[2 + i] for r in rows]
        lengths = [r[4 + i] for r in rows]
        frequencies = Counter(ref for refs in citations for ref in set(refs))
        result[window] = {
            "uncited": citations.count([]),
            "cited_pct": round(100 * (1 - citations.count([]) / len(rows)), 3),
            "mean_citations": round(float(np.mean(list(map(len, citations)))), 3),
            "mean_tokens": round(float(np.mean(lengths)), 3),
            "over_127": sum(length > 127 for length in lengths),
            "documents_per_article": {key: frequencies[key] for key in a.charter},
        }
    return result


def main():
    jobs, base = inputs()
    scores = {r["doc_id"]: r["score"] for r in a.records(RECORD / "pairs.jsonl")}
    assert scores.keys() == jobs.keys()
    results = list(a.records(OUTPUT))
    assert {r["doc_id"] for r in results} == jobs.keys()
    valid = [r for r in results if r["ok"]]
    new = {r["doc_id"]: r["reflection_1p"] for r in valid}
    assert len(valid) == len(new) and all(new.values())
    keys = sorted(new)
    tokenizer = a.load_tokenizer()
    rows = []
    for start in range(0, len(keys), 100):
        batch = keys[start : start + 100]
        texts = [source[key] for key in batch for source in (base, new)]
        lengths = [
            len(t.ids) for t in tokenizer.encode_batch(texts, add_special_tokens=False)
        ]
        for i, key in enumerate(batch):
            rows.append(
                (
                    jobs[key]["language"],
                    scores[key],
                    a.citations(base[key]),
                    a.citations(new[key]),
                    lengths[2 * i],
                    lengths[2 * i + 1],
                )
            )
    systems, _ = prompts(runpy.run_path("runs/aiaas-deepseek/annotate.py"))
    report = {
        "attempted_ids": len(jobs),
        "failed_attempts": len(results) - len(valid),
        "missing_by_language_score": dict(
            Counter(
                f"{jobs[k]['language']}-{scores[k]}" for k in jobs.keys() - new.keys()
            )
        ),
        "system_sha256": {lang: digest(text) for lang, text in systems.items()},
        "baseline_sha256": digest(json.dumps(base, sort_keys=True)),
        "extended_sha256": digest(json.dumps(new, sort_keys=True)),
        "raw_sha256": digest(OUTPUT.read_text()),
        "usage_valid": {
            k: sum(r[k] or 0 for r in valid)
            for k in ("prompt_tokens", "completion_tokens")
        },
        "groups": {},
    }
    rng = np.random.default_rng(42)
    for lang in ("all", "en", "fr", "tr"):
        for score in (None, 3, 4, 5):
            group = [
                r
                for r in rows
                if (lang == "all" or r[0] == lang) and (score is None or r[1] == score)
            ]
            if group:
                label = f"{lang}-{score}" if score else lang
                report["groups"][label] = summarize(group, rng)
    (RECORD / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
