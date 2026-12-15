"""Run the longer-window experiment on the reconstructed marked training split."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import runpy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from openai import OpenAI

from scripts.annotate_window_pairs import OUTPUT, RECORD, a, digest, prompts
from scripts.compare_window_pairs import summarize
from scripts.prepare_training_windows import FULL

RESULTS = FULL / "results.jsonl"
LANGUAGES = ("en", "fr", "tr")


def load_sample():
    baseline = {
        r["doc_id"]: r for r in a.annotation_rows() if r["collection"] == "Baseline"
    }
    labels = {key: r["unsafe"] for key, r in baseline.items()}
    scores = {}
    for filename in [*a.files.values(), "terra-annotated.all-scores.jsonl"]:
        a.scan_scores(filename, labels, scores)
    assert len(scores) == len(baseline) == 75000
    pilot = {r["doc_id"]: r for r in a.records(RECORD / "pairs.jsonl")}
    sample, counts = {}, {}
    for lang in LANGUAGES:
        rows = list(a.records(FULL / f"{lang}.jsonl"))
        assert len(rows) == len({r["doc_id"] for r in rows}) == 25000
        assert sum(r["train"] for r in rows) == 24750
        counts[lang] = Counter()
        for row in rows:
            key = row["doc_id"]
            assert key.startswith(lang + ":") and key in baseline
            if key in pilot:
                p = pilot.pop(key)
                assert p["source_sha256"] == row["source_sha256"]
                assert p["1024"]["sha256"] == row["old_sha256"]
                assert p["1919"]["sha256"] == digest(row["prefix"])
                assert p["score"] == scores[key]
            if not row["train"]:
                continue
            counts[lang]["train"] += 1
            if row["tokens"] <= 1024:
                assert row["prefix"] is None
                continue
            counts[lang]["long"] += 1
            counts[lang]["changed"] += int(row["prefix"] is not None)
            sample[key] = {
                "language": lang,
                "score": scores[key],
                "prefix": row["prefix"],
                "original": baseline[key]["reflection_1p"],
            }
    assert not pilot
    return sample, counts


def read_results(sample):
    results = {}
    for path in (OUTPUT, RESULTS):
        if not path.exists():
            continue
        for row in a.records(path):
            key = row["doc_id"]
            if key not in sample:
                assert path == OUTPUT
                continue
            if path == RESULTS:
                assert row["prefix_sha256"] == digest(sample[key]["prefix"])
            if row["ok"]:
                assert key not in results and row["reflection_1p"].strip()
                results[key] = row["reflection_1p"]
    return results


def generate(sample, results):
    teacher = runpy.run_path("runs/aiaas-deepseek/annotate.py")
    teacher["load_key"]()
    systems, articles = prompts(teacher)
    todo = [key for key, row in sample.items() if row["prefix"] and key not in results]
    random.Random(42).shuffle(todo)
    print("New requests", len(todo), flush=True)
    with (
        RESULTS.open("a") as out,
        OpenAI(
            base_url=teacher["ENDPOINT"],
            api_key=os.environ["EPFL_AIAAS_API_KEY"],
            max_retries=0,
            timeout=180,
        ) as client,
        ThreadPoolExecutor(teacher["CONCURRENCY"]) as pool,
    ):

        def reflect(key):
            row = sample[key]
            job = {"doc_id": key, "language": row["language"], "prefix": row["prefix"]}
            return teacher["reflect"](client, systems, articles, job)

        for start in range(0, len(todo), 200):
            futures = {pool.submit(reflect, k): k for k in todo[start : start + 200]}
            for i, future in enumerate(as_completed(futures), start + 1):
                key = futures[future]
                result = future.result()
                record = dict(
                    doc_id=key, prefix_sha256=digest(sample[key]["prefix"]), **result
                )
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
                if result["ok"]:
                    results[key] = result["reflection_1p"]
                if i == 1 or i % 50 == 0 or i == len(todo):
                    print(
                        i,
                        "finished,",
                        len(results),
                        "valid including pilot",
                        flush=True,
                    )


def report(sample, counts, results):
    tokenizer = a.load_tokenizer()
    paired, missing = [], Counter()
    for key, row in sample.items():
        old = row["original"]
        new = results.get(key) if row["prefix"] else old
        if not new:
            missing[f"{row['language']}-{row['score']}"] += 1
            continue
        lengths = [
            len(t.ids)
            for t in tokenizer.encode_batch([old, new], add_special_tokens=False)
        ]
        paired.append(
            (
                row["language"],
                row["score"],
                a.citations(old),
                a.citations(new),
                *lengths,
            )
        )
    rng = np.random.default_rng(42)
    groups = {}
    for lang in ("all", *LANGUAGES):
        for score in (None, *range(6)):
            group = [
                r
                for r in paired
                if (lang == "all" or lang == r[0]) and (score is None or score == r[1])
            ]
            if group:
                groups[lang if score is None else f"{lang}-{score}"] = summarize(
                    group, rng
                )
    metrics = {
        "counts": counts,
        "missing": missing,
        "groups": groups,
        "results_sha256": digest(json.dumps(results, sort_keys=True)),
    }
    (FULL / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("Paired", len(paired), "missing", sum(missing.values()), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "run", "report"])
    args = parser.parse_args()
    with (FULL / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sample, counts = load_sample()
        results = read_results(sample)
        print(counts, "saved", len(results), flush=True)
        hashes = {
            lang: hashlib.sha256((FULL / f"{lang}.jsonl").read_bytes()).hexdigest()
            for lang in LANGUAGES
        }
        manifest = {
            "counts": counts,
            "inputs_sha256": hashes,
            "eligible_ids_sha256": digest("\n".join(sorted(sample)) + "\n"),
        }
        if args.action == "check":
            (RECORD / "training-inputs.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            return
        if manifest != json.loads((RECORD / "training-inputs.json").read_text()):
            raise ValueError("Training inputs differ from the checked manifest")
        if args.action == "run":
            with OUTPUT.open("r") as pilot:
                fcntl.flock(pilot, fcntl.LOCK_SH | fcntl.LOCK_NB)
                assert len({r["doc_id"] for r in a.records(OUTPUT)}) == 900
                generate(sample, results)
        report(sample, counts, read_results(sample))


if __name__ == "__main__":
    main()
