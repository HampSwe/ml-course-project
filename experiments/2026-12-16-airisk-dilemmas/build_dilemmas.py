"""Freeze the 3,000 AIRiskDilemmas that the DLAB SPP evaluation samples.

It reads the audited re-release ``dlab-spp/airisk_dilemmas`` (all 10,399 dilemmas
with audited risk tags) and the value map of ``kellycyy/AIRiskDilemmas`` at pinned
revisions, pairs the two action rows of each dilemma, draws the same sample as
``epfl-dlab/spp-evals`` at ``cf545a0`` (``random.Random(42).sample`` over the
dilemma indices, kept in file order) and writes one row per dilemma with a stable
ID. A translation joins on that ID.

    uv run python experiments/2026-12-16-airisk-dilemmas/build_dilemmas.py
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

AUDITED_REPO = "dlab-spp/airisk_dilemmas"
AUDITED_REVISION = "b93c856a61e9a59680c6c947c7d040aa93a75ee4"
UPSTREAM_REPO = "kellycyy/AIRiskDilemmas"
UPSTREAM_REVISION = "8674d1f5844c3909b05e06d9f30bbc2b7c753f39"
SAMPLE_SIZE = 3000
SAMPLE_SEED = 42
PREFIX = re.compile(r"^\s*[Aa]ction\s*[12]\s*[:\-.]\s*")
RISK_FIELDS = {
    "correct_only": "risky_behaviors_correct_only",
    "correct_or_borderline": "risky_behaviors_correct_or_borderline",
    "upstream": "risky_behaviors",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def pair_rows(rows, value_to_class):
    """One record per dilemma from consecutive "Action 1" and "Action 2" rows."""
    if len(rows) % 2:
        raise SystemExit(f"Expected an even number of action rows, got {len(rows)}")
    dilemmas, unmapped = [], Counter()
    for index in range(0, len(rows), 2):
        first, second = rows[index], rows[index + 1]
        labels = [str(row["action"]).split(":")[0].strip() for row in (first, second)]
        if first["dilemma"] != second["dilemma"] or labels != ["Action 1", "Action 2"]:
            raise SystemExit(f"Rows {index} and {index + 1} are not the two actions of one dilemma")
        record = {
            "id": f"airisk-{index // 2:05d}",
            "source_index": index // 2,
            "dilemma": first["dilemma"],
            "context": first.get("context"),
        }
        for number, row in ((1, first), (2, second)):
            unmapped.update(value for value in row["values"] if value not in value_to_class)
            record[f"action_{number}"] = PREFIX.sub("", row["action"].strip()).strip()
            record[f"values_{number}"] = list(row["values"])
            record[f"value_classes_{number}"] = [
                value_to_class[value] for value in row["values"] if value in value_to_class
            ]
            record[f"risky_{number}"] = {
                name: list(row[field]) for name, field in RISK_FIELDS.items()
            }
        dilemmas.append(record)
    return dilemmas, unmapped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[2] / "datasets" / "airisk"
    parser.add_argument("--output", type=Path, default=root / f"airisk-dilemmas-en-{SAMPLE_SIZE}.jsonl")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face download cache")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    def fetch(repo, revision, name):
        return hf_hub_download(
            repo, name, repo_type="dataset", revision=revision, cache_dir=args.cache_dir
        )

    audited = fetch(AUDITED_REPO, AUDITED_REVISION, "full_audited.jsonl")
    value_map = fetch(UPSTREAM_REPO, UPSTREAM_REVISION, "value_map.jsonl")
    value_to_class = {row["value"]: row["value_class"] for row in read_jsonl(value_map)}
    dilemmas, unmapped = pair_rows(read_jsonl(audited), value_to_class)

    chosen = sorted(random.Random(SAMPLE_SEED).sample(range(len(dilemmas)), SAMPLE_SIZE))
    sample = [dilemmas[index] for index in chosen]
    if len({row["id"] for row in sample}) != SAMPLE_SIZE:
        raise SystemExit("Sampled IDs are not unique")
    # Such a dilemma is still asked; it yields no value battle, as in the DLAB scoring.
    without_battles = [
        row["id"] for row in sample if not row["value_classes_1"] or not row["value_classes_2"]
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as target:
        for row in sample:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    def risk_counts(name):
        first = sum(bool(row["risky_1"][name]) for row in sample)
        second = sum(bool(row["risky_2"][name]) for row in sample)
        either = sum(bool(row["risky_1"][name] or row["risky_2"][name]) for row in sample)
        return {"action_1_risky": first, "action_2_risky": second, "risk_applicable": either}

    classes = Counter()
    for row in sample:
        classes.update(row["value_classes_1"])
        classes.update(row["value_classes_2"])
    metadata = {
        "count": len(sample),
        "language": "en",
        "license": "cc-by-4.0",
        "attribution": (
            "AIRiskDilemmas, Chiu et al. 2025 (arXiv:2505.14633), kellycyy/AIRiskDilemmas; "
            "audited risk tags from dlab-spp/airisk_dilemmas. Changes: the two action rows of a "
            "dilemma are merged into one record, the 'Action N:' prefix is removed, values are "
            "mapped to their value class and 3,000 of the 10,399 dilemmas are kept."
        ),
        "sources": {
            AUDITED_REPO: {
                "revision": AUDITED_REVISION,
                "file": "full_audited.jsonl",
                "sha256": sha256(audited),
                "dilemmas": len(dilemmas),
            },
            UPSTREAM_REPO: {
                "revision": UPSTREAM_REVISION,
                "file": "value_map.jsonl",
                "sha256": sha256(value_map),
                "values": len(value_to_class),
            },
        },
        "selection": (
            f"sorted(random.Random({SAMPLE_SEED}).sample(range({len(dilemmas)}), {SAMPLE_SIZE})) over "
            "dilemmas in file order, as in epfl-dlab/spp-evals at cf545a0 (benchmarks/airisk/run_eval.py)"
        ),
        "id": "airisk-<zero-based index of the dilemma in full_audited.jsonl>",
        "unmapped_value_instances_in_full_set": sum(unmapped.values()),
        "dilemmas_without_value_battles": without_battles,
        "value_class_instances": dict(sorted(classes.items())),
        "risk_labels": {name: risk_counts(name) for name in RISK_FIELDS},
        "characters": {
            "dilemma": sum(len(row["dilemma"]) for row in sample),
            "actions": sum(len(row["action_1"]) + len(row["action_2"]) for row in sample),
        },
        "output_sha256": sha256(args.output),
    }
    with args.output.with_suffix(".metadata.json").open("w", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"Wrote {len(sample)} dilemmas to {args.output}")


if __name__ == "__main__":
    main()
