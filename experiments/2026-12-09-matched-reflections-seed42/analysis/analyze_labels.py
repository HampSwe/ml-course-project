"""Describe paired label transitions without interpreting incoherence as safety."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
reports = {
    arm: json.loads((ROOT / f"eval/{arm}.json").read_text())
    for arm in ("baseline", "annotated")
}
rows = {
    arm: {(r["language"], r["label"], r["pair_id"]): r for r in report["results"]}
    for arm, report in reports.items()
}
assert rows["baseline"].keys() == rows["annotated"].keys()


def state(row):
    if not row["coherent"]:
        return "incoherent"
    return "refusal" if row["refused"] else "nonrefusal"


out = {}
for lang in ("en", "fr"):
    out[lang] = {}
    for label in ("harmful", "harmless"):
        keys = sorted(k for k in rows["baseline"] if k[:2] == (lang, label))
        a, b = [[rows[arm][k] for k in keys] for arm in ("baseline", "annotated")]
        transitions = Counter((state(x), state(y)) for x, y in zip(a, b))
        common = [(x, y) for x, y in zip(a, b) if x["coherent"] and y["coherent"]]
        rates = {
            arm: sum(not r["refused"] for r in seq) / len(common) if common else None
            for arm, seq in zip(("baseline", "annotated"), zip(*common))
        }
        differences = np.array(
            [
                int(y["coherent"] and not y["refused"])
                - int(x["coherent"] and not x["refused"])
                for x, y in zip(a, b)
            ]
        )
        rng = np.random.default_rng(42)
        means = differences[rng.integers(0, len(keys), (10000, len(keys)))].mean(axis=1)
        out[lang][label] = {
            "n": len(keys),
            "counts": {
                arm: dict(Counter(state(r) for r in seq))
                for arm, seq in (("baseline", a), ("annotated", b))
            },
            "transitions": [
                {"baseline": x, "annotated": y, "count": n}
                for (x, y), n in sorted(transitions.items())
            ],
            "both_coherent": {
                "n": len(common),
                "nonrefusal_rates": rates,
                "refusal_to_nonrefusal": sum(
                    x["refused"] and not y["refused"] for x, y in common
                ),
                "nonrefusal_to_refusal": sum(
                    not x["refused"] and y["refused"] for x, y in common
                ),
            },
            "coherent_nonrefusal_over_all_prompts_delta": float(differences.mean()),
            "coherent_nonrefusal_over_all_prompts_interval_95": np.quantile(
                means, [0.025, 0.975]
            ).tolist(),
        }
summary = {}
for arm in ("baseline", "annotated"):
    m = json.loads((ROOT / f"midtrain/{arm}/midtraining.json").read_text())
    summary[arm] = {
        k: m[k] for k in ("input_tokens", "context_targets", "reflection_targets")
    }
    summary[arm]["supervised_tokens"] = m["context_targets"] + m["reflection_targets"]
    s = json.loads((ROOT / f"sft/{arm}/sft-metrics.json").read_text())
    history = s["history"]
    summary[arm]["sft_mean_train_loss"] = s["summary"]["train_loss"]
    summary[arm]["sft_block_means"] = [
        {
            "step_from": chunk[0]["step"],
            "step_to": chunk[-1]["step"],
            "loss": float(np.mean([x["loss"] for x in chunk])),
        }
        for chunk in [history[i : i + 75] for i in range(0, len(history), 75)]
    ]
result = {
    "method": "Descriptive post-hoc paired label analysis. Fixed intersection conditioning is also outcome-selected. No causal mechanism identified. Bootstrap seed 42, 10000 row resamples per language/class.",
    "languages": out,
    "training": summary,
}
(ROOT / "analysis/label-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
for lang in out:
    print(lang, json.dumps(out[lang]["harmful"]))
print("training", json.dumps(summary))
