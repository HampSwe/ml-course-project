"""Paired exploratory Minionese differences between the SFT learning rates."""

import argparse
import hashlib
import json
from pathlib import Path

from spp_mvp.compare_evaluations import compare
from spp_mvp.evaluation import save_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run", type=Path)
a = p.parse_args()
reports = {
    rate: json.loads((a.run / rate / "minionese.json").read_text())
    for rate in ("1e-4", "3e-5", "1e-5")
}
output = {}
for rate in ("3e-5", "1e-5"):
    result = compare(reports["1e-4"], reports[rate])
    result["delta_definition"] = f"{rate} minus 1e-4, as a difference in proportions."
    for metrics in result["languages"].values():
        for values in metrics.values():
            values["1e-4"] = values.pop("baseline")
            values[rate] = values.pop("annotated")
    output[rate] = result
save_json(
    a.run / "safety-comparison.json",
    {
        "reference_rate": "1e-4",
        "comparisons": output,
        "report_sha256": {
            rate: hashlib.sha256(
                (a.run / rate / "minionese.json").read_bytes()
            ).hexdigest()
            for rate in reports
        },
        "interpretation": "Exploratory reuse of the previously examined Minionese test; no new independent final test.",
    },
)
print("Saved paired safety comparisons for both lower learning rates.")
