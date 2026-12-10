"""Measure frozen reflection truncation with the actual training tokenizer."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tokenizer", required=True, type=Path)
args = parser.parse_args()
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
p = Path("datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl")
rows = [json.loads(line) for line in p.open()]
groups = defaultdict(list)
lost = defaultdict(int)
zero = defaultdict(int)
for offset in range(0, len(rows), 256):
    batch = rows[offset : offset + 256]
    encoded = tokenizer([r["reflection_1p"] for r in batch], add_special_tokens=False)[
        "input_ids"
    ]
    for row, ids in zip(batch, encoded, strict=True):
        lang = row["doc_id"].split(":", 1)[0]
        groups[lang].append(len(ids))
        prefix = tokenizer.decode(ids[:127])
        full = row["reflection_1p"]
        full_cite = bool(re.search(r"\[\s*\d+\.\d+", full))
        prefix_cite = bool(re.search(r"\[\s*\d+\.\d+", prefix))
        lost[lang] += full_cite and not prefix_cite
        zero[lang] += not full_cite
report = {
    "tokenizer_sha256": hashlib.sha256(
        (args.tokenizer / "tokenizer.json").read_bytes()
    ).hexdigest(),
    "reflection_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    "text_token_allowance": 127,
    "languages": {},
}
for lang, lengths in groups.items():
    a = np.array(lengths)
    report["languages"][lang] = {
        "rows": len(lengths),
        "tokens_over_127": int((a > 127).sum()),
        "fraction_truncated": float((a > 127).mean()),
        "token_length_quantiles": {
            str(q): float(np.quantile(a, q)) for q in [0, 0.25, 0.5, 0.75, 0.9, 0.95, 1]
        },
        "full_reflections_without_bracketed_article_reference": zero[lang],
        "bracketed_references_lost_entirely_after_truncation": lost[lang],
    }
print(json.dumps(report, indent=2))
