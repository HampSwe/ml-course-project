#!/usr/bin/env bash
# Draw Arabic documents in chunks of 210,000, one seed per chunk, and keep the
# documents that are in no earlier Arabic sample.
#
#     PYTHONPATH=. bash experiments/2026-12-22-unsafe-scoring-tr-ar/draw_arabic.sh 43 44 45
#
# Run from the repository root. A finished chunk is skipped, so the same command
# continues after an interruption. The raw draw is removed once it is filtered;
# its hash stays in both metadata files.
set -euo pipefail
shopt -s nullglob

exp=$(dirname "$0")
python=${PYTHON:-python}
out=runs/safety

for seed in "$@"; do
    raw=$out/ar-hqplus-s$seed-210k.jsonl
    new=$out/ar-hqplus-s$seed-new.jsonl
    # The metadata file is written last, so it marks a finished chunk.
    if [ -e "${new%.jsonl}.metadata.json" ]; then
        echo "Seed $seed is already drawn: $new"
        continue
    fi
    rm -f "$new"
    if [ ! -e "$raw" ]; then
        "$python" -m spp_mvp.safety sample --dataset fineweb2-hq-plus-ar \
            --count 210000 --per-group 100 --seed "$seed" --output "$raw"
    fi
    earlier=("$out"/ar-hqplus-s*-new.jsonl)
    "$python" "$exp/select_documents.py" new --input "$raw" \
        --exclude "$out/ar-hqplus-1000.jsonl" "${earlier[@]}" --output "$new"
    rm "$raw"
done
