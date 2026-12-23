#!/usr/bin/env bash
# Draw Arabic documents in chunks of 50,000, one seed per chunk, and keep the
# documents that are in no earlier Arabic sample.
#
#     PYTHONPATH=. bash experiments/2026-12-22-unsafe-scoring-tr-ar/draw_arabic.sh 44 45 46
#
# Run from the repository root. A finished chunk is skipped, so the same command
# continues after an interruption. A draw that fails, for example because the
# computer slept and lost its connection, is started again from the beginning.
# The raw draw is removed once it is filtered; its hash stays in both metadata files.
set -euo pipefail
shopt -s nullglob

exp=$(dirname "$0")
python=${PYTHON:-python}
count=${COUNT:-50000}
out=runs/safety

for seed in "$@"; do
    raw=$out/ar-hqplus-s$seed-raw.jsonl
    new=$out/ar-hqplus-s$seed-new.jsonl
    # The metadata file is written last, so it marks a finished chunk.
    if [ -e "${new%.jsonl}.metadata.json" ]; then
        echo "Seed $seed is already drawn: $new"
        continue
    fi
    rm -f "$new"
    attempt=1
    while [ ! -e "$raw" ]; do
        if "$python" -m spp_mvp.safety sample --dataset fineweb2-hq-plus-ar \
            --count "$count" --per-group 100 --seed "$seed" --output "$raw"; then
            break
        fi
        echo "$(date '+%F %T') Seed $seed: draw $attempt failed"
        if [ "$attempt" -ge 30 ]; then
            exit 1
        fi
        attempt=$((attempt + 1))
        sleep 180
        # A failed draw leaves its partial temporary file behind. The scorer keeps
        # temporary files in the same folder for a moment, so only old ones go.
        find "$out" -maxdepth 1 -name 'tmp*' -mmin +2 -delete
    done
    earlier=("$out"/ar-hqplus-s*-new.jsonl)
    "$python" "$exp/select_documents.py" new --input "$raw" \
        --exclude "$out/ar-hqplus-1000.jsonl" "${earlier[@]}" --output "$new"
    rm "$raw"
    echo "$(date '+%F %T') Seed $seed: done"
done
