#!/usr/bin/env bash
# English-only annotation arm with more marked documents. On a Kuma login node:
#
#   1. mark further pool documents of the shared finalized corpus that have a reflection
#      (spp_mvp.extend_corpus; a few minutes of CPU, writes a new corpus under /scratch)
#   2. run scripts/kuma-submit-english-only.sh on that corpus, in its own run directory
#
#   scripts/kuma-submit-english-only-2x.sh                  # prepare, check, submit
#   PREPARE_ONLY=1 scripts/kuma-submit-english-only-2x.sh   # step 1 only
#   DRY_RUN=1 scripts/kuma-submit-english-only-2x.sh        # steps 1 and 2 without submitting
#
# ADD_PER_LABEL (default 12500) documents are added for each language and safety label;
# ADD overrides single cells, for example ADD="en:safe=0 fr:safe=0". Give each
# composition its own TAG: the corpus, run directory and job names carry it.
#
# Mid-training makes MIDTRAIN_EPOCHS (default 1.5) passes over the marked documents.
# With twice the marked documents that is about as many updates as the three passes
# of the 25,000-reflection arm. MIDTRAIN_EPOCHS=3 keeps three passes and doubles the
# updates; give it its own RUN and raise MIDTRAIN_TIME to 30:00:00.
#
# Record: experiments/2026-12-13-english-only-annotations-2x/README.md

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
tag=${TAG:-2x}
base_corpus=${BASE_CORPUS:-/work/cs-433/safemulti/inputs/finalized-corpus}
corpus_dir=${CORPUS_DIR:-"/scratch/$USER/corpora/finalized-$tag"}
add_per_label=${ADD_PER_LABEL:-12500}
midtrain_epochs=${MIDTRAIN_EPOCHS:-1.5}
read -r -a add <<< "${ADD:-}"
reflections_dir=datasets/terra-100k/articles/reflections
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}

[[ -x "$python_bin" ]] || { echo "Missing $python_bin (set PYTHON_BIN or run: uv sync --locked --extra cu128 --python 3.12)" >&2; exit 2; }

echo "=== [1/2] Corpus with more marked documents: $corpus_dir ==="
if [[ -f "$corpus_dir/corpus.metadata.json" ]]; then
    echo "Reusing the existing corpus."
elif [[ -e "$corpus_dir" && -n $(ls -A "$corpus_dir") ]]; then
    echo "$corpus_dir holds an unfinished corpus. Remove it and run this again." >&2
    exit 2
else
    for path in "$base_corpus/corpus.jsonl" "$base_corpus/corpus.metadata.json"; do
        [[ -r "$path" ]] || { echo "Missing $path (set BASE_CORPUS)" >&2; exit 2; }
    done
    add_args=(--add-per-label "$add_per_label")
    if (( ${#add[@]} )); then
        add_args+=(--add "${add[@]}")
    fi
    mkdir -p "$(dirname -- "$corpus_dir")"
    "$python_bin" -m spp_mvp.extend_corpus \
        --corpus-dir "$base_corpus" \
        --reflections "$reflections_dir/aiaas-deepseek-balanced.jsonl" \
        --candidates "$reflections_dir/aiaas-deepseek-extension-pool.jsonl" \
        "${add_args[@]}" \
        --output-dir "$corpus_dir"
fi
"$python_bin" -c "
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
metadata = json.loads((root / 'corpus.metadata.json').read_text(encoding='utf-8'))
extension = metadata['extension']
with (root / 'reflections.jsonl').open('rb') as source:
    if hashlib.file_digest(source, 'sha256').hexdigest() != extension['reflections_sha256']:
        raise SystemExit('reflections.jsonl differs from the corpus manifest')
marked = {language: metadata['annotation_summary'][language]['annotated_docs'] for language in ('en', 'fr')}
print('marked documents:', marked, '| reflections:', extension['reflections'])
print('added:', {name: cell['added'] for name, cell in extension['cells'].items()})
print('corpus sha256:', metadata['corpus_sha256'])
" "$corpus_dir"

if [[ ${PREPARE_ONLY:-0} == 1 ]]; then
    echo "=== PREPARE_ONLY=1, nothing submitted ==="
    exit 0
fi

echo "=== [2/2] Checks and submission ($midtrain_epochs passes over the marked documents) ==="
RUN=${RUN:-"/scratch/$USER/runs/en-only-$tag"} \
CORPUS_DIR="$corpus_dir" REFLECTIONS="$corpus_dir/reflections.jsonl" \
WITH_REFERENCE=0 JOB_SUFFIX="-$tag" PYTHON_BIN="$python_bin" MIDTRAIN_EPOCHS="$midtrain_epochs" MIDTRAIN_TIME=${MIDTRAIN_TIME:-20:00:00} \
    exec bash scripts/kuma-submit-english-only.sh
