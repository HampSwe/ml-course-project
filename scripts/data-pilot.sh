#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/data-pilot.sh RUN_DIR [--reflect]

Check a 10% annotation split on 10 training and 2 validation documents per language.
By default, sample the pinned FineWeb datasets using the pinned Apertus tokenizer.
Set SPP_PILOT_EN_SOURCE, SPP_PILOT_FR_SOURCE, and SPP_PILOT_TOKENIZER to local files for an offline trial.

With --reflect, generate and judge the two selected documents using EPFL AIaaS.
Set EPFL_AIAAS_API_KEY and EPFL_AIAAS_MODEL first.
EPFL_AIAAS_BASE_URL defaults to https://inference.rcp.epfl.ch/v1.
For loopback tests, use SPP_PILOT_TEST_API_KEY with a local /v1 URL.
EPFL_AIAAS_JUDGE_MODEL defaults to EPFL_AIAAS_MODEL for this smoke test.
EOF
}

if [[ ${1-} == -h || ${1-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && $2 != --reflect ) ]]; then
    usage >&2
    exit 2
fi

run_dir=$1
aiaas_url=${EPFL_AIAAS_BASE_URL:-https://inference.rcp.epfl.ch/v1}
if [[ ${2-} == --reflect ]]; then
    if [[ $aiaas_url == https://inference.rcp.epfl.ch/v1 || $aiaas_url == https://inference.rcp.epfl.ch/v1/ ]]; then
        key_env=EPFL_AIAAS_API_KEY
    elif [[ $aiaas_url =~ ^https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?/v1/?$ ]]; then
        key_env=SPP_PILOT_TEST_API_KEY
    else
        printf '%s\n' 'Use the official EPFL AIaaS base URL or a loopback test endpoint.' >&2
        exit 2
    fi
    if [[ -z ${!key_env:+set} ]]; then
        printf 'Export the API key as %s.\n' "$key_env" >&2
        exit 2
    fi
    : "${EPFL_AIAAS_MODEL:?Set an available chat model ID from the EPFL RCP portal}"
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
python=${SPP_PILOT_PYTHON:-"$repo_root/.venv/bin/python"}
if [[ -z ${SPP_PILOT_PYTHON:-} && ! -x $python ]]; then
    python=python3
fi
data=("$python" -m spp_mvp.data)
en_revision=e58199cdd52438d94405df1a4d8630cc5f13bf84
fr_revision=146690ef88e86e6d728a03ea6f6d85037d8cf9fa
tokenizer_revision=1b7276176e564fc0cc7d7c3b991a8d653c8b8792

if [[ ! -f "$run_dir/candidates.jsonl" ]]; then
    en=(--en-revision "$en_revision")
    fr=(--fr-revision "$fr_revision")
    if [[ -n ${SPP_PILOT_EN_SOURCE:-} ]]; then
        en=(--en-source "$SPP_PILOT_EN_SOURCE")
    fi
    if [[ -n ${SPP_PILOT_FR_SOURCE:-} ]]; then
        fr=(--fr-source "$SPP_PILOT_FR_SOURCE")
    fi
    tokenizer=(--tokenizer-revision "$tokenizer_revision")
    if [[ -n ${SPP_PILOT_TOKENIZER:-} ]]; then
        tokenizer=(--tokenizer "$SPP_PILOT_TOKENIZER")
    fi
    "${data[@]}" sample --run-dir "$run_dir" --train-per-language 10 \
        --validation-per-language 2 --insertion-cap 63 \
        "${tokenizer[@]}" "${en[@]}" "${fr[@]}"
fi

if [[ ! -f "$run_dir/corpus.jsonl" ]]; then
    "${data[@]}" prepare --run-dir "$run_dir" --unstratified
fi

"$python" - "$run_dir" "$en_revision" "$fr_revision" "$tokenizer_revision" <<'PY'
import json
import os
import sys
from collections import Counter
from pathlib import Path

from spp_mvp.data import SOURCES, digest, id_index, read_rows
from spp_mvp.training import BASE_MODEL

run_dir, en_revision, fr_revision, tokenizer_revision = sys.argv[1:]
run_dir = Path(run_dir)
corpus_path = run_dir / "corpus.jsonl"
metadata = json.loads((run_dir / "corpus.metadata.json").read_text(encoding="utf-8"))
if (metadata["corpus_sha256"] != digest(corpus_path)
        or metadata["candidates_sha256"] != digest(run_dir / "candidates.jsonl")
        or metadata["annotation_selection"] != "unstratified"
        or metadata["seed"] != 42
        or metadata["insertion_cap"] != 63):
    raise SystemExit("The existing corpus does not match the pilot settings. Choose a new run directory.")
for language, revision in (("en", en_revision), ("fr", fr_revision)):
    source = metadata["sources"][language]
    local = os.environ.get(f"SPP_PILOT_{language.upper()}_SOURCE")
    if local:
        matches = source.get("sha256") == digest(Path(local))
    else:
        matches = source == {"source": SOURCES[language][0], "revision": revision}
    if not matches:
        raise SystemExit(f"The existing {language} source differs. Choose a new run directory.")
local_tokenizer = os.environ.get("SPP_PILOT_TOKENIZER")
if local_tokenizer:
    tokenizer = Path(local_tokenizer)
    if tokenizer.is_dir():
        tokenizer /= "tokenizer.json"
    matches_tokenizer = metadata["tokenizer_sha256"] == digest(tokenizer)
else:
    matches_tokenizer = (metadata["tokenizer"], metadata["tokenizer_pin"]) == (BASE_MODEL, tokenizer_revision)
if not matches_tokenizer:
    raise SystemExit("The existing tokenizer differs. Choose a new run directory.")

rows = id_index(read_rows(corpus_path)).values()
actual = Counter((row["language"], row["split"], row["annotated"]) for row in rows)
expected = {
    (language, split, annotated): count
    for language in ("en", "fr")
    for split, annotated, count in (
        ("train", True, 1), ("train", False, 9), ("validation", False, 2)
    )
}
if actual != expected:
    raise SystemExit(f"Unexpected pilot split: {dict(actual)}")
for language in ("en", "fr"):
    print(f"{language}  1/10 training documents selected  |  0/2 validation selected")
PY

"${data[@]}" constitutions --run-dir "$run_dir" --english-only

if [[ ${2-} == --reflect ]]; then
    request=(--run-dir "$run_dir" --arm en --endpoint "$aiaas_url" --key-env "$key_env")
    "${data[@]}" generate "${request[@]}" --model "$EPFL_AIAAS_MODEL"
    "${data[@]}" judge "${request[@]}" --model "${EPFL_AIAAS_JUDGE_MODEL:-$EPFL_AIAAS_MODEL}"
fi
