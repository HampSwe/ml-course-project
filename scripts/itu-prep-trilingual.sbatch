#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-prep-tril
#SBATCH --partition=scavenge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x-%j.out

# CPU prep job on ITU HPC3 for Trilingual (EN+FR+TR) Clean-Compact:
#   1. Decompresses uploaded EN+FR clean-compact corpus.jsonl.zst
#   2. Replays FineWeb2-HQ-Plus (tur_Latn, 250k, seed=42, per_group=100) and builds:
#        - $RUN/corpus.jsonl (EN+FR+TR, 0% unannotated unsafe)
#        - $RUN/corpus.metadata.json
#        - $RUN/reflections-trilingual-75k.jsonl (25k EN + 25k FR + 25k TR)
#   3. Builds the full 35k Cited SFT cache (15k EN + 15k FR + 5k TR)

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"

JOB_TMP="/tmp/${USER}-slurm-${SLURM_JOB_ID:-$$}"
mkdir -p runs/slurm "$JOB_TMP/tmp" "$JOB_TMP/uv-cache" "$JOB_TMP/hf-cache"
trap 'rm -rf "$JOB_TMP"' EXIT

if [[ -f "$repo/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$repo/.env"
    set +a
fi

export PATH="$HOME/.local/bin:$PATH"
export TMPDIR="$JOB_TMP/tmp"
export UV_CACHE_DIR="$JOB_TMP/uv-cache"
export HF_HOME="$JOB_TMP/hf-cache"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}

run=${RUN:-"$HOME/runs/matched-trilingual-clean-compact"}
base_dir=${BASE_EN_FR_DIR:-"$run/en-fr-clean"}
env_tar=${ITU_ENV_TAR:-"$HOME/runs/matched-3ep-b64/itu-env.tar"}
chat_template=${CHAT_TEMPLATE:-"$HOME/runs/matched-3ep-b64/apertus-template/chat_template.jinja"}
dialogues=${DIALOGUES:-"$repo/datasets/terra-100k/wildchat/sft-cited-35k-trilingual.json"}
sft_cache=${SFT_CACHE:-"$run/sft-final-b16-lr2.4e-4/cache-35k"}
model=${MODEL_DIR:-swiss-ai/Apertus-v1.1-0.5B}
model_rev=${MODEL_REV:-1b7276176e564fc0cc7d7c3b991a8d653c8b8792}
expected_base_sha=${EXPECTED_BASE_SHA256:-30a49671b7962d63a555acca8e5894e08aa333aaffadab359e900c91a7ed7c17}

if [[ ! -f "$env_tar" ]]; then
    echo "Missing $env_tar" >&2
    exit 2
fi
if [[ ! -f "$chat_template" ]]; then
    echo "Missing $chat_template" >&2
    exit 2
fi
if [[ ! -f "$dialogues" ]]; then
    echo "Missing trilingual SFT manifest: $dialogues" >&2
    exit 2
fi

mkdir -p "$JOB_TMP/env" "$run"
tar -xf "$env_tar" -C "$JOB_TMP/env"
py_bin_dir=$(dirname "$(readlink -f "$JOB_TMP/env/venv/bin/python")")
sed -i "s|^home = .*|home = $py_bin_dir|" "$JOB_TMP/env/venv/pyvenv.cfg"
python_bin="$JOB_TMP/env/venv/bin/python"

# 1. Decompress EN+FR clean-compact corpus to node-local scratch for fast streaming
base_corpus="$base_dir/corpus.jsonl"
base_zst="$base_dir/corpus.jsonl.zst"
base_meta="$base_dir/corpus.metadata.json"
if [[ -f "$base_corpus" ]]; then
    local_base_corpus="$base_corpus"
elif [[ -f "$base_zst" ]]; then
    echo "=== [1/3] Decompressing $base_zst ==="
    local_base_corpus="$JOB_TMP/en_fr_corpus.jsonl"
    "$python_bin" -c "
import pathlib, shutil, zstandard as zstd
src, dst = pathlib.Path('$base_zst'), pathlib.Path('$local_base_corpus')
try:
    with src.open('rb') as fin, dst.open('wb') as fout:
        zstd.ZstdDecompressor().copy_stream(fin, fout)
except Exception:
    raise
" 2>/dev/null || zstd -d -c "$base_zst" > "$local_base_corpus"
else
    echo "Missing base EN+FR corpus in $base_dir" >&2
    exit 2
fi

# 2. Replay Turkish FineWeb2-HQ-Plus (250k) and assemble trilingual clean-compact corpus
if [[ ! -f "$run/corpus.jsonl" || ! -f "$run/corpus.metadata.json" || ! -f "$run/reflections-trilingual-75k.jsonl" ]]; then
    echo "=== [2/3] Building trilingual clean-compact corpus + 75k reflections ==="
    "$python_bin" "$repo/scripts/build_trilingual_clean_compact.py" \
        --base-corpus "$local_base_corpus" \
        --base-metadata "$base_meta" \
        --expected-base-sha256 "$expected_base_sha" \
        --output-dir "$run"
else
    echo "=== [2/3] Reusing existing trilingual corpus at $run/corpus.jsonl ==="
fi

# 3. Prepare and verify 35k trilingual Cited SFT cache (15k EN + 15k FR + 5k TR)
recipe_args=(--wildchat-cited --dialogues "$dialogues"
    --chat-template "$chat_template"
    --sequence-length 2048 --val-per-language 0)
if [[ ! -f "$sft_cache/sft.json" ]]; then
    echo "=== [3/3] Preparing 35k trilingual Cited SFT cache at $sft_cache ==="
    rm -rf "$sft_cache"
    "$python_bin" -m spp_mvp.sft prepare \
        "${recipe_args[@]}" \
        --model "$model" \
        --model-revision "$model_rev" \
        --output-dir "$sft_cache"
fi
"$python_bin" -m spp_mvp.sft check-cache "${recipe_args[@]}" --cache-dir "$sft_cache"

echo "=== Trilingual prep complete: $run ==="
