#!/usr/bin/env bash
# Prepare a private, standalone Plain run on Kuma. No Slurm calls without --submit.
set -euo pipefail
umask 077
fail() { echo "$*" >&2; exit 1; }
usage() {
    echo "Usage: launch-plain.sh [--run-dir /scratch/$user/name] [--inputs DIR] [--dry-run|--submit]"
}
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
root=$(realpath "$here/../..")
user=$(id -un)
RUN="/scratch/$user/mixed-spp-20261231-$user"
inputs=/scratch/dejean/plain-spp-1p5b-v1/inputs
mode=
while (( $# )); do
    case "$1" in
        --run-dir) RUN=${2:?Missing --run-dir value}; shift 2 ;;
        --inputs) inputs=${2:?Missing --inputs value}; shift 2 ;;
        --submit|--dry-run)
            [[ -z "$mode" ]] || fail "Choose just one of --submit and --dry-run"
            mode=$1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
mode=${mode:---dry-run}
[[ "${RUN%/*}" == "/scratch/$user" && "${RUN##*/}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] ||
    fail "Choose a new run directory directly under /scratch/$user"
[[ -r "$inputs/mt-cache-v3/corpus.metadata.json" ]] ||
    fail "Cannot read $inputs. Ask the bundle owner for read access for $user."
inputs=$(realpath "$inputs")
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || fail 'Install uv first'
if [[ "$mode" == --submit ]]; then command -v sbatch >/dev/null || fail 'Run on Kuma'; fi
echo "Checking the Plain code and input manifest"
(cd "$root" && sha256sum --quiet -c "$here/revision.sha256")
mkdir -p "$RUN"
[[ ! -L "$RUN" && -O "$RUN" && "$(stat -c %a "$RUN")" == 700 ]] ||
    fail "Expected a private directory owned by $user at $RUN"
exec 9<"$RUN"
flock -n 9 || fail "Another process is preparing $RUN"
[[ ! -e "$RUN/mt/jobs-plain-4gpu-v1.tsv" && ! -e "$RUN/mt/plain-4gpu-v1" ]] ||
    fail "Plain was already started. Inspect $RUN/mt before attempting recovery."
if [[ ! -e "$RUN/.plain-revision" ]]; then
    [[ -z "$(find "$RUN" -mindepth 1 -print -quit)" ]] || fail "Refusing to overwrite $RUN"
    cp "$here/revision.sha256" "$RUN/.plain-revision"
fi
cmp "$here/revision.sha256" "$RUN/.plain-revision" ||
    fail 'Different code was staged here. Choose a fresh --run-dir.'
EXP="$RUN/mt-code-v5"
CODE="$EXP/repo"
export RUN EXP CODE
cd "$RUN"
while read -r _ path; do
    case "$path" in
        experiments/2026-12-31-mixed-spp-1p5b/*) dest="$EXP/${path#experiments/*/}" ;;
        spp_mvp/*|pyproject.toml|uv.lock) dest="$CODE/$path" ;;
        *) fail "Unexpected revision path: $path" ;;
    esac
    install -Dm600 "$root/$path" "$dest"
done < "$here/revision.sha256"

unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_NO_SYNC UV_OFFLINE
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export UV_CACHE_DIR="${UV_CACHE_DIR:-$RUN/uv-cache}" UV_PYTHON=3.13
export PYTHONPATH="$EXP:$CODE" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_CACHE="$RUN/hf/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_ENTITY=multisafe_epfl WANDB_PROJECT=mixed-spp-1p5b WANDB_MODE=online
# Use the submitter's credentials. Check both destinations before requesting GPUs.
uv run --locked --script "$EXP/recovery_hub.py" check
echo "Preparing the locked CUDA environment in $CODE (first run can take several minutes)"
uv sync --project "$CODE" --locked --extra cu128 --no-progress --quiet
uv run --project "$CODE" --offline --no-sync python -B - <<'PY'
import os
import wandb

entity = os.environ["WANDB_ENTITY"]
api = wandb.Api(timeout=30)
if entity not in {getattr(team, "name", team) for team in api.viewer.teams}:
    raise SystemExit(f"Log in with a W&B account on the {entity} team")
project = os.environ["WANDB_PROJECT"]
if not any(p.name == project for p in api.projects(entity=entity)):
    raise SystemExit(f"Cannot access {entity}/{project}")
print(f"Verified W&B membership and project {entity}/{project}")
PY

echo "Copying and verifying the pinned Apertus files and packed cache in $RUN"
base="$HF_HUB_CACHE/models--swiss-ai--Apertus-v1.1-1.5B/snapshots/dbe8919b2f0389888bada6b3a19e81e0ef4286c1"
mkdir -p "$base" "$RUN/mt-cache-v3"
while read -r digest path; do
    case "$path" in
        base/*) dest="$base/${path#base/}" ;;
        mt-cache-v3/*) dest="$RUN/$path" ;;
        *) fail "Unexpected input path: $path" ;;
    esac
    if [[ ! -f "$dest" ]]; then
        cp --reflink=auto "$inputs/$path" "$dest.part"
        mv "$dest.part" "$dest"
    fi
    printf '%s  %s\n' "$digest" "$dest" | sha256sum --quiet -c -
done < "$EXP/plain-inputs.sha256"
uv run --project "$CODE" --offline --no-sync python -B - <<'PY'
import os
from pathlib import Path

from midtrain import verify_inputs
from validation_callback import MixedValidation  # noqa: F401

flags = verify_inputs(Path(os.environ["RUN"]) / "mt-cache-v3")
if flags[flags.index("--gradient-accumulation-steps") + 1] != "40":
    raise SystemExit("Unexpected gradient accumulation")
print("Verified Plain inputs and 4-GPU schedule")
PY
bash "$EXP/submit.sh" "$mode" plain
