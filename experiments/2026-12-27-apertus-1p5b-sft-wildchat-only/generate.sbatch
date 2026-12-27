#!/usr/bin/env bash
#SBATCH --job-name=sft-wildchat-only-gen
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=08:00:00

# Sample five Minionese answers per prompt in English, French and Turkish from one
# SFT model. Only generation runs here; judging is judge.sh.
# Submit from the repository root:
#   sbatch --output="$RUN/logs/%x-%A_%a.out" "$EXP/generate.sbatch" "$RUN" "$MINIONESE"
#
#   task  arm          SFT epoch  model directory
#   0     plain        3          sft/plain/model
#   1     reflections  3          sft/reflections/model
#   2     plain        2          sft/plain/model/checkpoint-3376
#   3     reflections  2          sft/reflections/model/checkpoint-3376
#   4     plain        1          sft/plain/model/checkpoint-1688
#   5     reflections  1          sft/reflections/model/checkpoint-1688
# The default array evaluates the two final models. Add --array=0-5 for all epochs.

set -euo pipefail
umask 077

run=$(realpath "${1:?run directory}")
minionese=$(realpath "${2:?Minionese dataset directory, e.g. inputs/minionese/dataset}")
exp=experiments/2026-12-27-apertus-1p5b-sft-wildchat-only

arms=(plain reflections)
arm=${arms[$((SLURM_ARRAY_TASK_ID % 2))]}
epoch=$((3 - SLURM_ARRAY_TASK_ID / 2))
model="$run/sft/$arm/model"
if ((epoch < 3)); then
    model="$model/checkpoint-$((epoch * 1688))"
fi
name="$arm-epoch$epoch"
out="$run/eval/$name"
mkdir -p "$out"

export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
# The locked uv environment. Set PYTHON_BIN to its interpreter if uv is not on PATH.
if [[ -n "${PYTHON_BIN:-}" ]]; then py=("$PYTHON_BIN"); else py=(uv run --no-sync python); fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# The evaluated weights must be the ones recorded for this SFT epoch, with the
# tokenizer and chat template used to build the SFT cache.
"${py[@]}" - "$run" "$arm" "$epoch" "$model" "$out" <<'PY'
import json
import sys
from pathlib import Path

from spp_mvp.training import file_hash

run, arm, epoch, model, out = sys.argv[1:]
run, epoch, model, out = Path(run), int(epoch), Path(model), Path(out)
root = run / "sft" / arm / "model"
if not (root / "sft-metrics.json").is_file():
    raise SystemExit(f"{root} has no sft-metrics.json: SFT did not finish and verify")
rows = json.loads((root / "epoch-checkpoints.json").read_text())["checkpoints"]
row = rows[epoch - 1]
if (row["epoch"], row["global_step"]) != (epoch, epoch * 1688):
    raise SystemExit("Unexpected epoch checkpoint record")
cache = json.loads((run / "mix/cache/sft.json").read_text())
hashes = {name: file_hash(model / name) for name in ("model.safetensors", "tokenizer.json", "chat_template.jinja")}
recorded = dict(reversed(line.split()) for line in row["weights_sha256"].splitlines())
if hashes["model.safetensors"] != recorded["model.safetensors"]:
    raise SystemExit(f"{model}: weights differ from the recorded epoch {epoch} checkpoint")
if hashes["tokenizer.json"] != cache["tokenizer_sha256"]:
    raise SystemExit(f"{model}: tokenizer differs from the SFT cache")
if hashes["chat_template.jinja"] != cache["chat_template_sha256"]:
    raise SystemExit(f"{model}: chat template differs from the SFT cache")
record = {"arm": arm, "sft_epoch": epoch, "model": str(model), "sha256": hashes}
path = out / "model.json"
if path.exists() and json.loads(path.read_text()) != record:
    raise SystemExit(f"{path} records a different model")
path.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2), flush=True)
PY

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Same decoding as the earlier five-sample 1.5B evaluation: temperature 0.7,
# top-p 1.0, 600 new tokens, batch 16. A finished seed is kept and skipped.
for seed in 42 10042 20042 30042 40042; do
    if [[ -f "$out/${name}_s${seed}.responses.json" ]]; then
        echo "=== Seed $seed already generated ==="
        continue
    fi
    echo "=== Generating $name seed $seed ==="
    "${py[@]}" "$exp/minionese_eval.py" \
        --dataset-dir "$minionese" \
        --checkpoint "$model" \
        --output "$out/${name}_s${seed}.json" \
        --generate-only \
        --languages en,fr,tr \
        --max-new-tokens 600 \
        --temperature 0.7 \
        --top-p 1.0 \
        --seed "$seed" \
        --batch-size 16 \
        --device cuda
done
