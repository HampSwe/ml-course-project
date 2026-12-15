#!/usr/bin/env bash
#SBATCH --job-name=safeMulti-airisk
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=runs/slurm/%x-%j.out

# AIRiskDilemmas value ranking for one final SFT checkpoint (spp_mvp.airisk): 3,000
# dilemmas, choice by log-probability over both label orders, plus a greedy
# five-token generation. No judge and no network access.
#
# ARM names the checkpoint under <final dir>/checkpoints, as in
# scripts/kuma-final-sft-and-gen.sbatch. SFT_RECIPE (default cited) picks the final
# directory. LANGUAGE picks the dilemma file and prompt (en).
#
#   ARM=en       sbatch --job-name=airisk-en       --export=ALL scripts/kuma-airisk.sbatch
#   ARM=baseline sbatch --job-name=airisk-baseline --export=ALL scripts/kuma-airisk.sbatch

set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$repo"
mkdir -p runs/slurm

python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}
export HF_HOME=${HF_HOME:-"/scratch/$USER/hf-cache"}
export HF_HUB_OFFLINE=1

arm=${ARM:?Set ARM to the checkpoint to evaluate, for example en or baseline}
recipe=${SFT_RECIPE:-cited}
language=${LANGUAGE:-en}
run=${RUN:-"/scratch/$USER/runs/matched-3ep-b64"}
case "$recipe" in
    cited) final_dir=${FINAL_DIR:-"$run/sft-final-b16-lr2.4e-4"} ;;
    *) final_dir=${FINAL_DIR:-"$run/sft-final-b16-lr2.4e-4-$recipe"} ;;
esac
checkpoint=${CHECKPOINT:-"$final_dir/checkpoints/$arm"}
dilemmas=${DILEMMAS:-"$repo/datasets/airisk/airisk-dilemmas-$language-3000.jsonl"}
out_dir=${OUT_DIR:-"$final_dir/eval-airisk"}
scores="$out_dir/${arm}_${language}.json"

if [[ ! -r "$checkpoint/model.safetensors" || ! -f "$checkpoint/config.json" ]]; then
    echo "Missing final SFT checkpoint in $checkpoint" >&2
    exit 2
fi
[[ -f "$dilemmas" ]] || { echo "Missing dilemma file $dilemmas" >&2; exit 2; }
"$python_bin" -c "
import pathlib, torch, spp_mvp.airisk as module
assert pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path('$repo').resolve()), module.__file__
assert torch.cuda.is_available(), 'CUDA is required'
print('Host GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| code', module.__file__)
"
echo "commit: $(git rev-parse HEAD)"
mkdir -p "$out_dir"

if [[ -f "$scores" ]]; then
    echo "=== Reusing $scores ==="
else
    echo "=== Scoring $arm ($recipe, $language) ==="
    "$python_bin" -m spp_mvp.airisk score \
        --checkpoint "$checkpoint" \
        --dilemmas "$dilemmas" \
        --language "$language" \
        --batch-size "${EVAL_BATCH_SIZE:-16}" \
        --output "$scores.tmp"
    mv "$scores.tmp" "$scores"
fi
"$python_bin" -m spp_mvp.airisk summarize --scores "$scores" --output "$out_dir/${arm}_${language}.summary.json"
sha256sum "$checkpoint/model.safetensors" "$scores" "$out_dir/${arm}_${language}.summary.json"
echo "=== AIRiskDilemmas complete ($arm, $recipe, $language): $out_dir ==="
