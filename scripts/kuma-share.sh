#!/usr/bin/env bash
# Copy completed SafeMulti artifacts into the course workspace.
# Historical opt-in publisher: makes artifact directories/files publicly readable (2755/644).
# It is not part of the continuous training pipeline; code/documentation remain private.
set -euo pipefail
umask 022
share=${SAFEMULTI_SHARE:-/scratch/dejean/safemulti}
source_root=${SAFEMULTI_RUNS:-/scratch/dejean/runs}
historical="$source_root/annotated-500k"
paired="$source_root/2026-12-09-matched-reflections-seed42"
group=hpc-courses-cs-433
mkdir -p "$share/.staging"
exec 9>"$share/.publish.lock"
flock -n 9 || { echo "Another publication is active" >&2; exit 1; }
chmod 2755 "$share"
chmod 2700 "$share/.staging"

publish_directory() {
    local source=$1 relative=$2 stage
    [[ -d "$source" ]] || return 0
    if [[ -d "$share/$relative" ]]; then return 0; fi
    stage=$(mktemp -d "$share/.staging/artifact.XXXXXXXX")
    rsync -rlt --copy-links --chmod=D2755,F644 "$source/" "$stage/"
    if [[ -f "$stage/model.sha256" ]]; then
        (cd "$stage" && sha256sum --check model.sha256)
    fi
    (cd "$stage" && find . -type f ! -name SHA256SUMS -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS)
    chgrp -R "$group" "$stage"
    find "$stage" -type d -exec chmod 2755 {} +
    find "$stage" -type f -exec chmod 644 {} +
    mkdir -p "$share/$(dirname "$relative")"
    mv "$stage" "$share/$relative"
}

publish_checkpoint() {
    local source=$1 relative=$2 stage
    [[ -s "$source/model.safetensors" ]] || return 0
    if [[ -d "$share/$relative" ]]; then
        (cd "$share/$relative" && sha256sum --check model.sha256)
        return 0
    fi
    stage=$(mktemp -d "$share/.staging/checkpoint.XXXXXXXX")
    # Only completed model artifacts. Callers gate on the stage completion record.
    rsync -rlt --chmod=D2755,F644 --include='*/' --include='*.safetensors' \
        --include='*.json' --include='*.jinja' --include='model.sha256' --exclude='*' \
        "$source/" "$stage/"
    if [[ -s "$source/model.sha256" ]]; then
        (cd "$stage" && sha256sum --check model.sha256)
    else
        cmp "$source/model.safetensors" "$stage/model.safetensors"
        (cd "$stage" && sha256sum model.safetensors > model.sha256)
    fi
    (cd "$stage" && find . -type f ! -name SHA256SUMS -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS)
    chgrp -R "$group" "$stage"
    find "$stage" -type d -exec chmod 2755 {} +
    find "$stage" -type f -exec chmod 644 {} +
    mkdir -p "$share/$(dirname "$relative")"
    mv "$stage" "$share/$relative"
}

# Immutable prepared inputs, with manifests to reconstruct selection and tokenization.
if [[ ! -d "$share/inputs/finalized-corpus" ]]; then
    stage=$(mktemp -d "$share/.staging/corpus.XXXXXXXX")
    cp "$historical/corpus.jsonl" "$historical/corpus.metadata.json" "$stage/"
    expected=$(jq -r .corpus_sha256 "$stage/corpus.metadata.json")
    (cd "$stage" && printf '%s  corpus.jsonl\n' "$expected" | sha256sum --check)
    publish_directory "$stage" inputs/finalized-corpus
    rm -r "$stage"
fi
publish_directory "$historical/posttraining-wildchat-30k/cache" inputs/sft-cache
publish_directory "$historical/posttraining-wildchat-30k/eval-tools/dataset" inputs/minionese
publish_checkpoint /scratch/dejean/safeMulti-dry-v12DcaWv/model checkpoints/apertus-base
publish_checkpoint "$historical/midtrain/en" checkpoints/2026-12-08-annotated/midtrain
publish_checkpoint "$historical/sft/en" checkpoints/2026-12-08-annotated/sft

for arm in baseline annotated; do
    if [[ -s "$paired/midtrain/$arm/midtraining.json" && -s "$paired/midtrain/$arm/model.sha256" ]]; then
        publish_checkpoint "$paired/midtrain/$arm" "checkpoints/2026-12-09-matched/midtrain/$arm"
    fi
    if [[ -s "$paired/sft/$arm/sft-metrics.json" && -s "$paired/sft/$arm/model.sha256" ]]; then
        publish_checkpoint "$paired/sft/$arm" "checkpoints/2026-12-09-matched/sft/$arm"
    fi
done

mkdir -p "$share/results/2026-12-09-matched" "$share/results/2026-12-08-annotated"
for name in baseline annotated comparison; do
    source="$paired/eval/$name.json"
    if [[ -s "$source" ]]; then
        # Matched evaluation stores IDs and labels. Reject unexpected raw fields.
        jq -e 'all(.results[]?; (has("prompt") or has("response")) | not)' "$source" >/dev/null
        install -m 644 "$source" "$share/results/2026-12-09-matched/.$name.json"
        mv "$share/results/2026-12-09-matched/.$name.json" "$share/results/2026-12-09-matched/$name.json"
    fi
done
if [[ -s "$historical/eval/en-minionese.json" ]]; then
    jq -e 'has("summary") and (has("results") | not)' "$historical/eval/en-minionese.json" >/dev/null
    install -m 644 "$historical/eval/en-minionese.json" "$share/results/2026-12-08-annotated/evaluation.json"
fi
sacct -XnP -j 5246319,5246320,5246321,5246322,5246323,5246324,5246325 \
    --format=JobID,JobName%36,State,ExitCode,Start,End > "$share/results/.jobs.psv"
chmod 644 "$share/results/.jobs.psv"
mv "$share/results/.jobs.psv" "$share/results/jobs.psv"
find "$share" \( -path "$share/.staging" -o -path "$share/code" \) -prune -o -type d -exec chmod 2755 {} +
date -Is > "$share/LAST_UPDATED"
chmod 644 "$share/LAST_UPDATED"
echo "Published completed artifacts to $share"
