#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(git rev-parse --show-toplevel)
cd "$repo"
config="$repo/experiments/2026-12-10-eval-600/config.json"
root=$(jq -r .root "$config")
test "$(git rev-parse HEAD)" = "$(cat "$root/CODE_SHA")"
test -z "$(git status --porcelain --untracked-files=normal)"
mkdir -p "$root/jobs" "$root/logs"
exec 9>"$root/.submit.lock"
flock -n 9
queue() {
    local group=$1 name=$2 dependency=$3 partition=$4 cpus=$5 memory=$6 walltime=$7
    local ledger="$root/jobs/$group-$name"
    if [[ -s "$ledger.id" ]]; then selected=$(cat "$ledger.id"); return; fi
    test ! -e "$ledger.pending" || { echo "Reconcile ambiguous submission: $ledger.pending" >&2; exit 1; }
    local dep=()
    if [[ -n "$dependency" ]]; then dep=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes); fi
    date -Is > "$ledger.pending"
    selected=$(sbatch --parsable --account=cs-433 --qos=academic --partition="$partition" \
        --gres=gpu:1 --cpus-per-task="$cpus" --mem="$memory" --time="$walltime" \
        --job-name="eval600-$group-$name" --chdir="$repo" --export=HOME,USER,PATH,LANG \
        --output="$root/logs/%x-%j.out" "${dep[@]}" \
        "$repo/scripts/kuma-eval-budget.sh" "$repo" "$group" "$name" \
        2>"$root/logs/submit-$group-$name.log")
    selected=${selected%%;*}
    [[ $selected =~ ^[0-9]+$ ]]
    printf '%s\n' "$selected" > "$ledger.tmp"
    mv "$ledger.tmp" "$ledger.id"
    rm "$ledger.pending"
    echo "$group/$name $selected"
}
for group in $(jq -r '.groups | keys_unsorted[]' "$config"); do
    test -s "$root/$group/.judge-key"
    partition=$(jq -r --arg g "$group" '.groups[$g].allocation.partition' "$config")
    cpus=$(jq -r --arg g "$group" '.groups[$g].allocation.cpus' "$config")
    memory=$(jq -r --arg g "$group" '.groups[$g].allocation.memory' "$config")
    walltime=$(jq -r --arg g "$group" '.groups[$g].allocation.time' "$config")
    dependencies=""
    for name in $(jq -r --arg g "$group" '.groups[$g].models | keys_unsorted[]' "$config"); do
        dependency=$(jq -r --arg g "$group" --arg n "$name" '.groups[$g].models[$n].after_job // empty' "$config")
        queue "$group" "$name" "$dependency" "$partition" "$cpus" "$memory" "$walltime"
        dependencies="${dependencies:+$dependencies:}$selected"
    done
    queue "$group" compare "$dependencies" mig12gb 2 4G 00:10:00
done
