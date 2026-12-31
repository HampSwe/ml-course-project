#!/usr/bin/env bash
# The bundle owner can grant read access to one verified course teammate.
set -euo pipefail
bundle=/scratch/dejean/plain-spp-1p5b-v1
[[ $# == 1 && $1 =~ ^[a-z][a-z0-9_-]*$ ]] || { echo 'Usage: grant-plain.sh username' >&2; exit 2; }
user=$1
[[ -O "$bundle" && ! -L "$bundle" && "$user" != "$(id -un)" ]]
[[ "$(id -un "$user")" == "$user" ]]
id -nG "$user" | tr ' ' '\n' | grep -Fx hpc-courses-cs-433 >/dev/null ||
    { echo "Cannot confirm cs-433 membership for $user" >&2; exit 1; }

cd "$bundle"
for dir in inputs source; do
    [[ -d "$dir" && ! -L "$dir" ]]
    [[ -z "$(find "$dir" ! -type d ! -type f -print -quit)" ]]
    find "$dir" -type f -exec setfacl -m "u:$user:r--" {} +
    find "$dir" -type d -exec setfacl -m "u:$user:r-x" {} +
done
# The entry point is a symlink into source. No access to the original run.
setfacl -m "u:$user:r-x" .
echo "Granted $user read access to $bundle"
