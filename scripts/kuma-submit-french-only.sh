#!/usr/bin/env bash
# Check the inputs on a Kuma login node, then submit the French-only annotation arm,
# the mirror of scripts/kuma-submit-english-only.sh:
#
#   1. mt-fr-only     mid-training with reflections on French marked documents only (2 GPUs)
#   2. final-fr-only  SFT on original English + cited French replies, then k = 5 Minionese
#                     generation; starts when job 1 succeeds (1 GPU)
#   3. final-fr-only-cited  the same checkpoint with cited replies in both languages, which
#                     separates the mid-training change from the SFT change (1 GPU,
#                     WITH_CITED=0 skips it)
#
#   scripts/kuma-submit-french-only.sh               # check, then submit
#   DRY_RUN=1 scripts/kuma-submit-french-only.sh     # check only
#   WITH_CITED=0 scripts/kuma-submit-french-only.sh  # jobs 1 and 2 only
#
# The bilingual reference was evaluated for the English-only arm and is not resubmitted.
# Judging is left to scripts/kuma-judge-k5.sh on the login node (SKIP_JUDGE=1): the judge
# key allows one request at a time, which is too slow to hold a GPU for. The helper
# prints the judge commands after submitting.
#
# Record: experiments/2026-12-15-french-only-annotations/README.md

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ANNOTATED=fr WITH_REFERENCE=${WITH_REFERENCE:-0} WITH_CITED=${WITH_CITED:-1} SKIP_JUDGE=${SKIP_JUDGE:-1} \
    exec bash "$repo/scripts/kuma-submit-english-only.sh"
