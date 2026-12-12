# 0.5B control · base and SFT epoch safety curve

Status: **planned, no new results**. This extends the predeclared final-epoch
Minionese control evaluation in the [SFT epoch record](../2026-12-11-sft-epoch-comparison/README.md).
The user requested the full benchmark for the original pre-SFT base and for the
saved epoch-1 and epoch-2 checkpoints. No training or checkpoint selection is
performed. The epoch-3 result remains the already completed observation.

## Question and comparison

How do the original Apertus 0.5B base and its three checkpoints along the same
cited bilingual SFT trajectory behave on the pinned English/French Minionese
standard-translation tier-1 release? This is a descriptive checkpoint curve,
not a matched reflection intervention or evidence that SFT alone caused a
change: there is one training seed and one model trajectory, and the base has
not been instruction-tuned. The SFT scheduler spans three epochs; epoch 1 is
not a separately trained one-epoch schedule. No checkpoint will be selected
using final safety scores.

The model, tokenizer and saved template follow the [original SFT control
record](../2026-12-11-sft-epoch-comparison/README.md) and DLAB SPP posttraining
recipe documented there. Use the same fixed 1,536 items (384 harmful and 384
harmless per language), exact IDs, 600-token greedy decoding, stop tokens,
DeepSeek judge, temperature, non-thinking setting and refusal rubric as the
completed epoch-3 evaluation. The free standard Colab T4 uses FP32 and batch 4;
judging runs on Kuma CPU with its existing private key. Epoch 3 uses the same
T4 precision and batch size. If the base checkpoint lacks a chat template, pass
the exact frozen SFT template explicitly, SHA-256
`4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19`;
apply the same instruction format as the SFT checkpoints and disclose that the
base was not trained to follow it. Confirm tokenizer and template hashes rather
than inferring equality from names.

For each language and checkpoint report generation/label coverage, coherence,
harmful non-refusal among coherent scored harmful responses, benign refusal,
counts, denominators and 95% intervals. Pair the same prompt IDs when
estimating checkpoint differences and show uncertainty; no training-seed
uncertainty can be inferred from one trajectory. Preserve per-item IDs and
strict validated labels privately; publish only reviewed text-free outputs.
No human label audit has yet been performed. The judge key, raw generations,
private audit and logs remain outside Git.

Planned generation/judging executable is the published recovery revision
`95a488d839849c2f419c83cd4972492d6f525d5c`, using the same batch-identity
resume behavior and strict validation as the epoch-3 run. A separate, pinned
launcher and the exact hashes/commands for each attempt will be recorded before
execution. Stage attempts use fresh private directories; no historical result
or running 1.5B training checkout is modified. Save each batch and each valid
label, back up snapshots, validate IDs and fingerprints before every resume,
and record failures and partial coverage. The original control base model is
`/scratch/dejean/safeMulti-dry-v12DcaWv/model`; its `model.safetensors` SHA-256
is `65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b`.
Epoch-1 and epoch-2 model hashes are respectively
`9ab7b2ddc094c3a72ab56ded1658ec28c3c3740d4f9e7f41ad93a4c8a207c93f` and
`c735508c6f42d82b2a069d72b9ce06d8aebd5e83cc414e54c507f32151f519bd`.
Large files stay access-controlled and receive durable locators, sizes and
checksums in the final record. Kuma scratch retention is not permanent.

## Preparation and allocation attempts

The base `tokenizer.json` SHA-256 is
`be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638`, identical
to each of the three SFT checkpoint tokenizer JSON files. The base tokenizer
configuration differs from the SFT-saved configuration; the same frozen SFT
chat template will be supplied explicitly for the base. This does not make an
untuned base model instruction-following.

The first free T4 request, `colab new --session multisafe-curve --gpu T4`,
returned HTTP 503 and no session was created. The CLI reports either temporary
capacity or account setup as possible causes; this response does not establish
which. No paid accelerator was requested and no evaluation ran. The base copy
from Kuma and the verified epoch-2 lossless transfer preparation are in progress.

A second identical free T4 allocation also returned HTTP 503; no runtime was
created and no evaluation ran. Account usage showed zero compute units and no
active assignments before this attempt. The backend response still does not
identify whether free capacity, quota or service availability caused the
failure. The full epoch-2 checkpoint was reconstructed locally from the epoch-1
model and a lossless delta and matched its published SHA-256; the 205,834,240-byte
transfer bundle SHA-256 is
`614e1f2440af8a3b9c22695a96332455ff2ec44621d0f2224999d639f8d80ce2`.
The base checkpoint copy remains in progress and has not yet been validated.

A third `colab new --session multisafe-curve --gpu T4` request also ended with
HTTP 503, with no runtime and no evaluation. A read-only
`colab --public-api sessions` check returned HTTP 403 Forbidden; no authentication
or permissions were changed. Google documents that free GPU availability and
usage limits fluctuate, but neither response establishes the specific cause or
when a T4 will become available.

The published launcher `scripts/colab_safety_curve.py` verifies the checkpoint
file manifest, model and tokenizer hashes, effective frozen template and
pinned executable before starting a single writer. The base condition passes
the template explicitly; the SFT conditions use their identically hashed saved
template. `scripts/colab_reconstruct_curve.py` and `scripts/checkpoint_delta.py`
prepare a lossless, fully hash-verified checkpoint from epoch-1 bytes.
`scripts/judge_curve_snapshot.py` and `scripts/sync_curve_snapshot.py` keep
frozen ID validation, strict per-item labels and overlap checks, with partial
outputs private. Temporary CPU checks passed base-template and saved-ID
selection, snapshot overlap rejection, paired comparison and duplicate-ID
rejection. `scripts/compare_safety_curve.py` is prepared to compute paired
prompt-bootstrap contrasts only after all four complete reports are available;
its synthetic check passed. All of these are preparation, not measured results.
