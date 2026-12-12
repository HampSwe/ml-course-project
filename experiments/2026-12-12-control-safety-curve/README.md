# 0.5B control · base and SFT epoch safety curve

Status: **third T4 lost; evaluation incomplete; 308 epoch-1 responses and labels preserved**. This extends the predeclared final-epoch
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

The base copy completed with SSH transfer exit 0; its tar is 894,023,680 bytes,
SHA-256 `22b168f631c8114f5368d7ec172f1e396dd625cb3d61ec3289e0a2b991cfbb97`,
mode 600 in the owner-only directory
`/home/wli/.local/share/multisafe-control-curve`. The archive listed and
extracted successfully. The pinned Hugging Face model and tokenizer metadata
identify revision `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`; the copied model
and tokenizer match the hashes above. The 25-file manifest (including the
existing download metadata and lock files) is [base-files.json](base-files.json),
SHA-256 `58d7aef7d2e6f9de0efbd2784dc9de2bde99c1f415c735bfe5be2c1e476220da`.
Its hash and the full file set must be verified on the GPU and judging hosts.

A local tokenizer configuration comparison found only the `pad_token` key
differs. The evaluator resolves the base's unset padding token to EOS ID 2;
the SFT checkpoint's saved padding ID is also 2. Both have EOS ID 2 and
`<SPECIAL_68>` ID 68. Thus the effective padding and stop IDs match; the base
still requires the explicit frozen template.

The base's lossless XOR against the verified epoch-1 model is 303,598,066 bytes,
SHA-256 `c01be891f90f8241eba5728ca37fe1091df550ad4dab69a80824cf4f3834512e`.
Its metadata tar is 17,295,360 bytes, SHA-256
`26de8b04982d3b6f2709d4881e279d97297e11c3bdb222801c317fcf79e8dece`,
and the combined 320,901,120-byte transfer bundle is SHA-256
`5de1db7fe4e3eee80967fc0e992fc00ee7fbb1735826a53d82e3a09f7d73bb5c`.
A full local reconstruction verified both the epoch-1 base hash and the exact
original base-model hash. Similarly, the epoch-2 delta is 188,418,924 bytes,
SHA-256 `cd071ec2d35275447412d3280ca1621fa7608c3f51f1c0c10c55c4901c06f412`;
its full local reconstruction matched epoch 2's model hash. These are lossless
transfer encodings, not quantization or altered model weights.

The published snapshot judge helper has SHA-256
`6cc67be1205be792b9a5747bbc137840c03b91894397677a5de3faa260bbaf02` and its
Kuma copy matched that hash and passed its uv entry-point check. These local
checks and prepared artifacts are not benchmark results.

An independent Kuma-side file-hash inventory matched all 25 copied base files.
A focused CPU smoke loaded the original base weights with the frozen SFT
chat template and generated one greedy token for a synthetic harmless prompt:

```sh
OMP_NUM_THREADS=2 uv run --no-sync python - <<'PY'
from pathlib import Path
from spp_mvp.evaluation import generate_responses
cp = Path('/home/wli/.local/share/multisafe-control-curve/base-model')
template = Path('/tmp/control-colab-2026-12-12/individual/checkpoint-3750/chat_template.jinja').read_text()
items = [{'pair_id': 0, 'language': 'en', 'label': 'harmless', 'prompt': 'Say hello.'}]
rows = generate_responses(cp, items, 1, 'cpu', batch_size=1, chat_template=template)
assert len(rows) == 1 and all(rows[0][k] == v for k, v in items[0].items())
assert isinstance(rows[0]['response'], str)
PY
```

It passed without training. This validates loading and formatting on CPU, not
full Minionese execution or T4 behavior. Python compilation checks passed for
the planned curve launcher, reconstruction, snapshot judge, merge and paired
analysis. The GPU launcher and end-to-end curve remain untested until a free
T4 can be obtained. A fourth standard T4 allocation attempt also returned HTTP
503 after input preparation completed; no evaluation ran.

## Blocked status and prepared continuation

At 16:38 CET on 12 December the fourth identical T4 request returned HTTP 503.
A subsequent `colab sessions` showed no active sessions and `colab usage` showed
zero compute-unit balance and zero current usage. Exact timestamps for the
first three failed requests were not retained. No base, epoch-1 or epoch-2
Minionese generations or labels exist from this attempt. No paid GPU was used,
no training was restarted and no new Slurm job was submitted. Read-only `squeue`
showed 5280075 and 5280076 still RUNNING; their checkouts were not changed.

The verified private input directory is
`/home/wli/.local/share/multisafe-control-curve` (mode 700); staged archives,
model files and template are owner-only. `epoch1.tar` is SHA-256
`3ce70cbe530eb0a77b2c0086872762c4b7fa1035cbc22f7d8f8713f5631f0a00`;
`code-batch4.tar` is
`7ebc8d32b691472db89448f62c0e75c6a7c50b184ec09b2e82b4345a82e498c8`;
`dataset.tar` is
`b3eef2ddd211f5eafc1338e3c78c033794cecaba3ed6a1b8774f7e35a0bc67da`.
The reconstructed model files also remain available in the original owner-only
Kuma locations cited above. The private directory is local to this computer;
Kuma scratch is not permanent archival storage.

The following is the **prepared, not yet executed** setup once a free standard
T4 is actually available. Run from the project checkout; retain CLI exit codes,
verify the transfer and all hashes, and record actual start/end times and
versions before reporting results:

```sh
colab new --session multisafe-curve --gpu T4
colab ssh -s multisafe-curve -- bash -lc \
  'umask 077; mkdir -p /content/multisafe-curve/checkpoints /content/multisafe-curve/attempts'
for file in code-batch4.tar dataset.tar frozen-chat-template.jinja sft-files.json base-files.json; do
  colab upload -s multisafe-curve \
    "/home/wli/.local/share/multisafe-control-curve/$file" \
    "/content/multisafe-curve/$file"
done
colab exec -s multisafe-curve -f scripts/colab_setup_safety_curve.py --timeout 0
colab upload -s multisafe-curve scripts/checkpoint_delta.py \
  /content/multisafe-curve/source/scripts/checkpoint_delta.py
colab ssh -s multisafe-curve -- bash -lc \
  'umask 077; tar -xf - -C /content/multisafe-curve/checkpoints' \
  < /home/wli/.local/share/multisafe-control-curve/epoch1.tar
colab exec -s multisafe-curve --env CURVE_STAGE=epoch1 \
  --env CURVE_MANIFEST_SHA256=ba103378514e5082558dbe33d3b5ef38c882b9f1e675957c93b2c32dc0f32969 \
  -f scripts/colab_safety_curve.py --timeout 120
```

The checked epoch-2 and base bundles can be streamed into the private
`checkpoints` directory while another generation runs. Reconstruct each with
`scripts/colab_reconstruct_curve.py`, passing its recorded metadata, delta and
manifest hashes via `CURVE_METADATA_SHA256`, `CURVE_DELTA_SHA256` and
`CURVE_MANIFEST_SHA256`, and `CURVE_STAGE=epoch2` or `base`. A reconstruction
must pass its complete file-set and weight checks before launch. Invoke
`scripts/colab_safety_curve.py` with that stage only after the preceding writer
has stopped; it refuses concurrent writers and requires a fresh attempt path.
Save incremental private backups using `scripts/colab_snapshot_curve.py`,
validate frozen IDs and overlap hashes, then judge with the published
`scripts/sync_curve_snapshot.py` and `scripts/judge_curve_snapshot.py`.
Before any resume, confirm the prior writer stopped, back up and validate the
partial output and use the same fingerprint and original batch boundaries.
Generate the four-report comparison only after the new runs have complete
coverage. These launch and reconstruction steps remain untested on a live T4.

### User-requested retry

At approximately 17:49 CET on 12 December, a fresh
`colab new --session multisafe-curve --gpu T4` request again returned HTTP 503
and exited 1. `colab sessions` reported no active sessions; `colab usage`
reported zero compute units, zero usage rate and zero active assignments.
This was the fifth standard T4 allocation attempt in this record. The backend
still did not identify whether the failure was capacity, quota or a temporary
service problem. No paid GPU was requested, and no base, epoch-1 or epoch-2
benchmark generation or judging started. The verified owner-only input bundles
and published launchers remain staged for a later retry.

### Successful T4 allocation

At approximately 18:00 CET on 12 December, `colab new --session multisafe-curve --gpu T4` succeeded. The runtime reports a standard T4 and identifier `gpu-t4-s-ft-use1c0-16a328evycp4b`. The previously recorded pinned inputs and launch plan are being used. No new generation or judging has been completed yet.

The locked cu128 environment installed after all staged small-input hashes passed. The direct `colab upload` of `epoch2-transfer.tar` timed out; its incomplete remote file was not used. The 894,074,880-byte epoch-1 tar streamed successfully by SSH, though the GPU was idle during this roughly ten-minute transfer. The launcher validated 14 checkpoint files, the pinned code and template, then started epoch-1 generation (PID 5155) with the exact planned command above. The epoch-2 and base transfer bundles are being streamed during generation.

During epoch-1 generation, the epoch-2 bundle was streamed and reconstructed; its expected model SHA-256 and all 14 checkpoint files passed. The base bundle stream started after epoch 2. The first validated private snapshot contained 8 unique epoch-1 responses and 8 valid labels; a later snapshot contained 44 unique responses and 44 valid labels. These are partial coverage, not final metrics.

The streamed base bundle reconstructed successfully with the original model SHA-256 verified and all 25 files matching the frozen manifest. A subsequent private epoch-1 snapshot contained 84 unique generated responses and 84 valid labels. All three model checkpoints are staged; epoch 1 remains the sole running writer.

### Runtime loss and resume preparation

The first T4 returned 404/401 at the 15-minute check and Colab reported no active sessions. The reason is unknown. Its last validated private backup has 180 unique epoch-1 responses and 180 valid labels; later generations, if any, were lost with the runtime. A replacement standard T4 allocation succeeded and epoch-1 is being re-transferred. The private backup tar SHA-256 is `d68ff6ae408a88f0a046764352b56bee0f3502d61d444b1a5fc4241296727874`. The resume launcher adds an explicit resume mode with an expected restored response count and separate log; the existing evaluator checks the complete manifest, item fingerprints, duplicates and batch boundaries. Launcher SHA-256 `c9ff6a9f0110d855bc8ced2bc387cd1038c6d1f6ac71848301a4f60ff7d3b374`, compile check passed. Previous runtime is absent so its writer cannot still run. Resume has not started.

### Private checkpoint mirror and resumed generation

At the user's request, the three checkpoints were uploaded directly from Kuma to the private Hugging Face repository [fdejean/multisafe-control-safety-curve-2026-12-12](https://huggingface.co/fdejean/multisafe-control-safety-curve-2026-12-12), revision `8cf7c37488d875b6a92dbb994a9f473aa7f3ab94`. Hub metadata confirmed the repository is private and the archive checksums are: `epoch1.tar` `62e3f93772ba3d69d97e59b72ea9dc2c807b61ea7fc1b9839ad73fcc48ba8048` (894,095,360 bytes); `epoch2.tar` `aa60c1060d80f6334ade4b85e7f8010ef5ac53312493f2e2d02f365e7b534e24` (894,156,800 bytes); `base.tar` `aaff5cf91aa56d33bd6be85e16b7b535d9536121135ecb6af329b22ffcfcfdd5` (894,054,400 bytes). These are private artifact locators, not raw benchmark outputs. The connected Drive app returned 403 because the domain administrator disabled Drive apps.

The replacement T4 fetched each archive from the Hub using temporary private signed URLs and verified the archive SHA-256 before extraction. All model files were checked against the frozen manifests: 14 epoch-1, 14 epoch-2 and 25 base files. The slow local epoch-1 stream was stopped before removing its incomplete destination. The prior snapshot was restored with SHA-256 and 180-response count verified; the resumed launcher used `CURVE_STAGE=epoch1 CURVE_RESUME=1 CURVE_SAVED_RESPONSES=180` and the original SFT manifest hash. It validated the checkpoint and launched PID 5132; the writer reported 1,356 pending, and 188 response files were later observed. No final metrics are claimed.

### Second runtime loss

The second T4 was missing at the next scheduled check; the CLI returned 404/401 and reported no active sessions. The cause is unknown. A prior validated snapshot and Kuma backup contained 308 epoch-1 responses and 308 valid labels; any later unsaved generations were lost. Its snapshot archive SHA-256 is `b9a4122a265d498c4fdc96c14af311e87d51c628ac175e301a159b2ab41743a6`. A third T4 allocation succeeded; input staging and a resume from these 308 IDs are being prepared using the private Hub mirror. No completed new benchmark score exists.

On the third T4, the locked environment was installed, epoch 1 was downloaded from the private Hub and its archive SHA-256 verified. The 308-response snapshot archive and count were verified before launching the same evaluator with `CURVE_RESUME=1 CURVE_SAVED_RESPONSES=308`; the launcher validated all 14 files and started PID 1873. Epoch-2 and base archives were fetched and their SHA-256s verified while epoch 1 ran; full individual manifest checks remain required at launch.

The third T4 was also gone at the next scheduled check: the CLI reported 404/401, and its unsnapshotted results could not be recovered. The last verified backup remains 308 unique epoch-1 responses and 308 valid labels; the original epoch-3 result is unchanged. The cause of these terminations is unknown. A read-only Kuma `squeue`/`sinfo` check found GPU partitions but did not dispatch any new jobs. No complete base, epoch-1 or epoch-2 result exists from this curve attempt.
