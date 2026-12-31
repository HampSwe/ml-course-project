# 2026-12-31-mixed-spp-1p5b-plain · Plain arm of Florian's mixed 1.5B mid-training, submitted by Hampus

**Status, 31 December 2026, 21:50 CET: four chained jobs are queued on Kuma; none has started.**

This is the Plain arm of Florian's experiment `2026-12-31-mixed-spp-1p5b`. Florian designed the experiment, wrote the launcher and runs the Reflections arm himself (jobs 5479011 to 5479014, run folder `/scratch/dejean/mixed-spp-20261231-sjRZfUBg`). Hampus submitted the Plain arm from his own account at Florian's request. The hypothesis, control, seed, primary metric and held-out split belong to Florian's record and are not restated here.

## What was run

| | |
| --- | --- |
| Launcher | `bash /scratch/dejean/plain-spp-1p5b-v1/launch-plain.sh --submit`, with no other options |
| Code | Florian's bundle `/scratch/dejean/plain-spp-1p5b-v1/source`, `SOURCE_COMMIT` `cbfa2c12682f2b57155dd62b7754784e8a7e5ce4`. The launcher checks the files against its `revision.sha256` and copies them to `$RUN/mt-code-v5`. SHA-256 of the copied manifest `$RUN/.plain-revision`: `20e2837d9c8488fb5b589c553749861db4c21acb65af8c7e3238230dabecc225`. |
| Inputs | `/scratch/dejean/plain-spp-1p5b-v1/inputs` (9.8 GB): the pinned Apertus v1.1 1.5B files (`swiss-ai/Apertus-v1.1-1.5B` at `dbe8919b2f0389888bada6b3a19e81e0ef4286c1`) and the packed training cache `mt-cache-v3`. The launcher copies them into the run folder and checks each file against `input.sha256` (SHA-256 of that list: `58299e2731b4249e6932d8e3616a6c8735945bfe4b440bf2c88f1343b6171acc`). |
| Run folder | `/scratch/serneke/mixed-spp-20261231-serneke` (17 GB after preparation) |
| Schedule | One arm as four sequential allocations, each `afterok` on the one before. Stops at steps 2,187, 4,374, 6,561 and 8,748. |
| Resources per job | Account `cs-433`, QoS `academic`, partition `l40s`, 4 GPUs, 32 CPUs, 180 GB, limit 3 days |
| Checkpoint mirror | Hugging Face `multisafe/apertus-1.5b-mixed-spp` and its checkpoint bucket, written with Hampus's account |

Not verified by us: the commit `cbfa2c1` is not on a branch of `fdejean/ml-course-project` that we could fetch on 31 December, so the executed code is identified by the bundle on Kuma and its hash manifest only.

## Metrics and W&B

Destination `multisafe_epfl/mixed-spp-1p5b`, one resumable run per arm with ID `mixed-spp-20261231-serneke-plain-4gpu-v1`.

The pinned code (`mixed_tracking.py`) logs, at each validation step: loss per token (`nll_per_token`), document count and target-token count for five annotation groups (`annotation/<source>/<language>/…`) and four ordinary-text groups (`ordinary/<language>/…`), with `train/global_step`. The nine safety rates are marked in the run summary as unavailable until the evaluation after SFT. No raw text is logged.

These metrics were chosen by Florian. Hampus was told what the run logs before he submitted it; he has not separately stated his agreement, and nothing from this run has been compared or reported by us.

## Jobs and attempts

Times are CET on 31 December 2026.

| Attempt | Who | Outcome |
| --- | --- | --- |
| 1 | Hampus, own terminal | Stopped before any work: `Expected a private directory owned by serneke`. The launcher had created the run folder with mode 755 under the shell's umask 022. |
| 2 | Run for Hampus over SSH after `chmod 700` on the still empty folder, with umask 077 | Code copied and checked. Stopped at the checkpoint-mirror check: Hugging Face answered 403 for write access to `multisafe/apertus-1.5b-mixed-spp`. The login used a fine-grained token limited to the personal account. No job submitted. Log: `/scratch/serneke/launch-plain-20261231.log`. |
| 3 | Hampus, own terminal, after logging in with a token of type write (organisation role: write) | Passed all checks and submitted at 21:39:31. |

| Segment | Stops at step | Job | Depends on | State at 21:50 |
| --- | ---: | --- | --- | --- |
| 1 | 2,187 | 5481479 | none | PENDING (`QOSGrpGRES`: the course's 80 GPUs are in use); Slurm's start estimate 1 January 02:41 |
| 2 | 4,374 | 5481480 | 5481479 | PENDING (dependency) |
| 3 | 6,561 | 5481481 | 5481480 | PENDING (dependency) |
| 4 | 8,748 | 5481482 | 5481481 | PENDING (dependency) |

Job IDs are also in `$RUN/mt/jobs-plain-4gpu-v1.tsv`. Logs go to `$RUN/logs/mixed-plain-4gpu-v1-<segment>-<job>.out`.

## Results

None yet.
