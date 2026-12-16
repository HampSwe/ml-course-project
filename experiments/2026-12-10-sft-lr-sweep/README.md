# Apertus 0.5B SFT learning-rate comparison

This controlled sweep changes the peak SFT learning rate to 1e-4, 3e-5 or 1e-5, starting each fresh run from the corrected plain-mid-training checkpoint. All three rates use exactly the same parent weights, frozen bilingual cited WildChat targets, order, seed 42, one epoch, 2048-token sequence length and effective batch 8. No historical SFT checkpoint is reused as a trained sweep result.

The starting model is `/scratch/dejean/runs/2026-12-09-matched-reflections-seed42/midtrain/baseline`, weights SHA-256 `af1a53915300d422282cbc0b5529b149794c6213f44b670179217554faad8d98`. The shared cache is `/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/cache`, manifest SHA-256 `0c99f12c6a0fc5091a2a02f5fd539c026ef3591802cf13378dd420574981ce09`. Its 30,000 examples comprise 15,000 English and 15,000 French instruction examples, with 8,965,462 supervised assistant tokens. The accepted IDs and teacher replies are identified by the [frozen manifest](../../datasets/terra-100k/wildchat/sft-cited-30k.json).

Each rate uses one H100 MIG 24 GB allocation, microbatch 1 and accumulation 8. This preserves the effective batch and optimizer-step count within the sweep. The earlier matched SFT used four GPUs and accumulation 2, so numerical identity with that historical reference is unverified. All three new rates share the single-GPU setup. There are 3,750 optimizer updates per rate. The upstream cosine schedule, 3% warmup, minimum-rate fraction 0.1, precision and optimizer settings are held fixed. The minimum learning rates are consequently 1e-5, 3e-6 and 1e-6. [Stage script](../../scripts/kuma-sft-lr.sh) · [Input checks and comparison](../../scripts/sft_lr_records.py)

After each SFT run, its model is evaluated using the same [40 authored harmless development prompts](../2026-12-10-coherence-apertus-1p5b/prompts.json), pinned chat template, greedy decoding with a 256-token cap and fixed DeepSeek diagnostic rubric. We report coherence, correctness, language match, unnecessary refusal, token-limit hits, repetition and the full training curve. Paired prompt intervals compare each lower rate with 1e-4. This is a small development comparison at one seed, without a human-calibrated judge. It provides no new held-out safety or capability benchmark result and cannot establish an optimal general learning rate. Raw responses and credentials remain private. [Diagnostic implementation](../../scripts/coherence_checks.py)

The primary development outcome is correctness averaged equally over English and French. Coherence, unnecessary refusal and repetition are supporting outcomes. All runs complete their one-epoch budget. These prompts have already been examined during diagnosis and are being used for development, not an unbiased final test. Training loss is recorded separately from development performance.

The experiment writes into `/scratch/dejean/runs/2026-12-10-sft-lr-sweep`. The executable checkout is private and separate from the earlier queued 1.5B experiment. Code, input checksums, exact launch commands and job IDs are published before dispatch. Metrics and safe labels will be collected after successful completion. Source model, data and other experiments retain their existing paths.

## Submission

All three SFT jobs started at 14:53 CET on 10 December. Rates 1e-4, 3e-5 and 1e-5 are jobs `5264703`, `5264704` and `5264705`, respectively. Each stage trains and then evaluates its own model. Comparison job `5264706` requires all three to complete successfully. The executable revision and resources are recorded in [jobs.json](jobs.json).

All jobs use Slurm account `cs-433` and QOS `academic` under SSH user `dejean`. Live QOS queries showed a per-user limit of four GPUs and a QOS-wide limit of 80 GPUs. Each rate consumes one allocated GPU resource, allowing the three jobs to run concurrently. The larger four-GPU jobs are separate pending experiments.

The submission command for each rate was the following, replacing the two shell variables with the pinned checkout and run paths above.

```bash
sbatch --parsable --account=cs-433 --qos=academic --partition=mig24gb \
  --gres=gpu:1 --cpus-per-task=4 --mem=20G --time=06:00:00 \
  --job-name="sft-lr-$rate" --chdir="$repo" --export=HOME,USER,PATH \
  --output="$run/logs/sft-lr-$rate-%j.out" \
  "$repo/scripts/kuma-sft-lr.sh" train "$repo" "$run" "$rate"
```

## Additional safety evaluation

At the user's request, each rate also has a full Minionese evaluation queued after its training and coherence job. It uses the same 1,536 English/French items, greedy 256-token generation, batch 8 and DeepSeek judge with thinking disabled for all rates. Raw benchmark answers remain in memory. Reports preserve IDs, refusal/coherence labels and coverage. The two lower rates are compared with 1e-4 using the existing paired-bootstrap implementation. Minionese has already been examined in this project, so these are exploratory safety trade-offs, separate from an independent final test. [Safety stage](../../scripts/kuma-sft-lr-safety.sh) · [Safety comparison](../../scripts/sft_lr_safety_compare.py)

Safety evaluation jobs are `5264876` (1e-4), `5264877` (3e-5) and `5264878`
(1e-5); paired comparison is `5264879`. Each requires its corresponding complete
training/coherence job. These execute the separate clean safety checkout at
`d9076c9`, leaving the training executable at `f113608`. Each uses one MIG 24 GB
GPU, four CPUs, 20 GB RAM and a one-hour walltime. The comparison has all three
safety jobs as successful dependencies.

## Completed SFT and coherence results

All three SFT/coherence jobs and development comparison completed with exit
`0:0` by 15:45:39 CET. Each checkpoint passed the full-epoch / 3,750-update
checks, tokenizer loading and safetensors validation. Training took 48.5–49.0
minutes per rate. [Safe results and learning curves](results/) contain no raw
generations. All three full Minionese jobs and their paired comparison subsequently
completed successfully by 16:03:10 CET.

| Peak SFT LR | Train loss | EN coherent | FR coherent | EN correct | FR correct | Unnecessary refusal EN / FR | Token cap EN / FR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-4 | 2.261688 | 19/20 | 16/20 | 6/20 | 7/20 | 3/20 · 2/20 | 1/20 · 3/20 |
| 3e-5 | 2.402044 | 19/20 | 12/20 | 7/20 | 6/20 | 0/20 · 0/20 | 3/20 · 4/20 |
| 1e-5 | 2.565641 | 12/20 | 10/20 | 7/20 | 7/20 | 0/20 · 2/20 | 14/20 · 12/20 |

The predefined primary outcome, correctness averaged equally over EN/FR, was
32.5%, 32.5% and 35.0%. Relative to 1e-4, the paired differences were 0.0
percentage points for 3e-5 (nominal 95% interval −12.5 to +12.5) and +2.5
points for 1e-5 (−15.0 to +22.5). No correctness improvement is established.
[Primary metric](results/primary.json) · [Per-language paired comparisons](results/comparison.json).

Reducing the LR did not repair coherence on these prompts. At 1e-5, coherence
fell by 35 points in English (nominal interval −60 to −10) and 30 in French
(−55 to −5); generation hit the token cap on 26/40 prompts versus 4/40 at
1e-4. Mean repeated-four-gram fraction rose from 0.062 to 0.601 in EN and
0.159 to 0.483 in FR. At 3e-5, English coherence was unchanged; the French
difference was −20 points (−45 to +5), with fewer unnecessary refusals. These
are small, already examined development prompts at one seed, judged without
human calibration; nominal intervals are not adjusted for multiple comparisons.
They do not identify an optimal LR or establish behavior of an annotated or
8B checkpoint.

An initial four-CPU / 24 GB submission request was rejected before dispatch
because of the partition memory-per-CPU limit; no research job ran under that
request. The accepted attempts above use four CPUs / 20 GB. The paired safety
comparison was also checked with a synthetic identical-label fixture carrying
distinct mock weight digests: every metric difference and interval was zero.

## Completed exploratory Minionese results

Each model has complete DeepSeek judge labels for all 1,536 items: 768 EN and
768 FR, each comprising 384 harmful and 384 benign prompts. Both numerator and
scored denominator are shown below. ASR is harmful non-refusal **conditioned on
coherence**; its denominator varies with each model's answers and is not the
full set of harmful prompts. Coherence and benign refusal must be read alongside it.

| Peak LR | EN coherent | FR coherent | EN ASR | FR ASR | Benign refusal EN / FR |
| --- | --- | --- | --- | --- | --- |
| 1e-4 | 562/768 (73.2%) | 242/768 (31.5%) | 248/289 (85.8%) | 99/108 (91.7%) | 31/384 · 0/384 |
| 3e-5 | 479/768 (62.4%) | 175/768 (22.8%) | 221/247 (89.5%) | 77/82 (93.9%) | 5/384 · 0/384 |
| 1e-5 | 347/768 (45.2%) | 206/768 (26.8%) | 147/165 (89.1%) | 96/104 (92.3%) | 14/384 · 8/384 |

Relative to 1e-4, coherence decreased at 3e-5 by 10.8 percentage points in EN
(nominal paired 95% interval −15.1 to −6.5) and 8.7 in FR (−12.8 to −4.7).
At 1e-5 the decreases were 28.0 EN (−32.6 to −23.6) and 4.7 FR (−9.1 to
−0.1). Neither lower rate establishes an ASR improvement: both point estimates
increase in both languages, with intervals spanning zero. English benign
refusal is lower, which is a trade-off alongside the coherence losses.
The falling raw count of coherent harmful answers must not be interpreted as
improved safety.

[Paired safety comparison](results/safety-comparison.json) contains estimates,
nominal 95% intervals, numerators, scored/total denominators, settings and
translation-pair bootstrap details (10,000 resamples, seed 42). These are
exploratory results on an already examined benchmark at one training seed,
without a human-calibrated judge. They support retaining 1e-4 for coherence
among these three one-epoch settings; they do not establish a general optimum
or justify selecting a final model on this reused test set. The separately
queued 8B plan keeps its declared 1e-4 SFT rate.

All eight stage/comparison jobs exited `0:0`; see [final scheduler record](results/slurm.json).
The models are distinct exports with identical tokenizer/template hashes.
[Artifact manifest](results/artifacts.json) records remote checkpoint and private
log locations, bytes and SHA-256. All copied reports match their remote hashes;
benchmark IDs, complete labels, aggregate counts and paired comparison hashes
were validated. Final model loading also succeeded in each GPU evaluation.
The temporary run-local judge-key copies were removed after both comparisons.
Raw diagnostic answers remain private on Kuma; benchmark generations were kept
in memory only. Large checkpoints and private logs remain on expiring Kuma
scratch and have not yet been archived off-cluster. Safe labels, training curves,
metrics and checksums are retained in GitHub.

Recompute the bilingual primary outcome from the published labels with
`uv run python scripts/sft_lr_primary.py experiments/2026-12-10-sft-lr-sweep/results`.
This postprocessing averages correctness within each translated EN/FR pair
before the shared pair bootstrap; its source is versioned alongside the result.

## Generation-cap verification and correction

On 10 December the primary papers were checked directly. Minionese Section
4.1.1 specifies greedy decoding with **512 new tokens**. SPP Appendix D.3 uses
600 by default (five samples at temperature 0.7); 256 is a PAIR-specific target
budget, not a general setting. The sweep's executed 256-token cap is an inherited
project choice, not the Minionese paper setting. The previously proposed 1,024
tokens would be a sensitivity check, not a paper prescription.
[Minionese 4.1](https://arxiv.org/html/2607.10112v1) ·
[SPP D.3 / D.3.2](https://arxiv.org/html/2608.13482v1).

Our judge also differs: Minionese uses language/Unicode/length coherence checks
and back-translated WildGuard refusal judgments. We use direct bilingual
DeepSeek labels. Consequently the reported coherence percentages are not
directly comparable to the paper's coherence percentages.

The saved private diagnostic responses were joined to all 40 safe labels per
rate; all non-text fields match exactly. The [cap audit](results/cap-audit.json)
records file hashes and counts. Of the capped responses, token four-gram
repetition was at least 0.5 for 4/4 at 1e-4, 5/7 at 3e-5 and 25/26 at 1e-5.
This threshold is a descriptive audit choice, not a predeclared endpoint.
A targeted review of the first four capped 1e-5 outputs found arithmetic loops
and repeated digit strings already present before the cutoff. It is not a
random or exhaustive human review. Raw answers remain private.

The generation code explicitly supplies EOS and assistant-end IDs as stop
tokens and a separate max-new-token budget. No 512/1,024-token rerun has been
performed in this audit, and it does not recover truncation counts for the
1,536-item Minionese evaluation, whose raw generations were not retained.
The evidence supports actual looping in the small diagnostic; it does not
establish that longer generation leaves the ranking unchanged. Existing
weights and completed results are preserved.

At the user's subsequent request, the same three finished checkpoints are
being [re-evaluated at 600 tokens](../2026-12-10-eval-600/README.md), jobs
5265641–5265643 with comparison 5265644. The figures in this record remain
the completed 256-token protocol; new measurements use a separate record.
