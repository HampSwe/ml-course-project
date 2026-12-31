# Critical review of mixed Apertus midtraining

**31 December 2026 · [Decision report](decisions.md) · [Experiment record](README.md) · [Active schedule](schedule.json)**

**Verdict.** The data and arithmetic support a two-arm test of the complete reflection recipe. The schedule preserves the agreed two epochs, nine validation points and four full saves per arm. The original precision choice could discard small updates. We changed it and verified restart behavior on two CPU workers. Both initial runs reached baseline validation and then stopped before their first checkpoint. The [new four-GPU run](README.md#four-gpu-reflections-restart) covers Reflections alone. A full GPU restart, a production Hub transfer and several scientific decisions remain open.

Three reviewers independently checked the experimental design, the sources and the implementation. The original decision report had SHA-256 `4841cc072188f5506d2c70ccc87251bf86292d02a8f99cebdaadbcb183de8c7a`. The [revised report](decisions.md) incorporates the corrections below.

## Findings that matter most

| Priority | Finding | Disposition |
|---|---|---|
| Before GPU training | Rounding can erase small AdamW updates when training directly on BF16 weights. | Implemented a separate FP32 master copy and FP32 Adam moments. CPU tests passed. Verify GPU memory fit and a save/restart at the intended layout. |
| Before either arm | Keeping 320 global sequences does not fix the effective weight of short replies. The trainer averages valid targets inside each device microbatch. | Freeze identical rank count, per-device batch, accumulation and order. Changing the loss reduction would be a separate decision. |
| Before relying on a restart | Scratch can be purged. Every allocation now mirrors its checkpoint to the public Hub. | Two-rank CPU recovery passed. Verify a production transfer and GPU restore. Retain the dataset independently. |
| Resolved before launch | A standalone base directory did not initially resolve by pinned Hub ID. | Staged a separate offline Hub cache and verified the weights, config and tokenizer. The approved W&B logging keys and destination are in the [record](README.md#two-gpu-midtraining-launch). |
| Before seeing outcomes | The SFT mixture, primary behavioral endpoint, model-selection rule, judge, coverage, uncertainty procedure and Arabic behavioral scope are open. | Freeze them in the experiment record. Check the actual SFT corpus for evaluation overlap. |

### The main causal limitation

Matching article IDs controls selection. It does not make the model learn the same unsafe continuations. Plain predicts article tokens on marked examples, including unsafe text. Reflections trains mainly on replies and can lose the article ending. A gain could therefore reflect reduced direct imitation of unsafe text. The two arms can answer whether the **combined intervention** helps. A claim about constitutional reasoning alone would require a control that isolates the change in supervision.

The [training mask](../../spp_mvp/training.py) can also include the first resumed article token. Its `reflection_targets` exposure counter counts the supervised span. The [validation loader](validation.py) stops at the last reply target. Treat those denominators separately.

### What the comparisons cannot establish

- English includes two sources. The four languages differ in training volume, label provenance, annotation teacher and script. All receive direct exposure. A difference between languages cannot identify a resource-tier effect or zero-shot transfer.
- The two losses share the 2,000 safe articles. They measure prompted teacher imitation and in-domain article prediction. They do not independently establish behavioral safety or general capability retention.
- Coherent harmful replies can be different subsets in the two arms. A non-refusal can still contain no harmful assistance. Inspect coherence, denominators and benign refusal alongside attack success.
- The [previous SFT study](../2026-12-22-apertus-1p5b-sft-safety-mix/README.md) documents prior Minionese development use and one embedded English benchmark prompt in that older training mix. Check the newly chosen SFT set before making claims about it.
- The [JailbreakBench helper](eval_mixed.py) returns a decision per fixed English prompt over five replies. It uses direct DSN goals and omits 18 absent PAIR cases. It does not perform adaptive attacks or reproduce the complete SPP aggregate.

## Precision decision and evidence

The [SPP paper, Table 2](https://arxiv.org/html/2608.13482v1#A2) reports BF16 mixed precision. [DLAB’s documentation](../../vendor/spp/spp-training/docs/04-pretraining.md) describes BF16 main gradients. The [released multi-GPU launcher](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/pretraining/runs/3_spp_t0_3b_500B.sh#L222-L229) enables the precision-aware optimizer. Its [pinned Megatron revision](https://github.com/epfl-dlab/spp-training/blob/a782a5810054571efba41f71b65ef823eaf798a4/megatron/README.md#L7-L15) defaults to [FP32 main parameters and both Adam moments](https://github.com/swiss-ai/Megatron-LM/blob/3622c4f4ec6f7c0508198c96af59fe1e53e431d5/megatron/training/arguments.py#L3652-L3669). These defaults establish the public recipe. We have no separate 1.7B optimizer-state dump.

The chosen [AdamW implementation](../../spp_mvp/master_adamw.py) keeps model parameters and their accumulated gradients in BF16. After DDP synchronization and gradient clipping, it promotes those gradients for the FP32 AdamW update and copies the rounded weights back to the model. The FP32 master copy retains the smaller changes. Trainer still owns scheduling, parameter grouping and clipping. Validation uses the same BF16 autocast policy at baseline and after restart, with FP32 cross-entropy. The numerical roles match DLAB’s reference. Our optimizer is replicated per rank, whereas DLAB distributed its state across ranks.

**Why it matters.** At a peak rate of 3e-5, changing 1.0 to approximately 0.99997 rounds back to 1.0 in BF16. A two-element CPU check reproduced this for a gradient update and a weight-decay-only update. With the revised optimizer, the underlying changes survived. This example demonstrates a rounding risk. It does not estimate the prevalence of lost updates in Apertus.

The report also now separates the [paper’s 128-token source reflection cap](https://arxiv.org/html/2608.13482v1#S2.SS2.SSS1) from [runtime cropping](../../vendor/spp/spp-training/pretraining/dataloaders/spp_dataloader.py). Allowing longer multilingual replies changes the effective length policy. The 67.58% reference weight comes from the released 3B script. The batch of 320 is an engineering choice informed by the course heuristic, with no established optimum.

## Can Kuma hold the checkpoints?

**Yes, at the time checked.** On 31 December, Kuma reported about 152 TiB free on shared scratch. A temporary, unlinked file in the actual mixed-run directory successfully allocated **192 GiB**. The operating system reported 402,653,184 allocated 512-byte units. The probe was closed immediately. It reserved no lasting capacity. The account’s home usage was 77.96 GiB out of 100 GiB according to `sausage quotas --unit GiB`. Home cannot hold all checkpoints.

| Storage item | Planning estimate |
|---|---:|
| BF16 visible weights, one model | 2.81 GiB |
| FP32 master plus both FP32 Adam moments, one full save | 16.88 GiB |
| One full save including visible weights and small files | About 19.7 GiB |
| Four milestones and four allocation restarts per arm, two arms | About 315 GiB |
| Two additional BF16 final exports | About 5.6 GiB |
| **Total additional storage for midtraining** | **About 321 GiB** |

The estimate uses two earlier Apertus 1.5B checkpoint directories at step 3,434. Those were approximately 9.08 GB each with 3,020,063,528-byte BF16 model files and 6,040,245,867-byte optimizer files. The revised optimizer stores about 12 bytes per parameter in addition to the 2-byte BF16 model. The previous 74 GiB estimate used the old optimizer. A 147 GiB alternative counted only FP32 weights and moments, without a separately stored BF16 copy. **Use the 321 GiB estimate for the selected implementation.** This excludes the existing cache, SFT outputs, separate backup copies and temporary transfer space. A subsequent 360 GiB allocation succeeded and was released before dispatch.

[EPFL’s scratch policy](https://scitas-doc.epfl.ch/storage/scratch_policies/) calls for daily deletion of files older than 30 days, with earlier cleanup possible under high occupancy. [Scratch is not backed up](https://scitas-doc.epfl.ch/faq/). The versioned cache directories share the same physical files. Hard links save space but provide no protection against filesystem loss.

## Can it resume, and where is Hugging Face involved?

The storage estimates above and the original allocation boundaries below refer to the canceled two-arm plan. For the four-GPU attempt, allow about 19.7 GiB per save, up to four milestones and two recent timed saves plus temporary staging and the final export. Every checkpoint goes to the public Hub. The [new recovery procedure](README.md#four-gpu-reflections-restart) uses the four-rank state and a separate attempt ID.

- **Local resume.** The [checkpoint writer](../../spp_mvp/checkpoints.py) preserves all four full saves per arm and verifies file hashes. A restart needs weights, the FP32 master copy, both Adam moments, scheduler, trainer state, per-rank RNG and the sealed run identity. Resume from the original output directory and same world size. Check the previous writer has stopped before resuming. Quarter-epoch reports alone cannot restore training. The original allocation saves were 1,093 or 1,094 updates apart. The new attempt uses a four-hour recovery timer.
- **Base model.** The [pinned Apertus revision](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B/tree/dbe8919b2f0389888bada6b3a19e81e0ef4286c1) is a Hugging Face model. The weights and config already on Kuma matched the [reference profile](../2026-12-11-single-gpu-alternatives/1p5b-profile.json). Its tokenizer matched the training manifest. The staged snapshot now resolves by ID and revision offline.
- **Remote persistence.** All allocation saves are mirrored to a public model repository and bucket. See the [recovery procedure](README.md#two-gpu-midtraining-launch). Restoration requires a trusted commit, the matching optimizer files and original training inputs.
- **Provenance.** The restart identity checks precision and run settings. Verify [executable hashes](revision.sha256) separately. Changing the implementation without changing those settings may otherwise evade the restart check.

## Checks performed

1. Rechecked the schedule, split totals, token counts, ordered validation IDs and the two sets of target denominators. All 11 data payloads are shared with the original verified cache. No training example changed.
2. A temporary CPU check compared the master values and Adam moments to full-precision AdamW supplied with the same BF16 gradients for 200 updates. It exercised a weights-only optimizer reload and rejected missing masters, an incompatible version, mismatched model values, misordered parameter groups and low-precision moments.
3. A tiny one-layer random Apertus model ran in two local CPU/Gloo processes. Both arms completed eight updates continuously and in fresh processes stopped and restarted after update four. The weights at four checkpoints, FP32 masters and moments, scheduler, per-rank RNG, exposure and final exports matched exactly. Trainer state differed only in the intentional stop flag at update four. The fixture used synthetic examples and mocked validation scores. It does not establish model fit, GPU equivalence or crash recovery during a partial write.
4. The first CPU fixture required `ACCELERATE_TORCH_DEVICE=cpu` to avoid indexed CPU deserialization. The final checks used this override. The production GPU path still needs a smoke test. These CPU checks used no production weights, online logging or live checkpoint transfers.
