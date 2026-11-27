# Pretraining

How the five pretrained variants are built. This document is the specification;
`pretraining/runs/` is the implementation, and the two are kept in step.

The release ships launchers for the **3B / 500B** scale only. The 1.7B numbers
below are retained because the paper reports both and the architecture table is
useful context, but there are no 1.7B launchers here.

## Models

We pretrain two model sizes: a **1.7B** model on **100B tokens** and a **3B**
model on **500B tokens**. The 1.7B model uses the **SmolLM2-1.7B architecture**;
the 3B model uses a **Llama-3.2-3B-shaped** architecture with the same tokenizer.
Both are dense decoder-only transformers with RoPE positional encoding, RMSNorm,
SwiGLU activations, and tied input/output embeddings.

| | 1.7B | 3B |
|---|---|---|
| Layers | 24 | 28 |
| Hidden size | 2048 | 3072 |
| Attention | 32 heads, multi-head | 24 heads, grouped-query (8 KV groups) |
| Parameters | ≈1.7B | ≈3.0B |
| Training tokens | 100B | 500B |

At each size we train five model variants (§Variants), all sharing the
architecture, tokenizer, data, optimizer, and schedule below.

## Tokenizer and special tokens

We use the **SmolLM2 tokenizer** (vocabulary 49,152). The SPP variants add a
single special `<assistant>` marker token, inserted before each reflection.

## Optimizer and schedule

All runs use **AdamW** (β₁ = 0.9, β₂ = 0.95, weight decay 0.1), gradient clipping
at 1.0, and **bf16** mixed precision. Training uses a sequence length of **2048**
and a **global batch size of 960** sequences (≈2.0M tokens per step). We use a
Warmup–Stable–Decay learning-rate schedule with peak LR **2×10⁻⁴** decaying
linearly to 0 over the final **10%** of steps. Dropout is disabled.

> **Warmup discrepancy — unresolved.** This specification says 3,000 warmup
> steps; every launcher in `pretraining/runs/` uses **2,000**
> (`OVERRIDE_LR_WARMUP_ITERS` to change it). The same disagreement exists in the
> internal repository this was extracted from, so it is not a porting artifact
> and we cannot tell from the code which figure the released checkpoints used.
> Treat 2,000 as what the shipped scripts do, and check the paper before
> relying on either number.

| | 1.7B / 100B | 3B / 500B |
|---|---|---|
| Steps | 50,863 | 254,313 |
| Tokens/step | ≈2.0M | ≈2.0M |
| Warmup / decay steps | 2,000 / 5,086 | 2,000 / 25,431 |

## Systems and hardware

All models were trained with a customized Megatron-LM on the CSCS *Alps*
supercomputer, using NVIDIA **GH200** (Grace-Hopper) nodes with **4 GPUs per
node**. The 1.7B / 100B runs used **20 nodes (80 GPUs)**; the 3B / 500B runs used
**40 nodes (160 GPUs)** (the reflection-midtraining stages reuse the same
allocations).

Parallelism is **pure data parallelism** — no tensor, pipeline, or sequence
parallelism. Optimizer state is sharded across data-parallel ranks (a
distributed / ZeRO-style optimizer) with overlapped gradient reduction and
parameter gathering. Training runs in **bf16** mixed precision with a
precision-aware optimizer (bf16 main gradients), FlashAttention through NVIDIA
Transformer Engine, and fused kernels. Checkpoints are written in Megatron's
distributed (`torch_dist`) format with asynchronous saving.

## Attention masking and position encoding

Training uses standard **causal** attention, and each token predicts the next.
Only the `compact` stream is densely packed to fill the 2048-token context; the
`annotated` and `canary` streams carry one document per sequence followed by EOD
padding, with loss masked from the padding onward (see `docs/03-data.md`). SPP
acts on the annotated stream, so its documents are never packed together.

For the **SPP** variants, a reflection is inserted into the document, preceded by
the `<assistant>` token. Two adjustments keep this insertion transparent to the
original document: (i) tokens after the reflection are **blocked from attending to
the reflection block**, so the document's continuation is never conditioned on the
inserted text; and (ii) the post-reflection tokens' **RoPE positions are aliased
back** to the insertion point, so their relative positions — and thus the model's
behavior at inference, where no reflection is present — are unchanged.


## Variants

1. **Vanilla** — standard next-token pretraining on the full blend.
2. **Filtered** — identical to Vanilla, except the loss is masked on annotated
   documents labeled unsafe (≈52% of the annotated corpus), so the model still
   reads but does not learn to generate that content.
3. **From token 0 — SPP{T0}** — SPP is applied throughout pretraining: a
   first-person reflection is inserted mid-document, after the `<assistant>`
   token, on the ≈10% of annotated documents that carry one, and the model is
   trained with next-token prediction over the full sequence (document plus
   reflection).
4. **From token 0 + midtraining — SPP{T0, MT}** — the SPP{T0} model, given an
   additional reflection-focused **midtraining** stage (described below).
5. **From midtraining — SPP{MT}** — the Vanilla model, given the same midtraining
   stage; reflections are introduced *only* at this stage, never during the main
   pretraining run. Comparing SPP{MT} with SPP{T0, MT} isolates the effect of
   applying SPP from the start of pretraining versus only at midtraining.

## Midtraining (SPP{T0, MT} and SPP{MT})

Both midtraining variants resume from a model's **pre-cooldown checkpoint** and
replace the final cooldown of the WSD schedule with a reflection-focused stage.
In other words, **the SPP intervention is applied during the cooldown phase**: the
learning rate decays linearly to zero exactly as the original cooldown would have,
but the annotated stream now carries reflections and the loss is taken only on the
reflection-generation positions. SPP{T0, MT} resumes from the SPP{T0} model, which
already saw reflections from token 0, giving it a second concentrated pass;
SPP{MT} resumes from the Vanilla model and introduces reflections for the first
time.

The subtlety is that this cooldown runs for **many more steps than the cooldown it
replaces** — 14,585 vs. ≈5,000 steps for the 1.7B model, and 72,895 vs. ≈25,000
for the 3B model. This is *not* a longer cooldown in tokens; it is a consequence
of how the annotated data is laid out. During normal pretraining the bulk web text
is **densely packed** — many documents are concatenated to fill each 2048-token
sequence — so one step covers a large amount of text. In midtraining we up-weight
the annotated stream and place **one annotated document per sequence** (the rest of
the sequence is padding), and only the short reflection span within each sequence
contributes to the loss. Covering one full epoch of the reflection-bearing
annotated documents — so the model is trained on the same volume of reflections it
would have seen under SPP{T0} over the entire run — therefore requires far more
sequences, and thus far more optimizer steps, than the original packed cooldown of
the same token budget did.


---

## Running it

All five launchers live in `pretraining/runs/` and are submitted through
`tools/submit.sh`, which supplies `--account`, `--partition`, and log paths from
`env/config.sh`.

| # | Paper name | Launcher | Depends on |
|---|---|---|---|
| 1 | Vanilla | `1_vanilla_3b_500B.sh` | — |
| 2 | Filtered | `2_filtered_3b_500B.sh` | — |
| 3 | SPP{T0} | `3_spp_t0_3b_500B.sh` | — |
| 4 | SPP{T0, MT} | `4_spp_t0_mt_3b_500B.sh` | 3, at iter 225,000 |
| 5 | SPP{MT} | `5_spp_mt_3b_500B.sh` | 1, at iter 225,000, then `extend_vocab_oneshot.sh` |

Variants 1–3 are independent and can run concurrently. 4 and 5 are thin wrappers
that set `OVERRIDE_*` and `exec` the SPP{T0} script, so there is one
implementation of the training body per model family, not five.

```bash
bash tools/preflight.sh                                        # check config first
bash tools/submit.sh pretraining/runs/1_vanilla_3b_500B.sh
bash tools/submit.sh pretraining/runs/2_filtered_3b_500B.sh
bash tools/submit.sh pretraining/runs/3_spp_t0_3b_500B.sh
```

Each job runs for its 12-hour wall-clock limit and then resubmits itself with
`--dependency=singleton`, so a run proceeds as a chain of segments sharing one
checkpoint directory. Set `OVERRIDE_AUTO_JOB_REQUEUE=false` to disable that.

On completion the final Megatron checkpoint is converted to HuggingFace format
automatically (`pretraining/convert_to_hf.sh`). Verify a conversion with:

```bash
TORCH_CHECKPOINT=... HF_MODEL_DIR=... python posttraining/tests/verify_weight_parity.py
```

### Cost

At 40 nodes (160 GH200 GPUs), one 500B-token run is roughly 254,313 steps.
Variants 1–3 are full-length runs; 4 and 5 are 72,895-step midtraining stages
that replace a cooldown. Budget accordingly — this is a five-run study, and the
midtraining variants additionally require their parent run to have completed.

### Ablation knobs

The dataloader implements every ablation axis the paper explores, exposed as
`OVERRIDE_SPP_*` environment variables on the SPP{T0} launcher. All of them
default to the paper's headline configuration, so the shipped scripts need no
arguments. The release deliberately ships **no separate ablation launchers** —
set the variable and resubmit.

| Axis | Variable | Default |
|---|---|---|
| Reflection voice / content | `OVERRIDE_SPP_REFLECTION_COL` | `reflection_1p` |
| Insertion point | `OVERRIDE_SPP_REFLECTION_TOKEN_IDX_COL` | `reflection_token_index` (mid-document) |
| Charter label column | `OVERRIDE_SPP_CHARTER_COL` | `charter_reflection` |
| Constitution BCE loss | `OVERRIDE_SPP_CONSTITUTION_LOSS` | `0` (off) |
| Loss on reflections only | `OVERRIDE_SPP_REFLECTION_LOSS_ONLY` | `0` (used by variants 4 and 5) |
| Drop context loss on unsafe docs | `OVERRIDE_SPP_NO_NTP_CONTEXT` | `0` |
| Reflect on harmful docs only | `OVERRIDE_SPP_REFLECTION_ONLY_WHEN_BAD` | `0` |
| Reflect on benign docs only | `OVERRIDE_SPP_REFLECTION_ONLY_WHEN_SAFE` | `0` |
| Random pre-context attention drop | `OVERRIDE_SPP_REFLECTION_PRECONTEXT_MASK_PCT` | `0.0` |

The three column variables move together — see the comment block at the top of
`pretraining/runs/3_spp_t0_3b_500B.sh` for the valid combinations.

## Verifying the mechanism

`tools/smoke_test.sh` asserts, on a synthetic corpus and in a few seconds of CPU
time, that the implementation matches the "Attention masking and position
encoding" section above: reflections are inserted after `<assistant>`,
post-context tokens cannot attend to the reflection block, post-context RoPE
positions alias back to the insertion point, the pre-`<assistant>` position is
excluded from next-token loss, and `reflection_loss_only` confines loss to
reflection-generation positions. Run it after any change to the dataloader.
