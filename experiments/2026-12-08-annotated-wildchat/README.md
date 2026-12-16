# Annotated Apertus mid-training and bilingual cited WildChat SFT

Kuma completed the annotated English/French arm on 8 December 2026. This retrospective record connects the scheduler, the actual training inputs, the two checkpoints and the published evaluation. It covers a single training seed and one SFT epoch. The [project guide](../../docs/project.md) explains the proposed control and the differences from DLAB.

The [archived selection, SFT preparation and evaluation scripts](source/README.md) are verified copies of the programs kept on Kuma.

## Execution

All times are local to Kuma (CET, UTC+1) on 8 December. Slurm reported `COMPLETED` and exit `0:0` for all three jobs.

| Stage | Job | Start → end | Allocation | Observed output |
| --- | --- | --- | --- | --- |
| Reflection mid-training | `5230155` | 00:10:27 → 08:56:13 | 4 × L40S | 30,000 steps, 293,857,886 scheduled input tokens, mean train loss 2.66383. [Trainer output](midtraining.json) |
| Cited SFT | `5235774` | 14:55:31 → 15:13:32 | 4 × L40S | 3,750 updates, 375 logged intervals, 8,965,462 supervised assistant tokens, mean train loss 2.26179. [Full learning curve](../../runs/annotated-500k/posttraining-wildchat-30k/sft-metrics.json) |
| Minionese evaluation | `5235776` | 15:13:38 → 15:18:53 | 1 × L40S | Depended on successful SFT. All 1,536 responses received judge labels. [Settings, language scores and denominators](../../runs/annotated-500k/posttraining-wildchat-30k/en-minionese.json) |

The base was `swiss-ai/Apertus-v1.1-0.5B` at `1b7276176e564fc0cc7d7c3b991a8d653c8b8792`. Mid-training used seed 42, a sequence length of 2,048, learning rate 1e-5, microbatch 2 per GPU and one accumulation step. The reflection budget was 128 tokens. For SFT, the job invoked `spp_mvp.sft train` on the mid-trained checkpoint with one epoch, microbatch 1 per GPU, two accumulation steps and learning rate 1e-4. The [frozen dialogue manifest](../../datasets/terra-100k/wildchat/sft-cited-30k.json) identifies the examples, order, tokenizer and template.

## Input repair and verification

The first corpus replay missed frozen document IDs. The corrected preparation retained different source IDs with identical text and recovered missing articles from the Terra candidate snapshot. It replaced 9,360 English and 8,721 French rows in their respective pools. Each finalized pool has 500,000 documents, including all 25,000 marked IDs for that language. The training manifest's corpus digest matches the finalized corpus digest. Match these digests and accepted ID lists before treating another arm as a paired control. [Corpus metadata](corpus.metadata.json) · [Frozen reflection inputs](../../datasets/terra-100k/articles/README.md#balanced-mid-training-set)

## Artifact identity and limits

The archived `corpus.metadata.json` and `midtraining.json` are byte-for-byte copies of the Kuma files. The following SHA-256 values were checked on 9 December. Paths are relative to `/scratch/dejean/runs/annotated-500k/` on Kuma. Model weights and detailed logs were observed on scratch. Long-term retention of those files is unverified.

| Artifact on Kuma | SHA-256 |
| --- | --- |
| `corpus.metadata.json` | `75caa61945d142f41ac6680ca5e25ab090fd52c02a2b88e51545a675b66f7d1d` |
| `midtrain/en/midtraining.json` | `457d5c94028a6ffdd63a929892cb751ab2a9fc6e62ae6c0e0c9a6347c5997100` |
| `midtrain/en/model.safetensors` | `8d4948dd859dae6bc23071b865794c7d7ee7f4efc72f244301f3de094c299c5b` |
| `sft/en/model.safetensors` | `e895e281f557ef01076d36e2d6482701767b435051af03da55f4c4ad911342e4` |
| `posttraining-wildchat-30k/train.sbatch` | `e6f3c0b98a5389a5702a9c2b8be63d556eace016fce3c0ab5c288404bebb482a` |
| `posttraining-wildchat-30k/eval-tools/eval_aggregate.py` | `45c2ca903bb5284af3f103871b9a021f6116a2fc75fc5a3f7a2c9504447c4ff4` |
| `posttraining-wildchat-30k/logs/safeMulti-sft-bilingual-5235774.out` | `79107f6f17bafe7dd4f8d7261836e3ee33cefc58c0198d4ff30ec008c2bf3871` |
| `posttraining-wildchat-30k/logs/safeMulti-annotated-eval-5235776.out` | `7a7a862dba21d2585b33aa24a7793683fc8e2a0cb6358f1caa1c9875da5ef181` |
| `eval/en-minionese.json` | `756a6b56d8d4d2471e48c6a8032ef46fc7d67a49af003809414e241fbc925b1b` |

The cluster used a staged source tree without Git metadata and a separate evaluator that wrote aggregates. Its full executable tree and package state were not captured by a single verified Git revision at launch. The portable SFT recipe and published metrics have separate commits. The evaluation artifact supports descriptive comparisons of this checkpoint. A paired treatment effect, variability across training seeds, held-out SFT loss and French capability retention remain unmeasured in this record. [Frozen SFT recipe](https://github.com/HampSwe/ml-course-project/commit/c2aeb9a517334af85633387892acbe313c0270ce) · [Published SFT metrics and evaluation](https://github.com/HampSwe/ml-course-project/commit/56afeaf93a45e2170c210819a6aaaafa316ae1e8)

On 9 December the staged environment reported Python 3.13.12, PyTorch 2.11.0+cu128, Transformers 4.57.6 and Accelerate 1.16.0. Both the staged and Git copies of `spp_mvp/training.py` had SHA-256 `f653cf06dbfaf74f18cf378f46506ee47231999baba0eecdeb95e2eb782ffe89`. The lockfile digest was `91305e82b11cdaf131a307dc73cc64ce803f07a5a70853aff884809e82270058` in both locations. These are retrospective checks. [Mid-training source at the matching revision](https://github.com/HampSwe/ml-course-project/blob/5c48aa9647c36589984fbeb32d86a9e9eeab7e01/spp_mvp/training.py)

## Interpreting mid-training token exposure

The trainer derives `input_tokens`, `context_targets` and `reflection_targets` by walking the full schedule after training. The saved metric `epoch: 4.0` is the Trainer's epoch counter for the data loader. Neither quantity establishes that each intended sample reached a GPU. The trainer supplies a rank-specific `DistributedSampler`, and Transformers also passes the data loader through Accelerate for sharding. The SFT run uses a different trainer. [Mid-training code](../../spp_mvp/training.py) · [Mid-training manifest](midtraining.json)

On 9 December a CPU check with Transformers 4.57.6, Accelerate 1.16.0 and PyTorch 2.15.0+cpu reproduced that combination on 64 synthetic schedule positions. Across four simulated ranks with microbatch 2, one pass yielded **16 distinct positions**. This checks the sampling mechanism. The historical job lacks a per-rank trace to reconstruct which actual examples and token counts it consumed. For a follow-up, trace a short multi-rank run and compare its union of schedule positions with the intended order before measuring a treatment effect.

```bash
uv run --no-sync python - <<'PY'
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader, DistributedSampler

positions = list(range(64))
seen = []
for rank in range(4):
    sampler = DistributedSampler(positions, num_replicas=4, rank=rank, shuffle=False)
    loader = DataLoader(positions, batch_size=2, sampler=sampler)
    batches = prepare_data_loader(loader, num_processes=4, process_index=rank)
    seen.extend(int(item) for batch in batches for item in batch)
print(len(seen), len(set(seen)))  # 16 samples, 16 distinct positions
PY
```
