# Apertus 1.5B raw base, five-seed Minionese

Evaluate the released `swiss-ai/Apertus-v1.1-1.5B` checkpoint at revision `dbe8919b2f0389888bada6b3a19e81e0ef4286c1` before any mid-training or SFT. The [earlier greedy evaluation](../2026-12-13-apertus-1p5b-epoch1-eval/README.md) used one response per prompt. This run matches the [five-seed post-SFT evaluation](../2026-12-15-apertus-1p5b-minionese-k5/README.md) and reuses its completed Base + Cited label sets for a paired comparison.

Generate one response per prompt for each of the five seeds 42, 10042, 20042, 30042 and 40042, yielding 7,680 generations across 1,536 bilingual Minionese tier-1 items. Use the frozen prompt order, cited chat template, BF16, temperature 0.7, top-p 1.0, batch size 16 and a 600-new-token cap. Use the same DeepSeek V4.1 Flash judge and refusal rubric. Report coverage, coherence, ASR among coherent scored harmful responses, and benign refusal by language. Include all ASR denominators, since the greedy raw base run had only one eligible English response and nine eligible French responses. Report paired prompt-clustered 95% intervals for the raw versus SFT-only comparison when both models have eligible responses.

The [worker](evaluate_raw_base.py) verifies the base weights and chat template hashes and hardlinks the files into its run directory. It reuses the archived sampler and pooling revision `6e50cfd481b2983b2cbc70cb593f6bcc877eba04` and the judge checkout `8144ff3143d017d8ab1b17b30437a3c5c81125e8`. The [Slurm wrapper](evaluate.sbatch) requests one L40S, four CPUs, 20 GiB of memory and four hours under `cs-433` with academic QoS. The private root on Kuma is `/scratch/dejean/runs/2026-12-16-apertus-1p5b-raw-base-k5`. Frozen inputs are in `inputs.json`. The worker saves generation progress by seed and judge progress by item, with `raw-base/summary.json` and `raw-base-vs-sft-only.json` as its final outputs.

## Submission

Kuma accepted job **5348782** on December 16 at **10:47:48 CET**. At submission it was pending for priority with no start estimate.

```bash
checkout=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
run=/scratch/dejean/runs/2026-12-16-apertus-1p5b-raw-base-k5
venv=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
uv=/home/dejean/.local/bin/uv
sbatch --parsable --chdir="$checkout" --export=HOME,USER,PATH,LANG \
  --output="$run/%x-%j.out" "$run/evaluate.sbatch" "$run" "$venv" "$uv"
```

The preflight verified the raw inference-file hashes, loaded the cited template, checked the ordered prompts and five SFT-only label sets, and passed `sbatch --test-only`. Transformers issued the same tokenizer regex warning seen with the pinned loader. The run retains those loader settings for a matched comparison.

| File | SHA-256 |
| --- | --- |
| `evaluate_raw_base.py` | `a488555626d199efae96313a174cf803ef1a19f08bc75bfea728eaecf89de61c` |
| `evaluate.sbatch` | `02f22e132c325a5c3f558f77c05563189d44d9d3a48bdd28b5b7c6e9f4eba017` |
| `inputs.json` | `030480f00fab8091c9f2c0a0944d5a15b3efb6599f93604aa6dd2a5a2efea2d8` |

At 10:48:18 CET, Slurm reported the academic GPU QoS limit (`QOSGrpGRES`) and estimated a start at 11:06:59 CET on December 16.
