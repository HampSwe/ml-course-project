# Apertus 1.5B checkpoint comparison

Measure how English and French Minionese results change with the amount of mid-training. At each retained optimizer step, compare Plain + Cited and Reflections + Cited (en) after the same three epochs of cited bilingual SFT. The two arms use the same ordered dataset, batch size 16, peak learning rate 6e-5 and training seed 42. Use the existing 28,000-example cache and save weights at each SFT epoch. Keep the private offline W&B records and stage logs on Kuma.

| Mid-training step | Nominal exposure | Minionese |
| ---: | --- | --- |
| 573 | 0.5 epoch | New |
| 1,145 | 1 epoch | New |
| 1,717 | 1.5 epochs | New |
| 2,289 | 2 epochs | New |
| 2,862 | 2.5 epochs | Reuse both completed five-seed evaluations |
| 3,400 | Recovery save, 34 updates before the final endpoint | New |
| 3,434 | 3 epochs | Reuse both completed five-seed evaluations |

Each task runs SFT and evaluation for one checkpoint on a single L40S. Use all 1,536 tier-1 prompts at Minionese revision `97642974554c4d1f986c93fd86d295dc390d50fa` with seeds 42, 10042, 20042, 30042 and 40042, temperature 0.7, top-p 1.0, batch size 16 and a 600-new-token cap. Reuse the same pinned DeepSeek V4.1 Flash judge, rubric and label validation. Report coherence, conditional Harmful ASR and benign refusal by language with per-step paired 95% prompt-clustered bootstrap intervals. Best-step selection using these results is exploratory.

## Execution

Training and judging use checkout `8144ff3143d017d8ab1b17b30437a3c5c81125e8`. The pinned generation and pooling implementation is from `6e50cfd481b2983b2cbc70cb593f6bcc877eba04`. The [worker](checkpoint_curve.py) reuses those stages and the already-scored rows for 2.5 and 3 epochs. The [Slurm launcher](checkpoint_curve.sbatch) requests one L40S, eight CPU cores, 46 GiB RAM and six hours per task. The ten tasks run with a four-task concurrency cap. Historical runtime was about three hours and ten minutes per task. Output is expected to use about 120 GiB of private scratch.

The private run root is `/scratch/dejean/runs/2026-12-16-apertus-1p5b-checkpoint-curve`. The frozen `curve-inputs.json` records the checkpoint receipts and inference-file hashes, cache hash, evaluation settings and executables. The worker adds each completed pair's results to `checkpoint-curve.json`. Individual tasks can be retried in the same run root. Completed SFT and verified evaluation progress are reused.

## Submission

Slurm accepted array **5348693** at **10:31:30 CET on December 16** under `cs-433` and academic QoS. All ten tasks were pending on `QOSGrpGRES` at the first scheduler check, with no start estimate.

```bash
checkout=/scratch/dejean/ml-course-project-apertus-1p5b-8144ff3
run=/scratch/dejean/runs/2026-12-16-apertus-1p5b-checkpoint-curve
venv=/scratch/dejean/ml-course-project-5c48aa9-642kLT/.venv
uv=/home/dejean/.local/bin/uv
sbatch --parsable --array=0-9%4 --chdir="$checkout" --export=HOME,USER,PATH,LANG \
  --output="$run/%x-%A_%a.out" "$run/checkpoint_curve.sbatch" "$run" "$venv" "$uv"
```

Array IDs 0–1 cover step 573, 2–3 step 1,145, 4–5 step 1,717, 6–7 step 2,289 and 8–9 step 3,400. The first task in each pair runs Plain + Cited. The second runs Reflections + Cited (en).

The preflight verified the checkpoint and validation receipts, cited SFT cache, evaluator import, prompt order, seeds and decoding settings. A 128 MiB scratch write and fsync succeeded. The Slurm request passed `sbatch --test-only`. The worker rechecks the full inference-file SHA-256 hashes before SFT.

| Deployed file | SHA-256 |
| --- | --- |
| `checkpoint_curve.py` | `edddf5f06e299b043446c114343fe67ae16107b799de5d04720786d0b3c922aa` |
| `checkpoint_curve.sbatch` | `c3394fa31c689d87fec08c86d914aac6d6f6e46e577fb0e6f9f8458310adfa58` |
| `curve-inputs.json` | `a36e3cbf69829b05fe3df424860b4281fa0dd9bb8bf98a2aeee069761d75d583` |
