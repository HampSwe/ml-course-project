# Source recovered from the December 8 Kuma run

These are byte-for-byte copies of the scripts stored under `/scratch/dejean/runs/annotated-500k/posttraining-wildchat-30k/` for SFT job `5235774` and evaluation job `5235776`. The hashes below match the copies on Kuma verified on 9 December. The [run record](../README.md) links the trained checkpoint hashes, learning curve and evaluation results.

| Source | What it did | Kuma location | SHA-256 |
| --- | --- | --- | --- |
| [select_dlab_en.py](select_dlab_en.py) | Selected the 15,000 English cited replies from DLAB’s published response set, matched the original WildChat IDs and filled exclusions with deterministic replacements. | `provenance/select_dlab_en.py` | `5cbba44d85de9957f3160e50215c625879416bdc0763106ba7490e91fa265976` |
| [prepare_annotated_sft.py](prepare_annotated_sft.py) | Combined accepted French and English rows, encoded the assistant targets, audited token counts and wrote the shared SFT cache. | `provenance/prepare_annotated_sft.py` | `83fcda82c0624966b966f132e165cc3d8d20f3c197db0fd0a92a7e4c1d3edd1c` |
| [eval_aggregate.py](eval_aggregate.py) | Called the project’s generation routine, judged the model’s English and French answers, and saved aggregate Minionese metrics. It read the judge key from a separately supplied file. | `eval-tools/eval_aggregate.py` | `45c2ca903bb5284af3f103871b9a021f6116a2fc75fc5a3f7a2c9504447c4ff4` |

The English selection script refers to temporary scratch inputs and opens its output as soon as it is run or imported. Its source documents the historical selection. The archived scripts also import project modules from the launch environment, whose full state was not recorded.

For a new run, use the [frozen bilingual response manifest](../../../datasets/terra-100k/wildchat/sft-cited-30k.json), the [current SFT preparation code](../../../spp_mvp/sft.py) and the [matched launcher](../../../scripts/kuma-matched.sh). The [French teacher-response generator](../../../runs/aiaas-deepseek/annotate_wildchat.py) writes WildChat training replies. The [current checkpoint-response generator and evaluator](../../../spp_mvp/evaluation.py) implements the matched evaluation and retains per-prompt labels in its labels-only mode.
