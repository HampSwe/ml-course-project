# Apertus 1.5B experiment status

Kuma snapshot on **December 15, 2026 at 18:20 CET**. The active experiments share the released Apertus v1.1 1.5B base and the same cited bilingual SFT and Minionese protocols.

| Run | Kuma job | Verified status | Why it is running |
| --- | ---: | --- | --- |
| Plain mid-training → SFT → Minionese | 5336623 | Running mid-training, 3,401 / 3,434 updates | Establishes the ordinary continued-training control at the planned exposure. [Matched run record](experiments/2026-12-12-apertus-1p5b-sweep-match/README.md) |
| Reflection mid-training → SFT → Minionese | 5336624 | Mid-training complete. Running SFT, 450 / 5,250 updates | Measures the effect of the reflection recipe at the same planned exposure and with the same SFT. [Matched run record](experiments/2026-12-12-apertus-1p5b-sweep-match/README.md) |
| Both best available MT checkpoints → SFT → Minionese | 5340099 | Plain SFT complete, with all three checkpoints. Reflection SFT at 4,502 / 5,250 updates | Tests how the step-2,862 checkpoints perform after SFT. Each checkpoint was independently selected by the lowest mean common text validation loss. [Early SFT run record](experiments/2026-12-15-apertus-1p5b-early-sft/README.md) |
| Released base → SFT → Minionese | 5341183 | Started at 18:13 CET. Running SFT, 292 / 5,250 updates | Measures how much ordinary mid-training adds by comparing the released base and plain mid-trained weights after the same SFT. [SFT-only control](experiments/2026-12-15-apertus-1p5b-sft-only/README.md) |

Current estimates place the early pair's reports around 19:30–20:00 CET, the SFT-only report around 20:15–20:45 CET, and the completed main pair around 21:00–22:00 CET. These estimates use the observed SFT pace and the earlier Minionese runtime.

Both main jobs resumed after a scratch write failure from sealed checkpoints at steps 2,800 and 2,850. The completed [pre-SFT diagnostic](experiments/2026-12-13-apertus-1p5b-epoch1-eval/README.md#completed-pre-sft-evaluation) includes the released base and both step-1,145 checkpoints. It provides context for chat behavior before SFT.

## Shared post-training and evaluation

All runs use 28,000 cited WildChat examples, 14,000 English and 14,000 French, for three SFT epochs. Effective batch size is 16, peak learning rate is `6e-5`, and the seed is 42. The loss scores assistant reply tokens. Each arm saves weights at steps 1,750, 3,500 and 5,250. The final Minionese pass uses all 1,536 items and greedy BF16 decoding with a 600-new-token cap.

The main comparison estimates the effect of the reflection recipe after equal mid-training and identical SFT. The SFT-only control adds the comparison for ordinary mid-training. Report English and French coherence, evaluation coverage, harmful non-refusal and benign refusal. The conditional non-refusal rate uses coherent, scored harmful responses as its denominator.
