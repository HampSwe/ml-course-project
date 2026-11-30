# DLAB Synthetic Persona Pretraining sources

This directory contains selected, unmodified files from the DLAB SPP release. They are tracked as regular files in the course repository. See the source links for each complete upstream repository.

| Component | Pinned source | Included files |
| --- | --- | --- |
| SPP | [epfl-dlab/spp at `6fa7dc6`](https://github.com/epfl-dlab/spp/tree/6fa7dc6ae12ec8a018b75096869c26fa236f1a72) | Umbrella license and citation |
| `spp-data` | [epfl-dlab/spp-data at `ff474ce`](https://github.com/epfl-dlab/spp-data/tree/ff474cede2debdac946c5ef8eff7a7d46241dcfa) | Constitution, prompts, configuration, document safety scorer, reflection tokenizer and parser, reflection judge, and single-turn SFT response generation |
| `spp-training` | [epfl-dlab/spp-training at `a782a58`](https://github.com/epfl-dlab/spp-training/tree/a782a5810054571efba41f71b65ef823eaf798a4) | Hugging Face SFT trainer and supporting code, plus original SPP-MT launchers, loaders, overlays, and documentation for reference |
| `spp-evals` | [epfl-dlab/spp-evals at `cf545a0`](https://github.com/epfl-dlab/spp-evals/tree/cf545a077c585a82f3b81c046c2d624e3001e0ba) | Rubric judge and prompt |

Each component retains its upstream license and citation. The data component also includes the upstream third-party notices.

The course pipeline runs its own Apertus trainer. The included Megatron launchers are reference files for comparing the SPP-MT implementation and require the original upstream environment to run. The course setup fetches its FineWeb, Apertus, and fixed benchmark inputs separately.
