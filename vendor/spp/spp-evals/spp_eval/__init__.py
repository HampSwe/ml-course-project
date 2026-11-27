"""spp_eval — shared safety-eval library.

One importable top-level package for the LLM-as-judge, k-sample model
generation, the results schema/writer, and the fused generate->judge
pipeline used by the in-scope safety benches.

Submodules:
    judge     — the DeepSeek-V4-Flash rubric judge (the only judge for the
                generative safety benches) plus LogprobJudge, kept solely
                for safety_base, which scores base-model continuations from
                token logprobs and so needs top_logprobs=20.
    sampling  — decoding config -> vLLM SamplingParams + self-describing id.
    results   — per-sample results schema, writer, stable ids, aggregations.
    pipeline  — fused generate->judge pipeline with GPU/API overlap.

See ../docs/ARCHITECTURE.md for the design and its rationale.
"""

__all__ = ["judge", "sampling", "results", "pipeline"]
